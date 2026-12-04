// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

use std::marker::PhantomData;
use std::mem::MaybeUninit;
use std::ops::Range;

use vortex_buffer::Buffer;
use vortex_error::VortexResult;
use vortex_error::vortex_ensure;
use vortex_error::vortex_ensure_eq;
use vortex_error::vortex_err;
use vortex_mask::Mask;

use crate::ArrayRef;
use crate::ArrayView;
use crate::ExecutionCtx;
use crate::arrays::Dict;
use crate::arrays::PiecewiseSequence;
use crate::arrays::Primitive;
use crate::arrays::dict::DictArraySlotsExt;
use crate::arrays::piecewise_sequence::block::is_repeated;
use crate::arrays::piecewise_sequence::block::repeated_source;
use crate::block::BlockBuf;
use crate::block::BlockOut;
use crate::block::BlockSource;
use crate::block::BlockValidity;
use crate::block::BlockValue;
use crate::block::OutputBlockSource;
use crate::block::SourceBlock;
use crate::block::Written;
use crate::dtype::NativePType;
use crate::dtype::UnsignedPType;
use crate::match_each_native_ptype;
use crate::match_each_unsigned_integer_ptype;

/// Whether `TakeExecuteAdaptor` may leave `(codes, values)` on `Dict` so a spine parent (or
/// `Dict::execute` at the root) can stream the lookup block by block.
pub(super) fn can_defer_to_dict(codes: &ArrayRef, values: &ArrayRef) -> bool {
    !values.is_empty()
        && !values.dtype().is_nullable()
        && !codes.dtype().is_nullable()
        && codes.dtype().is_unsigned_int()
        && values.is::<Primitive>()
        && codes.as_opt::<PiecewiseSequence>().is_none_or(is_repeated)
        && !super::compute::contains_fallible_scalar_fn(codes)
}

pub(super) fn source(
    array: ArrayView<'_, Dict>,
    ctx: &mut ExecutionCtx,
) -> VortexResult<Option<Box<dyn BlockSource>>> {
    if !can_defer_to_dict(array.codes(), array.values()) {
        return Ok(None);
    }
    let values = array.values().as_::<Primitive>();
    if let Some(runs) = array.codes().as_opt::<PiecewiseSequence>() {
        return Ok(Some(match_each_native_ptype!(values.ptype(), |T| {
            let table = values.to_buffer::<T>();
            repeated_source(runs, move |code| {
                table.get(usize::try_from(code)?).copied().ok_or_else(|| {
                    vortex_err!(
                        "dictionary code {code} out of bounds for {} values",
                        table.len()
                    )
                })
            })
        })));
    }
    if let Some(codes) = array.codes().as_opt::<Primitive>() {
        return Ok(Some(match_each_unsigned_integer_ptype!(
            codes.ptype(),
            |I| {
                match_each_native_ptype!(values.ptype(), |T| {
                    Box::new(Gather {
                        codes: codes.to_buffer::<I>(),
                        table: values.to_buffer::<T>(),
                        validity: Mask::new_true(array.len()),
                    }) as Box<dyn BlockSource>
                })
            }
        )));
    }
    let Some(codes_source) = array.codes().block_source(ctx)? else {
        return Ok(None);
    };
    let code_ptype = array.codes().dtype().as_ptype();
    Ok(Some(match_each_unsigned_integer_ptype!(code_ptype, |I| {
        match_each_native_ptype!(values.ptype(), |T| {
            Box::new(CodedGather::<I, T> {
                codes: codes_source,
                codes_scratch: None,
                table: values.to_buffer::<T>(),
                _index: PhantomData,
            }) as Box<dyn BlockSource>
        })
    })))
}

struct Gather<I, T> {
    codes: Buffer<I>,
    table: Buffer<T>,
    validity: Mask,
}

impl<I: UnsignedPType, T: NativePType> OutputBlockSource for Gather<I, T> {
    fn fill_output<'a>(
        &mut self,
        rows: Range<usize>,
        output: BlockOut<'a>,
        _validity: &mut BlockValidity<'_>,
    ) -> VortexResult<Written<'a>> {
        let codes = &self.codes[rows];
        let table = self.table.as_slice();
        // SAFETY: `gather_checked` bounds-checks every code, and the sink writes every slot.
        Ok(unsafe {
            let mut res = Ok(());
            let written = output.fill_with(|dst: &mut [MaybeUninit<T>]| {
                res = gather_checked(codes, table, dst);
            });
            res?;
            written
        })
    }
}

impl<I: UnsignedPType, T: NativePType> BlockSource for Gather<I, T> {
    fn output_source(&mut self) -> Option<&mut dyn OutputBlockSource> {
        Some(self)
    }

    fn validity(&self) -> &Mask {
        &self.validity
    }

    fn fill<'s>(
        &'s mut self,
        rows: Range<usize>,
        scratch: &mut BlockBuf,
        _validity: &mut BlockValidity<'_>,
    ) -> VortexResult<SourceBlock<'s>> {
        let len = rows.len();
        gather_checked(
            &self.codes[rows],
            self.table.as_slice(),
            scratch.values_mut::<T>(len),
        )?;
        Ok(SourceBlock::Scratch { offset: 0, len })
    }
}

/// Streams blocks of compressed dictionary codes through `codes` into a reusable L1 scratch block
/// and gathers the corresponding `T` values directly into the output or consumer block.
struct CodedGather<I, T> {
    codes: Box<dyn BlockSource>,
    codes_scratch: Option<Box<BlockBuf>>,
    table: Buffer<T>,
    _index: PhantomData<fn() -> I>,
}

impl<I, T> Drop for CodedGather<I, T> {
    fn drop(&mut self) {
        if let Some(scratch) = self.codes_scratch.take() {
            BlockBuf::give_back(scratch);
        }
    }
}

impl<I: UnsignedPType, T: NativePType> CodedGather<I, T> {
    fn gather_rows(
        &mut self,
        rows: Range<usize>,
        validity: &mut BlockValidity<'_>,
        sink: impl GatherSink<T>,
    ) -> VortexResult<()> {
        let n = rows.len();
        let scratch = self.codes_scratch.get_or_insert_with(BlockBuf::take);
        let codes = match self.codes.fill(rows, scratch, validity)? {
            SourceBlock::Scratch { offset, len } => {
                vortex_ensure_eq!(len, n, "dictionary code source emitted wrong row count");
                &scratch.values_mut::<I>(offset + len)[offset..offset + len]
            }
            SourceBlock::Lent(block) => block.as_slice::<I>(),
        };
        vortex_ensure_eq!(
            codes.len(),
            n,
            "dictionary code source emitted wrong row count"
        );
        gather_checked(codes, self.table.as_slice(), sink)
    }
}

impl<I: UnsignedPType, T: NativePType> OutputBlockSource for CodedGather<I, T> {
    fn fill_output<'a>(
        &mut self,
        rows: Range<usize>,
        output: BlockOut<'a>,
        validity: &mut BlockValidity<'_>,
    ) -> VortexResult<Written<'a>> {
        // SAFETY: `gather_rows` writes every slot of `dst` when `Ok(())` is returned.
        unsafe {
            let mut res = Ok(());
            let written = output.fill_with(|dst: &mut [MaybeUninit<T>]| {
                res = self.gather_rows(rows, validity, dst);
            });
            res?;
            Ok(written)
        }
    }
}

impl<I: UnsignedPType, T: NativePType> BlockSource for CodedGather<I, T> {
    fn output_source(&mut self) -> Option<&mut dyn OutputBlockSource> {
        Some(self)
    }

    fn validity(&self) -> &Mask {
        self.codes.validity()
    }

    fn block_offset(&self) -> usize {
        self.codes.block_offset()
    }

    fn fill<'s>(
        &'s mut self,
        rows: Range<usize>,
        scratch: &mut BlockBuf,
        validity: &mut BlockValidity<'_>,
    ) -> VortexResult<SourceBlock<'s>> {
        let len = rows.len();
        self.gather_rows(rows, validity, scratch.values_mut::<T>(len))?;
        Ok(SourceBlock::Scratch { offset: 0, len })
    }
}

/// Where [`gather_checked`] writes each code's value.
///
/// # Safety
///
/// `write_checked` must call `f` only on elements of `codes`: [`gather_checked`] bounds-checks
/// those codes and nothing else before `f` reads the table unchecked.
pub(crate) unsafe trait GatherSink<T: BlockValue> {
    fn write_checked<I: UnsignedPType>(self, codes: &[I], f: impl Fn(I) -> T);
}

// SAFETY: `f` is called once on each element of `codes`, zipped with the output slots.
unsafe impl<T: BlockValue> GatherSink<T> for &mut [T] {
    #[inline]
    fn write_checked<I: UnsignedPType>(self, codes: &[I], f: impl Fn(I) -> T) {
        for (out, &code) in self.iter_mut().zip(codes) {
            *out = f(code);
        }
    }
}

// SAFETY: `f` is called once on each element of `codes`, zipped with the output slots.
unsafe impl<T: BlockValue> GatherSink<T> for &mut [MaybeUninit<T>] {
    #[inline]
    fn write_checked<I: UnsignedPType>(self, codes: &[I], f: impl Fn(I) -> T) {
        assert_eq!(self.len(), codes.len());
        let (out_chunks, out_rem) = self.as_chunks_mut::<4>();
        let (code_chunks, code_rem) = codes.as_chunks::<4>();
        for (out, &[c0, c1, c2, c3]) in out_chunks.iter_mut().zip(code_chunks) {
            out[0].write(f(c0));
            out[1].write(f(c1));
            out[2].write(f(c2));
            out[3].write(f(c3));
        }
        for (out, &code) in out_rem.iter_mut().zip(code_rem) {
            out.write(f(code));
        }
    }
}

// SAFETY: `push_map` calls `f` once on each element of `codes`.
unsafe impl<T: BlockValue> GatherSink<T> for &mut BlockOut<'_> {
    #[inline]
    fn write_checked<I: UnsignedPType>(self, codes: &[I], f: impl Fn(I) -> T) {
        self.push_map(codes, f);
    }
}

/// Bounds-check every code in `codes` against `table` in one pass, then gather the values into
/// `sink`. Keeping the check outside the gather loop lets independent table loads execute together.
pub(crate) fn gather_checked<I: UnsignedPType, T: NativePType>(
    codes: &[I],
    table: &[T],
    sink: impl GatherSink<T>,
) -> VortexResult<()> {
    if codes.is_empty() {
        sink.write_checked(codes, |_| unreachable!("empty codes slice"));
        return Ok(());
    }
    let max_code = codes
        .iter()
        .fold(I::zero(), |a, &b| if a > b { a } else { b });
    vortex_ensure!(
        max_code.to_usize().is_some_and(|max| max < table.len()),
        "dictionary code out of bounds for {} values",
        table.len()
    );
    // SAFETY: a `GatherSink` calls the closure only on elements of `codes`, every one of which is
    // `<= max_code < table.len()` as checked above.
    sink.write_checked(codes, |code| unsafe { *table.get_unchecked(code.as_()) });
    Ok(())
}
