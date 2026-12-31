// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

use vortex_array::ArrayRef;
use vortex_array::ExecutionCtx;
use vortex_array::IntoArray;
use vortex_array::arrays::BitmapIndices;
use vortex_array::arrays::BoolArray;
use vortex_array::arrays::ConstantArray;
use vortex_array::arrays::Patched;
use vortex_array::arrays::PatchedArray;
use vortex_array::arrays::PrimitiveArray;
use vortex_array::arrays::patched::PatchedArraySlotsExt;
use vortex_array::arrays::patched::PatchedSlots;
use vortex_array::arrays::primitive::PrimitiveArrayExt;
use vortex_array::dtype::DType;
use vortex_array::dtype::Nullability;
use vortex_array::dtype::PType;
use vortex_array::match_each_unsigned_integer_ptype;
use vortex_array::patches::PATCH_CHUNK_SIZE;
use vortex_array::patches::Patches;
use vortex_array::patches::PatchesParts;
use vortex_array::scalar::Scalar;
use vortex_array::stats::Stat;
use vortex_array::validity::Validity;
use vortex_buffer::BitBufferMut;
use vortex_error::VortexError;
use vortex_error::VortexResult;

use crate::Child;
use crate::Encoded;
use crate::EncodedChildren;
use crate::Scheme;

/// Smallest nonconstant patch values worth compressing.
const MIN_PATCH_VALUE_BYTES: u64 = 16 * 1024;

fn set_patch_bits<I: Into<u64> + Copy>(
    rows: &[I],
    offset: usize,
    bits: &mut BitBufferMut,
) -> VortexResult<()> {
    for &row in rows {
        let rel = usize::try_from(row.into())? - offset;
        bits.set(rel);
    }
    Ok(())
}

fn is_constant(values: &ArrayRef, ctx: &mut ExecutionCtx) -> bool {
    vortex_aggregates::compute_stat(values, Stat::IsConstant, ctx)
        .ok()
        .flatten()
        .and_then(|value| value.as_bool().value())
        .unwrap_or_default()
}

/// Compresses the given patches by downscaling integers and checking for constant values.
pub fn compress_patches(patches: Patches, ctx: &mut ExecutionCtx) -> VortexResult<Patches> {
    let indices = patches
        .indices()
        .clone()
        .execute::<PrimitiveArray>(ctx)?
        .narrow(ctx)?
        .into_array();

    let values = patches.values();
    let values = if is_constant(values, ctx) {
        ConstantArray::new(values.execute_scalar(0, ctx)?, values.len()).into_array()
    } else {
        values.clone()
    };
    let chunk_offsets = patches
        .chunk_offsets()
        .as_ref()
        .map(|offsets| {
            let offsets_primitive = offsets
                .clone()
                .execute::<PrimitiveArray>(ctx)?
                .narrow(ctx)?
                .into_array();
            Ok::<ArrayRef, VortexError>(offsets_primitive)
        })
        .transpose()?;

    Patches::new(
        patches.array_len(),
        patches.offset(),
        indices,
        values,
        chunk_offsets,
        ctx,
    )
}

/// The children a scheme registers for its patches.
pub(crate) struct PatchChildren {
    /// Children to compress, registered after the scheme's own.
    pub(crate) compress: Vec<Child>,
    /// Children to keep as they are, registered after the scheme's own.
    pub(crate) keep: Vec<Child>,
}

impl PatchChildren {
    fn keep(keep: Vec<Child>) -> Self {
        Self {
            compress: Vec::new(),
            keep,
        }
    }
}

/// Patches a scheme stores with its encoding.
pub(crate) enum KeptPatches {
    /// The encoding has no patches.
    None,
    /// Patches compressed by [`compress_patches`] and stored inside the encoding.
    Interior {
        /// The length of the patched array.
        array_len: usize,
        /// The offset of the patches into the patched array.
        offset: usize,
        /// Whether the patches have chunk offsets.
        has_chunk_offsets: bool,
        /// The offset of the patches into their first chunk.
        offset_within_chunk: Option<usize>,
    },
    /// Patches in a [`Patched`] array around a placeholder for the encoding.
    Patched {
        array: ArrayRef,
        compress_values: bool,
    },
}

impl KeptPatches {
    /// Registers the arrays of `patches` as children of `scheme` from `index`, in a [`Patched`]
    /// array when `patched` is set and inside the encoding otherwise.
    ///
    /// # Errors
    ///
    /// Returns an error if the patches cannot be narrowed or transposed.
    pub(crate) fn new(
        scheme: &dyn Scheme,
        index: usize,
        array: &ArrayRef,
        patches: Option<Patches>,
        patched: bool,
        ctx: &mut ExecutionCtx,
    ) -> VortexResult<(Self, PatchChildren)> {
        let Some(patches) = patches else {
            return Ok((Self::None, PatchChildren::keep(Vec::new())));
        };

        if patched {
            let patched = Patched::from_array_and_patches(array.clone(), &patches, ctx)?;
            let values = patched.patch_values();
            let compress_values =
                values.nbytes() >= MIN_PATCH_VALUE_BYTES || is_constant(values, ctx);
            let mut children = PatchChildren::keep(vec![
                Child::new(scheme, index + 1, patched.patch_indices().clone()),
                Child::new(scheme, index + 2, patched.lane_offsets().clone()),
            ]);
            let child = Child::new(scheme, index, values.clone());
            if compress_values {
                children.compress.push(child);
            } else {
                children.keep.push(child);
            }
            let patches = Self::Patched {
                array: patched.into_array(),
                compress_values,
            };
            return Ok((patches, children));
        }

        let (patches, keep) = Self::interior(scheme, index, Some(patches), ctx)?;
        Ok((patches, PatchChildren::keep(keep)))
    }

    /// Registers the arrays of `patches` as kept children of `scheme` from `index`, stored inside
    /// the encoding.
    ///
    /// # Errors
    ///
    /// Returns an error if the patches cannot be narrowed.
    pub(crate) fn interior(
        scheme: &dyn Scheme,
        index: usize,
        patches: Option<Patches>,
        ctx: &mut ExecutionCtx,
    ) -> VortexResult<(Self, Vec<Child>)> {
        let Some(patches) = patches else {
            return Ok((Self::None, Vec::new()));
        };
        let PatchesParts {
            array_len,
            offset,
            indices,
            values,
            chunk_offsets,
            offset_within_chunk,
        } = compress_patches(patches, ctx)?.into_parts();
        let has_chunk_offsets = chunk_offsets.is_some();
        let mut keep = Vec::with_capacity(2 + usize::from(has_chunk_offsets));
        keep.push(Child::new(scheme, index, indices));
        keep.push(Child::new(scheme, index + 1, values));
        if let Some(chunk_offsets) = chunk_offsets {
            keep.push(Child::new(scheme, index + 2, chunk_offsets));
        }
        let patches = Self::Interior {
            array_len,
            offset,
            has_chunk_offsets,
            offset_within_chunk,
        };
        Ok((patches, keep))
    }

    /// Builds the encoding with `build` and wraps it in its [`Patched`] array, if any.
    ///
    /// # Errors
    ///
    /// Returns an error if a patch child is missing, `build` fails, or the built encoding does not
    /// match the placeholder.
    pub(crate) fn build(
        self,
        children: &mut EncodedChildren,
        build: impl FnOnce(Option<Patches>) -> VortexResult<ArrayRef>,
    ) -> VortexResult<ArrayRef> {
        match self {
            Self::None => build(None),
            Self::Interior {
                array_len,
                offset,
                has_chunk_offsets,
                offset_within_chunk,
            } => {
                let [indices, values] = children.kept()?;
                let chunk_offsets = if has_chunk_offsets {
                    let [chunk_offsets] = children.kept()?;
                    Some(chunk_offsets)
                } else {
                    None
                };
                // SAFETY: the parts of valid patches, unchanged.
                let patches = unsafe {
                    Patches::new_unchecked(
                        array_len,
                        offset,
                        indices,
                        values,
                        chunk_offsets,
                        offset_within_chunk,
                    )
                };
                build(Some(patches))
            }
            Self::Patched {
                array,
                compress_values,
            } => {
                let inner = build(None)?;
                let [patch_indices, lane_offsets] = children.kept()?;
                let [patch_values] = if compress_values {
                    children.compressed()?
                } else {
                    children.kept()?
                };
                let slots = PatchedSlots {
                    inner,
                    lane_offsets,
                    patch_indices,
                    patch_values,
                }
                .into_slots();
                // SAFETY: each new slot holds the same values as the one it replaces.
                unsafe { array.with_slots(slots) }
            }
        }
    }
}

/// Encodes `len` rows of `fill` with `patches` as a [`Patched`] array around a constant.
///
/// When `allow_bitmap_indices` is true and a 1-bit-per-row presence bitmap is more compact than
/// 10-bit chunk-relative `u16` indices (`patch_count * 10 > len`), patch positions are encoded as a
/// [`BitmapIndices`] array wrapping a child `Bool` array that participates in BtrBlocks boolean
/// compression.
///
/// # Errors
///
/// Returns an error if `patches` do not patch an array of `len` rows of `fill`'s type.
pub(crate) fn encode_patched_constant(
    scheme: &dyn Scheme,
    fill: Scalar,
    len: usize,
    patches: &Patches,
    allow_bitmap_indices: bool,
    ctx: &mut ExecutionCtx,
) -> VortexResult<Encoded> {
    let patch_count = patches.num_patches();
    if allow_bitmap_indices && patch_count * 10 > len {
        let indices_prim = patches.indices().clone().execute::<PrimitiveArray>(ctx)?;
        let offset = patches.offset();
        let mut bits = BitBufferMut::new_unset(len);
        match_each_unsigned_integer_ptype!(indices_prim.ptype(), |I| {
            set_patch_bits(indices_prim.as_slice::<I>(), offset, &mut bits)?;
        });
        let bool_mask = BoolArray::new(bits.freeze(), Validity::NonNullable).into_array();
        let patched = Patched::from_bitmap(
            ConstantArray::new(fill, len).into_array(),
            bool_mask.clone(),
            patches.values().clone(),
            ctx,
        )?;
        let values = patched.patch_values().clone();
        let compress = vec![
            Child::new(scheme, 0, values),
            Child::new(scheme, 1, bool_mask),
        ];
        let keep = vec![Child::new(scheme, 2, patched.lane_offsets().clone())];
        return Ok(Encoded::new(compress, keep, move |children, _| {
            let [patch_values, compressed_bitmap] = children.compressed()?;
            let [lane_offsets] = children.kept()?;
            let patch_indices = BitmapIndices::try_new(
                compressed_bitmap,
                DType::Primitive(PType::U16, Nullability::NonNullable),
                patch_count,
                0,
                u32::try_from(PATCH_CHUNK_SIZE)?,
            )?
            .into_array();
            let slots = PatchedSlots {
                inner: patched.inner().clone(),
                lane_offsets,
                patch_indices,
                patch_values,
            }
            .into_slots();
            // SAFETY: each new slot holds the same logical values as the one it replaces.
            unsafe { patched.into_array().with_slots(slots) }
        }));
    }

    let patched: PatchedArray =
        Patched::from_array_and_patches(ConstantArray::new(fill, len).into_array(), patches, ctx)?;
    let values = patched.patch_values().clone();
    let indices = patched.patch_indices().clone();
    let compress = vec![
        Child::new(scheme, 0, values),
        Child::new(scheme, 1, indices),
    ];
    let keep = vec![Child::new(scheme, 2, patched.lane_offsets().clone())];
    Ok(Encoded::new(compress, keep, move |children, _| {
        let [patch_values, patch_indices] = children.compressed()?;
        let [lane_offsets] = children.kept()?;
        let slots = PatchedSlots {
            inner: patched.inner().clone(),
            lane_offsets,
            patch_indices,
            patch_values,
        }
        .into_slots();
        // SAFETY: each new slot holds the same values as the one it replaces.
        unsafe { patched.into_array().with_slots(slots) }
    }))
}
