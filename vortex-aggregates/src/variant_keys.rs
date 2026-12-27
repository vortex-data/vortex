// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! Approximate membership of top-level object keys in a Variant column.

use vortex_array::ArrayRef;
use vortex_array::Canonical;
use vortex_array::Columnar;
use vortex_array::ExecutionCtx;
use vortex_array::aggregate_fn::Accumulator;
use vortex_array::aggregate_fn::AggregateArgs;
use vortex_array::aggregate_fn::AggregateFnId;
use vortex_array::aggregate_fn::AggregateFnVTable;
use vortex_array::aggregate_fn::EmptyOptions;
use vortex_array::aggregate_fn::definedness::DefinedBatch;
use vortex_array::aggregate_fn::session::AggregateFnSessionExt;
use vortex_array::arrays::variant::VariantArraySlotsExt;
use vortex_array::dtype::DType;
use vortex_array::dtype::Nullability::Nullable;
use vortex_array::scalar::Scalar;
use vortex_error::VortexResult;
use vortex_error::vortex_ensure;
use vortex_session::VortexSession;
use vortex_session::registry::CachedId;

/// A 256-bit Bloom filter. The wire format uses the low three bytes of FNV-1a over the
/// UTF-8 key as bit positions, numbered from the least significant bit of each byte.
/// Only a negative probe proves absence.
#[derive(Clone, Copy, Debug, Default)]
pub struct KeyFilter([u8; 32]);

impl KeyFilter {
    fn positions(key: &str) -> impl Iterator<Item = (usize, u8)> {
        let hash = key.bytes().fold(0x811c9dc5_u32, |hash, byte| {
            (hash ^ u32::from(byte)).wrapping_mul(0x01000193)
        });
        hash.to_le_bytes()
            .into_iter()
            .take(3)
            .map(|bit| (usize::from(bit / 8), 1 << (bit % 8)))
    }

    /// Include every top-level field, even when its value is Variant null.
    pub fn insert(&mut self, key: &str) {
        for (byte, bit) in Self::positions(key) {
            self.0[byte] |= bit;
        }
    }

    /// Malformed or unknown statistics cannot rule a key out.
    pub fn excludes(bytes: &[u8], key: &str) -> bool {
        bytes.len() == 32 && Self::positions(key).any(|(byte, bit)| bytes[byte] & bit == 0)
    }

    /// Encode the key filter as a binary statistic.
    pub fn scalar(&self) -> Scalar {
        Scalar::binary(self.0.to_vec(), Nullable)
    }
}

/// Zone statistic for top-level Variant keys. A null partial means an encoding could
/// not establish coverage. It invalidates the whole zone, including across chunk boundaries.
#[derive(Clone, Debug)]
pub struct VariantKeys;

impl AggregateFnVTable for VariantKeys {
    type Options = EmptyOptions;
    type Partial = Option<KeyFilter>;

    fn id(&self) -> AggregateFnId {
        static ID: CachedId = CachedId::new("vortex.variant_keys");
        *ID
    }

    fn serialize(&self, _: &EmptyOptions) -> VortexResult<Option<Vec<u8>>> {
        Ok(Some(Vec::new()))
    }

    fn deserialize(&self, bytes: &[u8], _: &VortexSession) -> VortexResult<EmptyOptions> {
        vortex_ensure!(bytes.is_empty(), "variant_keys takes no options");
        Ok(EmptyOptions)
    }

    fn return_dtype(&self, _: &EmptyOptions, dtype: &DType) -> Option<DType> {
        dtype.is_variant().then_some(DType::Binary(Nullable))
    }

    fn partial_dtype(&self, options: &EmptyOptions, dtype: &DType) -> Option<DType> {
        self.return_dtype(options, dtype)
    }

    fn empty_partial(&self, _: AggregateArgs<'_, EmptyOptions>) -> VortexResult<Self::Partial> {
        Ok(Some(KeyFilter::default()))
    }

    fn partial_from_scalar(
        &self,
        _: AggregateArgs<'_, EmptyOptions>,
        scalar: &Scalar,
    ) -> VortexResult<Self::Partial> {
        Ok(scalar
            .as_binary()
            .value()
            .and_then(|bytes| <[u8; 32]>::try_from(bytes.as_ref()).ok().map(KeyFilter)))
    }

    fn merge_partials(
        &self,
        _: AggregateArgs<'_, EmptyOptions>,
        left: Self::Partial,
        right: Self::Partial,
    ) -> VortexResult<Self::Partial> {
        Ok(left.zip(right).map(|(mut a, b)| {
            for (byte, other) in a.0.iter_mut().zip(b.0) {
                *byte |= other;
            }
            a
        }))
    }

    fn to_scalar(
        &self,
        _: AggregateArgs<'_, EmptyOptions>,
        partial: &Self::Partial,
    ) -> VortexResult<Scalar> {
        Ok(partial
            .as_ref()
            .map_or_else(|| Scalar::null(DType::Binary(Nullable)), KeyFilter::scalar))
    }

    fn is_saturated(&self, _: AggregateArgs<'_, EmptyOptions>, state: &Self::Partial) -> bool {
        state.is_none()
    }

    fn try_accumulate_defined(
        &self,
        args: AggregateArgs<'_, EmptyOptions>,
        state: &mut Self::Partial,
        batch: &DefinedBatch<'_>,
        ctx: &mut ExecutionCtx,
    ) -> VortexResult<bool> {
        // Parent nulls contribute no keys. Select visible rows before canonicalization
        // so a validity wrapper does not hide the storage kernel.
        let defined = batch.definedness();
        let visible = defined.present() & defined.defined();
        if !visible.all_false() {
            let rows = batch.stored().filter(visible)?.execute::<Columnar>(ctx)?;
            self.accumulate(args, state, &rows, ctx)?;
        }
        Ok(true)
    }

    fn accumulate(
        &self,
        args: AggregateArgs<'_, EmptyOptions>,
        state: &mut Self::Partial,
        batch: &Columnar,
        ctx: &mut ExecutionCtx,
    ) -> VortexResult<()> {
        // Repartitioning wraps the storage in a canonical Variant. Its storage kernel
        // covers the whole object only when no fields live in a shredded child.
        if let Columnar::Canonical(Canonical::Variant(array)) = batch
            && array.shredded().is_none()
            && let Some(kernel) = ctx
                .session()
                .aggregate_fns()
                .find_aggregate_kernel(array.core_storage().encoding_id(), self.id())
        {
            let storage = array.core_storage();
            let mut acc = Accumulator::try_new(VariantKeys, EmptyOptions, storage.dtype().clone())?;
            if kernel.try_accumulate(&mut acc, storage, ctx)? {
                // Empty storage contributes nothing. A null partial invalidates coverage.
                if let Some(partial) = acc.take_partial() {
                    *state = self.merge_partials(args, *state, partial)?;
                }
                return Ok(());
            }
        }
        *state = None;
        Ok(())
    }

    fn finalize(
        &self,
        _: AggregateArgs<'_, EmptyOptions>,
        partials: ArrayRef,
    ) -> VortexResult<ArrayRef> {
        Ok(partials)
    }

    fn finalize_scalar(
        &self,
        args: AggregateArgs<'_, EmptyOptions>,
        partial: &Self::Partial,
    ) -> VortexResult<Scalar> {
        self.to_scalar(args, partial)
    }
}

#[cfg(test)]
mod tests {
    use vortex_array::Canonical;
    use vortex_array::IntoArray;
    use vortex_array::VortexSessionExecute;
    use vortex_array::aggregate_fn::Accumulator;
    use vortex_array::aggregate_fn::AggregateDTypes;
    use vortex_array::aggregate_fn::AggregateFnVTable;
    use vortex_array::aggregate_fn::DynAccumulator;
    use vortex_array::aggregate_fn::EmptyOptions;
    use vortex_array::dtype::DType;
    use vortex_array::dtype::Nullability::Nullable;
    use vortex_array::scalar::Scalar;
    use vortex_error::VortexResult;
    use vortex_session::VortexSession;

    use super::KeyFilter;
    use super::VariantKeys;

    #[test]
    fn empty_variant_preserves_known_keys() -> VortexResult<()> {
        let mut ctx = VortexSession::empty().create_execution_ctx();
        let dtype = DType::Variant(Nullable);
        let empty = Canonical::empty(&dtype).into_array();
        let mut acc = Accumulator::try_new(VariantKeys, EmptyOptions, dtype)?;
        let mut filter = KeyFilter::default();
        filter.insert("region");
        acc.fold_partial(Some(filter))?;

        acc.accumulate(&empty, &mut ctx)?;
        assert_eq!(acc.final_scalar()?, filter.scalar());
        Ok(())
    }

    #[test]
    fn unknown_coverage_invalidates_either_merge_order() -> VortexResult<()> {
        let dtypes =
            AggregateDTypes::try_new(&VariantKeys, &EmptyOptions, DType::Variant(Nullable))?;
        let args = dtypes.args(&EmptyOptions);
        let mut filter = KeyFilter::default();
        filter.insert("region");
        let known = Some(filter);
        let unknown =
            VariantKeys.partial_from_scalar(args, &Scalar::null(DType::Binary(Nullable)))?;

        for (left, right) in [(known, unknown), (unknown, known)] {
            let merged = VariantKeys.merge_partials(args, left, right)?;
            assert!(VariantKeys.finalize_scalar(args, &merged)?.is_null());
        }
        Ok(())
    }
}
