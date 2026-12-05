// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! Definedness masks tell an aggregate which stored values in a batch belong to the logical
//! column that it should describe.
//!
//! Vortex stores the children of nested arrays without applying their parents' nulls. When a
//! writer computes statistics, such as zone maps, for a child column, it cannot simply aggregate
//! the stored values, because some of them are not part of the column that a reader sees. This
//! happens in two ways.
//!
//! **Fields of a nullable struct.** A struct stores its validity separately from its fields. When
//! a struct row is null, each field still stores some value in that row, but a reader sees null.
//! Here the struct is null in row 1, where the field `s.a` stores `999`:
//!
//! ```text
//! row:              0      1      2      3
//! struct validity:  valid  null   valid  valid
//! stored `s.a`:     10     999    null   20
//! logical `s.a`:    10     null   null   20
//! ```
//!
//! The statistics of `s.a` must be min 10, max 20 and null count 2. Aggregating the stored values
//! instead gives max 999 and null count 1.
//!
//! **Elements of a null list.** A list column stores the elements of all its lists in one flat
//! child array, and a null list can still own elements there. Those elements are not part of the
//! elements column at all: a reader never sees them, not even as nulls. Here the list in row 1 is
//! null but owns the element `999`:
//!
//! ```text
//! list validity:     valid     null   valid
//! stored lists:      [10, 11]  [999]  [30]
//! stored elements:   10  11  999  30
//! logical elements:  10  11       30
//! ```
//!
//! The statistics of the elements must be min 10, max 30 and null count 0. Aggregating the stored
//! elements gives max 999, and reading `999` as null instead gives null count 1.
//!
//! A [`Definedness`] describes both cases for one stored batch, with one mask for each (see its
//! fields). Writers pass it to the aggregates along with each stored chunk. It is never written to
//! the file.
//!
//! [`DynAccumulator::accumulate_defined`] passes it to each aggregate in a [`DefinedBatch`]. An
//! aggregate can use it in three ways:
//!
//! - By default, the aggregate runs on the logical column that [`DefinedBatch::logical`] builds: it
//!   removes the stored rows that are not part of the column and replaces the rows hidden by a
//!   null ancestor with nulls. Aggregates over the same batch share this column and its cached
//!   statistics. Because the logical column can be nullable when the stored batch is not, callers
//!   that may pass undefined rows construct a nullable accumulator (nullable accumulators accept
//!   non-nullable batches as well).
//! - An aggregate can override [`AggregateFnVTable::try_accumulate_defined`] to read the stored
//!   batch and the masks directly, which avoids building the logical column. For example, a sum
//!   can skip the rows that either mask excludes.
//! - An aggregate that measures the stored data rather than the logical values, such as
//!   [`UncompressedSizeInBytes`], overrides it to ignore the definedness.
//!
//! [`DynAccumulator::accumulate_defined`]: crate::aggregate_fn::DynAccumulator::accumulate_defined
//! [`AggregateFnVTable::try_accumulate_defined`]: crate::aggregate_fn::AggregateFnVTable::try_accumulate_defined
//! [`UncompressedSizeInBytes`]: crate::aggregate_fn::fns::uncompressed_size_in_bytes::UncompressedSizeInBytes

use std::cell::OnceCell;
use std::ops::Range;

use vortex_error::VortexResult;
use vortex_error::vortex_ensure_eq;
use vortex_mask::Mask;

use crate::ArrayRef;
use crate::ExecutionCtx;
use crate::IntoArray;
use crate::arrays::ListArray;
use crate::arrays::PrimitiveArray;
use crate::arrays::list::ListArraySlotsExt;
use crate::arrays::list::element_mask_from_offsets;
use crate::builtins::ArrayBuiltins;
use crate::match_each_integer_ptype;

/// The rows of a stored batch that its logical column holds, and the rows of those that an
/// ancestor nulls out. See the [module documentation](self).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Definedness {
    /// Whether each stored row is part of the logical column at all.
    ///
    /// False for the elements of a list that is null, either itself or because an ancestor is
    /// null. Aggregates skip these rows entirely: they count neither as values nor as nulls. In the
    /// list example in the [module documentation](self), `present` is `[T, T, F, T]`.
    present: Mask,
    /// Whether each present row keeps its stored value in the logical column.
    ///
    /// False in the rows of a struct field where the struct or another ancestor is null.
    /// Aggregates treat these rows as null, whatever value is stored in them. In the struct example
    /// in the [module documentation](self), `defined` is `[T, F, T, T]`.
    ///
    /// Always true in the rows that are not present, so that a batch where no ancestor hides a row
    /// has an all-true mask.
    defined: Mask,
}

impl Definedness {
    /// Every row is present and defined.
    pub fn new_true(len: usize) -> Self {
        Self {
            present: Mask::new_true(len),
            defined: Mask::new_true(len),
        }
    }

    /// Combine the two masks, which must have the same length.
    pub fn try_new(present: Mask, defined: Mask) -> VortexResult<Self> {
        vortex_ensure_eq!(
            present.len(),
            defined.len(),
            "Present and defined masks must have the same length"
        );

        // Only the present rows can be undefined.
        let defined = if present.all_true() || defined.all_true() {
            defined
        } else {
            defined | &!&present
        };

        Ok(Self { present, defined })
    }

    /// The number of rows.
    pub fn len(&self) -> usize {
        self.present.len()
    }

    /// Whether there are no rows.
    pub fn is_empty(&self) -> bool {
        self.present.is_empty()
    }

    /// False in the rows that are absent from the logical column.
    pub fn present(&self) -> &Mask {
        &self.present
    }

    /// False in the present rows that are null in the logical column.
    pub fn defined(&self) -> &Mask {
        &self.defined
    }

    /// Whether the logical column is the stored batch: every row is present and defined.
    pub fn all_true(&self) -> bool {
        self.present.all_true() && self.defined.all_true()
    }

    /// The definedness on `range` of the rows.
    pub fn slice(&self, range: Range<usize>) -> Self {
        Self {
            present: self.present.slice(range.clone()),
            defined: self.defined.slice(range),
        }
    }

    /// The definedness on the rows of consecutive batches.
    pub fn concat<'a>(definedness: impl Iterator<Item = &'a Self> + Clone) -> VortexResult<Self> {
        Ok(Self {
            present: Mask::concat(definedness.clone().map(|d| &d.present))?,
            defined: Mask::concat(definedness.map(|d| &d.defined))?,
        })
    }

    /// The definedness on the fields of the struct `array`: a field is null where the struct is
    /// undefined or null.
    pub fn struct_fields(&self, array: &ArrayRef, ctx: &mut ExecutionCtx) -> VortexResult<Self> {
        vortex_ensure_eq!(self.len(), array.len());
        let validity = array.validity()?;
        if self.defined.all_false() || validity.definitely_no_nulls() {
            return Ok(self.clone());
        }

        let defined = &validity.execute_mask(array.len(), ctx)? & &self.defined;
        Self::try_new(self.present.clone(), defined)
    }

    /// The definedness on the elements of the list `array`. An element is present if a present,
    /// defined and valid list holds it. Every present element is defined.
    ///
    /// The elements of null lists, and any elements before the first or after the last offset,
    /// are absent.
    pub fn list_elements(&self, array: &ListArray, ctx: &mut ExecutionCtx) -> VortexResult<Self> {
        vortex_ensure_eq!(self.len(), array.len());
        let elements_len = array.elements().len();
        let mut lists = &self.present & &self.defined;
        let validity = array.as_ref().validity()?;
        if !lists.all_false() && !validity.definitely_no_nulls() {
            lists = &validity.execute_mask(array.len(), ctx)? & &lists;
        }

        if lists.all_false() || elements_len == 0 {
            return Self::try_new(Mask::new_false(elements_len), Mask::new_true(elements_len));
        }

        let offsets = array.offsets().clone().execute::<PrimitiveArray>(ctx)?;
        let present = match_each_integer_ptype!(offsets.ptype(), |O| {
            element_mask_from_offsets(offsets.as_slice::<O>(), &lists, 0..elements_len)
        });
        Self::try_new(present, Mask::new_true(elements_len))
    }

    /// The logical column of `stored`: its present rows, null where they are undefined.
    ///
    /// The result is lazy. Its dtype is nullable if some present row is undefined.
    fn apply(&self, stored: &ArrayRef) -> VortexResult<ArrayRef> {
        vortex_ensure_eq!(
            self.len(),
            stored.len(),
            "Definedness length must match the batch length"
        );

        let mut logical = stored.clone();
        if !self.defined.all_true() {
            logical = logical.mask(self.defined.clone().into_array())?;
        }

        if !self.present.all_true() {
            logical = logical.filter(self.present.clone())?;
        }

        Ok(logical)
    }
}

/// A stored batch and its [`Definedness`], shared by aggregates over the same rows.
pub struct DefinedBatch<'a> {
    stored: &'a ArrayRef,
    definedness: &'a Definedness,
    logical: OnceCell<ArrayRef>,
}

impl<'a> DefinedBatch<'a> {
    /// Bind a definedness with one row for each stored row.
    pub fn try_new(stored: &'a ArrayRef, definedness: &'a Definedness) -> VortexResult<Self> {
        vortex_ensure_eq!(
            definedness.len(),
            stored.len(),
            "Definedness length must match the batch length"
        );
        Ok(Self {
            stored,
            definedness,
            logical: OnceCell::new(),
        })
    }

    /// The stored batch, including the rows that are absent or undefined.
    pub fn stored(&self) -> &ArrayRef {
        self.stored
    }

    /// Which rows of the stored batch the logical column holds.
    pub fn definedness(&self) -> &Definedness {
        self.definedness
    }

    /// The logical column: present rows of the stored batch, null where undefined.
    ///
    /// Aggregates over the same `DefinedBatch` share the cached logical array and its statistics.
    pub fn logical(&self) -> VortexResult<&ArrayRef> {
        if self.definedness.all_true() {
            return Ok(self.stored);
        }

        if let Some(logical) = self.logical.get() {
            return Ok(logical);
        }

        let logical = self.definedness.apply(self.stored)?;
        Ok(self.logical.get_or_init(|| logical))
    }
}

#[cfg(test)]
mod tests {
    use std::num::NonZeroUsize;
    use std::sync::LazyLock;

    use rand::prelude::*;
    use rstest::rstest;
    use vortex_buffer::Buffer;
    use vortex_buffer::buffer;
    use vortex_error::VortexResult;
    use vortex_mask::Mask;
    use vortex_session::SessionExt;
    use vortex_session::VortexSession;

    use super::*;
    use crate::ArrayRef;
    use crate::IntoArray;
    use crate::VortexSessionExecute;
    use crate::aggregate_fn::AggregateFnRef;
    use crate::aggregate_fn::AggregateFnVTable;
    use crate::aggregate_fn::AggregateFnVTableExt;
    use crate::aggregate_fn::EmptyOptions;
    use crate::aggregate_fn::ExtensionStoragePushdown;
    use crate::aggregate_fn::NumericalAggregateOpts;
    use crate::aggregate_fn::combined::PairOptions;
    use crate::aggregate_fn::fns::all_nan::AllNan;
    use crate::aggregate_fn::fns::all_non_distinct::AllNonDistinct;
    use crate::aggregate_fn::fns::all_non_nan::AllNonNan;
    use crate::aggregate_fn::fns::all_non_null::AllNonNull;
    use crate::aggregate_fn::fns::all_null::AllNull;
    use crate::aggregate_fn::fns::bounded_max::BoundedMax;
    use crate::aggregate_fn::fns::bounded_max::BoundedMaxOptions;
    use crate::aggregate_fn::fns::bounded_min::BoundedMin;
    use crate::aggregate_fn::fns::bounded_min::BoundedMinOptions;
    use crate::aggregate_fn::fns::count::Count;
    use crate::aggregate_fn::fns::first::First;
    use crate::aggregate_fn::fns::is_constant::IsConstant;
    use crate::aggregate_fn::fns::is_sorted::IsSorted;
    use crate::aggregate_fn::fns::is_sorted::IsSortedOptions;
    use crate::aggregate_fn::fns::last::Last;
    use crate::aggregate_fn::fns::max::Max;
    use crate::aggregate_fn::fns::mean::Mean;
    use crate::aggregate_fn::fns::min::Min;
    use crate::aggregate_fn::fns::min_max::MinMax;
    use crate::aggregate_fn::fns::min_max::minmax_compute_supported_dtype;
    use crate::aggregate_fn::fns::nan_count::NanCount;
    use crate::aggregate_fn::fns::null_count::NullCount;
    use crate::aggregate_fn::fns::sum::Sum;
    use crate::aggregate_fn::fns::sum_v2::SumV2;
    use crate::aggregate_fn::fns::uncompressed_size_in_bytes::UncompressedSizeInBytes;
    use crate::aggregate_fn::kernels::DynAggregateKernel;
    use crate::aggregate_fn::session::AggregateFnSession;
    use crate::array::VTable;
    use crate::arrays::BoolArray;
    use crate::arrays::ConstantArray;
    use crate::arrays::DecimalArray;
    use crate::arrays::Dict;
    use crate::arrays::DictArray;
    use crate::arrays::ExtensionArray;
    use crate::arrays::FixedSizeListArray;
    use crate::arrays::StructArray;
    use crate::arrays::VarBinViewArray;
    use crate::assert_arrays_eq;
    use crate::builtins::ArrayBuiltins;
    use crate::dtype::DType;
    use crate::dtype::DecimalDType;
    use crate::dtype::MapDType;
    use crate::dtype::Nullability;
    use crate::dtype::PType;
    use crate::dtype::UnionVariants;
    use crate::dtype::extension::ExtDType;
    use crate::extension::tests::DivisibleInt;
    use crate::extension::tests::Divisor;
    use crate::scalar::Scalar;
    use crate::stats::Precision;
    use crate::stats::Stat;
    use crate::stats::StatsProviderExt;
    use crate::validity::Validity;

    static SESSION: LazyLock<VortexSession> = LazyLock::new(VortexSession::empty);

    fn ctx() -> ExecutionCtx {
        SESSION.create_execution_ctx()
    }

    /// Aggregates that keep the default definedness semantics. `UncompressedSizeInBytes` defines its own,
    /// see `uncompressed_size_ignores_definedness`.
    fn numeric_aggregates() -> Vec<AggregateFnRef> {
        let opts = NumericalAggregateOpts::default();
        vec![
            Sum.bind(opts),
            SumV2.bind(opts),
            Min.bind(opts),
            Max.bind(opts),
            MinMax.bind(opts),
            Count.bind(opts),
            Count.bind(NumericalAggregateOpts::include_nans()),
            Mean::combined().bind(PairOptions(opts, opts)),
            NullCount.bind(EmptyOptions),
            AllNull.bind(EmptyOptions),
            AllNonNull.bind(EmptyOptions),
            First.bind(EmptyOptions),
            Last.bind(EmptyOptions),
            IsConstant.bind(EmptyOptions),
            IsSorted.bind(IsSortedOptions { strict: false }),
            IsSorted.bind(IsSortedOptions { strict: true }),
        ]
    }

    fn float_aggregates() -> Vec<AggregateFnRef> {
        let mut aggregates = numeric_aggregates();
        aggregates.extend([
            NanCount.bind(EmptyOptions),
            AllNan.bind(EmptyOptions),
            AllNonNan.bind(EmptyOptions),
            Sum.bind(NumericalAggregateOpts::include_nans()),
            Min.bind(NumericalAggregateOpts::include_nans()),
        ]);
        aggregates
    }

    fn string_aggregates() -> Vec<AggregateFnRef> {
        let max_bytes = NonZeroUsize::new(2).expect("non zero");
        vec![
            Min.bind(NumericalAggregateOpts::default()),
            Max.bind(NumericalAggregateOpts::default()),
            BoundedMin.bind(BoundedMinOptions { max_bytes }),
            BoundedMax.bind(BoundedMaxOptions { max_bytes }),
            NullCount.bind(EmptyOptions),
            First.bind(EmptyOptions),
            IsConstant.bind(EmptyOptions),
        ]
    }

    fn from_defined(defined: Mask) -> Definedness {
        Definedness::try_new(Mask::new_true(defined.len()), defined).expect("lengths match")
    }

    fn from_present(present: Mask) -> Definedness {
        Definedness::try_new(present.clone(), Mask::new_true(present.len())).expect("lengths match")
    }

    /// Accumulating a defined batch gives the same partial as accumulating the batch masked to null
    /// outside the definedness.
    fn assert_definedness_matches_mask(
        aggregates: &[AggregateFnRef],
        batch: &ArrayRef,
        defined: &Mask,
    ) -> VortexResult<()> {
        let mut ctx = ctx();
        let definedness = from_defined(defined.clone());
        let input = DefinedBatch::try_new(batch, &definedness)?;
        for aggregate_fn in aggregates {
            let mut defined_acc = aggregate_fn.accumulator(&batch.dtype().as_nullable())?;
            defined_acc.accumulate_defined(&input, &mut ctx)?;

            let masked = batch.clone().mask(defined.clone().into_array())?;
            let mut logical = aggregate_fn.accumulator(masked.dtype())?;
            logical.accumulate(&masked, &mut ctx)?;

            assert_eq!(
                defined_acc.flush()?,
                logical.flush()?,
                "{aggregate_fn} over {} defined by {defined:?}",
                batch.display_values(&SESSION.create_execution_ctx()),
            );
        }
        Ok(())
    }

    fn defined_masks(len: usize) -> Vec<Mask> {
        vec![
            Mask::new_true(len),
            Mask::new_false(len),
            Mask::from_iter((0..len).map(|i| i % 2 == 0)),
            Mask::from_iter((0..len).map(|i| i % 3 != 1)),
            Mask::from_indices(len, [len - 1]),
        ]
    }

    #[rstest]
    #[case::non_nullable(buffer![5i32, -9, 3, 3, 7, 1].into_array())]
    #[case::nullable(
        PrimitiveArray::from_option_iter([Some(5i64), None, Some(3), Some(3), None, Some(1)])
            .into_array()
    )]
    #[case::sorted_where_defined(buffer![1u8, 9, 2, 0, 3, 0].into_array())]
    #[case::constant(ConstantArray::new(4i32, 6).into_array())]
    #[case::dict(
        DictArray::new(buffer![0u32, 1, 0, 2, 2, 1].into_array(), buffer![7i32, -2, 4].into_array())
            .into_array()
    )]
    #[case::bool(BoolArray::from_iter([true, false, true, true, false, false]).into_array())]
    fn definedness_matches_mask(#[case] batch: ArrayRef) -> VortexResult<()> {
        let aggregates: Vec<_> = numeric_aggregates()
            .into_iter()
            .filter(|aggregate_fn| aggregate_fn.return_dtype(batch.dtype()).is_some())
            .collect();
        for defined in defined_masks(batch.len()) {
            assert_definedness_matches_mask(&aggregates, &batch, &defined)?;
        }
        Ok(())
    }

    #[test]
    fn definedness_matches_mask_over_floats() -> VortexResult<()> {
        let batch = PrimitiveArray::from_option_iter([
            Some(f64::NAN),
            Some(2.5),
            None,
            Some(f64::NAN),
            Some(-1.0),
            None,
        ])
        .into_array();
        for defined in defined_masks(batch.len()) {
            assert_definedness_matches_mask(&float_aggregates(), &batch, &defined)?;
        }
        Ok(())
    }

    #[test]
    fn definedness_matches_mask_over_strings() -> VortexResult<()> {
        let batch = VarBinViewArray::from_iter_nullable_str([
            Some("zebra"),
            Some("apple"),
            None,
            Some("mango"),
            Some("apple"),
        ])
        .into_array();
        for defined in defined_masks(batch.len()) {
            assert_definedness_matches_mask(&string_aggregates(), &batch, &defined)?;
        }
        Ok(())
    }

    /// Batches with and without partial definedness accumulate into one state, whose result is that
    /// of the batches masked by their definedness masks.
    #[rstest]
    #[case::non_nullable(buffer![5i32, -9, 3, 3, 7, 1].into_array())]
    #[case::nullable(
        PrimitiveArray::from_option_iter([Some(5i64), None, Some(3), Some(3), None, Some(1)])
            .into_array()
    )]
    fn defined_and_undefined_batches_accumulate_together(
        #[case] batch: ArrayRef,
    ) -> VortexResult<()> {
        let mut ctx = ctx();
        let len = batch.len();
        let partial = Mask::from_iter((0..len).map(|i| i % 3 != 1));
        let defined_masks = [
            Mask::new_true(len),
            partial.clone(),
            Mask::new_true(len),
            partial,
        ];
        for aggregate_fn in numeric_aggregates()
            .into_iter()
            .filter(|aggregate_fn| aggregate_fn.return_dtype(batch.dtype()).is_some())
        {
            let mut defined_acc = aggregate_fn.accumulator(&batch.dtype().as_nullable())?;
            let mut logical = aggregate_fn.accumulator(&batch.dtype().as_nullable())?;
            for defined in &defined_masks {
                let definedness = from_defined(defined.clone());
                defined_acc
                    .accumulate_defined(&DefinedBatch::try_new(&batch, &definedness)?, &mut ctx)?;
                logical.accumulate(&batch.clone().mask(defined.clone().into_array())?, &mut ctx)?;
            }
            assert_eq!(defined_acc.finish()?, logical.finish()?, "{aggregate_fn}");
        }
        Ok(())
    }

    #[rstest]
    #[case::overflow(i64::MAX, 1, -1, None)]
    #[case::headroom(-1, i64::MAX, 1, Some(i64::MAX))]
    fn masked_sum_preserves_running_state(
        #[case] initial: i64,
        #[case] a: i64,
        #[case] b: i64,
        #[case] expected: Option<i64>,
    ) -> VortexResult<()> {
        let mut ctx = ctx();
        let first = buffer![initial].into_array();
        let next = buffer![a, 7i64, b].into_array();
        let mut acc = SumV2
            .bind(NumericalAggregateOpts::default())
            .accumulator(&first.dtype().as_nullable())?;

        acc.accumulate(&first, &mut ctx)?;
        acc.accumulate_defined(
            &DefinedBatch::try_new(&next, &from_defined(Mask::from_iter([true, false, true])))?,
            &mut ctx,
        )?;
        acc.accumulate(&buffer![0i64].into_array(), &mut ctx)?;
        assert_eq!(acc.finish()?.as_primitive().typed_value::<i64>(), expected);
        Ok(())
    }

    #[test]
    fn non_nullable_accumulator_rejects_undefined_rows() -> VortexResult<()> {
        let mut ctx = ctx();
        let batch = buffer![1i32, 2, 3].into_array();
        let mut acc = Sum
            .bind(NumericalAggregateOpts::default())
            .accumulator(batch.dtype())?;
        let definedness = from_defined(Mask::from_iter([true, false, true]));
        let err = acc
            .accumulate_defined(&DefinedBatch::try_new(&batch, &definedness)?, &mut ctx)
            .unwrap_err();
        assert!(
            err.to_string().contains("Input DType mismatch"),
            "unexpected error: {err}"
        );
        Ok(())
    }

    /// The aggregate of one batch under `definedness`.
    fn aggregate_defined(
        aggregate_fn: &AggregateFnRef,
        batch: &ArrayRef,
        definedness: &Definedness,
    ) -> VortexResult<Scalar> {
        let mut acc = aggregate_fn.accumulator(&batch.dtype().as_nullable())?;
        acc.accumulate_defined(&DefinedBatch::try_new(batch, definedness)?, &mut ctx())?;
        acc.finish()
    }

    /// Absent rows are skipped: unlike undefined rows, they do not count as null.
    #[test]
    fn absent_rows_are_skipped() -> VortexResult<()> {
        let batch =
            PrimitiveArray::from_option_iter([Some(5i32), Some(100), None, Some(3), Some(-7)])
                .into_array();
        let absent = from_present(Mask::from_iter([true, false, true, true, false]));
        let undefined = from_defined(Mask::from_iter([true, false, true, true, false]));

        let min = Min.bind(NumericalAggregateOpts::default());
        let max = Max.bind(NumericalAggregateOpts::default());
        let null_count = NullCount.bind(EmptyOptions);
        let count = Count.bind(NumericalAggregateOpts::default());
        for definedness in [&absent, &undefined] {
            assert_eq!(
                aggregate_defined(&min, &batch, definedness)?,
                Scalar::primitive(3i32, Nullability::Nullable)
            );
            assert_eq!(
                aggregate_defined(&max, &batch, definedness)?,
                Scalar::primitive(5i32, Nullability::Nullable)
            );
            assert_eq!(
                aggregate_defined(&count, &batch, definedness)?,
                Scalar::primitive(2u64, Nullability::NonNullable)
            );
        }

        // The batch's own null, and with undefined rows, the two rows the definedness nulls out.
        assert_eq!(
            aggregate_defined(&null_count, &batch, &absent)?,
            Scalar::primitive(1u64, Nullability::NonNullable)
        );
        assert_eq!(
            aggregate_defined(&null_count, &batch, &undefined)?,
            Scalar::primitive(3u64, Nullability::NonNullable)
        );
        Ok(())
    }

    /// Rows can be absent and undefined in one batch: the logical column holds the present rows,
    /// null where they are undefined.
    #[test]
    fn absent_and_undefined_rows_combine() -> VortexResult<()> {
        let batch = buffer![1i32, 50, 9, 4].into_array();
        let definedness = Definedness::try_new(
            Mask::from_iter([true, false, true, true]),
            Mask::from_iter([true, true, false, true]),
        )?;

        let mut ctx = ctx();
        assert_arrays_eq!(
            definedness.apply(&batch)?,
            PrimitiveArray::from_option_iter([Some(1i32), None, Some(4)]),
            &mut ctx
        );
        assert_eq!(
            aggregate_defined(
                &Max.bind(NumericalAggregateOpts::default()),
                &batch,
                &definedness
            )?,
            Scalar::primitive(4i32, Nullability::Nullable)
        );
        assert_eq!(
            aggregate_defined(&NullCount.bind(EmptyOptions), &batch, &definedness)?,
            Scalar::primitive(1u64, Nullability::NonNullable)
        );
        Ok(())
    }

    /// Absent rows are always defined, so a batch whose only undefined rows are absent is not
    /// made nullable.
    #[test]
    fn absent_rows_are_defined() -> VortexResult<()> {
        let definedness = Definedness::try_new(
            Mask::from_iter([true, false]),
            Mask::from_iter([true, false]),
        )?;
        assert!(definedness.defined().all_true());
        assert_eq!(
            definedness.apply(&buffer![1i32, 2].into_array())?.dtype(),
            &DType::Primitive(PType::I32, Nullability::NonNullable)
        );
        Ok(())
    }

    /// Non-nullable inputs covering the built-in aggregates and their nested and extension states.
    fn non_nullable_batches(ctx: &mut ExecutionCtx) -> VortexResult<Vec<ArrayRef>> {
        let i32s = buffer![5i32, -9, 3, 3, 7, 1].into_array();
        Ok(vec![
            i32s.clone(),
            buffer![2.5f64, -1.0, 0.0, 9.0, 1.5, 3.0].into_array(),
            BoolArray::from_iter([true, false, true, true, false, false]).into_array(),
            VarBinViewArray::from_iter_str(["a", "bb", "a", "ccc", "d", "bb"]).into_array(),
            DecimalArray::new(
                buffer![100i64, 250, -75, 0, 13, 999],
                DecimalDType::new(10, 2),
                Validity::NonNullable,
                ctx,
            )
            .into_array(),
            StructArray::try_from_iter([("lhs", i32s.clone()), ("rhs", i32s.clone())])?
                .into_array(),
            buffer![1u64, 2, 9].into_array(),
            VarBinViewArray::from_iter_bin([b"a", b"b", b"c"]).into_array(),
            ExtensionArray::new(
                ExtDType::<DivisibleInt>::try_new(Divisor(100), Nullability::NonNullable)?.erased(),
                buffer![100u64, 200, 300].into_array(),
            )
            .into_array(),
            FixedSizeListArray::try_new(
                buffer![1u8, 2, 3, 4].into_array(),
                2,
                Validity::NonNullable,
                2,
            )?
            .into_array(),
            ListArray::try_new(
                i32s.clone(),
                buffer![0u32, 1, 1, 3, 4, 5, 6].into_array(),
                Validity::NonNullable,
                ctx,
            )?
            .into_array(),
            FixedSizeListArray::try_new(i32s, 1, Validity::NonNullable, 6)?.into_array(),
        ])
    }

    #[test]
    fn definedness_preserves_aggregate_dtypes() -> VortexResult<()> {
        let opts = NumericalAggregateOpts::default();
        let nans = NumericalAggregateOpts::include_nans();
        let max_bytes = NonZeroUsize::new(2).expect("non zero");
        let aggregates = [
            AllNan.bind(EmptyOptions),
            AllNonDistinct.bind(EmptyOptions),
            AllNonNan.bind(EmptyOptions),
            AllNonNull.bind(EmptyOptions),
            AllNull.bind(EmptyOptions),
            BoundedMax.bind(BoundedMaxOptions { max_bytes }),
            BoundedMin.bind(BoundedMinOptions { max_bytes }),
            Count.bind(opts),
            Count.bind(nans),
            First.bind(EmptyOptions),
            IsConstant.bind(EmptyOptions),
            IsSorted.bind(IsSortedOptions { strict: false }),
            IsSorted.bind(IsSortedOptions { strict: true }),
            Last.bind(EmptyOptions),
            Max.bind(opts),
            Max.bind(nans),
            Mean::combined().bind(PairOptions(opts, opts)),
            Mean::combined().bind(PairOptions(nans, nans)),
            Min.bind(opts),
            Min.bind(nans),
            MinMax.bind(opts),
            MinMax.bind(nans),
            NanCount.bind(EmptyOptions),
            NullCount.bind(EmptyOptions),
            Sum.bind(opts),
            Sum.bind(nans),
            SumV2.bind(opts),
            SumV2.bind(nans),
            UncompressedSizeInBytes.bind(EmptyOptions),
            ExtensionStoragePushdown::new(MinMax, DivisibleInt).bind(opts),
            ExtensionStoragePushdown::new(IsSorted, DivisibleInt)
                .bind(IsSortedOptions { strict: false }),
        ];

        let mut ctx = ctx();
        let batches = non_nullable_batches(&mut ctx)?;
        let non_nullable = Nullability::NonNullable;
        let map = MapDType::try_new(
            DType::Utf8(non_nullable),
            DType::Bool(Nullability::Nullable),
            true,
        )?;
        let union = UnionVariants::new(["value"].into(), vec![DType::Utf8(Nullability::Nullable)])?;
        let other_dtypes = [
            DType::Null,
            DType::FixedSizeBinary(4, non_nullable),
            DType::Map(map, non_nullable),
            DType::Union(union, non_nullable),
            DType::Variant(non_nullable),
        ];
        for aggregate in aggregates {
            let dtypes =
                |dtype: &DType| (aggregate.state_dtype(dtype), aggregate.return_dtype(dtype));
            for stored in batches
                .iter()
                .map(|batch| batch.dtype())
                .chain(&other_dtypes)
            {
                assert_eq!(
                    dtypes(stored),
                    dtypes(&stored.as_nullable()),
                    "{aggregate} over {stored}"
                );
            }

            let mut exercised = false;
            for batch in &batches {
                let stored = batch.dtype();
                let (partial, result) = dtypes(stored);
                let Some(result) = result else {
                    assert!(partial.is_none(), "{aggregate} over {stored}");
                    continue;
                };
                let partial = partial.expect("supported aggregate has a partial dtype");
                // MinMax declares list extrema for expression lowering ahead of kernel support.
                if aggregate.id() == MinMax.id() && !minmax_compute_supported_dtype(stored) {
                    continue;
                }
                let mut acc = aggregate.accumulator(&stored.as_nullable())?;
                for defined in defined_masks(batch.len()) {
                    let definedness = from_defined(defined);
                    acc.accumulate_defined(&DefinedBatch::try_new(batch, &definedness)?, &mut ctx)?;
                    assert_eq!(
                        acc.partial_scalar()?.dtype(),
                        &partial,
                        "{aggregate} over {stored}"
                    );
                    assert_eq!(acc.finish()?.dtype(), &result, "{aggregate} over {stored}");
                }
                exercised = true;
            }
            assert!(exercised, "missing a supported input for {aggregate}");
        }
        Ok(())
    }

    /// The uncompressed size measures the stored batch, which definedness does not change, even
    /// when some of its rows are absent.
    #[test]
    fn uncompressed_size_ignores_definedness() -> VortexResult<()> {
        let mut ctx = ctx();
        let size = UncompressedSizeInBytes.bind(EmptyOptions);
        for batch in non_nullable_batches(&mut ctx)? {
            let mut defined_acc = size.accumulator(batch.dtype())?;
            defined_acc.accumulate_defined(
                &DefinedBatch::try_new(
                    &batch,
                    &Definedness::try_new(
                        Mask::from_iter((0..batch.len()).map(|i| i % 3 != 2)),
                        Mask::from_iter((0..batch.len()).map(|i| i % 2 == 0)),
                    )?,
                )?,
                &mut ctx,
            )?;
            let mut stored = size.accumulator(batch.dtype())?;
            stored.accumulate(&batch, &mut ctx)?;
            assert_eq!(defined_acc.finish()?, stored.finish()?, "{}", batch.dtype());
        }
        Ok(())
    }

    #[test]
    fn definedness_length_must_match_batch() -> VortexResult<()> {
        let batch = buffer![1i32, 2, 3].into_array();
        assert!(DefinedBatch::try_new(&batch, &Definedness::new_true(2)).is_err());
        assert!(Definedness::try_new(Mask::new_true(2), Mask::new_true(3)).is_err());
        Ok(())
    }

    /// Fully defined batches take the plain path, which caches the result on the batch; partially
    /// defined batches never cache a statistic on the batch.
    #[test]
    fn only_fully_defined_batches_cache_statistics() -> VortexResult<()> {
        let mut ctx = ctx();
        let min = Min.bind(NumericalAggregateOpts::default());

        let partially = buffer![5i32, 1, 3].into_array();
        let mut acc = min.accumulator(&partially.dtype().as_nullable())?;
        let defined = from_defined(Mask::from_iter([true, false, true]));
        let input = DefinedBatch::try_new(&partially, &defined)?;
        acc.accumulate_defined(&input, &mut ctx)?;
        // Min computes both extrema. The next aggregate sees the same logical array and its cached max.
        assert_eq!(
            input.logical()?.statistics().get_as::<i32>(Stat::Max),
            Precision::exact(5i32)
        );
        let mut max = Max
            .bind(NumericalAggregateOpts::default())
            .accumulator(&partially.dtype().as_nullable())?;
        max.accumulate_defined(&input, &mut ctx)?;
        assert_eq!(
            max.finish()?,
            Scalar::primitive(5i32, Nullability::Nullable)
        );
        assert_eq!(
            acc.finish()?,
            Scalar::primitive(3i32, Nullability::Nullable)
        );
        assert_eq!(
            partially.statistics().get_as::<i32>(Stat::Min),
            Precision::Absent
        );

        let fully = buffer![5i32, 1, 3].into_array();
        acc.accumulate_defined(
            &DefinedBatch::try_new(&fully, &Definedness::new_true(3))?,
            &mut ctx,
        )?;
        assert_eq!(
            acc.finish()?,
            Scalar::primitive(1i32, Nullability::Nullable)
        );
        assert_eq!(
            fully.statistics().get_as::<i32>(Stat::Min),
            Precision::exact(1i32)
        );
        Ok(())
    }

    /// A sentinel sum, distinguishable from any sum the test batches produce.
    #[derive(Debug)]
    struct SentinelSumKernel;
    impl DynAggregateKernel for SentinelSumKernel {
        fn aggregate(
            &self,
            _aggregate_fn: &AggregateFnRef,
            _batch: &ArrayRef,
            _ctx: &mut ExecutionCtx,
        ) -> VortexResult<Option<Scalar>> {
            Ok(Some(Scalar::primitive(42i64, Nullability::Nullable)))
        }
    }

    /// The rows are masked and filtered lazily, and a dictionary masks and filters only its codes,
    /// so the dictionary's kernel still fires.
    #[test]
    fn definedness_keeps_encoding_kernels() -> VortexResult<()> {
        static KERNEL: SentinelSumKernel = SentinelSumKernel;
        let session = VortexSession::empty();
        session
            .get::<AggregateFnSession>()
            .register_aggregate_kernel(Dict.id(), Some(Sum.id()), &KERNEL);
        let mut ctx = session.create_execution_ctx();

        let batch = DictArray::try_new(
            buffer![0u32, 1, 0].into_array(),
            buffer![7i32, 9].into_array(),
        )?
        .into_array();
        let mut acc = Sum
            .bind(NumericalAggregateOpts::default())
            .accumulator(&batch.dtype().as_nullable())?;
        acc.accumulate_defined(
            &DefinedBatch::try_new(
                &batch,
                &Definedness::try_new(
                    Mask::from_iter([true, true, false]),
                    Mask::from_iter([true, false, true]),
                )?,
            )?,
            &mut ctx,
        )?;

        assert_eq!(
            acc.finish()?,
            Scalar::primitive(42i64, Nullability::Nullable)
        );
        Ok(())
    }

    /// Aggregating a struct field under the field definedness matches aggregating the logical field,
    /// whose values are null wherever the struct is null.
    #[test]
    fn struct_field_aggregates_ignore_values_under_null_parents() -> VortexResult<()> {
        let mut ctx = ctx();
        // The field holds 100 and -100 under the struct's null rows.
        let field =
            PrimitiveArray::from_option_iter([Some(1i32), Some(100), None, Some(3), Some(-100)])
                .into_array();
        let array = StructArray::try_from_iter_with_validity(
            [("a", field.clone())],
            Validity::from_iter([true, false, true, true, false]),
        )?;
        let logical_field = array.clone().into_array().get_item("a")?;

        let field_definedness =
            Definedness::new_true(array.len()).struct_fields(array.as_ref(), &mut ctx)?;
        let aggregates = [
            Min.bind(NumericalAggregateOpts::default()),
            Max.bind(NumericalAggregateOpts::default()),
            Sum.bind(NumericalAggregateOpts::default()),
            NullCount.bind(EmptyOptions),
            IsConstant.bind(EmptyOptions),
        ];
        let input = DefinedBatch::try_new(&field, &field_definedness)?;
        for aggregate_fn in &aggregates {
            let mut defined_acc = aggregate_fn.accumulator(field.dtype())?;
            defined_acc.accumulate_defined(&input, &mut ctx)?;
            let mut logical = aggregate_fn.accumulator(logical_field.dtype())?;
            logical.accumulate(&logical_field, &mut ctx)?;
            assert_eq!(defined_acc.finish()?, logical.finish()?, "{aggregate_fn}");
        }

        let mut min = aggregates[0].accumulator(field.dtype())?;
        min.accumulate_defined(&input, &mut ctx)?;
        assert_eq!(
            min.finish()?,
            Scalar::primitive(1i32, Nullability::Nullable)
        );
        // The field's own null, and the two rows the struct nulls out.
        let mut null_count = aggregates[3].accumulator(field.dtype())?;
        null_count.accumulate_defined(&input, &mut ctx)?;
        assert_eq!(
            null_count.finish()?,
            Scalar::primitive(3u64, Nullability::NonNullable)
        );
        Ok(())
    }

    #[test]
    fn non_nullable_parents_define_every_row() -> VortexResult<()> {
        let mut ctx = ctx();
        let array = StructArray::try_from_iter([("a", buffer![1i32, 2].into_array())])?;
        assert!(
            Definedness::new_true(2)
                .struct_fields(array.as_ref(), &mut ctx)?
                .all_true()
        );
        Ok(())
    }

    #[test]
    fn struct_field_definedness_intersects_validity() -> VortexResult<()> {
        let array = StructArray::try_from_iter_with_validity(
            [("a", buffer![1i32, 2, 3, 4].into_array())],
            Validity::from_iter([true, false, true, true]),
        )?;
        // The last row is absent, so it stays defined.
        let definedness = Definedness::try_new(
            Mask::from_iter([true, true, true, false]),
            Mask::from_iter([true, true, false, true]),
        )?;

        let field_definedness = definedness.struct_fields(array.as_ref(), &mut ctx())?;

        assert_eq!(
            field_definedness,
            Definedness::try_new(
                Mask::from_iter([true, true, true, false]),
                Mask::from_iter([true, false, false, true]),
            )?
        );
        Ok(())
    }

    #[test]
    fn list_elements_definedness_skips_null_lists_and_unreferenced_elements() -> VortexResult<()> {
        // Lists [1, 2], [3] (null) and [4, 5] over elements that start with an unreferenced 0.
        let array = ListArray::try_new(
            buffer![0i32, 1, 2, 3, 4, 5, 6].into_array(),
            buffer![1u16, 3, 4, 6].into_array(),
            Validity::from_iter([true, false, true]),
            &mut SESSION.create_execution_ctx(),
        )?;

        let elements_definedness = Definedness::new_true(3).list_elements(&array, &mut ctx())?;

        assert_eq!(
            elements_definedness,
            from_present(Mask::from_iter([
                false, true, true, false, true, true, false
            ]))
        );
        Ok(())
    }

    /// The elements of the defined, valid lists, computed one element at a time.
    fn reference_elements_definedness(
        ranges: &[(u32, u32)],
        lists: &Mask,
        elements_end: u32,
    ) -> Mask {
        Mask::from_iter((0..elements_end).map(|element| {
            ranges
                .iter()
                .enumerate()
                .any(|(row, &(start, end))| lists.value(row) && start <= element && element < end)
        }))
    }

    /// Run-based list element definedness agrees with the element-by-element reference, across empty
    /// and null lists and partial definedness masks.
    #[rstest]
    #[case(1)]
    #[case(2)]
    #[case(3)]
    #[case(4)]
    fn elements_definedness_matches_reference(#[case] seed: u64) -> VortexResult<()> {
        let mut ctx = ctx();
        let mut rng = StdRng::seed_from_u64(seed);
        let len = 64;
        let mut offsets = vec![0u32];
        for _ in 0..len {
            let last = *offsets.last().expect("non-empty");
            offsets.push(last + rng.random_range(0..4u32));
        }
        let elements_end = *offsets.last().expect("non-empty");
        let ranges: Vec<(u32, u32)> = offsets.windows(2).map(|w| (w[0], w[1])).collect();
        let valid = Mask::from_iter((0..len).map(|_| rng.random_bool(0.7)));
        let present = Mask::from_iter((0..len).map(|_| rng.random_bool(0.9)));
        let defined = Mask::from_iter((0..len).map(|_| rng.random_bool(0.8)));
        let lists = &(&valid & &defined) & &present;
        let expected = reference_elements_definedness(&ranges, &lists, elements_end);
        let elements: ArrayRef = (0..elements_end).collect::<Buffer<u32>>().into_array();
        let validity = Validity::from_mask(valid, Nullability::Nullable);

        let list = ListArray::try_new(
            elements,
            offsets
                .iter()
                .copied()
                .collect::<Buffer<u32>>()
                .into_array(),
            validity,
            &mut ctx,
        )?;
        assert_eq!(
            Definedness::try_new(present, defined)?.list_elements(&list, &mut ctx)?,
            from_present(expected)
        );
        Ok(())
    }
}
