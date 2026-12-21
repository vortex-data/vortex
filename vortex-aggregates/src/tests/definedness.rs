// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

use std::fmt::Debug;
use std::num::NonZeroUsize;
use std::sync::LazyLock;

use rand::prelude::*;
use vortex_array::ArrayRef;
use vortex_array::ArrayVTable;
use vortex_array::ExecutionCtx;
use vortex_array::IntoArray;
use vortex_array::VortexSessionExecute;
use vortex_array::aggregate_fn::AggregateFnRef;
use vortex_array::aggregate_fn::AggregateFnVTable;
use vortex_array::aggregate_fn::AggregateFnVTableExt;
use vortex_array::aggregate_fn::DynAccumulator;
use vortex_array::aggregate_fn::EmptyOptions;
use vortex_array::aggregate_fn::ExtensionStoragePushdown;
use vortex_array::aggregate_fn::NumericalAggregateOpts;
use vortex_array::aggregate_fn::definedness::DefinedBatch;
use vortex_array::aggregate_fn::definedness::Definedness;
use vortex_array::aggregate_fn::fns::all_non_distinct::AllNonDistinct;
use vortex_array::aggregate_fn::kernels::DynAggregateKernel;
use vortex_array::aggregate_fn::session::AggregateFnSession;
use vortex_array::arrays::BoolArray;
use vortex_array::arrays::ConstantArray;
use vortex_array::arrays::DecimalArray;
use vortex_array::arrays::Dict;
use vortex_array::arrays::DictArray;
use vortex_array::arrays::ExtensionArray;
use vortex_array::arrays::FixedSizeListArray;
use vortex_array::arrays::ListArray;
use vortex_array::arrays::PrimitiveArray;
use vortex_array::arrays::StructArray;
use vortex_array::arrays::VarBinViewArray;
use vortex_array::assert_arrays_eq;
use vortex_array::builtins::ArrayBuiltins;
use vortex_array::dtype::Claim;
use vortex_array::dtype::Claims;
use vortex_array::dtype::DType;
use vortex_array::dtype::DecimalDType;
use vortex_array::dtype::MapDType;
use vortex_array::dtype::Nullability;
use vortex_array::dtype::PType;
use vortex_array::dtype::UnionVariants;
use vortex_array::dtype::extension::ExtDType;
use vortex_array::dtype::extension::ExtId;
use vortex_array::dtype::extension::ExtVTable;
use vortex_array::scalar::Scalar;
use vortex_array::scalar::ScalarValue;
use vortex_array::stats::Precision;
use vortex_array::stats::Stat;
use vortex_array::stats::StatsProviderExt;
use vortex_array::validity::Validity;
use vortex_buffer::Buffer;
use vortex_buffer::buffer;
use vortex_error::VortexResult;
use vortex_error::vortex_ensure;
use vortex_mask::Mask;
use vortex_session::SessionExt;
use vortex_session::VortexSession;
use vortex_session::registry::CachedId;

use crate::all_nan::AllNan;
use crate::all_non_nan::AllNonNan;
use crate::all_non_null::AllNonNull;
use crate::all_null::AllNull;
use crate::approx_distinct::ApproxDistinct;
use crate::approx_distinct::ApproxDistinctOptions;
use crate::bounded_max::BoundedMax;
use crate::bounded_max::BoundedMaxOptions;
use crate::bounded_min::BoundedMin;
use crate::bounded_min::BoundedMinOptions;
use crate::combined::PairOptions;
use crate::count::Count;
use crate::first::First;
use crate::is_constant::IsConstant;
use crate::is_sorted::IsSorted;
use crate::is_sorted::IsSortedOptions;
use crate::last::Last;
use crate::max::Max;
use crate::mean::Mean;
use crate::min::Min;
use crate::min_max::MinMax;
use crate::min_max::supports_min_max;
use crate::nan_count::NanCount;
use crate::null_count::NullCount;
use crate::sum::Sum;
use crate::sum_v2::SumV2;
use crate::uncompressed_size_in_bytes::UncompressedSizeInBytes;

static SESSION: LazyLock<VortexSession> = LazyLock::new(|| {
    let session = VortexSession::empty();
    crate::initialize(&session);
    session
});

fn ctx() -> ExecutionCtx {
    SESSION.create_execution_ctx()
}

/// A u64-backed extension whose storage preserves equality.
#[derive(Clone, Debug, Default, PartialEq, Eq, Hash)]
pub(crate) struct TestU64Ext;

impl ExtVTable for TestU64Ext {
    type Metadata = PType;
    type StoredMetadata = ();
    type NativeValue<'a> = &'a ScalarValue;

    fn id(&self) -> ExtId {
        static ID: CachedId = CachedId::new("vortex.test.definedness_u64");
        *ID
    }

    fn serialize_metadata(&self, _metadata: &Self::Metadata) -> VortexResult<Vec<u8>> {
        Ok(Vec::new())
    }

    fn deserialize_metadata(&self, _metadata: &[u8]) -> VortexResult<Self::StoredMetadata> {
        Ok(())
    }

    fn metadata_from_storage(
        &self,
        _stored_metadata: Self::StoredMetadata,
        storage_dtype: &DType,
    ) -> VortexResult<Self::Metadata> {
        PType::try_from(storage_dtype)
    }

    fn storage_dtype(metadata: &Self::Metadata) -> DType {
        DType::Primitive(*metadata, Nullability::NonNullable)
    }

    fn claims(_metadata: &Self::Metadata) -> Claims {
        Claims::none().with(Claim::Eq)
    }

    fn validate_metadata(metadata: &Self::Metadata) -> VortexResult<()> {
        vortex_ensure!(matches!(metadata, PType::U64), "expected u64 storage");
        Ok(())
    }

    fn unpack_native<'a>(
        _dtype: &'a ExtDType<Self>,
        storage_value: &'a ScalarValue,
    ) -> VortexResult<Self::NativeValue<'a>> {
        Ok(storage_value)
    }
}

fn from_defined(defined: Mask) -> Definedness {
    Definedness::try_new(Mask::new_true(defined.len()), defined).expect("lengths match")
}

fn from_present(present: Mask) -> Definedness {
    Definedness::try_new(present.clone(), Mask::new_true(present.len())).expect("lengths match")
}

/// Whether `aggregate` reduces through `min_max`.
fn needs_extrema(aggregate: &AggregateFnRef) -> bool {
    aggregate.is::<Min>()
        || aggregate.is::<Max>()
        || aggregate.is::<MinMax>()
        || aggregate.is::<BoundedMin>()
        || aggregate.is::<BoundedMax>()
}

fn all_aggregates() -> Vec<AggregateFnRef> {
    let opts = NumericalAggregateOpts::default();
    let nans = NumericalAggregateOpts::include_nans();
    let max_bytes = NonZeroUsize::new(2).expect("non zero");
    vec![
        AllNan.bind(EmptyOptions),
        AllNonDistinct.bind(EmptyOptions),
        AllNonNan.bind(EmptyOptions),
        AllNonNull.bind(EmptyOptions),
        AllNull.bind(EmptyOptions),
        ApproxDistinct.bind(ApproxDistinctOptions::default()),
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
        ExtensionStoragePushdown::new(MinMax, TestU64Ext).bind(opts),
        ExtensionStoragePushdown::new(IsSorted, TestU64Ext).bind(IsSortedOptions { strict: false }),
    ]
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
        StructArray::try_from_iter([("lhs", i32s.clone()), ("rhs", i32s.clone())])?.into_array(),
        buffer![1u64, 2, 9].into_array(),
        VarBinViewArray::from_iter_bin([b"a", b"b", b"c"]).into_array(),
        ExtensionArray::new(
            ExtDType::<TestU64Ext>::try_new(PType::U64, Nullability::NonNullable)?.erased(),
            buffer![100u64, 200, 300].into_array(),
        )
        .into_array(),
        ConstantArray::new(
            Scalar::extension::<TestU64Ext>(
                PType::U64,
                Scalar::primitive(100u64, Nullability::NonNullable),
            ),
            3,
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

/// Accumulating a defined batch matches accumulating the batch masked to null outside the
/// definedness, across ints, floats with NaNs, strings, and dicts.
#[test]
fn definedness_matches_mask() -> VortexResult<()> {
    let mut ctx = ctx();
    let batches = [
        buffer![5i32, -9, 3, 3, 7, 1].into_array(),
        PrimitiveArray::from_option_iter([
            Some(f64::NAN),
            Some(2.5),
            None,
            Some(f64::NAN),
            Some(-1.0),
            None,
        ])
        .into_array(),
        VarBinViewArray::from_iter_nullable_str([
            Some("zebra"),
            Some("apple"),
            None,
            Some("mango"),
            Some("apple"),
        ])
        .into_array(),
        DictArray::new(
            buffer![0u32, 1, 0, 2, 2, 1].into_array(),
            buffer![7i32, -2, 4].into_array(),
        )
        .into_array(),
    ];

    let aggregates: Vec<_> = all_aggregates()
        .into_iter()
        .filter(|a| a.id() != UncompressedSizeInBytes.id())
        .collect();

    for batch in &batches {
        let len = batch.len();
        let masks = [
            Mask::new_true(len),
            Mask::new_false(len),
            Mask::from_iter((0..len).map(|i| i % 3 != 1)),
        ];
        for defined in masks {
            let definedness = from_defined(defined.clone());
            let input = DefinedBatch::try_new(batch, &definedness)?;
            let masked = batch.clone().mask(defined.into_array())?;
            for aggregate_fn in &aggregates {
                if aggregate_fn.return_dtype(batch.dtype()).is_none() {
                    continue;
                }
                let mut defined_acc = aggregate_fn.accumulator(&batch.dtype().as_nullable())?;
                defined_acc.accumulate_defined(&input, &mut ctx)?;
                let mut logical = aggregate_fn.accumulator(masked.dtype())?;
                logical.accumulate(&masked, &mut ctx)?;
                assert_eq!(
                    defined_acc.flush()?,
                    logical.flush()?,
                    "{aggregate_fn} over {}",
                    batch.dtype(),
                );
            }
        }
    }
    Ok(())
}

/// Batches with and without partial definedness accumulate into one state, preserving running
/// overflow and headroom state across calls.
#[test]
fn defined_and_undefined_batches_accumulate_together() -> VortexResult<()> {
    let mut ctx = ctx();
    let batch = buffer![5i32, -9, 3, 3, 7, 1].into_array();
    let partial = Mask::from_iter((0..batch.len()).map(|i| i % 3 != 1));
    let defined_masks = [
        Mask::new_true(batch.len()),
        partial.clone(),
        Mask::new_true(batch.len()),
        partial,
    ];
    for aggregate_fn in [
        Sum.bind(NumericalAggregateOpts::default()),
        SumV2.bind(NumericalAggregateOpts::default()),
        MinMax.bind(NumericalAggregateOpts::default()),
        Mean::combined().bind(PairOptions(
            NumericalAggregateOpts::default(),
            NumericalAggregateOpts::default(),
        )),
        NullCount.bind(EmptyOptions),
        IsConstant.bind(EmptyOptions),
        IsSorted.bind(IsSortedOptions { strict: false }),
    ] {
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

    // Masked SumV2 preserves running overflow and headroom state across batches.
    for (initial, a, b, expected) in [
        (i64::MAX, 1i64, -1i64, None),
        (-1i64, i64::MAX, 1i64, Some(i64::MAX)),
    ] {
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
    }
    Ok(())
}

#[test]
fn invalid_definedness_and_dtype_inputs() -> VortexResult<()> {
    let mut ctx = ctx();
    let batch = buffer![1i32, 2, 3].into_array();

    assert!(DefinedBatch::try_new(&batch, &Definedness::new_true(2)).is_err());
    assert!(Definedness::try_new(Mask::new_true(2), Mask::new_true(3)).is_err());

    // Non-nullable accumulators reject undefined rows, including through `ExtensionStoragePushdown`.
    let ext_batch = ExtensionArray::new(
        ExtDType::<TestU64Ext>::try_new(PType::U64, Nullability::NonNullable)?.erased(),
        buffer![1u64, 2, 3].into_array(),
    )
    .into_array();
    let definedness = from_defined(Mask::from_iter([true, false, true]));
    for (aggregate, input) in [
        (Sum.bind(NumericalAggregateOpts::default()), &batch),
        (
            ExtensionStoragePushdown::new(MinMax, TestU64Ext)
                .bind(NumericalAggregateOpts::default()),
            &ext_batch,
        ),
    ] {
        let mut acc = aggregate.accumulator(input.dtype())?;
        let err = acc
            .accumulate_defined(&DefinedBatch::try_new(input, &definedness)?, &mut ctx)
            .unwrap_err();
        assert!(
            err.to_string().contains("Input DType mismatch"),
            "unexpected error for {aggregate}: {err}"
        );
    }

    // Nullable accumulator rejects mismatched nested nullability.
    let non_nullable_field = StructArray::from_fields(&[("a", buffer![1i32, 2].into_array())])?;
    let nullable_field = StructArray::from_fields(&[(
        "a",
        PrimitiveArray::from_option_iter([Some(1i32), None]).into_array(),
    )])?
    .into_array();
    let mut acc = NullCount
        .bind(EmptyOptions)
        .accumulator(&non_nullable_field.dtype().as_nullable())?;
    let err = acc.accumulate(&nullable_field, &mut ctx).unwrap_err();
    assert!(
        err.to_string().contains("Input DType mismatch"),
        "unexpected error: {err}"
    );
    Ok(())
}

/// Absent rows are skipped without counting as null; undefined rows count as null; both can
/// combine in one batch, and absent rows stay defined so non-nullable dtypes are preserved.
#[test]
fn absent_and_undefined_rows() -> VortexResult<()> {
    let mut ctx = ctx();
    let aggregate_defined = |aggregate_fn: &AggregateFnRef,
                             batch: &ArrayRef,
                             definedness: &Definedness,
                             ctx: &mut ExecutionCtx|
     -> VortexResult<Scalar> {
        let mut acc = aggregate_fn.accumulator(&batch.dtype().as_nullable())?;
        acc.accumulate_defined(&DefinedBatch::try_new(batch, definedness)?, ctx)?;
        acc.finish()
    };

    let batch = PrimitiveArray::from_option_iter([Some(5i32), Some(100), None, Some(3), Some(-7)])
        .into_array();
    let absent = from_present(Mask::from_iter([true, false, true, true, false]));
    let undefined = from_defined(Mask::from_iter([true, false, true, true, false]));

    let min = Min.bind(NumericalAggregateOpts::default());
    let max = Max.bind(NumericalAggregateOpts::default());
    let null_count = NullCount.bind(EmptyOptions);
    let count = Count.bind(NumericalAggregateOpts::default());
    for definedness in [&absent, &undefined] {
        assert_eq!(
            aggregate_defined(&min, &batch, definedness, &mut ctx)?,
            Scalar::primitive(3i32, Nullability::Nullable)
        );
        assert_eq!(
            aggregate_defined(&max, &batch, definedness, &mut ctx)?,
            Scalar::primitive(5i32, Nullability::Nullable)
        );
        assert_eq!(
            aggregate_defined(&count, &batch, definedness, &mut ctx)?,
            Scalar::primitive(2u64, Nullability::NonNullable)
        );
    }
    assert_eq!(
        aggregate_defined(&null_count, &batch, &absent, &mut ctx)?,
        Scalar::primitive(1u64, Nullability::NonNullable)
    );
    assert_eq!(
        aggregate_defined(&null_count, &batch, &undefined, &mut ctx)?,
        Scalar::primitive(3u64, Nullability::NonNullable)
    );

    // Combine absent and undefined rows in one batch.
    let combined_batch = buffer![1i32, 50, 9, 4].into_array();
    let combined = Definedness::try_new(
        Mask::from_iter([true, false, true, true]),
        Mask::from_iter([true, true, false, true]),
    )?;
    assert_arrays_eq!(
        DefinedBatch::try_new(&combined_batch, &combined)?
            .logical()?
            .clone(),
        PrimitiveArray::from_option_iter([Some(1i32), None, Some(4)]),
        &mut ctx
    );
    assert_eq!(
        aggregate_defined(&max, &combined_batch, &combined, &mut ctx)?,
        Scalar::primitive(4i32, Nullability::Nullable)
    );
    assert_eq!(
        aggregate_defined(&null_count, &combined_batch, &combined, &mut ctx)?,
        Scalar::primitive(1u64, Nullability::NonNullable)
    );

    // Absent rows stay defined, so a batch whose only undefined rows are absent stays
    // non-nullable.
    let absent_only = Definedness::try_new(
        Mask::from_iter([true, false]),
        Mask::from_iter([true, false]),
    )?;
    let two_rows = buffer![1i32, 2].into_array();
    assert!(absent_only.defined().all_true());
    assert_eq!(
        DefinedBatch::try_new(&two_rows, &absent_only)?
            .logical()?
            .dtype(),
        &DType::Primitive(PType::I32, Nullability::NonNullable)
    );
    Ok(())
}

#[test]
fn definedness_and_nullable_accumulators_preserve_dtypes() -> VortexResult<()> {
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

    for aggregate in all_aggregates() {
        let dtypes = |dtype: &DType| (aggregate.state_dtype(dtype), aggregate.return_dtype(dtype));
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
            if (aggregate.is::<Min>() || aggregate.is::<Max>() || aggregate.is::<MinMax>())
                && !supports_min_max(stored)
            {
                assert!(result.is_none());
                assert!(aggregate.accumulator(stored).is_err());
                assert!(aggregate.accumulator_grouped(stored).is_err());
                continue;
            }
            let Some(result) = result else {
                assert!(partial.is_none(), "{aggregate} over {stored}");
                continue;
            };
            let partial = partial.expect("supported aggregate has a partial dtype");

            if needs_extrema(&aggregate) && !supports_min_max(stored) {
                let mut acc = aggregate.accumulator(stored)?;
                let err = acc
                    .accumulate(batch, &mut ctx)
                    .expect_err("no canonical list kernel");

                assert!(err.to_string().contains("min_max kernel"), "{err}");
                continue;
            }

            // Nullable accumulators accept non-nullable batches with the same result.
            let mut nullable_acc = aggregate.accumulator(&stored.as_nullable())?;
            nullable_acc.accumulate(batch, &mut ctx)?;
            let mut non_nullable_acc = aggregate.accumulator(stored)?;
            non_nullable_acc.accumulate(batch, &mut ctx)?;
            assert_eq!(
                nullable_acc.finish()?,
                non_nullable_acc.finish()?,
                "{aggregate} over {stored}",
            );

            // Partial and return dtypes stay unchanged under definedness masks.
            for defined in [
                Mask::new_false(batch.len()),
                Mask::from_iter((0..batch.len()).map(|i| i % 2 == 0)),
            ] {
                let definedness = from_defined(defined);
                nullable_acc
                    .accumulate_defined(&DefinedBatch::try_new(batch, &definedness)?, &mut ctx)?;
                assert_eq!(
                    nullable_acc.partial_scalar()?.dtype(),
                    &partial,
                    "{aggregate} over {stored}"
                );
                assert_eq!(
                    nullable_acc.finish()?.dtype(),
                    &result,
                    "{aggregate} over {stored}"
                );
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
    let batches = non_nullable_batches(&mut ctx)?;
    for size in [
        UncompressedSizeInBytes.bind(EmptyOptions),
        ExtensionStoragePushdown::new(UncompressedSizeInBytes, TestU64Ext).bind(EmptyOptions),
    ] {
        let mut exercised = false;
        for batch in &batches {
            if size.return_dtype(batch.dtype()).is_none() {
                continue;
            }
            let mut defined_acc = size.accumulator(batch.dtype())?;
            defined_acc.accumulate_defined(
                &DefinedBatch::try_new(
                    batch,
                    &Definedness::try_new(
                        Mask::from_iter((0..batch.len()).map(|i| i % 3 != 2)),
                        Mask::from_iter((0..batch.len()).map(|i| i % 2 == 0)),
                    )?,
                )?,
                &mut ctx,
            )?;
            let mut stored = size.accumulator(batch.dtype())?;
            stored.accumulate(batch, &mut ctx)?;
            assert_eq!(defined_acc.finish()?, stored.finish()?, "{}", batch.dtype());
            exercised = true;
        }
        assert!(exercised, "missing a supported input for {size}");
    }
    Ok(())
}

/// Fully defined batches take the plain path, which caches the result on the batch; partially
/// defined batches cache only on the logical batch, never on the stored batch.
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
    fn try_accumulate(
        &self,
        accumulator: &mut dyn DynAccumulator,
        _batch: &ArrayRef,
        _ctx: &mut ExecutionCtx,
    ) -> VortexResult<bool> {
        accumulator.combine_partials(&Scalar::primitive(42i64, Nullability::Nullable))?;
        Ok(true)
    }
}

/// The rows are masked and filtered lazily, and a dictionary masks and filters only its codes,
/// so the dictionary's kernel still fires.
#[test]
fn definedness_keeps_encoding_kernels() -> VortexResult<()> {
    static KERNEL: SentinelSumKernel = SentinelSumKernel;
    let session = VortexSession::empty();
    crate::initialize(&session);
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

#[test]
fn struct_fields_and_list_elements_definedness() -> VortexResult<()> {
    let mut ctx = ctx();

    // Non-nullable struct keeps every row defined.
    let non_nullable = StructArray::try_from_iter([("a", buffer![1i32, 2].into_array())])?;
    assert!(
        Definedness::new_true(2)
            .struct_fields(&non_nullable, &mut ctx)?
            .all_true()
    );

    // Nullable struct intersects validity while absent rows stay defined.
    let nullable = StructArray::try_from_iter_with_validity(
        [("a", buffer![1i32, 2, 3, 4].into_array())],
        Validity::from_iter([true, false, true, true]),
    )?;
    let parent = Definedness::try_new(
        Mask::from_iter([true, true, true, false]),
        Mask::from_iter([true, true, false, true]),
    )?;
    assert_eq!(
        parent.struct_fields(&nullable, &mut ctx)?,
        Definedness::try_new(
            Mask::from_iter([true, true, true, false]),
            Mask::from_iter([true, false, false, true]),
        )?
    );

    // Aggregating a struct field under `struct_fields` matches `get_item`.
    let field =
        PrimitiveArray::from_option_iter([Some(1i32), Some(100), None, Some(3), Some(-100)])
            .into_array();
    let struct_array = StructArray::try_from_iter_with_validity(
        [("a", field.clone())],
        Validity::from_iter([true, false, true, true, false]),
    )?;
    let logical_field = struct_array.clone().into_array().get_item("a")?;
    let field_definedness =
        Definedness::new_true(struct_array.len()).struct_fields(&struct_array, &mut ctx)?;
    let input = DefinedBatch::try_new(&field, &field_definedness)?;
    for aggregate_fn in [
        Min.bind(NumericalAggregateOpts::default()),
        Max.bind(NumericalAggregateOpts::default()),
        Sum.bind(NumericalAggregateOpts::default()),
        NullCount.bind(EmptyOptions),
    ] {
        let mut defined_acc = aggregate_fn.accumulator(field.dtype())?;
        defined_acc.accumulate_defined(&input, &mut ctx)?;
        let mut logical = aggregate_fn.accumulator(logical_field.dtype())?;
        logical.accumulate(&logical_field, &mut ctx)?;
        assert_eq!(defined_acc.finish()?, logical.finish()?, "{aggregate_fn}");
    }

    // Lists [1, 2], [3] (null) and [4, 5] over elements with unreferenced 0 and 6.
    let list = ListArray::try_new(
        buffer![0i32, 1, 2, 3, 4, 5, 6].into_array(),
        buffer![1u16, 3, 4, 6].into_array(),
        Validity::from_iter([true, false, true]),
        &mut ctx,
    )?;
    assert_eq!(
        Definedness::new_true(3).list_elements(&list, &mut ctx)?,
        from_present(Mask::from_iter([
            false, true, true, false, true, true, false
        ]))
    );

    // Randomized list element definedness agrees with an element-by-element reference.
    for seed in 1..=4u64 {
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
        let expected = Mask::from_iter((0..elements_end).map(|element| {
            ranges
                .iter()
                .enumerate()
                .any(|(row, &(start, end))| lists.value(row) && start <= element && element < end)
        }));
        let list = ListArray::try_new(
            (0..elements_end).collect::<Buffer<u32>>().into_array(),
            offsets
                .iter()
                .copied()
                .collect::<Buffer<u32>>()
                .into_array(),
            Validity::from_mask(valid, Nullability::Nullable),
            &mut ctx,
        )?;
        assert_eq!(
            Definedness::try_new(present, defined)?.list_elements(&list, &mut ctx)?,
            from_present(expected)
        );
    }

    Ok(())
}
