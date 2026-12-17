// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

use std::panic::AssertUnwindSafe;
use std::panic::catch_unwind;
use std::sync::Arc;

use futures::TryStreamExt;
use vortex::VortexSessionDefault;
use vortex::array::VortexSessionExecute;
use vortex::array::arrays::Bool;
use vortex::array::arrays::DecimalArray;
use vortex::array::arrays::FilterArray;
use vortex::array::arrays::VarBinViewArray;
use vortex::array::assert_arrays_eq;
use vortex::array::builtins::ArrayBuiltins;
use vortex::array::optimizer::ArrayOptimizer;
use vortex::array::stream::ArrayStream;
use vortex::buffer::ByteBuffer;
use vortex::buffer::ByteBufferMut;
use vortex::dtype::DecimalDType;
use vortex::dtype::Nullability;
use vortex::encodings::fastlanes::BitPacked;
use vortex::encodings::fsst::fsst_compress;
use vortex::encodings::fsst::fsst_train_compressor;
use vortex::expr::ArrayExprExt;
use vortex::expr::and;
use vortex::expr::eq;
use vortex::expr::is_null;
use vortex::expr::lit;
use vortex::expr::not;
use vortex::expr::root;
use vortex::extension::datetime::Date;
use vortex::extension::datetime::TimeUnit;
use vortex::file::OpenOptionsSessionExt;
use vortex::file::VortexFile;
use vortex::file::WriteOptionsSessionExt;
use vortex::io::runtime::BlockingRuntime;
use vortex::io::runtime::current::CurrentThreadRuntime;
use vortex::io::session::RuntimeSessionExt;
use vortex::layout::scan::split_by::SplitBy;
use vortex::scalar_fn::EmptyOptions;
use vortex::scalar_fn::ScalarFnId;
use vortex::scalar_fn::ScalarFnVTableExt;
use vortex::scalar_fn::unstable::row::RowFn;
use vortex::scalar_fn::unstable::row::RowVisitor;
use vortex::scan::strict_sorted_buffer::StrictSortedBuffer;
use vortex::session::VortexSession;
use vortex::session::registry::CachedId;

use super::*;
use crate::CudaOpenOptionsExt;
use crate::CudaSession;
use crate::CudaSessionExt;
use crate::IntegrationOptions;
use crate::resident_read_at::tests::resident_ranges;

// Serialize the exact root encoding, rather than asking a compressor to choose a fixture.
// Keeping the root non-struct also avoids serializing a lazy field-select wrapper.
fn resident_array(
    runtime: &CurrentThreadRuntime,
    session: &VortexSession,
    array: ArrayRef,
    location: i32,
) -> VortexResult<(VortexFile, ArrayRef)> {
    let array = array.optimize_ctx(session)?;
    let bytes = runtime.block_on(async {
        let mut bytes = ByteBufferMut::empty();
        session
            .write_options()
            .with_strategy(Arc::new(crate::layout::CudaFlatLayoutStrategy::default()))
            .write(&mut bytes, array.clone().to_array_stream())
            .await?;
        Ok::<ByteBuffer, vortex::error::VortexError>(bytes.freeze())
    })?;
    let metadata = session.open_options().open_buffer(bytes.clone())?;
    let stream = session.cuda_session().stream()?;
    let (pointer, owner): (usize, Arc<dyn Send + Sync>) = if location == 0 {
        let mut device = stream.device_alloc::<u8>(bytes.len())?;
        stream
            .memcpy_htod(bytes.as_ref(), &mut device)
            .map_err(|e| vortex_err!("{e}"))?;
        stream.synchronize().map_err(|e| vortex_err!("{e}"))?;
        let ptr = device.device_address();
        (usize::try_from(ptr)?, Arc::new(device))
    } else {
        let mut host = session
            .cuda_session()
            .pinned_buffer_pool()
            .get(bytes.len())?;
        host.as_mut_slice().copy_from_slice(bytes.as_ref());
        (host.as_mut_slice().as_ptr() as usize, Arc::new(host))
    };
    let ranges = resident_ranges(metadata.footer().segment_map(), pointer, location, &stream)?;
    // SAFETY: Both placements retain the initialized immutable allocation through owner.
    let file = runtime.block_on(unsafe {
        session
            .open_options()
            .with_cuda()
            .open_resident_read(bytes, ranges, owner)
    })?;
    let mut arrays = runtime.block_on(
        file.scan()?
            .with_split_by(SplitBy::Layout)
            .into_array_stream()?
            .try_collect::<Vec<_>>(),
    )?;
    assert_eq!(arrays.len(), 1);
    let loaded = arrays.remove(0);
    assert_eq!(loaded.encoding_id(), array.encoding_id());
    Ok((file, loaded))
}

fn fixtures(session: &VortexSession) -> VortexResult<Vec<(&'static str, ArrayRef, Vec<Scalar>)>> {
    let mut cpu = session.create_execution_ctx();
    let mut result = Vec::new();
    macro_rules! bp {
        ($name:literal, $t:ty) => {{
            let input = PrimitiveArray::from_option_iter((0..3072).map(|i| {
                if i % 29 == 0 {
                    None
                } else {
                    Some(if i % 83 == 0 {
                        100 as $t
                    } else {
                        (i % 64) as $t
                    })
                }
            }))
            .into_array();
            let packed = BitPacked::encode(&input, 6, &mut cpu)?;
            assert!(packed.patches().is_some());
            result.push((
                $name,
                packed.into_array(),
                vec![(0 as $t).into(), (63 as $t).into(), (100 as $t).into()],
            ));
        }};
    }
    bp!("bp_i8", i8);
    bp!("bp_i16", i16);
    bp!("bp_u32", u32);
    bp!("bp_u8", u8);
    bp!("bp_u16", u16);
    bp!("bp_i32", i32);
    bp!("bp_i64", i64);
    bp!("bp_u64", u64);
    result.push((
        "primitive_multi_block",
        PrimitiveArray::from_option_iter((0..3073i32).map(|i| (i % 17 != 0).then_some(i - 1536)))
            .into_array(),
        vec![(-1535i32).into(), 0i32.into(), 1536i32.into()],
    ));
    let packed = result
        .iter()
        .find(|(name, ..)| *name == "bp_i64")
        .expect("i64 fixture")
        .1
        .clone();
    let small = result
        .iter()
        .find(|(name, ..)| *name == "bp_i8")
        .expect("i8 fixture")
        .1
        .clone();
    result.push((
        "for_wrap_bp",
        FoR::try_new(small, 127i8.into())?.into_array(),
        vec![i8::MIN.into(), 0i8.into(), i8::MAX.into()],
    ));
    result.push((
        "for_wrap_primitive",
        FoR::try_new(
            PrimitiveArray::from_iter([0i8, 1, 2, 127]).into_array(),
            127i8.into(),
        )?
        .into_array(),
        vec![i8::MIN.into(), 0i8.into(), i8::MAX.into()],
    ));
    let boundary = PrimitiveArray::from_iter([0u64, 1, u64::MAX]).into_array();
    result.push((
        "bp_u64_boundaries",
        BitPacked::encode(&boundary, 6, &mut cpu)?.into_array(),
        vec![0u64.into(), 1u64.into(), u64::MAX.into()],
    ));
    result.push((
        "for_patched",
        FoR::try_new(packed.clone(), (-1000i64).into())?.into_array(),
        vec![
            i64::MIN.into(),
            (-1001i64).into(),
            (-1000i64).into(),
            (-800i64).into(),
            i64::MAX.into(),
        ],
    ));
    let days = PrimitiveArray::from_option_iter((0..3072).map(|i| (i % 31 != 0).then_some(i % 80)))
        .into_array();
    let days = FoR::try_new(
        BitPacked::encode(&days, 5, &mut cpu)?.into_array(),
        9000i32.into(),
    )?
    .into_array();
    let date = Date::new(TimeUnit::Days, Nullability::Nullable).erased();
    result.push((
        "date",
        ExtensionArray::new(date.clone(), days).into_array(),
        vec![
            Scalar::extension_ref(
                date.clone(),
                Scalar::primitive(9000i32, Nullability::Nullable),
            ),
            Scalar::extension_ref(date, Scalar::primitive(9079i32, Nullability::Nullable)),
        ],
    ));
    let decimal = DecimalDType::new(15, 2);
    result.push((
        "decimal_bp",
        DecimalByteParts::try_new(packed, decimal)?.into_array(),
        [0i64, 63, 200, 10000]
            .into_iter()
            .map(|value| Scalar::decimal(value.into(), decimal, Nullability::NonNullable))
            .collect(),
    ));
    result.push((
        "constant",
        ConstantArray::new(7i32, 3072).into_array(),
        vec![6i32.into(), 7i32.into(), 8i32.into()],
    ));
    let run_values =
        PrimitiveArray::from_option_iter([Some(-1i32), None, Some(i32::MIN), Some(i32::MAX)])
            .into_array();
    let run = RunEnd::try_new(
        PrimitiveArray::from_iter([1024u32, 2048, 2560, 3072]).into_array(),
        run_values,
        &mut cpu,
    )?;
    result.push((
        "runend",
        run.into_array(),
        vec![i32::MIN.into(), (-1i32).into(), i32::MAX.into()],
    ));
    let strings = VarBinViewArray::from_iter_nullable_str([
        Some("alpha"),
        None,
        Some(""),
        Some("alphabet soup"),
    ])
    .into_array();
    let strings = DictArray::try_new(
        BitPacked::encode(
            &PrimitiveArray::from_iter((0u8..4).cycle().take(3072)).into_array(),
            2,
            &mut cpu,
        )?
        .into_array(),
        strings,
    )?;
    result.push((
        "dictionary",
        strings.into_array(),
        vec!["alpha".into(), "".into(), "z".into()],
    ));
    let input = VarBinViewArray::from_iter_nullable_str((0..3072).map(|i| {
        if i % 29 == 0 {
            None
        } else if i % 2 == 0 {
            Some("alpha")
        } else {
            Some("abcdefghijklmnopqrstuv")
        }
    }))
    .into_array();
    let compressor = fsst_train_compressor(&input, &mut cpu)?;
    let fsst = fsst_compress(&input, &compressor, &mut cpu)?;
    result.push(("fsst", fsst.into_array(), vec!["alpha".into()]));
    let primitive =
        PrimitiveArray::from_option_iter([Some(i64::MIN), None, Some(0i64), Some(i64::MAX)])
            .into_array();
    result.push((
        "primitive_boundaries",
        primitive,
        vec![i64::MIN.into(), 0i64.into(), i64::MAX.into()],
    ));
    // A native wide decimal exercises the decode-and-compare fallback without narrowing.
    result.push((
        "decimal_wide",
        DecimalArray::from_iter(
            [-10i128.pow(30), 0, 10i128.pow(30)],
            DecimalDType::new(38, 0),
        )
        .into_array(),
        vec![Scalar::decimal(
            0i128.into(),
            DecimalDType::new(38, 0),
            Nullability::NonNullable,
        )],
    ));
    Ok(result)
}

#[crate::test]
async fn nullable_dictionary_codes_reach_null_handling_predicates() -> VortexResult<()> {
    let session = crate::cuda_session();
    let mut cuda = CudaSession::create_execution_ctx(&session)?;
    let mut cpu = session.create_execution_ctx();
    let dict = DictArray::try_new(
        PrimitiveArray::from_option_iter([Some(0u8), None, Some(1)]).into_array(),
        BoolArray::from_iter([false, true]).into_array(),
    )?
    .into_array();
    let constant = ConstantArray::new(true, dict.len()).into_array();
    let fill = FillNull::try_new(dict.clone(), constant.clone())?.into_array();
    let or = Boolean::try_new(dict, constant, BooleanOperator::Or)?.into_array();
    let filled = evaluate(fill, &mut cuda).await?;
    let combined = evaluate(or, &mut cuda).await?;
    cuda.validate_checked_output().await?;
    assert_arrays_eq!(filled, BoolArray::from_iter([false, true, true]), &mut cpu);
    assert_arrays_eq!(
        combined,
        BoolArray::from_iter([Some(true), Some(true), Some(true)]),
        &mut cpu
    );
    Ok(())
}

#[derive(Clone)]
struct CheckedBool;

impl RowFn for CheckedBool {
    type Options = EmptyOptions;

    const ARG_NAMES: &'static [&'static str] = &["value"];
    const INFALLIBLE: bool = false;

    fn id(&self) -> ScalarFnId {
        static ID: CachedId = CachedId::new("test.checked_bool");
        *ID
    }

    fn dispatch<V: RowVisitor>(
        &self,
        _options: &EmptyOptions,
        args: &[DType],
        visitor: V,
    ) -> VortexResult<V::VisitResult> {
        vortex_ensure!(
            matches!(args, [DType::Primitive(PType::U8, _)]),
            "expected u8"
        );
        visitor.visit_deferred_bool::<(u8,), bool, false>(
            |(value,)| (value == 1, value > 1),
            |invalid| {
                vortex_ensure!(!invalid, "invalid Boolean value");
                Ok(())
            },
        )
    }
}

#[crate::test]
async fn fallible_predicate_skips_unused_dictionary_values() -> VortexResult<()> {
    let session = crate::cuda_session();
    let mut cuda = CudaSession::create_execution_ctx(&session)?;
    let mut cpu = session.create_execution_ctx();
    // Applying the predicate to the entire values array would reject the unused 2.
    let dict = DictArray::try_new(
        PrimitiveArray::from_iter([1u8, 0, 1]).into_array(),
        PrimitiveArray::from_iter([0u8, 1, 2]).into_array(),
    )?;
    let predicate = ScalarFnArray::try_new(CheckedBool.bind(EmptyOptions), [dict.into_array()])?;
    let actual = evaluate(predicate.into_array(), &mut cuda).await?;
    cuda.validate_checked_output().await?;
    assert_arrays_eq!(actual, BoolArray::from_iter([true, false, true]), &mut cpu);
    Ok(())
}

#[crate::test]
async fn fill_null_preserves_lazy_boolean_scalar() -> VortexResult<()> {
    let session = crate::cuda_session();
    let mut cuda = CudaSession::create_execution_ctx(&session)?;
    let mut cpu = session.create_execution_ctx();
    let input = BoolArray::from_iter([Some(false), None]).into_array();
    let fill = Not::try_new(ConstantArray::new(false, input.len()).into_array())?;
    let predicate = FillNull::try_new(input, fill.into_array())?;
    let actual = evaluate(predicate.into_array(), &mut cuda).await?;
    cuda.validate_checked_output().await?;
    assert_arrays_eq!(actual, BoolArray::from_iter([false, true]), &mut cpu);
    Ok(())
}

// assert_arrays_eq! reports mismatched values but has no custom message argument.
#[track_caller]
fn assert_case_eq(
    actual: ArrayRef,
    expected: &ArrayRef,
    cpu: &mut vortex::array::ExecutionCtx,
    case: std::fmt::Arguments<'_>,
) {
    let result = catch_unwind(AssertUnwindSafe(|| {
        assert_arrays_eq!(actual, expected, cpu)
    }));
    assert!(result.is_ok(), "{case}");
}

#[rstest::rstest]
#[case::gpu(0)]
#[case::host(1)]
#[crate::test]
fn encoded_masks_and_late_materialization_match_decoded(#[case] location: i32) -> VortexResult<()> {
    let runtime = CurrentThreadRuntime::new();
    for prepared in [false, true] {
        let session = VortexSession::default()
            .with_handle(runtime.handle())
            .with_some(CudaSession::try_default()?.with_integration_options(
                IntegrationOptions {
                    prepared_scans: prepared,
                    ..Default::default()
                },
            )?);
        crate::layout::register_cuda_layout(&session);
        for (name, original, constants) in fixtures(&session)? {
            let (_file, encoded) = resident_array(&runtime, &session, original.clone(), location)?;
            let mut cpu = session.create_execution_ctx();
            let decoded = original
                .clone()
                .execute::<Canonical>(&mut cpu)?
                .into_array();
            for scalar in constants {
                for op in 0..6 {
                    let mut cuda =
                        CudaSession::create_execution_ctx(&session)?.with_require_gpu_decode(true);
                    let actual = runtime.block_on(compare(
                        encoded.clone(),
                        scalar.clone(),
                        op,
                        &mut cuda,
                    ))?;
                    runtime.block_on(cuda.validate_checked_output())?;
                    let operator = [
                        CompareOperator::Eq,
                        CompareOperator::NotEq,
                        CompareOperator::Lt,
                        CompareOperator::Lte,
                        CompareOperator::Gt,
                        CompareOperator::Gte,
                    ][op as usize];
                    let expected = Compare::try_new(
                        decoded.clone(),
                        ConstantArray::new(scalar.clone(), decoded.len()).into_array(),
                        operator,
                        CompareMode::TOTAL_ORDER,
                    )?
                    .into_array()
                    .execute::<Canonical>(&mut cpu)?
                    .into_array();
                    assert_case_eq(
                        actual,
                        &expected,
                        &mut cpu,
                        format_args!(
                            "compare {name}: location={location} prepared={prepared} scalar={scalar} op={op}"
                        ),
                    );
                }
            }
            for mask in [
                Mask::AllFalse(original.len()),
                Mask::AllTrue(original.len()),
                Mask::from_iter((0..original.len()).map(|i| i % 13 == 0)),
                Mask::from_iter((0..original.len()).map(|i| i % 13 != 0)),
            ] {
                let mut cuda =
                    CudaSession::create_execution_ctx(&session)?.with_require_gpu_decode(true);
                let actual = runtime.block_on(async {
                    let selected = select(encoded.clone(), mask.clone(), &mut cuda).await?;
                    assert_canonical_validity_materialized(&selected)?;
                    let canonical = selected.execute_cuda(&mut cuda).await?;
                    assert_canonical_validity_materialized(&canonical.clone().into_array())?;
                    let actual = canonical
                        .into_host(cuda.execution_ctx())
                        .await?
                        .into_array();
                    cuda.validate_checked_output().await?;
                    Ok::<_, vortex::error::VortexError>(actual)
                })?;
                let expected = decoded
                    .clone()
                    .filter(mask.clone())?
                    .execute::<Canonical>(&mut cpu)?
                    .into_array();
                assert_case_eq(
                    actual,
                    &expected,
                    &mut cpu,
                    format_args!(
                        "select {name}: location={location} prepared={prepared} survivors={}",
                        mask.true_count()
                    ),
                );
            }
        }
    }
    Ok(())
}

fn assert_canonical_validity_materialized(array: &ArrayRef) -> VortexResult<()> {
    for node in array
        .depth_first_traversal()
        .filter(|node| node.is_canonical())
    {
        // Selection may retain compressed extension storage for checked carrier export;
        // its validity belongs to that storage. Canonical storage is checked independently.
        if node.is::<Extension>() {
            continue;
        }
        if let Validity::Array(bits) = node.validity()? {
            assert!(bits.is::<Bool>(), "lazy validity: {}", bits.encoding_id());
        }
    }
    Ok(())
}

#[rstest::rstest]
#[case::gpu(0)]
#[case::host(1)]
#[crate::test]
fn selected_runend_validity_is_materialized(#[case] location: i32) -> VortexResult<()> {
    let runtime = CurrentThreadRuntime::new();
    for prepared in [false, true] {
        let session = VortexSession::default()
            .with_handle(runtime.handle())
            .with_some(CudaSession::try_default()?.with_integration_options(
                IntegrationOptions {
                    prepared_scans: prepared,
                    ..Default::default()
                },
            )?);
        crate::layout::register_cuda_layout(&session);
        let mut cpu = session.create_execution_ctx();
        let validity = RunEnd::new(
            PrimitiveArray::from_iter((1..=1301u32).map(|run| run * 3)).into_array(),
            BoolArray::from_iter((0..1304).map(|run| run % 3 != 0))
                .into_array()
                .slice(3..1304)?,
            &mut cpu,
        )
        .into_array();
        let (_file, resident) = resident_array(&runtime, &session, validity.clone(), location)?;
        let range = 13..3888;
        let validity = validity.slice(range.clone())?;
        let resident = resident.slice(range.clone())?;
        assert!(!resident.is_host());
        assert!(!resident.is_canonical());
        let values = Buffer::from_iter(0..i32::try_from(range.len())?);
        let expected = PrimitiveArray::new(values.clone(), Validity::Array(validity)).into_array();
        for dispatch in [
            crate::CudaDispatchMode::Auto,
            crate::CudaDispatchMode::StandaloneOnly,
        ] {
            let mut ctx = CudaSession::create_execution_ctx(&session)?
                .with_require_gpu_decode(true)
                .with_dispatch_mode(dispatch);
            runtime.block_on(async {
                let values = ctx
                    .ensure_on_device(BufferHandle::new_host(values.clone().into_byte_buffer()))?;
                let array = PrimitiveArray::from_buffer_handle(
                    values,
                    PType::I32,
                    Validity::Array(resident.clone()),
                )
                .into_array();
                // Exercise the context-free host conversion before execute_cuda can repair it.
                let host = array
                    .clone()
                    .execute::<Canonical>(&mut cpu)?
                    .into_host(ctx.execution_ctx())
                    .await?
                    .into_array();
                assert_arrays_eq!(expected.clone(), host, &mut cpu);
                let canonical = array.clone().execute_cuda(&mut ctx).await?.into_array();
                assert_canonical_validity_materialized(&canonical)?;
                let host = canonical
                    .execute_cuda(&mut ctx)
                    .await?
                    .into_host(ctx.execution_ctx())
                    .await?
                    .into_array();
                assert_arrays_eq!(expected.clone(), host, &mut cpu);
                for mask in [
                    Mask::AllFalse(range.len()),
                    Mask::AllTrue(range.len()),
                    Mask::from_iter((0..range.len()).map(|row| row % 13 == 0)),
                    Mask::from_iter((0..range.len()).map(|row| row % 13 != 0)),
                ] {
                    let selected = select(array.clone(), mask.clone(), &mut ctx).await?;
                    assert_canonical_validity_materialized(&selected)?;
                    let actual = selected.execute_cuda(&mut ctx).await?;
                    assert_canonical_validity_materialized(&actual.clone().into_array())?;
                    let oracle = expected
                        .clone()
                        .filter(mask)?
                        .execute::<Canonical>(&mut cpu)?
                        .into_array();
                    assert_arrays_eq!(
                        oracle,
                        actual.into_host(ctx.execution_ctx()).await?.into_array(),
                        &mut cpu
                    );
                }
                Ok::<_, vortex::error::VortexError>(())
            })?;
        }
    }
    Ok(())
}

// Canonical payloads deliberately use device-resident validity and sliced bitmap offsets.
// These bypass the packed selection specialization exercised by the matrix above.
#[rstest::rstest]
#[case::gpu(0)]
#[case::host(1)]
#[crate::test]
fn canonical_selection_is_materialized(#[case] location: i32) -> VortexResult<()> {
    let runtime = CurrentThreadRuntime::new();
    for prepared in [false, true] {
        let session = VortexSession::default()
            .with_handle(runtime.handle())
            .with_some(CudaSession::try_default()?.with_integration_options(
                IntegrationOptions {
                    prepared_scans: prepared,
                    ..Default::default()
                },
            )?);
        crate::layout::register_cuda_layout(&session);
        let nullable = || (0..3075i32).map(|i| (i % 17 != 0).then_some(i - 1300));
        let strings = || {
            (0..3075).map(|i| {
                (i % 17 != 0).then_some(match i % 3 {
                    0 => "",
                    1 => "short",
                    _ => "an out-of-line string with more than twelve bytes",
                })
            })
        };
        let day = Date::new(TimeUnit::Days, Nullability::Nullable).erased();
        let inputs = [
            (
                "primitive",
                PrimitiveArray::from_iter(0..3075i64).into_array(),
            ),
            (
                "nullable",
                PrimitiveArray::from_option_iter(nullable()).into_array(),
            ),
            (
                "float",
                PrimitiveArray::from_option_iter(nullable().map(|v| v.map(f64::from))).into_array(),
            ),
            (
                "decimal",
                DecimalArray::from_option_iter(
                    nullable().map(|v| v.map(i128::from)),
                    DecimalDType::new(15, 2),
                )
                .into_array(),
            ),
            (
                "date",
                ExtensionArray::new(
                    day,
                    PrimitiveArray::from_option_iter(nullable()).into_array(),
                )
                .into_array(),
            ),
            (
                "view",
                VarBinViewArray::from_iter_nullable_str(strings()).into_array(),
            ),
            (
                "varbin",
                VarBinArray::from_iter(strings(), DType::Utf8(Nullability::Nullable)).into_array(),
            ),
            (
                "bool",
                BoolArray::from_iter((0..3075).map(|i| (i % 17 != 0).then_some(i % 3 == 0)))
                    .into_array(),
            ),
            (
                "for_constant",
                FoR::try_new(ConstantArray::new(3u32, 3075).into_array(), 100u32.into())?
                    .into_array(),
            ),
        ];
        for (name, input) in inputs {
            let original = input.slice(1..3074)?;
            let (file, encoded) = resident_array(&runtime, &session, original.clone(), location)?;
            for mask in [
                Mask::AllFalse(original.len()),
                Mask::AllTrue(original.len()),
                Mask::from_iter((0..original.len()).map(|i| i % 13 == 0)),
                Mask::from_iter((0..original.len()).map(|i| i % 13 != 0)),
                Mask::from_iter((0..original.len()).map(|i| (101..809).contains(&i))),
            ] {
                let survivors = mask.true_count();
                let case = format_args!(
                    "canonical {name}: location={location} prepared={prepared} survivors={survivors}"
                );
                let mut cpu = session.create_execution_ctx();
                let expected = original
                    .filter(mask.clone())?
                    .execute::<Canonical>(&mut cpu)?
                    .into_array();
                let mut cuda =
                    CudaSession::create_execution_ctx(&session)?.with_require_gpu_decode(true);
                let actual = runtime.block_on(async {
                    let selected = select(encoded.clone(), mask.clone(), &mut cuda).await?;
                    assert!(
                        selected.depth_first_traversal().all(|a| !a.is::<Filter>()),
                        "{case}: lazy selection"
                    );
                    let actual = selected
                        .execute_cuda(&mut cuda)
                        .await?
                        .into_host(cuda.execution_ctx())
                        .await?
                        .into_array();
                    cuda.validate_checked_output().await?;
                    Ok::<_, vortex::error::VortexError>(actual)
                })?;
                assert_case_eq(actual, &expected, &mut cpu, case);
                if !mask.all_false() {
                    let indices = (0..original.len())
                        .filter(|&i| mask.value(i))
                        .map(|i| i as u64)
                        .collect::<Vec<_>>();
                    let selected = file
                        .scan()?
                        .with_row_indices(StrictSortedBuffer::try_new(Buffer::from(indices))?)
                        .with_split_by(SplitBy::Layout)
                        .into_array_stream()?;
                    assert!(
                        selected.source_metadata().is_none(),
                        "selected scan acquired prepared-scan metadata"
                    );
                    let arrays = runtime.block_on(selected.try_collect::<Vec<_>>())?;
                    assert_eq!(arrays.len(), 1);
                    for array in arrays {
                        assert!(
                            array.depth_first_traversal().all(|a| !a.is::<Filter>()),
                            "{case}: lazy layout projection"
                        );
                        let actual = runtime.block_on(async {
                            array
                                .execute_cuda(&mut cuda)
                                .await?
                                .into_host(cuda.execution_ctx())
                                .await
                                .map(Canonical::into_array)
                        })?;
                        assert_case_eq(actual, &expected, &mut cpu, case);
                    }
                }
                // The ordinary CUDA FilterExecutor must also accept canonical device validity.
                let actual = runtime.block_on(async {
                    let lazy = FilterArray::try_new(encoded.clone(), mask.clone())?.into_array();
                    let actual = lazy
                        .execute_cuda(&mut cuda)
                        .await?
                        .into_host(cuda.execution_ctx())
                        .await?
                        .into_array();
                    cuda.validate_checked_output().await?;
                    Ok::<_, vortex::error::VortexError>(actual)
                })?;
                assert_case_eq(actual, &expected, &mut cpu, case);
            }
        }
    }
    Ok(())
}

#[rstest::rstest]
#[case::gpu(0)]
#[case::host(1)]
#[crate::test]
fn resident_filter_request_and_prepared_off_are_exact(
    #[case] location: i32,
    #[values(false, true)] encoded_filters: bool,
) -> VortexResult<()> {
    let runtime = CurrentThreadRuntime::new();
    for prepared in [false, true] {
        let session = VortexSession::default()
            .with_handle(runtime.handle())
            .with_some(CudaSession::try_default()?.with_integration_options(
                IntegrationOptions {
                    prepared_scans: prepared,
                    encoded_filters,
                    ..Default::default()
                },
            )?);
        crate::layout::register_cuda_layout(&session);
        let mut cpu = session.create_execution_ctx();
        let source = PrimitiveArray::from_option_iter(
            (0..3072i64).map(|i| (i % 17 != 0).then_some(i % 100)),
        )
        .into_array();
        let packed = BitPacked::encode(&source, 6, &mut cpu)?.into_array();
        let (file, _) = resident_array(&runtime, &session, packed.clone(), location)?;
        assert!(file.layout_reader()?.is_resident());
        let unfiltered = file.scan()?.into_array_stream()?;
        if !prepared {
            assert!(unfiltered.source_metadata().is_none());
        }
        drop(unfiltered);
        let indices = [7u16, 17, 107, 3071];
        let selected = file
            .scan()?
            .with_row_indices(StrictSortedBuffer::try_new(Buffer::from(
                indices.map(u64::from).to_vec(),
            ))?)
            .with_split_by(SplitBy::Layout)
            .into_array_stream()?;
        assert!(
            selected.source_metadata().is_none(),
            "selected scans must decline prepared-batch reuse"
        );
        let arrays = runtime.block_on(selected.try_collect::<Vec<_>>());
        if encoded_filters {
            let expected = source
                .clone()
                .filter(Mask::from_indices(source.len(), indices.map(usize::from)))?
                .execute::<Canonical>(&mut cpu)?
                .into_array();
            let mut rows = 0;
            for array in arrays? {
                let mut cuda =
                    CudaSession::create_execution_ctx(&session)?.with_require_gpu_decode(true);
                let actual = runtime.block_on(array.execute_cuda(&mut cuda))?;
                let actual = runtime
                    .block_on(actual.into_host(cuda.execution_ctx()))?
                    .into_array();
                rows += actual.len();
                assert_arrays_eq!(actual, expected, &mut cpu);
            }
            assert_eq!(rows, expected.len());
        } else {
            let error = arrays.expect_err("row selection requires encoded filters");
            assert!(
                error.to_string().contains("projection and row ranges only"),
                "{error}"
            );
        }
        let predicates = [
            eq(root(), lit(7i64)),
            is_null(root()),
            eq(root(), lit(-1i64)),
        ];
        for predicate in predicates {
            let expected_mask = source
                .clone()
                .apply(&predicate)?
                .fill_null(false)?
                .execute::<Mask>(&mut cpu)?;
            let expected = source
                .clone()
                .filter(expected_mask)?
                .execute::<Canonical>(&mut cpu)?
                .into_array();
            for _ in 0..2 {
                let scan = file
                    .scan()?
                    .with_filter(predicate.bind(file.dtype())?)
                    .with_split_by(SplitBy::Layout)
                    .into_array_stream()?;
                assert!(
                    scan.source_metadata().is_none(),
                    "filtered scans must decline prepared-batch reuse"
                );
                let arrays = runtime.block_on(scan.try_collect::<Vec<_>>());
                if !encoded_filters {
                    let error = arrays.expect_err("predicate pushdown requires encoded filters");
                    assert!(
                        error.to_string().contains("projection and row ranges only"),
                        "{error}"
                    );
                    continue;
                }
                let mut cuda =
                    CudaSession::create_execution_ctx(&session)?.with_require_gpu_decode(true);
                let mut rows = 0;
                for array in arrays? {
                    let actual = runtime.block_on(array.execute_cuda(&mut cuda))?;
                    let actual = runtime
                        .block_on(actual.into_host(cuda.execution_ctx()))?
                        .into_array();
                    rows += actual.len();
                    assert_arrays_eq!(actual, expected, &mut cpu);
                }
                assert_eq!(rows, expected.len());
            }
        }
    }
    Ok(())
}

#[rstest::rstest]
#[case::gpu(0)]
#[case::host(1)]
#[crate::test]
fn encoded_predicate_forms_preserve_unknown(#[case] location: i32) -> VortexResult<()> {
    use vortex::expr::between;
    use vortex::expr::in_list;
    use vortex::expr::like;
    use vortex::expr::or;
    use vortex::functions::between::BetweenOptions;
    use vortex::functions::between::StrictComparison;
    let runtime = CurrentThreadRuntime::new();
    let session = VortexSession::default()
        .with_handle(runtime.handle())
        .with_some(CudaSession::try_default()?);
    crate::layout::register_cuda_layout(&session);
    let mut cpu = session.create_execution_ctx();
    for (name, original, _) in fixtures(&session)? {
        let expressions = if name == "bp_i64" {
            let dtype = DType::Primitive(PType::I64, Nullability::Nullable);
            let list = Scalar::list(
                dtype.clone(),
                vec![
                    Scalar::primitive(7i64, Nullability::Nullable),
                    Scalar::null(dtype),
                ],
                Nullability::NonNullable,
            );
            let member = in_list(root(), lit(list));
            vec![
                member.clone(),
                not(member.clone()),
                or(member, is_null(root())),
                between(
                    root(),
                    lit(7i64),
                    lit(60i64),
                    BetweenOptions {
                        lower_strict: StrictComparison::NonStrict,
                        upper_strict: StrictComparison::Strict,
                    },
                ),
                and(eq(root(), lit(7i64)), is_null(root())),
            ]
        } else if name == "dictionary" {
            let utf8 = DType::Utf8(Nullability::Nullable);
            let members = Scalar::list(
                utf8.clone(),
                vec![
                    Scalar::utf8("alpha", Nullability::Nullable),
                    Scalar::null(utf8),
                ],
                Nullability::NonNullable,
            );
            vec![
                in_list(root(), lit(members)),
                like(root(), lit("alph%")),
                like(root(), lit("%soup%")),
                not(eq(root(), lit("alpha"))),
                or(eq(root(), lit("alpha")), is_null(root())),
            ]
        } else {
            continue;
        };
        let (_file, encoded) = resident_array(&runtime, &session, original.clone(), location)?;
        for expression in expressions {
            let decoded = original
                .clone()
                .execute::<Canonical>(&mut cpu)?
                .into_array();
            let expected = decoded
                .apply(&expression)?
                .execute::<Canonical>(&mut cpu)?
                .into_array();
            let bound = expression.bind(encoded.dtype())?;
            for predicate in [&bound, &bound.optimize()?] {
                let mut cuda =
                    CudaSession::create_execution_ctx(&session)?.with_require_gpu_decode(true);
                let actual = runtime
                    .block_on(evaluate(encoded.clone().apply_bound(predicate)?, &mut cuda))?;
                runtime.block_on(cuda.validate_checked_output())?;
                assert_case_eq(
                    actual,
                    &expected,
                    &mut cpu,
                    format_args!("predicate {name}: location={location} expression={expression}"),
                );
            }
        }
    }
    Ok(())
}

#[rstest::rstest]
#[crate::test]
fn host_scan_with_cuda_session_preserves_cpu_filters(
    #[values(false, true)] encoded_filters: bool,
) -> VortexResult<()> {
    let runtime = CurrentThreadRuntime::new();
    let session = VortexSession::default()
        .with_handle(runtime.handle())
        .with_some(
            CudaSession::try_default()?.with_integration_options(IntegrationOptions {
                encoded_filters,
                ..Default::default()
            })?,
        );
    crate::layout::register_cuda_layout(&session);
    let mut cpu = session.create_execution_ctx();
    for (name, original, _) in fixtures(&session)? {
        let scalar = match name {
            "bp_i64" => Scalar::from(7i64),
            "dictionary" => Scalar::from("alpha"),
            _ => continue,
        };
        let predicate = eq(root(), lit(scalar));
        let expected = original
            .clone()
            .apply(&predicate)?
            .fill_null(false)?
            .execute::<Mask>(&mut cpu)?;
        let expected = original
            .clone()
            .filter(expected)?
            .execute::<Canonical>(&mut cpu)?
            .into_array();
        let arrays = runtime.block_on(async {
            let mut bytes = ByteBufferMut::empty();
            session
                .write_options()
                .with_strategy(Arc::new(crate::layout::CudaFlatLayoutStrategy::default()))
                .write(&mut bytes, original.to_array_stream())
                .await?;
            let file = session.open_options().open_buffer(bytes.freeze())?;
            file.scan()?
                .with_filter(predicate.bind(file.dtype())?)
                .with_split_by(SplitBy::Layout)
                .into_array_stream()?
                .try_collect::<Vec<_>>()
                .await
        })?;
        assert_eq!(arrays.len(), 1, "{name}");
        assert!(
            arrays[0].is_host(),
            "{name}: ordinary host scan used device selection"
        );
        assert_arrays_eq!(arrays[0], expected, &mut cpu);
    }
    Ok(())
}

#[crate::test]
async fn predicate_gather_rejects_invalid_codes_before_mask_publication() -> VortexResult<()> {
    let session = crate::cuda_session();
    for run in [false, true] {
        let mut cuda = CudaSession::create_execution_ctx(&session)?.with_require_gpu_decode(true);
        let indices = if run {
            PrimitiveArray::from_iter([1u32]).into_array()
        } else {
            PrimitiveArray::from_iter([0u32, 2]).into_array()
        };
        let values = BoolArray::from_iter([true]).into_array();
        let result = expand_predicate(indices, values, run.then_some(0), 2, &mut cuda).await;
        assert!(result.is_err() || cuda.validate_checked_output().await.is_err());
    }
    Ok(())
}

#[rstest::rstest]
#[case::gpu(0)]
#[case::host(1)]
#[crate::test]
fn patched_slice_masks_and_selected_rows_preserve_offsets(
    #[case] location: i32,
) -> VortexResult<()> {
    let runtime = CurrentThreadRuntime::new();
    let session = VortexSession::default()
        .with_handle(runtime.handle())
        .with_some(CudaSession::try_default()?);
    crate::layout::register_cuda_layout(&session);
    let mut cpu = session.create_execution_ctx();
    for (name, original, constants) in fixtures(&session)? {
        if !["bp_i64", "for_patched", "for_wrap_bp", "date"].contains(&name) {
            continue;
        }
        let (_file, encoded) = resident_array(&runtime, &session, original.clone(), location)?;
        let source = original.slice(67..2051)?.slice(8..1401)?;
        let encoded = encoded.slice(67..2051)?.slice(8..1401)?;
        let decoded = source.execute::<Canonical>(&mut cpu)?.into_array();
        for scalar in constants {
            let mut cuda =
                CudaSession::create_execution_ctx(&session)?.with_require_gpu_decode(true);
            let actual =
                runtime.block_on(compare(encoded.clone(), scalar.clone(), 3, &mut cuda))?;
            runtime.block_on(cuda.validate_checked_output())?;
            let expected = Compare::try_new(
                decoded.clone(),
                ConstantArray::new(scalar, decoded.len()).into_array(),
                CompareOperator::Lte,
                CompareMode::TOTAL_ORDER,
            )?
            .into_array()
            .execute::<Canonical>(&mut cpu)?
            .into_array();
            assert_arrays_eq!(actual, expected, &mut cpu);
        }
        let mask = Mask::from_iter((0..encoded.len()).map(|i| i % 23 == 0));
        let mut cuda = CudaSession::create_execution_ctx(&session)?.with_require_gpu_decode(true);
        let actual = runtime
            .block_on(async {
                select(encoded, mask.clone(), &mut cuda)
                    .await?
                    .execute_cuda(&mut cuda)
                    .await?
                    .into_host(cuda.execution_ctx())
                    .await
            })?
            .into_array();
        runtime.block_on(cuda.validate_checked_output())?;
        let expected = decoded
            .filter(mask)?
            .execute::<Canonical>(&mut cpu)?
            .into_array();
        assert_arrays_eq!(actual, expected, &mut cpu);
    }
    Ok(())
}

#[crate::test]
async fn empty_and_full_masks_skip_projection_selection() -> VortexResult<()> {
    let session = crate::cuda_session();
    let mut cpu = session.create_execution_ctx();
    let array = BitPacked::encode(
        &PrimitiveArray::from_iter((0..3072i64).map(|i| i % 64)).into_array(),
        6,
        &mut cpu,
    )?
    .into_array();
    let mut ctx = CudaSession::create_execution_ctx(&session)?.with_require_gpu_decode(true);
    let empty = select(array.clone(), Mask::new_false(array.len()), &mut ctx).await?;
    assert_eq!(empty.len(), 0);
    assert_eq!(empty.dtype(), array.dtype());
    let full = select(array.clone(), Mask::new_true(array.len()), &mut ctx).await?;
    assert_eq!(full.encoding_id(), array.encoding_id());
    assert_eq!(full.len(), array.len());
    Ok(())
}

#[crate::test]
async fn selected_fsst_rejects_invalid_device_offsets() -> VortexResult<()> {
    let session = crate::cuda_session();
    let mut cpu = session.create_execution_ctx();
    let input = VarBinViewArray::from_iter_str(["alpha", "beta", "gamma"]).into_array();
    let compressor = fsst_train_compressor(&input, &mut cpu)?;
    let fsst = fsst_compress(&input, &compressor, &mut cpu)?;
    for offsets in [
        vec![-1i64, 0, 0, 0],
        vec![0, 2, 1, 2],
        vec![0, 0, 0, i64::MAX],
    ] {
        let mut ctx = CudaSession::create_execution_ctx(&session)?.with_require_gpu_decode(true);
        let offsets = ctx.copy_to_device(&offsets)?;
        let offsets =
            PrimitiveArray::from_buffer_handle(offsets, PType::I64, Validity::NonNullable)
                .into_array();
        let bytes = ctx.ensure_on_device(fsst.codes_bytes_handle().clone())?;
        // SAFETY: Only this corruption witness constructs invalid device offsets. Selection
        // must validate the entire offsets array, including rejected rows, before payload copy.
        let codes = unsafe {
            VarBinArray::new_unchecked_from_handle(
                offsets,
                bytes,
                fsst.codes_dtype(),
                fsst.codes().validity()?,
            )
        };
        let malformed = FSST::try_new_with_symbol_table(
            fsst.dtype().clone(),
            fsst.symbol_table(),
            codes,
            fsst.uncompressed_lengths().clone(),
            ctx.execution_ctx(),
        )?
        .into_array();
        let error = select(malformed, Mask::from_iter([true, false, true]), &mut ctx)
            .await
            .expect_err("corrupt offsets must fail");
        assert!(error.to_string().contains("FSST"), "{error}");
    }
    Ok(())
}

#[crate::test]
async fn selection_rank_scatter_rejects_out_of_range() -> VortexResult<()> {
    let session = crate::cuda_session();
    let mut ctx = CudaSession::create_execution_ctx(&session)?;
    let bits = ctx
        .stream()
        .clone_htod(&[0b111u8])
        .map_err(vortex::error::VortexError::external)?;
    let mut ranks = ctx
        .stream()
        .clone_htod(&[-1i64, 0, 2])
        .map_err(vortex::error::VortexError::external)?;
    let mut indices = ctx.stream().alloc_zeros::<u64>(2)?;
    let mut status = ctx.take_checked_output_flag()?;
    let kernel = ctx.load_function_with_suffixes("selection", &["indices"])?;
    let (rows, offset, count) = (3u64, 0u64, 2u64);
    ctx.launch_kernel_config(&kernel, row_launch_config(3)?, 2, |args| {
        args.arg(&bits)
            .arg(&mut ranks)
            .arg(&mut indices)
            .arg(&mut status)
            .arg(&rows)
            .arg(&offset)
            .arg(&count);
    })?;
    ctx.put_checked_output_flag(status, "selection rank outside checked survivor count");
    let error = ctx
        .validate_selection()
        .await
        .expect_err("invalid scatter ranks");
    assert!(
        error
            .to_string()
            .contains("selection rank outside checked survivor count")
    );
    // Bounds errors must not poison the CUDA context or touch either allocation's neighbours.
    assert_eq!(
        ctx.stream()
            .clone_dtoh(&indices)
            .map_err(|e| vortex_err!("{e}"))?,
        [1, 0]
    );
    let valid = Mask::from_iter([true, false, true]);
    let selection = selection::get(&valid, &mut ctx).await?;
    assert_eq!(selection.count, 2);
    Ok(())
}

#[crate::test]
fn projected_predicate_respects_parent_and_field_validity() -> VortexResult<()> {
    let runtime = CurrentThreadRuntime::new();
    let session = VortexSession::default()
        .with_handle(runtime.handle())
        .with_some(CudaSession::try_default()?);
    let mut cuda = CudaSession::create_execution_ctx(&session)?.with_require_gpu_decode(true);
    let mut cpu = session.create_execution_ctx();
    let numbers =
        PrimitiveArray::from_option_iter([Some(7i32), None, Some(1), Some(9)]).into_array();
    let threshold = ConstantArray::new(Scalar::from(4i32), numbers.len()).into_array();
    let predicate = Compare::try_new(
        numbers,
        threshold,
        CompareOperator::Gt,
        CompareMode::TOTAL_ORDER,
    )?
    .into_array();
    let parent = Validity::Array(BoolArray::from_iter([true, true, true, false]).into_array());
    let record = StructArray::new(
        ["selected", "other"].into(),
        vec![predicate.clone(), predicate],
        4,
        parent,
    )
    .into_array();
    let projected = record.get_item("selected")?;
    let actual = runtime.block_on(async {
        let value = evaluate_device(projected.clone(), &mut cuda).await?;
        copy_to_host(value, &cuda).await
    })?;
    assert_arrays_eq!(actual, projected, &mut cpu);
    Ok(())
}
