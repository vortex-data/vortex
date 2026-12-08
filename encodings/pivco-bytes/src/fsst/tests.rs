// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

use std::sync::LazyLock;

use rand::RngExt;
use rand::SeedableRng;
use rand::rngs::StdRng;
use rstest::rstest;
use vortex_array::ArrayContext;
use vortex_array::IntoArray;
use vortex_array::VortexSessionExecute;
use vortex_array::arrays::ConstantArray;
use vortex_array::arrays::PrimitiveArray;
use vortex_array::arrays::VarBinArray;
use vortex_array::arrays::filter::FilterKernel;
use vortex_array::assert_arrays_eq;
use vortex_array::builtins::ArrayBuiltins;
use vortex_array::dtype::DType;
use vortex_array::optimizer::ArrayOptimizer;
use vortex_array::scalar_fn::builtin::compare::CompareKernel;
use vortex_array::scalar_fn::builtin::operators::CompareMode;
use vortex_array::scalar_fn::builtin::operators::CompareOperator;
use vortex_array::serde::SerializeOptions;
use vortex_array::serde::SerializedArray;
use vortex_buffer::ByteBufferMut;
use vortex_error::VortexResult;
use vortex_functions::like::Like;
use vortex_functions::like::LikeKernel;
use vortex_functions::like::LikeOptions;
use vortex_mask::Mask;
use vortex_session::VortexSession;
use vortex_session::registry::ReadContext;

use super::PivcoFsst;
use crate::ByteOptions;

static SESSION: LazyLock<VortexSession> = LazyLock::new(|| {
    let session = VortexSession::empty();
    crate::initialize(&session);
    vortex_fsst::initialize(&session);
    session
});

const WORDS: [&str; 12] = [
    "the ",
    "quick ",
    "brown ",
    "fox ",
    "jumps ",
    "over ",
    "lazy ",
    "dog ",
    "carefully ",
    "final ",
    "deposits ",
    "requests ",
];

/// Sentences of skewed words, as TPC-H comments are.
fn sentences(len: usize, nullable: bool) -> VarBinArray {
    let mut rng = StdRng::seed_from_u64(5);
    let rows = (0..len).map(|i| {
        let words = rng.random_range(2..10usize);
        let row: String = (0..words)
            .map(|_| {
                let r: usize = rng.random_range(0..WORDS.len() * WORDS.len());
                WORDS[r.isqrt()]
            })
            .collect();
        (!nullable || i % 11 != 5).then_some(row)
    });
    VarBinArray::from_iter(rows, DType::Utf8(nullable.into()))
}

#[rstest]
#[case::non_nullable(false)]
#[case::nullable(true)]
fn round_trips_and_serializes(#[case] nullable: bool) -> VortexResult<()> {
    let mut ctx = SESSION.create_execution_ctx();
    let input = sentences(5_000, nullable).into_array();
    let encoded = PivcoFsst::encode(&input, ByteOptions::pha(), &mut ctx)?.into_array();
    assert_arrays_eq!(encoded.clone(), input.clone(), &mut ctx);
    for index in [0, 17, 4_999] {
        assert_eq!(
            encoded.execute_scalar(index, &mut ctx)?,
            input.execute_scalar(index, &mut ctx)?,
            "scalar_at({index})"
        );
    }

    let encoded = encoded.optimize_ctx(&*SESSION)?;
    let array_ctx = ArrayContext::empty();
    let buffers = encoded.serialize(&array_ctx, &SESSION, &SerializeOptions::default())?;
    let mut concat = ByteBufferMut::empty();
    for buffer in buffers {
        concat.extend_from_slice(buffer.as_ref());
    }
    let decoded = SerializedArray::try_from(concat.freeze())?.decode(
        encoded.dtype(),
        encoded.len(),
        &ReadContext::new(array_ctx.to_ids()),
        &SESSION,
    )?;
    assert_arrays_eq!(decoded, input, &mut ctx);
    Ok(())
}

/// Predicates run FSST's kernels on the decoded codes, and agree with running them on the strings.
#[rstest]
#[case::non_nullable(false)]
#[case::nullable(true)]
fn predicates_run_on_codes(#[case] nullable: bool) -> VortexResult<()> {
    let mut ctx = SESSION.create_execution_ctx();
    let input = sentences(5_000, nullable).into_array();
    let encoded = PivcoFsst::encode(&input, ByteOptions::pha(), &mut ctx)?;
    let len = input.len();

    for pattern in ["%lazy dog%", "the %", "%fox%"] {
        let pattern = ConstantArray::new(pattern, len).into_array();
        for options in [
            LikeOptions::default(),
            LikeOptions {
                negated: true,
                ..LikeOptions::default()
            },
        ] {
            let actual =
                <PivcoFsst as LikeKernel>::like(encoded.as_view(), &pattern, options, &mut ctx)?
                    .expect("PivcoFsst LIKE kernel");
            let expected = Like::try_new(input.clone(), pattern.clone(), options)?.into_array();
            assert_arrays_eq!(actual, expected, &mut ctx);
        }
    }

    let rhs = ConstantArray::new("the fox ", len).into_array();
    let actual = <PivcoFsst as CompareKernel>::compare(
        encoded.as_view(),
        &rhs,
        CompareOperator::Eq,
        &mut ctx,
    )?
    .expect("PivcoFsst compare kernel");
    let expected = input.compare(rhs, CompareOperator::Eq, CompareMode::TOTAL_ORDER)?;
    assert_arrays_eq!(actual, expected, &mut ctx);

    // Sparse masks gather the kept rows' codes, dense ones decode them all.
    for step in [3, 100] {
        let mask = Mask::from_iter((0..len).map(|i| i % step == 1));
        let actual = <PivcoFsst as FilterKernel>::filter(encoded.as_view(), &mask, &mut ctx)?
            .expect("PivcoFsst filter kernel");
        assert_arrays_eq!(actual, input.filter(mask)?, &mut ctx);
    }
    Ok(())
}

/// Slices decode only the code bytes they span, and sparse takes only the taken rows'.
#[rstest]
#[case::non_nullable(false)]
#[case::nullable(true)]
fn slices_and_takes(#[case] nullable: bool) -> VortexResult<()> {
    let mut ctx = SESSION.create_execution_ctx();
    let input = sentences(5_000, nullable).into_array();
    let encoded = PivcoFsst::encode(&input, ByteOptions::pha(), &mut ctx)?.into_array();

    let sliced = encoded.slice(1_234..3_210)?.optimize_ctx(&*SESSION)?;
    assert!(
        sliced.is::<PivcoFsst>(),
        "slice kept {}",
        sliced.display_tree()
    );
    assert_arrays_eq!(sliced, input.slice(1_234..3_210)?, &mut ctx);
    let mask = Mask::from_iter((0..sliced.len()).map(|i| i % 50 == 4));
    assert_arrays_eq!(
        sliced.filter(mask.clone())?,
        input.slice(1_234..3_210)?.filter(mask)?,
        &mut ctx
    );

    for indices in [
        PrimitiveArray::from_iter([4_999u32, 0, 17, 17, 2_500]).into_array(),
        PrimitiveArray::from_option_iter([Some(3u32), None, Some(4_000)]).into_array(),
        PrimitiveArray::from_iter((0..5_000u32).rev()).into_array(),
    ] {
        assert_arrays_eq!(
            encoded.take(indices.clone())?,
            input.take(indices)?,
            &mut ctx
        );
    }
    Ok(())
}
