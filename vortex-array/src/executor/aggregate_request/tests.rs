// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

use vortex_error::VortexResult;
use vortex_error::vortex_bail;
use vortex_session::VortexSession;
use vortex_session::registry::CachedId;

use super::is_fulfilled;
use crate::ArrayRef;
use crate::ExecutionCtx;
use crate::IntoArray;
use crate::VortexSessionExecute;
use crate::aggregate_fn::AggregateFnRef;
use crate::aggregate_fn::AggregateFnVTableExt;
use crate::aggregate_fn::NumericalAggregateOpts;
use crate::aggregate_fn::fns::max::Max;
use crate::aggregate_fn::fns::min_max::MinMax;
use crate::aggregate_fn::fns::sum::Sum;
use crate::arrays::BoolArray;
use crate::arrays::Chunked;
use crate::arrays::ChunkedArray;
use crate::arrays::ConstantArray;
use crate::arrays::ScalarFn;
use crate::arrays::ScalarFnArray;
use crate::arrays::bool::BoolArrayExt;
use crate::arrays::scalar_fn::ScalarFnArrayExt;
use crate::builtins::ArrayBuiltins;
use crate::dtype::DType;
use crate::dtype::Nullability;
use crate::scalar_fn::Arity;
use crate::scalar_fn::ChildName;
use crate::scalar_fn::EmptyOptions;
use crate::scalar_fn::ExecutionArgs;
use crate::scalar_fn::ScalarFnExecutionResult;
use crate::scalar_fn::ScalarFnId;
use crate::scalar_fn::ScalarFnVTable;
use crate::scalar_fn::ScalarFnVTableExt;
use crate::scalar_fn::VecExecutionArgs;
use crate::stats::Precision;
use crate::stats::Stat;
use crate::stats::StatsProvider;
use crate::stats::StatsProviderExt;

/// A real scalar consumer: two nonconstant inputs prevent generic unary/constant Chunked
/// pushdown from moving the request off the original Chunked domain.
#[derive(Clone)]
struct RequestProof;
impl ScalarFnVTable for RequestProof {
    type Options = AggregateFnRef;
    fn id(&self) -> ScalarFnId {
        static ID: CachedId = CachedId::new("test.native-aggregate-proof");
        *ID
    }
    fn arity(&self, _: &AggregateFnRef) -> Arity {
        Arity::Exact(2)
    }
    fn child_name(&self, _: &AggregateFnRef, index: usize) -> ChildName {
        if index == 0 {
            "input".into()
        } else {
            "other".into()
        }
    }
    fn return_dtype(&self, _: &AggregateFnRef, dtypes: &[DType]) -> VortexResult<DType> {
        Ok(dtypes[0].clone())
    }
    fn execute(
        &self,
        _: &AggregateFnRef,
        _: &dyn ExecutionArgs,
        _: &mut ExecutionCtx,
    ) -> VortexResult<ArrayRef> {
        vortex_bail!("test consumer uses scheduler steps")
    }
    fn execute_step(
        &self,
        aggregate: &AggregateFnRef,
        args: &dyn ExecutionArgs,
        _: &mut ExecutionCtx,
    ) -> VortexResult<ScalarFnExecutionResult> {
        let input = args.get(0)?;
        if is_fulfilled(&input, aggregate)? {
            Ok(ScalarFnExecutionResult::done(input))
        } else {
            Ok(ScalarFnExecutionResult::aggregate_input(
                0,
                aggregate.clone(),
            ))
        }
    }
}

#[derive(Clone)]
struct FailIfExecuted;
impl ScalarFnVTable for FailIfExecuted {
    type Options = EmptyOptions;
    fn id(&self) -> ScalarFnId {
        static ID: CachedId = CachedId::new("test.aggregate-failing-input");
        *ID
    }
    fn arity(&self, _: &EmptyOptions) -> Arity {
        Arity::Exact(1)
    }
    fn child_name(&self, _: &EmptyOptions, _: usize) -> ChildName {
        "input".into()
    }
    fn return_dtype(&self, _: &EmptyOptions, _: &[DType]) -> VortexResult<DType> {
        Ok(DType::Bool(Nullability::NonNullable))
    }
    fn execute(
        &self,
        _: &EmptyOptions,
        _: &dyn ExecutionArgs,
        _: &mut ExecutionCtx,
    ) -> VortexResult<ArrayRef> {
        vortex_bail!("original lazy input executed")
    }
}

fn bools(values: impl IntoIterator<Item = bool>) -> ArrayRef {
    BoolArray::from_iter(values).into_array()
}
fn failing(len: usize) -> ArrayRef {
    ScalarFnArray::try_new(
        FailIfExecuted.bind(EmptyOptions),
        [bools((0..len).map(|i| i % 2 == 0))],
    )
    .unwrap()
    .into_array()
}
fn arguments(input: &ArrayRef) -> VecExecutionArgs {
    VecExecutionArgs::new(
        vec![input.clone(), bools((0..input.len()).map(|i| i % 2 == 0))],
        input.len(),
    )
}

#[test]
fn aggregate_request_caches_original_lazy_and_chunked_bool_inputs() -> VortexResult<()> {
    let session = VortexSession::empty();
    let mut ctx = session.create_execution_ctx();
    for aggregate in [
        Max.bind(NumericalAggregateOpts::default()),
        MinMax.bind(NumericalAggregateOpts::default()),
    ] {
        let lazy = bools([true, false, true]).not()?;
        let chunked = ChunkedArray::try_new(
            [bools([false, true, false]), bools([true, false, true])],
            DType::Bool(Nullability::NonNullable),
        )?
        .into_array();
        for input in [lazy, chunked] {
            let args = arguments(&input);
            // The legacy direct scalar adapter exposes a lazy request-bearing array. It does
            // not fulfill the aggregate within scalar dispatch.
            let mut plan = RequestProof
                .bind(aggregate.clone())
                .execute(&args, &mut ctx)?;
            assert!(!is_fulfilled(&input, &aggregate)?);
            for _ in 0..8 {
                if is_fulfilled(&input, &aggregate)? {
                    break;
                }
                plan = plan.execute::<ArrayRef>(&mut ctx)?;
            }
            assert!(is_fulfilled(&input, &aggregate)?);
            let current = plan.as_::<ScalarFn>().child_at(0).clone();
            assert!(ArrayRef::ptr_eq(&current, &input));
            assert_eq!(
                input.statistics().get_as::<bool>(Stat::Max),
                Precision::exact(true)
            );
            if aggregate.is::<MinMax>() {
                assert_eq!(
                    input.statistics().get_as::<bool>(Stat::Min),
                    Precision::exact(false)
                );
            }
        }
        // Fresh unresolved stats through the matcher-driven outer executor, rather than only
        // its single-step entrypoint. The original lazy input remains the proof cache owner.
        let fresh = bools([true, false, true]).not()?;
        let args = arguments(&fresh);
        let plan = RequestProof
            .bind(aggregate.clone())
            .execute(&args, &mut ctx)?;
        assert!(!is_fulfilled(&fresh, &aggregate)?);
        let result = plan.execute::<BoolArray>(&mut ctx)?;
        assert_eq!(
            result.to_bit_buffer().iter().collect::<Vec<_>>(),
            [false, true, false]
        );
        assert_eq!(result.dtype(), &DType::Bool(Nullability::NonNullable));
        assert!(is_fulfilled(&fresh, &aggregate)?);
    }
    Ok(())
}

#[test]
fn aggregate_request_max_reuses_child_stats_without_chunked_concatenation() -> VortexResult<()> {
    let session = VortexSession::empty();
    let mut ctx = session.create_execution_ctx();
    let left = failing(3);
    let right = failing(3);
    left.statistics().set(Stat::Max, Precision::exact(false));
    right.statistics().set(Stat::Max, Precision::exact(true));
    let input =
        ChunkedArray::try_new([left, right], DType::Bool(Nullability::NonNullable))?.into_array();
    let aggregate = Max.bind(NumericalAggregateOpts::default());
    let args = arguments(&input);
    let mut plan = RequestProof
        .bind(aggregate.clone())
        .execute(&args, &mut ctx)?;
    for _ in 0..8 {
        if is_fulfilled(&input, &aggregate)? {
            break;
        }
        plan = plan.execute::<ArrayRef>(&mut ctx)?;
    }
    assert!(is_fulfilled(&input, &aggregate)?);
    assert!(input.is::<Chunked>());
    assert!(ArrayRef::ptr_eq(plan.as_::<ScalarFn>().child_at(0), &input));
    assert_eq!(
        input.statistics().get_as::<bool>(Stat::Max),
        Precision::exact(true)
    );
    // A second real scalar request consumes the original exact proof without touching either
    // deliberately failing child. Successful aggregation also rules out concatenating them.
    let output = RequestProof.bind(aggregate).execute(&args, &mut ctx)?;
    assert!(ArrayRef::ptr_eq(&output, &input));
    Ok(())
}

#[test]
fn aggregate_request_propagates_native_errors_and_rejects_unsupported_proofs() -> VortexResult<()> {
    let session = VortexSession::empty();
    let mut ctx = session.create_execution_ctx();
    let input = failing(3);
    let aggregate = Max.bind(NumericalAggregateOpts::default());
    let args = arguments(&input);
    let plan = RequestProof.bind(aggregate).execute(&args, &mut ctx)?;
    let error = plan.execute::<ArrayRef>(&mut ctx).unwrap_err();
    assert!(error.to_string().contains("original lazy input executed"));
    assert!(!input.statistics().get(Stat::Max).is_exact());
    let error = RequestProof
        .bind(Sum.bind(NumericalAggregateOpts::default()))
        .execute(&args, &mut ctx)
        .unwrap_err();
    assert!(
        error
            .to_string()
            .contains("Unsupported aggregate proof request")
    );
    // The cache cannot represent a NULL extremum: fail explicitly instead of returning to an
    // unmet request forever. This exercises the same outer-slot fulfillment helper.
    let empty = bools([]);
    let empty_parent = ScalarFnArray::try_new(
        RequestProof.bind(Max.bind(NumericalAggregateOpts::default())),
        [empty.clone(), empty],
    )?
    .into_array();
    let error = super::fulfill_slot(
        &empty_parent,
        0,
        &Max.bind(NumericalAggregateOpts::default()),
        &mut ctx,
    )
    .unwrap_err();
    assert!(
        error
            .to_string()
            .contains("did not produce cacheable non-NULL extrema")
    );
    Ok(())
}

#[test]
fn aggregate_request_chunked_cached_witness_precedes_unknown_child() -> VortexResult<()> {
    let session = VortexSession::empty();
    let mut ctx = session.create_execution_ctx();
    let witness = failing(5);
    witness.statistics().set(Stat::Max, Precision::exact(true));
    let input = ChunkedArray::try_new(
        [
            failing(3),
            ConstantArray::new(false, 0).into_array(),
            witness,
        ],
        DType::Bool(Nullability::NonNullable),
    )?
    .into_array();
    let args = arguments(&input);
    let max = Max.bind(NumericalAggregateOpts::default());
    let plan = RequestProof.bind(max.clone()).execute(&args, &mut ctx)?;
    let _parent = plan.execute::<ArrayRef>(&mut ctx)?;
    assert!(is_fulfilled(&input, &max)?);
    assert_eq!(
        input.statistics().get_as::<bool>(Stat::Max),
        Precision::exact(true)
    );
    assert!(!input.statistics().get(Stat::Min).is_exact());
    assert!(input.statistics().get(Stat::Sum).is_absent());
    // A Max witness alone cannot establish the MinMax needed by a fallible consumer.
    // Insufficient metadata falls through to the existing native child execution/error.
    let minmax = MinMax.bind(NumericalAggregateOpts::default());
    let plan = RequestProof.bind(minmax).execute(&args, &mut ctx)?;
    assert!(
        plan.execute::<ArrayRef>(&mut ctx)
            .unwrap_err()
            .to_string()
            .contains("original lazy input executed")
    );
    assert!(!input.statistics().get(Stat::Min).is_exact());
    Ok(())
}

#[test]
fn aggregate_request_chunked_minmax_uses_exact_cached_domains() -> VortexResult<()> {
    let session = VortexSession::empty();
    let mut ctx = session.create_execution_ctx();
    let all_false = failing(3);
    all_false
        .statistics()
        .set(Stat::Max, Precision::exact(false));
    let all_true = failing(3);
    all_true.statistics().set(Stat::Min, Precision::exact(true));
    let mixed = failing(3);
    mixed.statistics().set(Stat::Sum, Precision::exact(1u64));
    let true_witness = failing(2);
    true_witness
        .statistics()
        .set(Stat::Max, Precision::exact(true));
    let false_witness = failing(2);
    false_witness
        .statistics()
        .set(Stat::Min, Precision::exact(false));
    for (children, minimum, maximum) in [
        (
            vec![all_false, ConstantArray::new(false, 2).into_array()],
            false,
            false,
        ),
        (
            vec![all_true, ConstantArray::new(true, 2).into_array()],
            true,
            true,
        ),
        (
            vec![mixed, ConstantArray::new(true, 0).into_array()],
            false,
            true,
        ),
        (vec![failing(3), true_witness, false_witness], false, true),
    ] {
        let input =
            ChunkedArray::try_new(children, DType::Bool(Nullability::NonNullable))?.into_array();
        let args = arguments(&input);
        let aggregate = MinMax.bind(NumericalAggregateOpts::default());
        let plan = RequestProof
            .bind(aggregate.clone())
            .execute(&args, &mut ctx)?;
        let _parent = plan.execute::<ArrayRef>(&mut ctx)?;
        assert!(is_fulfilled(&input, &aggregate)?);
        assert_eq!(
            input.statistics().get_as::<bool>(Stat::Min),
            Precision::exact(minimum)
        );
        assert_eq!(
            input.statistics().get_as::<bool>(Stat::Max),
            Precision::exact(maximum)
        );
        assert!(input.statistics().get(Stat::Sum).is_absent());
    }
    Ok(())
}
