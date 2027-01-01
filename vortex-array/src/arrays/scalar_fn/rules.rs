// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

use itertools::Itertools;
use vortex_error::VortexResult;
use vortex_session::VortexSession;

use crate::ArrayRef;
use crate::IntoArray;
use crate::array::ArrayView;
use crate::arrays::Constant;
use crate::arrays::ConstantArray;
use crate::arrays::Dict;
use crate::arrays::Filter;
use crate::arrays::ScalarFn;
use crate::arrays::ScalarFnArray;
use crate::arrays::Slice;
use crate::arrays::StructArray;
use crate::arrays::dict::DictArraySlotsExt;
use crate::arrays::dict::has_fallible_scalar_fn;
use crate::arrays::filter::prepare_mask_for_reuse;
use crate::arrays::scalar_fn::ScalarFnArrayExt;
use crate::optimizer::kernels::ArrayKernelsExt;
use crate::optimizer::rules::ArrayParentReduceRule;
use crate::optimizer::rules::ArrayReduceRule;
use crate::optimizer::rules::ReduceRuleSet;
use crate::scalar_fn::ArrayReduceNode;
use crate::scalar_fn::builtin::get_item::GetItem;
use crate::scalar_fn::builtin::pack::Pack;
use crate::validity::Validity;

pub(super) const RULES: ReduceRuleSet<ScalarFn> =
    ReduceRuleSet::new(&[&ScalarFnPackToStructRule, &ScalarFnAbstractReduceRule]);

pub(crate) fn register_parent_rules(session: &VortexSession) {
    let kernels = session.kernels();
    kernels.register_scalar_fn_reduce_parent_rule(Filter, const { &ScalarFilterPushdownRule });
    kernels.register_scalar_fn_reduce_parent_rule(Slice, const { &ScalarFnSliceReduceRule });
}

/// Converts a ScalarFnArray with Pack into a StructArray directly.
#[derive(Debug)]
struct ScalarFnPackToStructRule;
impl ArrayReduceRule<ScalarFn> for ScalarFnPackToStructRule {
    fn reduce(&self, array: ArrayView<'_, ScalarFn>) -> VortexResult<Option<ArrayRef>> {
        let Some(pack_options) = array.scalar_fn().as_opt::<Pack>() else {
            return Ok(None);
        };

        let validity = match pack_options.nullability {
            crate::dtype::Nullability::NonNullable => Validity::NonNullable,
            crate::dtype::Nullability::Nullable => Validity::AllValid,
        };

        Ok(Some(
            StructArray::try_new(
                pack_options.names.clone(),
                array.children(),
                array.len(),
                validity,
            )?
            .into_array(),
        ))
    }
}

/// Whether pushing a `Slice` or `Filter` below `GetItem` will be absorbed rather than bouncing
/// back through `SliceGetItemRule` / `FilterGetItemRule`.
///
/// `SliceGetItemRule` and `FilterGetItemRule` rewrite `get_item(slice(x)) -> slice(get_item(x))`
/// and `get_item(filter(x)) -> filter(get_item(x))`. Pushing a selection back down through
/// `GetItem` is therefore only terminating when the innermost child below any nested `GetItem`
/// nodes is guaranteed to absorb that `Slice`/`Filter` into another encoding (a non-`GetItem`
/// `ScalarFn`, or a `Dict` whose `SliceReduce`/`FilterReduce` will not defer to execution).
fn can_push_selection_through_get_item(child: &ArrayRef) -> bool {
    let mut cur = child.clone();
    while let Some(sfn) = cur.as_opt::<ScalarFn>()
        && sfn.scalar_fn().is::<GetItem>()
    {
        cur = sfn.child_at(0).clone();
    }
    cur.is::<ScalarFn>()
        || cur.as_opt::<Dict>().is_some_and(|dict| {
            !dict.codes().dtype().is_nullable() || !has_fallible_scalar_fn(dict.values())
        })
}

#[derive(Debug)]
struct ScalarFnSliceReduceRule;
impl ArrayParentReduceRule<ScalarFn> for ScalarFnSliceReduceRule {
    type Parent = Slice;

    fn reduce_parent(
        &self,
        array: ArrayView<'_, ScalarFn>,
        parent: ArrayView<'_, Slice>,
        _child_idx: usize,
    ) -> VortexResult<Option<ArrayRef>> {
        if array.scalar_fn().is::<GetItem>()
            && !can_push_selection_through_get_item(array.child_at(0))
        {
            return Ok(None);
        }

        let range = parent.slice_range();

        let children: Vec<_> = array
            .iter_children()
            .map(|c| c.slice(range.clone()))
            .collect::<VortexResult<_>>()?;

        Ok(Some(
            ScalarFnArray::try_new_with_len(array.scalar_fn().clone(), children, range.len())?
                .into_array(),
        ))
    }
}

#[derive(Debug)]
struct ScalarFnAbstractReduceRule;
impl ArrayReduceRule<ScalarFn> for ScalarFnAbstractReduceRule {
    fn reduce(&self, array: ArrayView<'_, ScalarFn>) -> VortexResult<Option<ArrayRef>> {
        let node = ArrayReduceNode::new(array.as_ref());
        if let Some(reduced) = array.scalar_fn().reduce_array(&node)? {
            return Ok(Some(reduced.into_array()));
        }
        Ok(None)
    }
}

#[derive(Debug)]
struct ScalarFilterPushdownRule;

impl ArrayParentReduceRule<ScalarFn> for ScalarFilterPushdownRule {
    type Parent = Filter;

    fn reduce_parent(
        &self,
        child: ArrayView<'_, ScalarFn>,
        parent: ArrayView<'_, Filter>,
        _child_idx: usize,
    ) -> VortexResult<Option<ArrayRef>> {
        if child.scalar_fn().is::<GetItem>()
            && !can_push_selection_through_get_item(child.child_at(0))
        {
            return Ok(None);
        }

        let nchildren = child
            .iter_children()
            .filter(|c| !c.is::<Constant>())
            .count();
        if nchildren > 1
            && let Some(values) = parent.filter_mask().values()
        {
            prepare_mask_for_reuse(values, nchildren);
        }

        // Selection precedes value evaluation, including errors in unselected rows.
        let new_children: Vec<_> = child
            .iter_children()
            .map(|c| match c.as_opt::<Constant>() {
                Some(array) => {
                    Ok(ConstantArray::new(array.scalar().clone(), parent.len()).into_array())
                }
                None => c.filter(parent.filter_mask().clone()),
            })
            .try_collect()?;

        Ok(Some(
            ScalarFnArray::try_new_with_len(child.scalar_fn().clone(), new_children, parent.len())?
                .into_array(),
        ))
    }
}

#[cfg(test)]
mod tests {
    use std::sync::LazyLock;

    use rstest::rstest;
    use vortex_buffer::buffer;
    use vortex_error::VortexExpect;
    use vortex_error::VortexResult;
    use vortex_error::vortex_err;
    use vortex_mask::Mask;
    use vortex_session::VortexSession;

    use super::ScalarFilterPushdownRule;
    use crate::VortexSessionExecute;
    use crate::array::IntoArray;
    use crate::arrays::BoolArray;
    use crate::arrays::ChunkedArray;
    use crate::arrays::Constant;
    use crate::arrays::DictArray;
    use crate::arrays::Filter;
    use crate::arrays::FilterArray;
    use crate::arrays::PrimitiveArray;
    use crate::arrays::ScalarFn;
    use crate::arrays::ScalarFnArray;
    use crate::arrays::Slice;
    use crate::arrays::StructArray;
    use crate::arrays::scalar_fn::ScalarFnArrayExt;
    use crate::arrays::scalar_fn::rules::ConstantArray;
    use crate::assert_arrays_eq;
    use crate::builtins::ArrayBuiltins;
    use crate::dtype::DType;
    use crate::dtype::FieldNames;
    use crate::dtype::Nullability;
    use crate::dtype::PType;
    use crate::optimizer::ArrayOptimizer;
    use crate::optimizer::rules::ArrayParentReduceRule;
    use crate::scalar::NumericOperator;
    use crate::scalar_fn::TypedScalarFnInstance;
    use crate::scalar_fn::builtin::get_item::GetItem;
    use crate::scalar_fn::builtin::numeric::Numeric;
    use crate::validity::Validity;

    static SESSION: LazyLock<VortexSession> = LazyLock::new(VortexSession::empty);

    #[rstest]
    #[case(0, [14, 14, 14, 14, 14])]
    #[case(1, [7, 27, 47, 67, 87])]
    #[case(2, [0, 40, 80, 120, 160])]
    fn test_filter_pushdown(
        #[case] nchildren: usize,
        #[case] expected: [i32; 5],
    ) -> VortexResult<()> {
        let children = (0..2)
            .map(|index| {
                if index < nchildren {
                    PrimitiveArray::from_iter(0i32..100).into_array()
                } else {
                    ConstantArray::new(7i32, 100).into_array()
                }
            })
            .collect::<Vec<_>>();
        let array = ScalarFnArray::try_new(
            TypedScalarFnInstance::new(Numeric, NumericOperator::Add).erased(),
            children,
        )?;
        let mask = Mask::from_iter((0..100).map(|index| index % 20 == 0));
        let values = mask
            .values()
            .ok_or_else(|| vortex_err!("expected mask values"))?;
        assert!(values.cached_indices().is_none());
        let parent = FilterArray::try_new(array.clone().into_array(), mask.clone())?;

        let result = ScalarFilterPushdownRule
            .reduce_parent(array.as_view(), parent.as_view(), 0)?
            .ok_or_else(|| vortex_err!("expected filter pushdown"))?;

        assert_eq!(values.cached_indices().is_some(), nchildren > 1);
        let scalar_fn = result.as_::<ScalarFn>();
        assert_eq!(scalar_fn.len(), 5);
        for (index, child) in scalar_fn.iter_children().enumerate() {
            assert_eq!(child.len(), 5);
            if index < nchildren {
                assert!(child.is::<Filter>());
            } else {
                assert!(child.is::<Constant>());
            }
        }
        let expected = PrimitiveArray::from_iter(expected);
        assert_arrays_eq!(result, expected, &mut SESSION.create_execution_ctx());
        Ok(())
    }

    #[test]
    fn test_empty_constants() {
        let array = ChunkedArray::try_new(
            vec![
                ConstantArray::new(Some(1u64), 0).into_array(),
                PrimitiveArray::from_iter(vec![2u64])
                    .into_array()
                    .cast(DType::Primitive(PType::U64, Nullability::Nullable))
                    .vortex_expect("casted"),
            ],
            DType::Primitive(PType::U64, Nullability::Nullable),
        )
        .vortex_expect("construction")
        .into_array();

        let result = array.is_not_null().vortex_expect("is_not_null");
        assert_arrays_eq!(
            result,
            BoolArray::from_iter([true]),
            &mut SESSION.create_execution_ctx()
        );
    }

    #[test]
    fn test_reduce_is_not_null() -> VortexResult<()> {
        let ctx = &mut SESSION.create_execution_ctx();
        let validity = BoolArray::from_iter([true, false, true]).into_array();

        assert_arrays_eq!(validity.is_not_null()?, ConstantArray::new(true, 3), ctx);

        let buffer = buffer![1, 2, 3];
        let nullable = PrimitiveArray::new(buffer, Validity::Array(validity.clone())).into_array();

        assert_arrays_eq!(nullable.is_not_null()?, validity, ctx);

        Ok(())
    }

    #[test]
    fn selection_pushes_through_get_item_into_scalar_fn() -> VortexResult<()> {
        let mut ctx = SESSION.create_execution_ctx();
        let struct_dtype = DType::struct_(
            [("a", DType::Primitive(PType::I32, Nullability::NonNullable))],
            Nullability::NonNullable,
        );
        // Row 3 is null, so casting the whole struct to non-nullable fails unless Slice/Filter
        // pushes through GetItem into Cast.
        let input = StructArray::try_new(
            FieldNames::from(["a"]),
            vec![PrimitiveArray::from_iter([10i32, 20, 30, 40]).into_array()],
            4,
            Validity::from_iter([true, true, true, false]),
        )?
        .into_array();
        let casted = input.cast(struct_dtype)?;

        let sliced = casted.get_item("a")?.slice(0..2)?.optimize_ctx(&*SESSION)?;
        assert!(sliced.is::<ScalarFn>());
        assert!(sliced.as_::<ScalarFn>().scalar_fn().is::<GetItem>());
        assert_arrays_eq!(sliced, PrimitiveArray::from_iter([10i32, 20]), &mut ctx);

        let mask = Mask::from_iter([true, false, true, false]);
        let filtered = casted
            .get_item("a")?
            .filter(mask)?
            .optimize_ctx(&*SESSION)?;
        assert!(filtered.is::<ScalarFn>());
        assert!(filtered.as_::<ScalarFn>().scalar_fn().is::<GetItem>());
        assert_arrays_eq!(filtered, PrimitiveArray::from_iter([10i32, 30]), &mut ctx);
        Ok(())
    }

    #[test]
    fn selection_over_get_item_of_nullable_fallible_dict_terminates() -> VortexResult<()> {
        let mut ctx = SESSION.create_execution_ctx();
        // Values have more rows than codes so GetItem does not push into Dict, and values are a
        // fallible ScalarFn (cast over a mixed-validity struct from nullable to non-nullable) while
        // codes are nullable so Dict's SliceReduce/FilterReduce defers to execution.
        let values = StructArray::try_new(
            FieldNames::from(["a"]),
            vec![PrimitiveArray::from_iter([1i32, 2, 3, 4]).into_array()],
            4,
            Validity::from_iter([true, true, true, false]),
        )?
        .into_array()
        .cast(DType::struct_(
            [("a", DType::Primitive(PType::I32, Nullability::NonNullable))],
            Nullability::NonNullable,
        ))?;
        let codes = PrimitiveArray::from_option_iter([Some(0u32), None, Some(2)]).into_array();
        let dict = DictArray::try_new(codes, values)?.into_array();

        let sliced = dict.get_item("a")?.slice(0..2)?.optimize_ctx(&*SESSION)?;
        assert!(sliced.is::<Slice>());
        assert_arrays_eq!(
            sliced,
            PrimitiveArray::from_option_iter([Some(1i32), None]),
            &mut ctx
        );

        let filtered = dict
            .get_item("a")?
            .filter(Mask::from_iter([true, false, true]))?
            .optimize_ctx(&*SESSION)?;
        assert!(filtered.is::<Filter>());
        assert_arrays_eq!(
            filtered,
            PrimitiveArray::from_option_iter([Some(1i32), Some(3)]),
            &mut ctx
        );
        Ok(())
    }

    #[test]
    fn selection_pushes_through_get_item_into_infallible_dict() -> VortexResult<()> {
        let mut ctx = SESSION.create_execution_ctx();
        let values = StructArray::try_new(
            FieldNames::from(["a"]),
            vec![PrimitiveArray::from_iter([10i32, 20, 30, 40]).into_array()],
            4,
            Validity::NonNullable,
        )?
        .into_array();
        let codes = PrimitiveArray::from_iter([0u32, 2, 3]).into_array();
        let dict = DictArray::try_new(codes, values)?.into_array();

        let sliced = dict.get_item("a")?.slice(1..3)?.optimize_ctx(&*SESSION)?;
        assert!(!sliced.is::<Slice>());
        assert_arrays_eq!(sliced, PrimitiveArray::from_iter([30i32, 40]), &mut ctx);
        Ok(())
    }
}
