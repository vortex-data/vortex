// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

use vortex_array::ArrayRef;
use vortex_array::ArrayView;
use vortex_array::ExecutionCtx;
use vortex_array::IntoArray;
use vortex_array::arrays::BoolArray;
use vortex_array::arrays::Constant;
use vortex_array::arrays::ConstantArray;
use vortex_array::arrays::Patched;
use vortex_array::arrays::ScalarFnArray;
use vortex_array::arrays::patched::BoolPatchStrategy;
use vortex_array::arrays::patched::FloatPatchStrategy;
use vortex_array::arrays::patched::IntegerPatchStrategy;
use vortex_array::arrays::patched::PatchStrategy;
use vortex_array::arrays::patched::PatchedArrayExt;
use vortex_array::arrays::patched::PatchedArraySlotsExt;
use vortex_array::builtins::ArrayBuiltins;
use vortex_array::dtype::DType;
use vortex_array::scalar_fn::ScalarFnVTableExt;
use vortex_error::VortexResult;

use crate::list_contains::ListContains;
use crate::list_contains::ListContainsElementKernel;
use crate::list_contains::ListContainsOptions;
use crate::list_contains::PreparedSet;

/// Evaluates `list_contains` of a constant or prepared set on the base of patched needles and on
/// their patch values, then replaces the results of the patched rows.
///
/// Each row of the result depends only on the set and on that row's needle, and a `Replace`
/// patch replaces the needle's value and validity, so the result of a patched row is the result of
/// its patch value. The base kernel of the inner array, such as the fused one of `BitPacked`,
/// answers the unpatched rows.
impl ListContainsElementKernel for Patched {
    fn list_contains(
        list: &ArrayRef,
        needles: ArrayView<'_, Patched>,
        options: &ListContainsOptions,
        ctx: &mut ExecutionCtx,
    ) -> VortexResult<Option<ArrayRef>> {
        if !matches!(
            needles.strategy(),
            PatchStrategy::Bool(BoolPatchStrategy::Replace)
                | PatchStrategy::Integer(IntegerPatchStrategy::Replace)
                | PatchStrategy::Float(FloatPatchStrategy::Replace)
        ) {
            return Ok(None);
        }

        // The patch values need the same set at their own length, which only a set shared by
        // every row can give.
        let set_with_len = |len: usize| -> VortexResult<Option<ArrayRef>> {
            if let Some(set) = PreparedSet::set_of(list) {
                return Ok(Some(
                    ScalarFnArray::try_new_with_len(PreparedSet.bind(set.clone()), [], len)?
                        .into_array(),
                ));
            }
            Ok(list.as_opt::<Constant>().map(|constant| {
                ConstantArray::new(constant.data().scalar().clone(), len).into_array()
            }))
        };

        let Some(patch_set) = set_with_len(needles.patch_values().len())? else {
            return Ok(None);
        };

        let base = ListContains::try_new_opts(list.clone(), needles.inner().clone(), *options)?
            .into_array()
            .execute::<BoolArray>(ctx)?;
        let patches = needles.absolute_patches(ctx)?.map_values(|values| {
            Ok(ListContains::try_new_opts(patch_set, values, *options)?.into_array())
        })?;
        let result = base.patch(&patches, ctx)?.into_array();

        let dtype = DType::Bool(options.result_nullability(list.dtype(), needles.dtype()));
        if result.dtype() == &dtype {
            Ok(Some(result))
        } else {
            result.cast(dtype).map(Some)
        }
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;
    use std::sync::LazyLock;

    use rstest::rstest;
    use vortex_array::ArrayRef;
    use vortex_array::Canonical;
    use vortex_array::IntoArray;
    use vortex_array::VortexSessionExecute;
    use vortex_array::arrays::ConstantArray;
    use vortex_array::arrays::Patched;
    use vortex_array::arrays::PrimitiveArray;
    use vortex_array::arrays::ScalarFnArray;
    use vortex_array::arrays::slice::SliceKernel;
    use vortex_array::assert_arrays_eq;
    use vortex_array::dtype::DType;
    use vortex_array::dtype::Nullability;
    use vortex_array::dtype::PType;
    use vortex_array::patches::Patches;
    use vortex_array::scalar::Scalar;
    use vortex_array::scalar_fn::ScalarFnVTableExt;
    use vortex_array::scalar_fn::builtin::operators::CompareMode;
    use vortex_error::VortexResult;
    use vortex_error::vortex_err;
    use vortex_session::VortexSession;

    use crate::list_contains::ListContains;
    use crate::list_contains::ListContainsElementKernel;
    use crate::list_contains::ListContainsOptions;
    use crate::list_contains::PreparedSet;
    use crate::list_contains::PreparedSetData;

    static SESSION: LazyLock<VortexSession> = LazyLock::new(|| {
        let session = VortexSession::empty();
        vortex_array::initialize(&session);
        crate::initialize(&session);
        session
    });

    const LEN: usize = 2100;

    /// Needles `i % 100` over [`LEN`] rows, every seventh null when `nullable`, patched at three
    /// rows in different chunks: `1000` (never in the base), a null and `7`.
    fn patched_needles(nullable: bool) -> VortexResult<ArrayRef> {
        let mut ctx = SESSION.create_execution_ctx();
        let values = (0..LEN).map(|i| u32::try_from(i % 100).map_err(|e| vortex_err!("{e}")));
        let inner = if nullable {
            PrimitiveArray::from_option_iter(
                values
                    .enumerate()
                    .map(|(i, v)| v.map(|v| (i % 7 != 0).then_some(v)))
                    .collect::<VortexResult<Vec<_>>>()?,
            )
        } else {
            PrimitiveArray::from_iter(values.collect::<VortexResult<Vec<_>>>()?)
        }
        .into_array();
        let patch_values = if nullable {
            PrimitiveArray::from_option_iter([Some(1000u32), None, Some(7)])
        } else {
            PrimitiveArray::from_iter([1000u32, 1000, 7])
        }
        .into_array();
        let patches = Patches::new(
            LEN,
            0,
            PrimitiveArray::from_iter([5u32, 1051, 2099]).into_array(),
            patch_values,
            None,
            &mut ctx,
        )?;
        Ok(Patched::from_array_and_patches(inner, &patches, &mut ctx)?.into_array())
    }

    fn set(elements: &[Option<u32>]) -> Scalar {
        let element_dtype = Arc::new(DType::Primitive(PType::U32, Nullability::Nullable));
        Scalar::list(
            Arc::clone(&element_dtype),
            elements
                .iter()
                .map(|e| match e {
                    Some(v) => Scalar::primitive(*v, Nullability::Nullable),
                    None => Scalar::null(element_dtype.as_ref().clone()),
                })
                .collect(),
            Nullability::NonNullable,
        )
    }

    const SQL: ListContainsOptions = ListContainsOptions {
        sql_null_semantics: true,
        compare_mode: CompareMode::TOTAL_ORDER,
    };
    const DEFAULT: ListContainsOptions = ListContainsOptions {
        sql_null_semantics: false,
        compare_mode: CompareMode::TOTAL_ORDER,
    };

    #[rstest]
    // `1000` is only in patch values.
    #[case::patch_only(false, None, &[Some(1000)], DEFAULT)]
    // `5` and `51` are only in the base at patched rows 5 and 1051, which must not match.
    #[case::replaced_base_only(false, None, &[Some(5), Some(51)], DEFAULT)]
    #[case::base_and_patch(false, None, &[Some(7), Some(99)], DEFAULT)]
    #[case::sliced(false, Some((6, 2100)), &[Some(1000), Some(5)], DEFAULT)]
    #[case::sliced_mid_chunk(true, Some((1030, 2050)), &[Some(51), Some(1000)], DEFAULT)]
    #[case::nullable(true, None, &[Some(1000), Some(3)], DEFAULT)]
    #[case::nullable_sql(true, None, &[Some(1000), Some(3)], SQL)]
    #[case::null_element(true, None, &[Some(1000), None], DEFAULT)]
    #[case::null_element_sql(true, None, &[Some(1000), None], SQL)]
    #[case::empty(true, None, &[], DEFAULT)]
    #[case::empty_sql(true, None, &[], SQL)]
    fn test_patched_list_contains(
        #[case] nullable: bool,
        #[case] slice: Option<(usize, usize)>,
        #[case] elements: &[Option<u32>],
        #[case] options: ListContainsOptions,
    ) -> VortexResult<()> {
        let mut ctx = SESSION.create_execution_ctx();
        let downcast = |array: ArrayRef| {
            array
                .try_downcast::<Patched>()
                .map_err(|_| vortex_err!("expected a patched array"))
        };
        let mut patched = downcast(patched_needles(nullable)?)?;
        if let Some((start, end)) = slice {
            let sliced = <Patched as SliceKernel>::slice(patched.as_view(), start..end, &mut ctx)?
                .ok_or_else(|| vortex_err!("expected a sliced patched array"))?;
            patched = downcast(sliced)?;
        }
        let needles = patched.clone().into_array();
        let canonical = needles.clone().execute::<Canonical>(&mut ctx)?.into_array();
        let len = needles.len();
        let list = set(elements);

        let expected = ListContains::try_new_opts(
            ConstantArray::new(list.clone(), len).into_array(),
            canonical,
            options,
        )?
        .into_array()
        .execute::<ArrayRef>(&mut ctx)?;

        let constant = ConstantArray::new(list.clone(), len).into_array();
        let prepared = ScalarFnArray::try_new_with_len(
            PreparedSet.bind(PreparedSetData::try_new(list)?),
            [],
            len,
        )?
        .into_array();
        for haystack in [constant, prepared] {
            let result = <Patched as ListContainsElementKernel>::list_contains(
                &haystack,
                patched.as_view(),
                &options,
                &mut ctx,
            )?
            .ok_or_else(|| vortex_err!("expected a list_contains result"))?;
            assert_arrays_eq!(result, expected.clone(), &mut ctx);

            // The registered kernel answers through the session too.
            let dispatched = ListContains::try_new_opts(haystack, needles.clone(), options)?
                .into_array()
                .execute::<ArrayRef>(&mut ctx)?;
            assert_arrays_eq!(dispatched, expected.clone(), &mut ctx);
        }
        Ok(())
    }
}
