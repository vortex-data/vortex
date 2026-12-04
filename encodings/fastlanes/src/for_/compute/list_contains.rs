// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! `ListContainsElementReduce` rule for [`FoR`].
//!
//! Shifts constant set members down by the global FoR reference, drops members strictly below the
//! reference (no valid FoR value can match them), preserves a null member if present for SQL null
//! semantics, and rewrites `ListContains` onto the encoded child array.

use std::sync::Arc;

use num_traits::WrappingSub;
use vortex_array::ArrayRef;
use vortex_array::ArrayView;
use vortex_array::IntoArray;
use vortex_array::arrays::Constant;
use vortex_array::dtype::DType;
use vortex_array::dtype::IntegerPType;
use vortex_array::dtype::Nullability;
use vortex_array::match_each_integer_ptype;
use vortex_array::scalar::PValue;
use vortex_array::scalar::Scalar;
use vortex_error::VortexError;
use vortex_error::VortexExpect;
use vortex_error::VortexResult;
use vortex_functions::list_contains::ListContainsElementReduce;
use vortex_functions::list_contains::MembershipOptions;
use vortex_functions::list_contains::PreparedSet;
use vortex_functions::list_contains::PreparedSetData;

use crate::FoR;
use crate::FoRReferences;
use crate::for_::array::FoRArrayExt;
use crate::for_::array::FoRArraySlotsExt;

/// Bail out on large `IN` sets so chunked scans reuse the shared `PreparedSet` haystack instead
/// of shifting and rebuilding a new `PreparedSet` per FoR chunk.
const MAX_SET_LEN: usize = 64;

impl ListContainsElementReduce for FoR {
    fn list_contains(
        list: &ArrayRef,
        element: ArrayView<'_, Self>,
        options: &MembershipOptions,
    ) -> VortexResult<Option<ArrayRef>> {
        let FoRReferences::Global(reference) = element.references() else {
            return Ok(None);
        };

        let Some(list_scalar) = PreparedSet::set_of(list)
            .map(PreparedSetData::list)
            .or_else(|| {
                list.as_opt::<Constant>()
                    .map(|constant| constant.data().scalar())
            })
        else {
            return Ok(None);
        };

        let DType::List(member_dtype, list_nullability) = list_scalar.dtype() else {
            return Ok(None);
        };
        if !member_dtype.eq_ignore_nullability(element.dtype()) {
            return Ok(None);
        }
        let list_value = list_scalar.as_list();
        if list_value.len() > MAX_SET_LEN {
            return Ok(None);
        }
        let Some(list_elements) = list_value.elements() else {
            return Ok(None);
        };

        match_each_integer_ptype!(element.dtype().as_ptype(), |T| {
            reduce_for_list_contains::<T>(
                element,
                reference,
                member_dtype,
                *list_nullability,
                &list_elements,
                options,
            )
        })
    }
}

fn reduce_for_list_contains<T>(
    element: ArrayView<'_, FoR>,
    reference: &Scalar,
    member_dtype: &Arc<DType>,
    list_nullability: Nullability,
    list_elements: &[Scalar],
    options: &MembershipOptions,
) -> VortexResult<Option<ArrayRef>>
where
    T: IntegerPType + WrappingSub + TryFrom<PValue, Error = VortexError>,
    PValue: From<T>,
{
    let reference_val = reference
        .as_primitive()
        .typed_value::<T>()
        .vortex_expect("FoR reference is non-null and matches the array ptype");

    let member_nullability = member_dtype.nullability();
    let mut shifted = Vec::with_capacity(list_elements.len());
    let mut has_null = false;

    for scalar in list_elements {
        let Some(value) = scalar
            .as_primitive_opt()
            .and_then(|prim| prim.typed_value::<T>())
        else {
            if scalar.is_null() {
                has_null = true;
                continue;
            }
            return Ok(None);
        };

        // No valid FoR value is below the reference.
        if value < reference_val {
            continue;
        }
        shifted.push(Scalar::primitive(
            value.wrapping_sub(&reference_val),
            member_nullability,
        ));
    }

    // No valid row can match any element.
    if shifted.is_empty() {
        let list_dtype = DType::List(Arc::clone(member_dtype), list_nullability);
        return options
            .all_false_result(
                element.len(),
                element.validity()?,
                &list_dtype,
                element.dtype(),
                list_elements.is_empty(),
                has_null,
            )
            .map(Some);
    }

    if has_null {
        shifted.push(Scalar::null(member_dtype.as_ref().clone()));
    }

    let shifted_list = Scalar::list(Arc::clone(member_dtype), shifted, list_nullability);
    let prepared_list = PreparedSet::try_new_array(shifted_list, element.len())?;
    Ok(Some(
        options
            .try_new_array(prepared_list, element.encoded().clone())?
            .into_array(),
    ))
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;
    use std::sync::LazyLock;

    use hegel::TestCase;
    use hegel::generators as gs;
    use num_traits::Bounded;
    use num_traits::One;
    use num_traits::WrappingAdd;
    use num_traits::WrappingSub;
    use rstest::rstest;
    use vortex_array::ArrayRef;
    use vortex_array::IntoArray;
    use vortex_array::VortexSessionExecute;
    use vortex_array::arrays::Constant;
    use vortex_array::arrays::PrimitiveArray;
    use vortex_array::arrays::ScalarFn;
    use vortex_array::arrays::generate::validities;
    use vortex_array::arrays::scalar_fn::ScalarFnArrayExt;
    use vortex_array::assert_arrays_eq;
    use vortex_array::dtype::DType;
    use vortex_array::dtype::NativePType;
    use vortex_array::dtype::Nullability;
    use vortex_array::dtype::PType;
    use vortex_array::match_each_integer_ptype;
    use vortex_array::optimizer::ArrayOptimizer;
    use vortex_array::scalar::PValue;
    use vortex_array::scalar::Scalar;
    use vortex_array::scalar_fn::builtin::operators::CompareMode;
    use vortex_array::validity::Validity;
    use vortex_buffer::Buffer;
    use vortex_error::VortexExpect;
    use vortex_error::VortexResult;
    use vortex_expr::ArrayExprExt;
    use vortex_expr::lit;
    use vortex_expr::root;
    use vortex_functions::expr::in_list_with_mode;
    use vortex_functions::expr::list_contains_with_mode;
    use vortex_functions::list_contains::MembershipOptions;
    use vortex_session::VortexSession;

    use crate::FoR;
    use crate::FoRData;
    use crate::bitpack_compress::bitpack_encode;
    use crate::for_::array::FoRArraySlotsExt;

    static SESSION: LazyLock<VortexSession> = LazyLock::new(|| {
        let session = VortexSession::empty();
        vortex_array::initialize(&session);
        vortex_functions::initialize(&session);
        crate::initialize(&session);
        session
    });

    fn eval_list_contains(
        array: &ArrayRef,
        list: Scalar,
        options: MembershipOptions,
    ) -> VortexResult<ArrayRef> {
        let expr = if options.sql_null_semantics {
            in_list_with_mode(root(), lit(list), options.compare_mode)
        } else {
            list_contains_with_mode(lit(list), root(), options.compare_mode)
        }
        .bind(array.dtype())?
        .optimize_recursive()?;
        array.clone().apply_bound(&expr)?.optimize_ctx(&SESSION)
    }

    #[rstest]
    #[case::mixed(vec![Some(900), Some(1000), Some(1005), Some(1012)])]
    #[case::all_below_ref(vec![Some(100), Some(500), Some(999)])]
    #[case::with_null_and_match(vec![Some(900), None, Some(1005)])]
    #[case::all_below_ref_with_null(vec![Some(100), None, Some(999)])]
    #[case::empty(vec![])]
    fn test_for_bitpacked_i32(#[case] members: Vec<Option<i32>>) -> VortexResult<()> {
        let mut ctx = SESSION.create_execution_ctx();
        let prim = PrimitiveArray::from_iter((0..1200i32).map(|i| 1000 + (i % 32)));
        let for_arr = FoRData::encode(prim.clone(), &mut ctx)?;
        let packed_child = bitpack_encode(
            &for_arr
                .encoded()
                .clone()
                .execute::<PrimitiveArray>(&mut ctx)?,
            5,
            None,
            &mut ctx,
        )?;
        let for_bp = FoR::try_new(
            packed_child.into_array(),
            Scalar::primitive(1000i32, Nullability::NonNullable),
        )?
        .into_array();
        let expected_arr = prim.into_array();

        let elem_dtype = Arc::new(DType::Primitive(PType::I32, Nullability::Nullable));
        let scalars = members
            .into_iter()
            .map(|opt| match opt {
                Some(v) => Scalar::primitive(v, Nullability::Nullable),
                None => Scalar::null(elem_dtype.as_ref().clone()),
            })
            .collect();
        let list = Scalar::list(elem_dtype, scalars, Nullability::NonNullable);

        for sql_null_semantics in [false, true] {
            let opts = MembershipOptions {
                sql_null_semantics,
                compare_mode: CompareMode::TOTAL_ORDER,
            };
            let actual = eval_list_contains(&for_bp, list.clone(), opts)?;
            let expected = eval_list_contains(&expected_arr, list.clone(), opts)?;
            // FoR reduce rule should have eliminated the FoR wrapper.
            assert!(
                !actual.is::<FoR>()
                    && !actual
                        .as_opt::<ScalarFn>()
                        .is_some_and(|sfn| sfn.children().iter().any(|c| c.is::<FoR>())),
                "FoR should be reduced away"
            );
            let mut ctx = SESSION.create_execution_ctx();
            assert_arrays_eq!(actual, expected, &mut ctx);
        }
        Ok(())
    }

    #[test]
    fn test_for_all_below_ref_reduces_to_constant() -> VortexResult<()> {
        let mut ctx = SESSION.create_execution_ctx();
        let prim = PrimitiveArray::from_iter((0..500u32).map(|i| 10_000 + (i % 16)));
        let for_arr = FoRData::encode(prim, &mut ctx)?.into_array();
        let elem_dtype = Arc::new(DType::Primitive(PType::U32, Nullability::NonNullable));
        let list = Scalar::list(
            elem_dtype,
            vec![
                Scalar::primitive(1u32, Nullability::NonNullable),
                Scalar::primitive(9_999u32, Nullability::NonNullable),
            ],
            Nullability::NonNullable,
        );
        let reduced = eval_list_contains(
            &for_arr,
            list,
            MembershipOptions {
                sql_null_semantics: true,
                compare_mode: CompareMode::TOTAL_ORDER,
            },
        )?;
        assert!(reduced.is::<Constant>());
        assert_eq!(
            reduced.as_constant(),
            Some(&Scalar::bool(false, Nullability::NonNullable))
        );
        Ok(())
    }

    fn draw_for_prim_and_members<T>(
        tc: &TestCase,
        len: usize,
        validity: Validity,
        set_len: usize,
        list_has_null: bool,
        elem_nullability: Nullability,
    ) -> (PrimitiveArray, Vec<Scalar>)
    where
        T: NativePType
            + Into<PValue>
            + gs::Integer
            + Bounded
            + One
            + WrappingAdd
            + WrappingSub
            + Copy,
    {
        let vals = tc.draw(gs::vecs(gs::integers::<T>()).min_size(len).max_size(len));
        let one = T::one();
        let extremes = [T::min_value(), T::max_value()];
        let mut members: Vec<Scalar> = (0..set_len)
            .map(|_| {
                let v = if !vals.is_empty() && tc.draw(gs::booleans()) {
                    let base = vals[tc.draw(gs::integers::<usize>().max_value(len - 1))];
                    match tc.draw(gs::integers::<u8>().max_value(3)) {
                        0 => base,
                        1 => base.wrapping_sub(&one),
                        2 => base.wrapping_add(&one),
                        _ => tc.draw(gs::sampled_from(&extremes)),
                    }
                } else {
                    tc.draw(gs::integers::<T>())
                };
                Scalar::primitive(v, elem_nullability)
            })
            .collect();
        let prim = PrimitiveArray::new(Buffer::from(vals), validity);
        if list_has_null {
            members.push(Scalar::null(DType::Primitive(
                T::PTYPE,
                Nullability::Nullable,
            )));
        }
        (prim, members)
    }

    #[vortex_hegel::test(test_cases = 30, print_blob = true)]
    fn test_for_list_contains_differential(tc: TestCase) {
        let mut ctx = SESSION.create_execution_ctx();
        let ptype = crate::prop_tests::draw_int_ptype(&tc);
        let len = tc.draw(gs::integers::<usize>().max_value(64));
        let validity = tc.draw(validities(Nullability::from(tc.draw(gs::booleans())), len));
        let list_has_null = tc.draw(gs::booleans());
        let elem_nullability = Nullability::from(list_has_null);
        let set_len = tc.draw(gs::integers::<usize>().max_value(6));

        let (prim, members) = match_each_integer_ptype!(ptype, |T| {
            draw_for_prim_and_members::<T>(
                &tc,
                len,
                validity,
                set_len,
                list_has_null,
                elem_nullability,
            )
        });

        let has_valid = prim
            .validity()
            .vortex_expect("prim validity")
            .execute_mask(len, &mut ctx)
            .vortex_expect("validity mask")
            .true_count()
            > 0;
        let for_arr = if has_valid {
            FoRData::encode(prim.clone(), &mut ctx)
                .vortex_expect("FoR::encode")
                .into_array()
        } else {
            let zero = Scalar::default_value(&DType::Primitive(ptype, Nullability::NonNullable))
                .cast(prim.dtype())
                .vortex_expect("zero ref");
            FoR::try_new(prim.clone().into_array(), zero)
                .vortex_expect("FoR::try_new")
                .into_array()
        };
        let list = Scalar::list(
            Arc::new(DType::Primitive(ptype, elem_nullability)),
            members,
            Nullability::NonNullable,
        );
        let opts = MembershipOptions {
            sql_null_semantics: tc.draw(gs::booleans()),
            compare_mode: CompareMode::TOTAL_ORDER,
        };

        let actual = eval_list_contains(&for_arr, list.clone(), opts)
            .vortex_expect("eval FoR list_contains");
        let expected = eval_list_contains(&prim.into_array(), list, opts)
            .vortex_expect("eval prim list_contains");
        assert_eq!(actual.dtype(), expected.dtype());
        assert_arrays_eq!(actual, expected, &mut ctx);
    }

    #[test]
    fn test_for_large_set_falls_back() -> VortexResult<()> {
        let mut ctx = SESSION.create_execution_ctx();
        let prim = PrimitiveArray::from_iter(1000i32..1128);
        let for_arr = FoRData::encode(prim, &mut ctx)?;
        let list = Scalar::list(
            Arc::new(DType::Primitive(PType::I32, Nullability::NonNullable)),
            (0..(super::MAX_SET_LEN as i32) + 1)
                .map(|v| Scalar::from(1000 + v))
                .collect(),
            Nullability::NonNullable,
        );
        let prepared = super::PreparedSet::try_new_array(list, for_arr.len())?;
        let res = <FoR as super::ListContainsElementReduce>::list_contains(
            &prepared,
            for_arr.as_view(),
            &MembershipOptions::list_contains(CompareMode::TOTAL_ORDER),
        )?;
        assert!(res.is_none());
        Ok(())
    }
}
