// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

use vortex_error::VortexResult;

use crate::ArrayRef;
use crate::ExecutionCtx;
use crate::array::ArrayDataRef;
use crate::array::ArrayView;
use crate::array::VTable;
use crate::arrays::ScalarFn;
use crate::arrays::scalar_fn::ExactScalarFn;
use crate::arrays::scalar_fn::ScalarFnArrayView;
use crate::dtype::DType;
use crate::kernel::ExecuteParentKernel;
use crate::kernel::SupportsFn;
use crate::matcher::Matcher;
use crate::optimizer::rules::ArrayParentReduceRule;
use crate::scalar_fn::ScalarFnVTableExt;
use crate::scalar_fn::builtin::cast::Cast;

/// Reduce rule for cast: restructure the array without reading buffers.
///
/// Encodings implement this to push cast operations through their structure.
/// For example, RunEnd pushes cast down to its values array, ZigZag transforms
/// the target dtype to unsigned and pushes to its encoded array.
///
/// Returns `Ok(None)` if the rule doesn't apply to this array/dtype combination.
///
/// # Nullability
///
/// A cast to a non-nullable dtype **must** fail when the array has a null row. A rule cannot
/// execute, so it handles this in one of two ways:
///
/// - It builds a new [`Validity`], as [`Primitive`] does. It **must** return `Ok(None)` when
///   [`Validity::trivially_cast_nullability`] does, and the encoding implements [`CastKernel`] for
///   that case.
/// - It pushes the cast into the children that hold its validity, as FoR does, and the casts of
///   those children check the nulls. Every null in those children **must** reach a row of the
///   array. The values of [`Dict`] break this with nulls that no code references.
///
/// [`test_cast_conformance`] checks both forms with a partially valid array.
///
/// [`Primitive`]: crate::arrays::Primitive
/// [`Dict`]: crate::arrays::Dict
/// [`Validity`]: crate::validity::Validity
/// [`Validity::trivially_cast_nullability`]: crate::validity::Validity::trivially_cast_nullability
/// [`test_cast_conformance`]: crate::compute::conformance::cast::test_cast_conformance
pub trait CastReduce: VTable {
    fn cast(array: ArrayView<'_, Self>, dtype: &DType) -> VortexResult<Option<ArrayRef>>;
}

/// Execute kernel for cast: perform the actual value conversion, potentially reading buffers.
///
/// Canonical array types implement this to do the real type conversion work.
/// For example, PrimitiveArray converts numeric values between types.
///
/// Returns `Ok(None)` if this kernel cannot handle the given dtype conversion.
pub trait CastKernel: VTable {
    fn cast(
        array: ArrayView<'_, Self>,
        dtype: &DType,
        ctx: &mut ExecutionCtx,
    ) -> VortexResult<Option<ArrayRef>>;

    /// Returns whether [`cast`](Self::cast) converts arrays of `source` to `target`.
    /// Implementations must check that `source` matches this encoding's dtype.
    ///
    /// [`CastExecuteAdaptor`] answers [`ExecuteParentKernel::supports`] with it, so registering
    /// the adaptor registers the cast's support. [`Cast`] declares identity and
    /// outer-nullability-only casts for every dtype itself, so kernels only need to declare
    /// conversions that change the type beyond outer nullability. `supports` answers for nested
    /// casts, such as a list's elements.
    fn supports(_supports: SupportsFn<'_>, _source: &DType, _target: &DType) -> bool {
        false
    }
}

/// Adapts a [`CastReduce`] impl into an [`ArrayParentReduceRule`] for `ScalarFnArray(Cast, ...)`.
#[derive(Default, Debug)]
pub struct CastReduceAdaptor<V>(pub V);

impl<V> ArrayParentReduceRule<V> for CastReduceAdaptor<V>
where
    V: CastReduce,
{
    type Parent = ExactScalarFn<Cast>;

    fn reduce_parent(
        &self,
        array: ArrayView<'_, V>,
        parent: ScalarFnArrayView<'_, Cast>,
        _child_idx: usize,
    ) -> VortexResult<Option<ArrayRef>> {
        let dtype = parent.options;
        if array.dtype() == dtype {
            return Ok(Some(array.array().clone()));
        }
        <V as CastReduce>::cast(array, dtype)
    }
}

/// Adapts a [`CastKernel`] impl into an [`ExecuteParentKernel`] for `ScalarFnArray(Cast, ...)`.
#[derive(Default, Debug)]
pub struct CastExecuteAdaptor<V>(pub V);

impl<V> ExecuteParentKernel<V> for CastExecuteAdaptor<V>
where
    V: CastKernel,
{
    type Parent = ExactScalarFn<Cast>;

    fn execute_parent(
        &self,
        array: ArrayView<'_, V>,
        parent: <Self::Parent as Matcher>::Match<'_>,
        _child_idx: usize,
        ctx: &mut ExecutionCtx,
    ) -> VortexResult<Option<ArrayRef>> {
        let dtype = parent.options;
        if array.dtype() == dtype {
            return Ok(Some(array.array().clone()));
        }
        <V as CastKernel>::cast(array, dtype, ctx)
    }

    fn supports(
        &self,
        supports: SupportsFn<'_>,
        parent: &ArrayDataRef,
        children: &[DType],
    ) -> bool {
        match (cast_target(parent), children) {
            (Some(target), [source]) => <V as CastKernel>::supports(supports, source, target),
            _ => false,
        }
    }
}

/// The target dtype of a cast parent: the options of the `Cast` bound to the `ScalarFn` encoding.
pub(crate) fn cast_target(parent: &ArrayDataRef) -> Option<&DType> {
    parent.as_opt::<ScalarFn>()?.scalar_fn().as_opt::<Cast>()
}

/// Returns whether a cast from `source` to `target` is supported. Implementations of
/// [`CastKernel::supports`] call this for the dtypes nested in theirs.
pub(crate) fn cast_supported(supports: SupportsFn<'_>, source: &DType, target: &DType) -> bool {
    supports(
        &ArrayDataRef::from(&Cast.bind(target.clone())),
        std::slice::from_ref(source),
    )
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;
    use std::sync::LazyLock;

    use rstest::rstest;
    use vortex_session::VortexSession;

    use crate::dtype::DType;
    use crate::dtype::DecimalDType;
    use crate::dtype::Nullability;
    use crate::dtype::Nullability::NonNullable;
    use crate::dtype::Nullability::Nullable;
    use crate::dtype::PType;
    use crate::dtype::StructFields;
    use crate::dtype::UnionVariants;
    use crate::extension::tests::extension_dtype_with_id;
    use crate::optimizer::kernels::ArrayKernelsExt;
    use crate::optimizer::kernels::KernelSession;
    use crate::scalar_fn::ScalarFnVTableExt;
    use crate::scalar_fn::builtin::cast::Cast;

    static SESSION: LazyLock<VortexSession> =
        LazyLock::new(|| VortexSession::empty().with::<KernelSession>());

    fn int(ptype: PType) -> DType {
        DType::Primitive(ptype, NonNullable)
    }

    fn decimal() -> DType {
        DType::Decimal(DecimalDType::new(10, 2), NonNullable)
    }

    fn list(element: DType) -> DType {
        DType::List(Arc::new(element), NonNullable)
    }

    fn fixed_size_list(element: DType, size: u32) -> DType {
        DType::FixedSizeList(Arc::new(element), size, NonNullable)
    }

    fn struct_(fields: impl IntoIterator<Item = (&'static str, DType)>) -> DType {
        DType::Struct(fields.into_iter().collect::<StructFields>(), NonNullable)
    }

    fn extension(id: &str, nullability: Nullability) -> DType {
        DType::Extension(
            extension_dtype_with_id(id, vec![], DType::Primitive(PType::I64, nullability))
                .expect("build generic extension dtype"),
        )
    }

    fn union_(
        variants: impl IntoIterator<Item = (&'static str, DType, u8)>,
        nullability: Nullability,
    ) -> DType {
        let (names, dtypes, type_ids): (Vec<_>, Vec<_>, Vec<_>) = itertools::multiunzip(variants);
        DType::Union(
            UnionVariants::try_new(names.into(), dtypes, type_ids).expect("build union variants"),
            nullability,
        )
    }

    /// The casts the canonical cast kernels declare, matching what their `cast` executes.
    #[rstest]
    #[case::widen_int(int(PType::I32), int(PType::I64), true)]
    #[case::change_sign(int(PType::I32), int(PType::U32), true)]
    #[case::int_to_decimal(int(PType::I32), decimal(), true)]
    #[case::float_to_decimal(int(PType::F64), decimal(), false)]
    #[case::decimal_to_f64(decimal(), int(PType::F64), true)]
    #[case::decimal_to_f32(decimal(), int(PType::F32), false)]
    #[case::int_to_utf8(int(PType::I32), DType::Utf8(NonNullable), false)]
    #[case::utf8_to_binary(DType::Utf8(NonNullable), DType::Binary(NonNullable), false)]
    #[case::variant_widen(DType::Variant(NonNullable), DType::Variant(Nullable), true)]
    #[case::variant_narrow(DType::Variant(Nullable), DType::Variant(NonNullable), true)]
    #[case::variant_to_primitive(DType::Variant(NonNullable), int(PType::I32), false)]
    #[case::utf8_nullability(DType::Utf8(NonNullable), DType::Utf8(Nullable), true)]
    #[case::fixed_size_binary_nullability(
        DType::FixedSizeBinary(16, NonNullable),
        DType::FixedSizeBinary(16, Nullable),
        true
    )]
    #[case::fixed_size_binary_width(
        DType::FixedSizeBinary(16, NonNullable),
        DType::FixedSizeBinary(8, NonNullable),
        false
    )]
    #[case::bool_to_int(DType::Bool(NonNullable), int(PType::U8), true)]
    #[case::null_to_nullable(DType::Null, DType::Primitive(PType::I32, Nullable), true)]
    #[case::null_to_non_nullable(DType::Null, int(PType::I32), false)]
    #[case::list_elements(list(int(PType::I32)), list(int(PType::I64)), true)]
    #[case::list_elements_unsupported(list(int(PType::I32)), list(DType::Utf8(NonNullable)), false)]
    #[case::fixed_size_list_size(
        fixed_size_list(int(PType::I32), 2),
        fixed_size_list(int(PType::I64), 3),
        false
    )]
    #[case::struct_added_nullable_field(
        struct_([("a", int(PType::I32))]),
        struct_([("a", int(PType::I64)), ("b", DType::Utf8(Nullable))]),
        true
    )]
    #[case::struct_added_non_nullable_field(
        struct_([("a", int(PType::I32))]),
        struct_([("a", int(PType::I64)), ("b", DType::Utf8(NonNullable))]),
        false
    )]
    #[case::extension_type_change(
        extension("test.source", NonNullable),
        extension("test.target", NonNullable),
        false
    )]
    #[case::extension_nullability(
        extension("test.generic", NonNullable),
        extension("test.generic", Nullable),
        true
    )]
    #[case::union_widen_nullability(
        union_([("a", int(PType::I32), 5), ("b", DType::Bool(NonNullable), 9)], NonNullable),
        union_([("a", int(PType::I32), 5), ("b", DType::Bool(NonNullable), 9)], Nullable),
        true
    )]
    #[case::union_narrow_nullability(
        union_([("a", int(PType::I32), 5), ("b", DType::Bool(NonNullable), 9)], Nullable),
        union_([("a", int(PType::I32), 5), ("b", DType::Bool(NonNullable), 9)], NonNullable),
        true
    )]
    #[case::union_variant_dtype_change(
        union_([("a", int(PType::I32), 5)], NonNullable),
        union_([("a", int(PType::I64), 5)], Nullable),
        false
    )]
    #[case::union_inner_nullability_change(
        union_([("a", int(PType::I32), 5)], NonNullable),
        union_([("a", DType::Primitive(PType::I32, Nullable), 5)], Nullable),
        false
    )]
    #[case::union_to_primitive(
        union_([("a", int(PType::I32), 5)], NonNullable),
        int(PType::I32),
        false
    )]
    fn cast_supports(#[case] source: DType, #[case] target: DType, #[case] supported: bool) {
        assert_eq!(
            SESSION.kernels().supports(&Cast.bind(target), &[source]),
            supported
        );
    }
}
