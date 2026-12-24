// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! The `vortex.variant_shred` scalar function.

mod policy;

use std::fmt;
use std::fmt::Display;
use std::fmt::Formatter;

pub use policy::FixedShredding;
pub use policy::Reshred;
pub use policy::VariantShredding;
pub use policy::VariantShreddingPolicy;
use prost::Message;
use vortex_array::ArrayRef;
use vortex_array::ArrayView;
use vortex_array::ExecutionCtx;
use vortex_array::IntoArray;
use vortex_array::arrays::Dict;
use vortex_array::arrays::Filter;
use vortex_array::arrays::Masked;
use vortex_array::arrays::MaskedArray;
use vortex_array::arrays::ScalarFnArray;
use vortex_array::arrays::Slice;
use vortex_array::arrays::Variant;
use vortex_array::arrays::VariantArray;
use vortex_array::arrays::masked::MaskedArrayExt;
use vortex_array::arrays::masked::MaskedArraySlotsExt;
use vortex_array::arrays::scalar_fn::ExactScalarFn;
use vortex_array::arrays::scalar_fn::ScalarFnArrayView;
use vortex_array::arrays::variant::VariantArraySlotsExt;
use vortex_array::dtype::DType;
use vortex_array::kernel::SupportsFn;
use vortex_array::optimizer::kernels::ArrayKernelsExt;
use vortex_array::optimizer::rules::ArrayParentReduceRule;
use vortex_array::proto::dtype as pb;
use vortex_array::scalar_fn::Arity;
use vortex_array::scalar_fn::ChildName;
use vortex_array::scalar_fn::ExecutionArgs;
use vortex_array::scalar_fn::ScalarFnExecutionResult;
use vortex_array::scalar_fn::ScalarFnId;
use vortex_array::scalar_fn::ScalarFnVTable;
use vortex_array::scalar_fn::ScalarFnVTableExt;
use vortex_array::session::SessionRegisterExt;
use vortex_error::VortexResult;
use vortex_error::vortex_bail;
use vortex_error::vortex_ensure;
use vortex_error::vortex_panic;
use vortex_session::VortexSession;
use vortex_session::registry::CachedId;

/// Registers [`VariantShred`] and its parent-reduce rules.
pub(crate) fn initialize(session: &VortexSession) {
    session.register_scalar_fn(VariantShred);
    let kernels = session.kernels();
    kernels.register_reduce_parent_rule(VariantShred, Variant, const { &VariantShredVariantRule });
    kernels.register_reduce_parent_rule(VariantShred, Masked, const { &VariantShredMaskedRule });
}

/// Shreds a Variant by a schema, replacing any previous shredding.
///
/// A root Variant schema requests unshredded storage. Its nullability is ignored, as the
/// result always has the input dtype.
///
/// The schema is a tree of the typed columns to shred into: a struct for an object, a list for
/// an array, and any other dtype for a typed leaf. The result holds the same values as the input.
/// Each value that fits the schema moves into the shredded child, and the core storage keeps the
/// rest. So the schema only says where the values are stored, not what they are.
///
/// The shredded child follows the shape of the schema, but its dtype is not the schema: a leaf
/// can be a Variant, which also holds the values of other types.
///
/// The encoding of the Variant storage does the work, through a kernel that it registers for this
/// function. An encoding without such a kernel cannot be shredded, and execution fails.
#[derive(Clone)]
pub struct VariantShred;

impl VariantShred {
    /// Creates a lazy shredding of the Variant `input` by `schema`.
    ///
    /// # Errors
    ///
    /// Returns an error if `input` is not a Variant.
    pub fn try_new(input: ArrayRef, schema: DType) -> VortexResult<ScalarFnArray> {
        ScalarFnArray::try_new(VariantShred.bind(VariantShredOptions::new(schema)), [input])
    }

    /// Returns the unshredded input a policy can sample and shred, resolving deferred selections.
    pub fn shreddable_input(
        variant: &VariantArray,
        ctx: &mut ExecutionCtx,
    ) -> VortexResult<Option<VariantArray>> {
        if variant.shredded().is_some() {
            return Ok(None);
        }
        let core = variant.core_storage();
        if Self::can_shred(core, ctx.session()) {
            return Ok(Some(variant.clone()));
        }
        // A take with fallible indices cannot reduce until its codes have executed.
        // Only execute selections: an unsupported storage encoding may canonicalize
        // to a Variant over itself.
        let selection = unwrap_masked(core);
        if !selection.is::<Dict>() && !selection.is::<Filter>() && !selection.is::<Slice>() {
            return Ok(None);
        }
        let resolved = core.clone().execute::<VariantArray>(ctx)?;
        Ok((resolved.shredded().is_none()
            && Self::can_shred(resolved.core_storage(), ctx.session()))
        .then_some(resolved))
    }

    /// Returns whether `core` can be shredded by a kernel registered in `session`.
    pub fn can_shred(core: &ArrayRef, session: &VortexSession) -> bool {
        let current = unwrap_masked(core);
        session
            .kernels()
            .has_execute_parent(VariantShred.id(), current.encoding_id())
    }
}

fn unwrap_masked(mut array: &ArrayRef) -> &ArrayRef {
    while let Some(masked) = array.as_opt::<Masked>() {
        array = masked.child();
    }
    array
}

#[derive(Debug)]
struct VariantShredVariantRule;

impl ArrayParentReduceRule<Variant> for VariantShredVariantRule {
    type Parent = ExactScalarFn<VariantShred>;

    fn reduce_parent(
        &self,
        array: ArrayView<'_, Variant>,
        parent: ScalarFnArrayView<'_, VariantShred>,
        child_idx: usize,
    ) -> VortexResult<Option<ArrayRef>> {
        if child_idx != 0 || array.shredded().is_some() {
            return Ok(None);
        }
        Ok(Some(
            VariantShred::try_new(
                array.core_storage().clone(),
                parent.options.schema().clone(),
            )?
            .into_array(),
        ))
    }
}

#[derive(Debug)]
struct VariantShredMaskedRule;

impl ArrayParentReduceRule<Masked> for VariantShredMaskedRule {
    type Parent = ExactScalarFn<VariantShred>;

    fn reduce_parent(
        &self,
        array: ArrayView<'_, Masked>,
        parent: ScalarFnArrayView<'_, VariantShred>,
        child_idx: usize,
    ) -> VortexResult<Option<ArrayRef>> {
        if child_idx != 0 {
            return Ok(None);
        }
        let shredded =
            VariantShred::try_new(array.child().clone(), parent.options.schema().clone())?
                .into_array();
        // SAFETY: `array` is a valid `MaskedArray`, so its child has no nulls, its validity is
        // nullable, and any array-backed validity matches `array.len()`. `VariantShred` preserves
        // logical values and length, so `shredded` also has no nulls and the same length.
        Ok(Some(
            unsafe { MaskedArray::new_unchecked(shredded, array.masked_validity()) }.into_array(),
        ))
    }
}

/// Options for [`VariantShred`].
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct VariantShredOptions {
    schema: DType,
}

impl VariantShredOptions {
    /// Creates options that shred by `schema`.
    pub fn new(schema: DType) -> Self {
        Self { schema }
    }

    /// The tree of the typed columns to shred into.
    pub fn schema(&self) -> &DType {
        &self.schema
    }
}

impl Display for VariantShredOptions {
    fn fmt(&self, f: &mut Formatter<'_>) -> fmt::Result {
        write!(f, "{}", self.schema)
    }
}

impl ScalarFnVTable for VariantShred {
    type Options = VariantShredOptions;

    fn id(&self) -> ScalarFnId {
        static ID: CachedId = CachedId::new("vortex.variant_shred");
        *ID
    }

    fn serialize(&self, options: &Self::Options) -> VortexResult<Option<Vec<u8>>> {
        Ok(Some(pb::DType::try_from(&options.schema)?.encode_to_vec()))
    }

    fn deserialize(&self, metadata: &[u8], session: &VortexSession) -> VortexResult<Self::Options> {
        let dtype = pb::DType::decode(metadata)?;
        Ok(VariantShredOptions::new(DType::from_proto(
            &dtype, session,
        )?))
    }

    fn arity(&self, _options: &Self::Options) -> Arity {
        Arity::Exact(1)
    }

    fn child_name(&self, _options: &Self::Options, child_idx: usize) -> ChildName {
        match child_idx {
            0 => ChildName::from("input"),
            _ => unreachable!("Invalid child index {child_idx} for VariantShred expression"),
        }
    }

    fn return_dtype(&self, _options: &Self::Options, arg_dtypes: &[DType]) -> VortexResult<DType> {
        vortex_ensure!(
            arg_dtypes[0].is_variant(),
            "VariantShred input must be a Variant, found {}",
            arg_dtypes[0]
        );
        Ok(arg_dtypes[0].clone())
    }

    fn supports(
        &self,
        _supports: SupportsFn<'_>,
        _options: &Self::Options,
        _args: &[DType],
    ) -> bool {
        // The storage encoding declares which schemas it can shred.
        false
    }

    fn execute(
        &self,
        _options: &Self::Options,
        _args: &dyn ExecutionArgs,
        _ctx: &mut ExecutionCtx,
    ) -> VortexResult<ArrayRef> {
        vortex_panic!("VariantShred executes via execute_step")
    }

    /// Hands the core storage of the input to the kernel of its encoding without nested execution.
    ///
    /// Parent-reduce rules unwrap unshredded [`Variant`] and [`Masked`] inputs before execution,
    /// and kernels keyed on the storage encodings run via `execute_parent` before this step. This
    /// step asks the scheduler to canonicalize remaining lazy inputs to [`Variant`], and either
    /// dispatches into a shreddable core storage produced by execution or fails.
    fn execute_step(
        &self,
        options: &Self::Options,
        args: &dyn ExecutionArgs,
        ctx: &mut ExecutionCtx,
    ) -> VortexResult<ScalarFnExecutionResult> {
        let input = args.get(0)?;
        let Some(variant) = input.as_opt::<Variant>() else {
            return Ok(ScalarFnExecutionResult::execute_input::<Variant>(0));
        };
        vortex_ensure!(
            variant.shredded().is_none(),
            "Variant storage {} has no kernel to reshred it",
            variant.core_storage().encoding_id()
        );
        let core = variant.core_storage();
        if Self::can_shred(core, ctx.session()) {
            return Ok(ScalarFnExecutionResult::done(
                VariantShred::try_new(core.clone(), options.schema.clone())?.into_array(),
            ));
        }
        vortex_bail!(
            "Variant storage {} has no kernel to shred it",
            core.encoding_id()
        )
    }
}

#[cfg(test)]
mod tests {
    use vortex_array::ArrayRef;
    use vortex_array::ArrayVTable;
    use vortex_array::ArrayView;
    use vortex_array::ExecutionCtx;
    use vortex_array::IntoArray;
    use vortex_array::VortexSessionExecute;
    use vortex_array::arrays::Constant;
    use vortex_array::arrays::ConstantArray;
    use vortex_array::arrays::Dict;
    use vortex_array::arrays::DictArray;
    use vortex_array::arrays::Filter;
    use vortex_array::arrays::FilterArray;
    use vortex_array::arrays::Masked;
    use vortex_array::arrays::MaskedArray;
    use vortex_array::arrays::PrimitiveArray;
    use vortex_array::arrays::Slice;
    use vortex_array::arrays::SliceArray;
    use vortex_array::arrays::Variant;
    use vortex_array::arrays::VariantArray;
    use vortex_array::arrays::masked::MaskedArraySlotsExt;
    use vortex_array::arrays::scalar_fn::ExactScalarFn;
    use vortex_array::arrays::scalar_fn::ScalarFnArrayView;
    use vortex_array::arrays::variant::VariantArraySlotsExt;
    use vortex_array::assert_arrays_eq;
    use vortex_array::dtype::DType;
    use vortex_array::dtype::FieldName;
    use vortex_array::dtype::Nullability;
    use vortex_array::dtype::PType;
    use vortex_array::dtype::StructFields;
    use vortex_array::kernel::ExecuteParentKernel;
    use vortex_array::optimizer::ArrayOptimizer;
    use vortex_array::optimizer::kernels::ArrayKernelsExt;
    use vortex_array::scalar::Scalar;
    use vortex_array::scalar_fn::ScalarFnVTable;
    use vortex_array::validity::Validity;
    use vortex_error::VortexResult;
    use vortex_mask::Mask;
    use vortex_session::VortexSession;

    use super::VariantShred;
    use super::VariantShredOptions;

    #[derive(Debug)]
    struct ConstantVariantShredKernel;

    impl ExecuteParentKernel<Constant> for ConstantVariantShredKernel {
        type Parent = ExactScalarFn<VariantShred>;

        fn execute_parent(
            &self,
            array: ArrayView<'_, Constant>,
            parent: ScalarFnArrayView<'_, VariantShred>,
            child_idx: usize,
            _ctx: &mut ExecutionCtx,
        ) -> VortexResult<Option<ArrayRef>> {
            if child_idx != 0 {
                return Ok(None);
            }
            let target = parent.options.schema().as_nullable();
            let value = array
                .scalar()
                .as_variant()
                .value()
                .and_then(|inner| inner.cast(&target).ok())
                .unwrap_or_else(|| Scalar::null(target));
            let shredded = ConstantArray::new(value, array.len()).into_array();
            Ok(Some(
                VariantArray::try_new(array.into_owned().into_array(), Some(shredded))?
                    .into_array(),
            ))
        }
    }

    fn base_session() -> VortexSession {
        let session = VortexSession::empty();
        vortex_array::initialize(&session);
        crate::initialize(&session);
        session
    }

    fn shredding_session() -> VortexSession {
        let session = base_session();
        session.kernels().register_execute_parent_kernel(
            VariantShred.id(),
            Constant,
            ConstantVariantShredKernel,
        );
        session
    }

    #[test]
    fn options_roundtrip() -> VortexResult<()> {
        let dtype = DType::Struct(
            StructFields::from_iter([
                (
                    FieldName::from("a"),
                    DType::Primitive(PType::I64, Nullability::Nullable),
                ),
                (FieldName::from("b"), DType::Utf8(Nullability::Nullable)),
            ]),
            Nullability::Nullable,
        );
        let options = VariantShredOptions::new(dtype);

        let metadata = VariantShred.serialize(&options)?.unwrap_or_default();
        let decoded = VariantShred.deserialize(&metadata, &VortexSession::empty())?;

        assert_eq!(decoded, options);
        Ok(())
    }

    #[test]
    fn return_dtype_is_the_input_dtype() -> VortexResult<()> {
        let options = VariantShredOptions::new(DType::Utf8(Nullability::Nullable));
        let variant = DType::Variant(Nullability::NonNullable);

        assert_eq!(
            VariantShred.return_dtype(&options, std::slice::from_ref(&variant))?,
            variant
        );
        assert!(
            VariantShred
                .return_dtype(&options, &[DType::Utf8(Nullability::Nullable)])
                .is_err()
        );
        Ok(())
    }

    #[test]
    fn delegates_to_registered_storage_kernel() -> VortexResult<()> {
        let session = shredding_session();
        let mut ctx = session.create_execution_ctx();
        let schema = DType::Primitive(PType::I32, Nullability::Nullable);

        let core = ConstantArray::new(Scalar::variant(Scalar::from(7i32)), 3).into_array();
        assert!(VariantShred::can_shred(&core, &session));

        // Direct unshredded Variant input delegates to the registered Constant kernel.
        let unshredded = VariantArray::try_new(core, None)?.into_array();
        let shredded = VariantShred::try_new(unshredded.clone(), schema.clone())?
            .into_array()
            .execute::<VariantArray>(&mut ctx)?;

        assert_arrays_eq!(
            shredded
                .shredded()
                .expect("registered kernel must populate shredded child")
                .clone(),
            PrimitiveArray::from_option_iter([Some(7i32), Some(7), Some(7)]).into_array(),
            &mut ctx
        );
        assert_arrays_eq!(shredded.into_array(), unshredded, &mut ctx);

        // Lazy non-Variant input (SliceArray) asks the scheduler to execute the input to Variant
        // before delegating to the storage kernel.
        let sliced = unshredded.slice(0..2)?;
        assert!(!sliced.is::<Variant>());
        let sliced_shredded = VariantShred::try_new(sliced.clone(), schema)?
            .into_array()
            .execute::<VariantArray>(&mut ctx)?;
        assert_arrays_eq!(
            sliced_shredded
                .shredded()
                .expect("sliced input must be shredded after scheduler executes it")
                .clone(),
            PrimitiveArray::from_option_iter([Some(7i32), Some(7)]).into_array(),
            &mut ctx
        );
        assert_arrays_eq!(sliced_shredded.into_array(), sliced, &mut ctx);
        Ok(())
    }

    #[test]
    fn preserves_values_and_nulls_through_masked_wrappers() -> VortexResult<()> {
        let session = shredding_session();
        let mut ctx = session.create_execution_ctx();
        let schema = DType::Primitive(PType::I32, Nullability::Nullable);
        let core = ConstantArray::new(Scalar::variant(Scalar::from(11i32)), 3).into_array();

        // Outer Masked wrapper around an unshredded VariantArray.
        let outer_masked = MaskedArray::try_new(
            VariantArray::try_new(core.clone(), None)?.into_array(),
            Validity::from_iter([true, false, true]),
            &mut ctx,
        )?
        .into_array();
        let outer_result = VariantShred::try_new(outer_masked.clone(), schema.clone())?
            .into_array()
            .execute::<VariantArray>(&mut ctx)?;
        assert_arrays_eq!(
            outer_result
                .shredded()
                .expect("outer masked input must be shredded")
                .clone(),
            PrimitiveArray::from_option_iter([Some(11i32), None, Some(11)]).into_array(),
            &mut ctx
        );
        assert_arrays_eq!(outer_result.into_array(), outer_masked, &mut ctx);

        // Inner Masked wrapper around the Variant's core storage.
        let inner_core =
            MaskedArray::try_new(core, Validity::from_iter([false, true, true]), &mut ctx)?
                .into_array();
        assert!(VariantShred::can_shred(&inner_core, &session));
        let inner_masked = VariantArray::try_new(inner_core, None)?.into_array();
        let inner_result = VariantShred::try_new(inner_masked.clone(), schema)?
            .into_array()
            .execute::<VariantArray>(&mut ctx)?;
        assert_arrays_eq!(
            inner_result
                .shredded()
                .expect("inner masked core must be shredded")
                .clone(),
            PrimitiveArray::from_option_iter([None, Some(11i32), Some(11)]).into_array(),
            &mut ctx
        );
        assert_arrays_eq!(inner_result.into_array(), inner_masked, &mut ctx);
        Ok(())
    }

    #[test]
    fn resolves_and_shreds_masked_selections() -> VortexResult<()> {
        let session = shredding_session();
        let mut ctx = session.create_execution_ctx();
        let schema = DType::Primitive(PType::I32, Nullability::Nullable);
        let core = ConstantArray::new(Scalar::variant(Scalar::from(19i32)), 4).into_array();
        let mask_validity = Validity::from_iter([true, false, true]);
        let expected_shredded =
            PrimitiveArray::from_option_iter([Some(19i32), None, Some(19)]).into_array();

        let selections = [
            (
                "slice",
                SliceArray::new(core.clone(), 0..3).into_array(),
                Slice.id(),
            ),
            (
                "filter",
                FilterArray::new(core.clone(), Mask::from_iter([true, false, true, true]))
                    .into_array(),
                Filter.id(),
            ),
            (
                "dict",
                DictArray::try_new(
                    PrimitiveArray::from_iter([0u32, 2, 1]).into_array(),
                    core.clone(),
                )?
                .into_array(),
                Dict.id(),
            ),
        ];

        for (label, selection, expected_encoding) in selections {
            assert_eq!(selection.encoding_id(), expected_encoding, "{label}");
            let masked_core =
                MaskedArray::try_new(selection, mask_validity.clone(), &mut ctx)?.into_array();
            assert!(masked_core.is::<Masked>(), "{label}");
            assert_eq!(
                masked_core.as_::<Masked>().child().encoding_id(),
                expected_encoding,
                "{label}"
            );
            assert!(!VariantShred::can_shred(&masked_core, &session), "{label}");

            let variant = VariantArray::try_new(masked_core, None)?;

            // Direct execution peels Masked before capability checks and shreds the selection.
            let shredded = VariantShred::try_new(variant.clone().into_array(), schema.clone())?
                .into_array()
                .execute::<VariantArray>(&mut ctx)?;
            assert_arrays_eq!(
                shredded
                    .shredded()
                    .expect("masked selection must be shredded")
                    .clone(),
                expected_shredded.clone(),
                &mut ctx
            );
            assert_arrays_eq!(
                shredded.into_array(),
                variant.clone().into_array(),
                &mut ctx
            );

            // Optimizing reduces the selection beneath Masked while preserving its mask.
            let resolved = variant
                .as_ref()
                .optimize_ctx(&ctx)?
                .execute::<VariantArray>(&mut ctx)?;
            assert!(
                VariantShred::can_shred(resolved.core_storage(), &session),
                "{label}: optimized storage {} should be shreddable",
                resolved.core_storage().encoding_id()
            );
            assert_arrays_eq!(resolved.into_array(), variant.into_array(), &mut ctx);
        }

        // Nested Masked wrappers around a selection also optimize and shred cleanly.
        let nested_masked = MaskedArray::try_new(
            MaskedArray::try_new(
                SliceArray::new(core, 0..3).into_array(),
                Validity::AllValid,
                &mut ctx,
            )?
            .into_array(),
            mask_validity,
            &mut ctx,
        )?
        .into_array();
        let nested_variant = VariantArray::try_new(nested_masked, None)?;
        let nested_resolved = nested_variant
            .as_ref()
            .optimize_ctx(&ctx)?
            .execute::<VariantArray>(&mut ctx)?;
        assert!(VariantShred::can_shred(
            nested_resolved.core_storage(),
            &session
        ));
        assert_arrays_eq!(
            nested_resolved.into_array(),
            nested_variant.clone().into_array(),
            &mut ctx
        );
        let nested_shredded = VariantShred::try_new(nested_variant.clone().into_array(), schema)?
            .into_array()
            .execute::<VariantArray>(&mut ctx)?;
        assert_arrays_eq!(
            nested_shredded
                .shredded()
                .expect("nested masked selection must be shredded")
                .clone(),
            expected_shredded,
            &mut ctx
        );
        assert_arrays_eq!(
            nested_shredded.into_array(),
            nested_variant.into_array(),
            &mut ctx
        );
        Ok(())
    }

    #[test]
    fn rejects_storage_without_a_matching_kernel() -> VortexResult<()> {
        let schema = DType::Primitive(PType::I32, Nullability::Nullable);
        let core = ConstantArray::new(Scalar::variant(Scalar::from(5i32)), 2).into_array();

        // Without a kernel registered for Constant, can_shred is false and execution fails.
        let unshredded_session = base_session();
        assert!(!VariantShred::can_shred(&core, &unshredded_session));
        let mut ctx = unshredded_session.create_execution_ctx();
        let unshredded = VariantArray::try_new(core.clone(), None)?.into_array();
        let err = VariantShred::try_new(unshredded, schema.clone())?
            .into_array()
            .execute::<VariantArray>(&mut ctx)
            .expect_err("unsupported storage must fail");
        assert!(
            err.to_string().contains("has no kernel to shred it"),
            "unexpected error: {err}"
        );

        // Masked selection over unsupported storage resolves the selection but still fails to
        // shred.
        let masked_slice = MaskedArray::try_new(
            SliceArray::new(core.clone(), 0..2).into_array(),
            Validity::from_iter([true, false]),
            &mut ctx,
        )?
        .into_array();
        let masked_variant = VariantArray::try_new(masked_slice, None)?;
        let resolved = masked_variant
            .as_ref()
            .optimize_ctx(&ctx)?
            .execute::<VariantArray>(&mut ctx)?;
        assert!(!VariantShred::can_shred(
            resolved.core_storage(),
            &unshredded_session
        ));
        assert_arrays_eq!(
            resolved.into_array(),
            masked_variant.clone().into_array(),
            &mut ctx
        );
        let err = VariantShred::try_new(masked_variant.into_array(), schema.clone())?
            .into_array()
            .execute::<VariantArray>(&mut ctx)
            .expect_err("masked unsupported selection must fail");
        assert!(
            err.to_string().contains("has no kernel to shred it"),
            "unexpected error: {err}"
        );

        // A kernel for the core alone cannot handle an existing shredded child.
        let session = shredding_session();
        let mut ctx = session.create_execution_ctx();
        let already_shredded = VariantArray::try_new(
            core,
            Some(ConstantArray::new(Scalar::from(Some(5i32)), 2).into_array()),
        )?
        .into_array();
        let err = VariantShred::try_new(already_shredded, schema)?
            .into_array()
            .execute::<VariantArray>(&mut ctx)
            .expect_err("already-shredded Variant must fail");
        assert!(
            err.to_string().contains("has no kernel to reshred it"),
            "unexpected error: {err}"
        );
        Ok(())
    }
}
