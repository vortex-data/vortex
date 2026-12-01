// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

use std::fmt::Display;
use std::fmt::Formatter;
use std::slice;

use prost::Message;
use vortex_error::VortexResult;
use vortex_error::vortex_err;
use vortex_session::VortexSession;
use vortex_session::registry::CachedId;

use crate::ArrayRef;
use crate::ExecutionCtx;
use crate::IntoArray;
use crate::arrays::ConstantArray;
use crate::arrays::ScalarFnArray;
use crate::arrays::StructArray;
use crate::arrays::struct_::StructArrayExt;
use crate::builtins::ArrayBuiltins;
use crate::dtype::DType;
use crate::dtype::FieldName;
use crate::dtype::Nullability;
use crate::proto::expr as pb;
use crate::scalar::Scalar;
use crate::scalar_fn::Arity;
use crate::scalar_fn::ChildName;
use crate::scalar_fn::EmptyOptions;
use crate::scalar_fn::ExecutionArgs;
use crate::scalar_fn::ReduceNode;
use crate::scalar_fn::ScalarFnId;
use crate::scalar_fn::ScalarFnVTable;
use crate::scalar_fn::ScalarFnVTableExt;
use crate::scalar_fn::builtin::mask::Mask;
use crate::scalar_fn::builtin::pack::Pack;
use crate::scalar_fn::display::ExprDisplay;

#[derive(Clone)]
pub struct GetItem;

impl GetItem {
    /// Creates a lazy projection of `field_name` from `input`.
    ///
    /// # Errors
    ///
    /// Returns an error if `input` is not a struct or does not contain `field_name`.
    pub fn try_new(
        input: ArrayRef,
        field_name: impl Into<FieldName>,
    ) -> VortexResult<ScalarFnArray> {
        ScalarFnArray::try_new(GetItem.bind(field_name.into()), [input])
    }

    /// Read `field_name` out of `struct_node`, without a `get_item` node where possible.
    ///
    /// Rules that read a field out of their own child use this instead of building the
    /// `get_item` node themselves. The optimizer visits children before their parent, so a
    /// `get_item` that a rule introduces is never simplified again. Removing it here keeps the
    /// output of the rule a fixed point.
    pub fn apply_now<T: ReduceNode>(struct_node: &T, field_name: &FieldName) -> VortexResult<T> {
        if let Some(field) = Self::maybe_apply_now(struct_node, field_name)? {
            return Ok(field);
        }

        struct_node.new_node(
            GetItem.bind(field_name.clone()),
            slice::from_ref(struct_node),
        )
    }

    /// Extract a constant field, read through a function that forwards the field, read a field
    /// below a mask, or read a field directly from a pack.
    fn maybe_apply_now<T: ReduceNode>(
        struct_node: &T,
        field_name: &FieldName,
    ) -> VortexResult<Option<T>> {
        if let Some(scalar) = struct_node.as_constant() {
            return Ok(Some(
                struct_node.new_constant(Self::constant_field(scalar, field_name)?),
            ));
        }

        if let Some(child_idx) = struct_node
            .scalar_fn()
            .and_then(|scalar_fn| scalar_fn.signature().forwarded_field(field_name))
        {
            return Self::apply_now(&struct_node.child(child_idx), field_name).map(Some);
        }

        // Reading a field of a masked struct intersects the field with the struct's validity and
        // the mask, and so does masking the field read from the unmasked struct. Both results are
        // the field's dtype made nullable. Reading below the mask lets a layout reader that masks
        // its fields with the struct's validity read only the requested field.
        if struct_node
            .scalar_fn()
            .is_some_and(|scalar_fn| scalar_fn.is::<Mask>())
        {
            let field = Self::apply_now(&struct_node.child(0), field_name)?;
            return Ok(Some(struct_node.new_node(
                Mask.bind(EmptyOptions),
                &[field, struct_node.child(1)],
            )?));
        }

        let Some(pack) = struct_node
            .scalar_fn()
            .and_then(|scalar_fn| scalar_fn.as_opt::<Pack>())
        else {
            return Ok(None);
        };
        let Some(idx) = pack.names.find(field_name) else {
            return Ok(None);
        };

        let field = struct_node.child(idx);
        if !pack.nullability.is_nullable() {
            return Ok(Some(field));
        }

        // A nullable pack intersects its validity into the field, so mask the field with an
        // all-true constant to make its dtype nullable.
        Ok(Some(struct_node.new_node(
            Mask.bind(EmptyOptions),
            &[field, struct_node.new_constant(true.into())],
        )?))
    }

    fn constant_field(scalar: &Scalar, field_name: &FieldName) -> VortexResult<Scalar> {
        let dtype = Self.return_dtype(field_name, &[scalar.dtype().clone()])?;
        if scalar.is_null() {
            return Ok(Scalar::null(dtype));
        }
        scalar
            .as_struct()
            .field(field_name)
            .ok_or_else(|| {
                vortex_err!(
                    "Field '{}' missing from constant struct array {}",
                    field_name,
                    scalar.dtype()
                )
            })?
            .cast(&dtype)
    }
}

impl ScalarFnVTable for GetItem {
    type Options = FieldName;

    fn id(&self) -> ScalarFnId {
        static ID: CachedId = CachedId::new("vortex.get_item");
        *ID
    }

    fn serialize(&self, instance: &Self::Options) -> VortexResult<Option<Vec<u8>>> {
        Ok(Some(
            pb::GetItemOpts {
                path: instance.as_ref().to_owned(),
            }
            .encode_to_vec(),
        ))
    }

    fn deserialize(
        &self,
        _metadata: &[u8],
        _session: &VortexSession,
    ) -> VortexResult<Self::Options> {
        let opts = pb::GetItemOpts::decode(_metadata)?;
        Ok(FieldName::from(opts.path))
    }

    fn arity(&self, _field_name: &FieldName) -> Arity {
        Arity::Exact(1)
    }

    fn child_name(&self, _instance: &Self::Options, child_idx: usize) -> ChildName {
        match child_idx {
            0 => ChildName::from("input"),
            _ => unreachable!("Invalid child index {} for GetItem expression", child_idx),
        }
    }

    fn fmt_sql(
        &self,
        field_name: &FieldName,
        expr: &dyn ExprDisplay,
        f: &mut Formatter<'_>,
    ) -> std::fmt::Result {
        Display::fmt(expr.display_child(0), f)?;
        write!(f, ".{}", field_name)
    }

    fn return_dtype(&self, field_name: &FieldName, arg_dtypes: &[DType]) -> VortexResult<DType> {
        let struct_dtype = &arg_dtypes[0];
        let field_dtype = struct_dtype
            .as_struct_fields_opt()
            .and_then(|st| st.field(field_name))
            .ok_or_else(|| {
                vortex_err!("Couldn't find the {} field in the input scope", field_name)
            })?;

        // Match here to avoid cloning the dtype if nullability doesn't need to change
        if matches!(
            (struct_dtype.nullability(), field_dtype.nullability()),
            (Nullability::Nullable, Nullability::NonNullable)
        ) {
            return Ok(field_dtype.with_nullability(Nullability::Nullable));
        }

        Ok(field_dtype)
    }

    fn supports(&self, field_name: &FieldName, args: &[DType]) -> bool {
        matches!(args, [DType::Struct(fields, _)] if fields.find(field_name).is_some())
    }

    fn execute(
        &self,
        field_name: &FieldName,
        args: &dyn ExecutionArgs,
        ctx: &mut ExecutionCtx,
    ) -> VortexResult<ArrayRef> {
        let input = args.get(0)?;
        if let Some(scalar) = input.as_constant() {
            return Ok(
                ConstantArray::new(Self::constant_field(scalar, field_name)?, input.len())
                    .into_array(),
            );
        }

        let input = input.execute::<StructArray>(ctx)?;
        let field = input.unmasked_field_by_name(field_name).cloned()?;

        match input.dtype().nullability() {
            Nullability::NonNullable => Ok(field),
            Nullability::Nullable => field.mask(input.validity()?.to_array(input.len())),
        }
    }

    fn reduce<T: ReduceNode>(&self, field_name: &FieldName, node: &T) -> VortexResult<Option<T>> {
        Self::maybe_apply_now(&node.child(0), field_name)
    }

    fn is_strict(&self, _field_name: &FieldName) -> bool {
        true
    }

    fn is_infallible(&self, _field_name: &FieldName) -> bool {
        // If this type-checks, it is infallible.
        true
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;
    use std::sync::LazyLock;

    use rstest::rstest;
    use vortex_error::VortexResult;
    use vortex_session::VortexSession;

    use crate::dtype::DType;
    use crate::dtype::FieldName;
    use crate::dtype::Nullability;
    use crate::dtype::Nullability::NonNullable;
    use crate::dtype::Nullability::Nullable;
    use crate::dtype::PType;
    use crate::dtype::StructFields;
    use crate::dtype::extension::ExtId;
    use crate::dtype::extension::ForeignExtDType;
    use crate::optimizer::kernels::ArrayKernelsExt;
    use crate::optimizer::kernels::KernelSession;
    use crate::scalar_fn::ScalarFnVTableExt;
    use crate::scalar_fn::builtin::get_item::GetItem;

    static SESSION: LazyLock<VortexSession> =
        LazyLock::new(|| VortexSession::empty().with::<KernelSession>());

    fn i32() -> DType {
        DType::Primitive(PType::I32, NonNullable)
    }

    fn struct_(field: DType, nullability: Nullability) -> DType {
        DType::Struct(
            [("a", field), ("b", DType::Utf8(NonNullable))]
                .into_iter()
                .collect::<StructFields>(),
            nullability,
        )
    }

    fn extension_of_struct() -> VortexResult<DType> {
        #[expect(clippy::disallowed_methods, reason = "test-only extension id")]
        let id = ExtId::new("test.struct_storage");
        Ok(DType::Extension(ForeignExtDType::from_parts(
            id,
            vec![],
            struct_(i32(), NonNullable),
        )?))
    }

    /// `execute` reads the field from a struct input; it does not look through extensions.
    #[rstest]
    #[case::non_nullable_struct(vec![struct_(i32(), NonNullable)], "a", true)]
    #[case::nullable_struct(vec![struct_(i32(), Nullable)], "a", true)]
    #[case::list_field(
        vec![struct_(DType::List(Arc::new(i32()), NonNullable), Nullable)],
        "a",
        true
    )]
    #[case::struct_field(vec![struct_(struct_(i32(), Nullable), NonNullable)], "a", true)]
    #[case::missing_field(vec![struct_(i32(), NonNullable)], "c", false)]
    #[case::not_a_struct(vec![i32()], "a", false)]
    #[case::extension_with_struct_storage(vec![extension_of_struct().unwrap()], "a", false)]
    #[case::no_args(vec![], "a", false)]
    #[case::two_args(
        vec![struct_(i32(), NonNullable), struct_(i32(), NonNullable)],
        "a",
        false
    )]
    fn get_item_supports(#[case] args: Vec<DType>, #[case] field: &str, #[case] supported: bool) {
        assert_eq!(
            SESSION
                .kernels()
                .supports(&GetItem.bind(FieldName::from(field)), &args),
            supported
        );
    }
}
