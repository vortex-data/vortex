// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! Conversion from the enum extension dtype to UTF-8 text.

use std::fmt;
use std::fmt::Formatter;

use vortex_array::ArrayRef;
use vortex_array::Canonical;
use vortex_array::ExecutionCtx;
use vortex_array::IntoArray;
use vortex_array::arrays::DictArray;
use vortex_array::arrays::ExtensionArray;
use vortex_array::arrays::PrimitiveArray;
use vortex_array::arrays::VarBinViewArray;
use vortex_array::arrays::extension::ExtensionArrayExt;
use vortex_array::dtype::DType;
use vortex_array::kernel::SupportsFn;
use vortex_array::scalar_fn::Arity;
use vortex_array::scalar_fn::ChildName;
use vortex_array::scalar_fn::EmptyOptions;
use vortex_array::scalar_fn::ExecutionArgs;
use vortex_array::scalar_fn::ScalarFnId;
use vortex_array::scalar_fn::ScalarFnVTable;
use vortex_array::scalar_fn::display::ExprDisplay;
use vortex_error::VortexExpect;
use vortex_error::VortexResult;
use vortex_error::vortex_ensure;
use vortex_error::vortex_ensure_eq;
use vortex_expr::Expression;
use vortex_expr::ScalarFnExprExt;
use vortex_session::VortexSession;
use vortex_session::registry::CachedId;

use crate::Enum;

/// Returns the variant of each [`Enum`] value as UTF-8 text.
///
/// The input **must** have an [`Enum`] extension dtype, or binding fails. Nulls stay null, and the
/// output keeps the input's nullability. The result is a [`DictArray`] whose codes are the enum's
/// storage codes and whose values are the variants, so no row is decoded to a string here.
/// A non-null code outside the variant list returns an error when the expression is evaluated.
///
/// A generic `cast` cannot do this, because casts never change an extension type. Cast the result
/// to change its nullability.
pub fn enum_to_utf8(child: Expression) -> Expression {
    EnumToUtf8.new_expr(EmptyOptions, [child])
}

/// The scalar function behind [`enum_to_utf8()`].
#[derive(Clone)]
pub struct EnumToUtf8;

impl ScalarFnVTable for EnumToUtf8 {
    type Options = EmptyOptions;

    fn id(&self) -> ScalarFnId {
        static ID: CachedId = CachedId::new("vortex.enum_to_utf8");
        *ID
    }

    fn serialize(&self, _: &Self::Options) -> VortexResult<Option<Vec<u8>>> {
        Ok(Some(Vec::new()))
    }

    fn deserialize(&self, bytes: &[u8], _: &VortexSession) -> VortexResult<Self::Options> {
        vortex_ensure_eq!(bytes.len(), 0, "enum_to_utf8 options must be empty");

        Ok(EmptyOptions)
    }

    fn arity(&self, _: &Self::Options) -> Arity {
        Arity::Exact(1)
    }

    fn child_name(&self, _: &Self::Options, _: usize) -> ChildName {
        ChildName::from("input")
    }

    fn fmt_sql(
        &self,
        _: &Self::Options,
        expr: &dyn ExprDisplay,
        f: &mut Formatter<'_>,
    ) -> fmt::Result {
        write!(f, "enum_to_utf8({})", expr.display_child(0))
    }

    fn return_dtype(&self, _: &Self::Options, inputs: &[DType]) -> VortexResult<DType> {
        let input = &inputs[0];
        vortex_ensure!(
            input.as_extension_opt().is_some_and(|ext| ext.is::<Enum>()),
            "enum_to_utf8 input must be an enum, got {input}"
        );

        Ok(DType::Utf8(input.nullability()))
    }

    fn supports(&self, _: SupportsFn<'_>, _: &Self::Options, args: &[DType]) -> bool {
        matches!(args, [DType::Extension(ext)] if ext.is::<Enum>())
    }

    fn execute(
        &self,
        options: &Self::Options,
        args: &dyn ExecutionArgs,
        ctx: &mut ExecutionCtx,
    ) -> VortexResult<ArrayRef> {
        let input = args.get(0)?;
        let dtype = self.return_dtype(options, std::slice::from_ref(input.dtype()))?;
        if input.is_empty() {
            return Ok(Canonical::empty(&dtype).into_array());
        }

        let input = input.execute::<ExtensionArray>(ctx)?;
        let metadata = input
            .ext_dtype()
            .metadata_opt::<Enum>()
            .vortex_expect("`return_dtype` above accepts only `Enum` extensions");
        let codes = input
            .storage_array()
            .clone()
            .execute::<PrimitiveArray>(ctx)?;
        let mask = codes.validity()?.execute_mask(codes.len(), ctx)?;
        validate_codes(codes.as_slice(), mask.iter(), metadata.len())?;

        let variants = VarBinViewArray::from_iter_str(metadata.variants()).into_array();

        // SAFETY: `validate_codes` checked every valid code against the variants.
        Ok(unsafe { DictArray::new_unchecked(codes.into_array(), variants) }.into_array())
    }

    fn is_strict(&self, _: &Self::Options) -> bool {
        true
    }
}

fn validate_codes(
    codes: &[u32],
    valid_rows: impl Iterator<Item = bool>,
    variant_count: usize,
) -> VortexResult<()> {
    for (&code, valid) in codes.iter().zip(valid_rows) {
        vortex_ensure!(
            !valid || (code as usize) < variant_count,
            "enum code must be less than the variant count {variant_count}, got {code}"
        );
    }

    Ok(())
}
