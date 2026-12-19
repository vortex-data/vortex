// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! Conversion from UTF-8 text to the enum extension dtype.

use std::fmt;
use std::fmt::Formatter;

use vortex_array::ArrayRef;
use vortex_array::Canonical;
use vortex_array::ExecutionCtx;
use vortex_array::IntoArray;
use vortex_array::arrays::ExtensionArray;
use vortex_array::arrays::PrimitiveArray;
use vortex_array::arrays::VarBinViewArray;
use vortex_array::arrays::varbinview::ResolvedViews;
use vortex_array::dtype::DType;
use vortex_array::dtype::Nullability;
use vortex_array::dtype::extension::ExtDType;
use vortex_array::dtype::extension::ExtDTypeRef;
use vortex_array::dtype::extension::ExtVTable;
use vortex_array::kernel::SupportsFn;
use vortex_array::scalar_fn::Arity;
use vortex_array::scalar_fn::ChildName;
use vortex_array::scalar_fn::ExecutionArgs;
use vortex_array::scalar_fn::ScalarFnId;
use vortex_array::scalar_fn::ScalarFnVTable;
use vortex_array::scalar_fn::display::ExprDisplay;
use vortex_buffer::Buffer;
use vortex_buffer::BufferMut;
use vortex_error::VortexResult;
use vortex_error::vortex_ensure;
use vortex_error::vortex_err;
use vortex_expr::Expression;
use vortex_expr::ScalarFnExprExt;
use vortex_session::VortexSession;
use vortex_session::registry::CachedId;
use vortex_utils::aliases::hash_map::HashMap;

use crate::Enum;
use crate::EnumMetadata;

/// Looks up each UTF-8 value in the variants of `metadata` and returns it as an [`Enum`].
///
/// The input **must** have a [`DType::Utf8`] dtype, or binding fails. Nulls stay null, and the
/// output keeps the input's nullability. A non-null value that is not a variant fails the whole
/// expression when its values are computed, and the error names the value.
///
/// A generic `cast` cannot do this, because casts never change an extension type. Cast the result
/// to change its nullability.
pub fn utf8_to_enum(child: Expression, metadata: EnumMetadata) -> Expression {
    Utf8ToEnum.new_expr(metadata, [child])
}

/// The scalar function behind [`utf8_to_enum()`].
#[derive(Clone)]
pub struct Utf8ToEnum;

impl ScalarFnVTable for Utf8ToEnum {
    type Options = EnumMetadata;

    fn id(&self) -> ScalarFnId {
        static ID: CachedId = CachedId::new("vortex.utf8_to_enum");
        *ID
    }

    fn serialize(&self, metadata: &Self::Options) -> VortexResult<Option<Vec<u8>>> {
        Ok(Some(Enum.serialize_metadata(metadata)?))
    }

    fn deserialize(&self, bytes: &[u8], _: &VortexSession) -> VortexResult<Self::Options> {
        Enum.deserialize_metadata(bytes)
    }

    fn arity(&self, _: &Self::Options) -> Arity {
        Arity::Exact(1)
    }

    fn child_name(&self, _: &Self::Options, _: usize) -> ChildName {
        ChildName::from("input")
    }

    fn fmt_sql(
        &self,
        metadata: &Self::Options,
        expr: &dyn ExprDisplay,
        f: &mut Formatter<'_>,
    ) -> fmt::Result {
        write!(f, "utf8_to_enum({}, [{metadata}])", expr.display_child(0))
    }

    fn return_dtype(&self, metadata: &Self::Options, inputs: &[DType]) -> VortexResult<DType> {
        utf8_to_enum_dtype(metadata, &inputs[0]).map(DType::Extension)
    }

    fn supports(&self, _: SupportsFn<'_>, metadata: &Self::Options, args: &[DType]) -> bool {
        if metadata.is_empty() {
            matches!(args, [DType::Utf8(Nullability::Nullable)])
        } else {
            matches!(args, [DType::Utf8(_)])
        }
    }

    fn execute(
        &self,
        metadata: &Self::Options,
        args: &dyn ExecutionArgs,
        ctx: &mut ExecutionCtx,
    ) -> VortexResult<ArrayRef> {
        let input = args.get(0)?;
        let enum_dtype = utf8_to_enum_dtype(metadata, input.dtype())?;
        if input.is_empty() {
            return Ok(Canonical::empty(&DType::Extension(enum_dtype)).into_array());
        }

        let text = input.execute::<VarBinViewArray>(ctx)?;
        let validity = text.validity()?;
        let mask = validity.execute_mask(text.len(), ctx)?;
        let codes = encode_variants(&text.resolved_views(), mask.iter(), metadata)?;
        let storage = PrimitiveArray::new(codes, validity);

        Ok(ExtensionArray::try_new(enum_dtype, storage.into_array())?.into_array())
    }

    fn is_strict(&self, _: &Self::Options) -> bool {
        true
    }
}

fn encode_variants(
    text: &ResolvedViews<'_>,
    valid_rows: impl Iterator<Item = bool>,
    metadata: &EnumMetadata,
) -> VortexResult<Buffer<u32>> {
    // Look up variants by bytes so the loop does not revalidate UTF-8.
    let codes_by_variant = metadata
        .variants()
        .zip(0u32..)
        .map(|(variant, code)| (variant.as_bytes(), code))
        .collect::<HashMap<_, _>>();

    let mut codes = BufferMut::with_capacity(text.len());
    for (view, valid) in text.views().iter().zip(valid_rows) {
        if !valid {
            codes.push(0);
            continue;
        }

        let value = text.view_bytes(view);
        let code = codes_by_variant.get(value).ok_or_else(|| {
            vortex_err!(
                "utf8_to_enum value must be one of the variants [{metadata}], got {:?}",
                String::from_utf8_lossy(value)
            )
        })?;
        codes.push(*code);
    }

    Ok(codes.freeze())
}

/// Resolves the enum dtype with `metadata` for a UTF-8 input.
fn utf8_to_enum_dtype(metadata: &EnumMetadata, input: &DType) -> VortexResult<ExtDTypeRef> {
    vortex_ensure!(
        matches!(input, DType::Utf8(_)),
        "utf8_to_enum input must be UTF-8 text, got {input}"
    );

    Ok(ExtDType::<Enum>::try_new(metadata.clone(), input.nullability())?.erased())
}
