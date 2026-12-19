// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! Conversion from UTF-8 text to the JSON extension dtype.

use std::fmt;
use std::fmt::Formatter;

use vortex_array::AnyColumnar;
use vortex_array::ArrayRef;
use vortex_array::Canonical;
use vortex_array::EmptyMetadata;
use vortex_array::ExecutionCtx;
use vortex_array::IntoArray;
use vortex_array::arrays::ConstantArray;
use vortex_array::arrays::ExtensionArray;
use vortex_array::dtype::DType;
use vortex_array::dtype::extension::ExtDType;
use vortex_array::dtype::extension::ExtDTypeRef;
use vortex_array::kernel::SupportsFn;
use vortex_array::require_input;
use vortex_array::scalar::Scalar;
use vortex_array::scalar_fn::Arity;
use vortex_array::scalar_fn::ChildName;
use vortex_array::scalar_fn::EmptyOptions;
use vortex_array::scalar_fn::ExecutionArgs;
use vortex_array::scalar_fn::ReduceNode;
use vortex_array::scalar_fn::ScalarFnExecutionResult;
use vortex_array::scalar_fn::ScalarFnId;
use vortex_array::scalar_fn::ScalarFnVTable;
use vortex_array::scalar_fn::ScalarFnVTableExt;
use vortex_array::scalar_fn::display::ExprDisplay;
use vortex_error::VortexResult;
use vortex_error::vortex_ensure;
use vortex_expr::Expression;
use vortex_expr::ScalarFnExprExt;
use vortex_functions::ext_storage::ExtStorage;
use vortex_session::VortexSession;
use vortex_session::registry::CachedId;

use super::JsonToUtf8;
use super::deserialize_options;
use super::validate_json_array;
use super::validate_json_scalar;
use crate::Json;

/// Validates each UTF-8 value as a complete JSON document and returns it as [`Json`].
///
/// The result keeps the original text and the input nullability. Null rows stay null. Invalid
/// JSON, including empty and whitespace-only text, fails the whole expression when its values are
/// computed. Validation requires host-resident text buffers.
///
/// As with other strict functions, the result's validity is the input's validity. A null check
/// such as `is_null(utf8_to_json(x))` reads it without validating the text, so it succeeds even
/// when `x` holds invalid JSON.
///
/// Validation follows the grammar of [RFC 8259] and accepts arbitrary nesting depth and number
/// magnitude, including `1e999`. Use [`json_to_variant`] to decode the text as a Variant. That
/// conversion can reject text that passes grammar validation.
///
/// [RFC 8259]: https://www.rfc-editor.org/rfc/rfc8259
/// [`json_to_variant`]: crate::json_to_variant()
pub fn utf8_to_json(child: Expression) -> Expression {
    Utf8ToJson.new_expr(EmptyOptions, [child])
}

/// The scalar function behind [`utf8_to_json()`].
#[derive(Clone)]
pub struct Utf8ToJson;

impl ScalarFnVTable for Utf8ToJson {
    type Options = EmptyOptions;

    fn id(&self) -> ScalarFnId {
        static ID: CachedId = CachedId::new("vortex.utf8_to_json");
        *ID
    }

    fn serialize(&self, _: &Self::Options) -> VortexResult<Option<Vec<u8>>> {
        Ok(Some(Vec::new()))
    }

    fn deserialize(&self, metadata: &[u8], _: &VortexSession) -> VortexResult<Self::Options> {
        deserialize_options(metadata)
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
        write!(f, "utf8_to_json({})", expr.display_child(0))
    }

    fn return_dtype(&self, _: &Self::Options, inputs: &[DType]) -> VortexResult<DType> {
        utf8_to_json_dtype(&inputs[0]).map(DType::Extension)
    }

    fn supports(&self, _: SupportsFn<'_>, _: &Self::Options, args: &[DType]) -> bool {
        matches!(args, [DType::Utf8(_)])
    }

    fn execute(
        &self,
        _: &Self::Options,
        args: &dyn ExecutionArgs,
        ctx: &mut ExecutionCtx,
    ) -> VortexResult<ArrayRef> {
        let input = args.get(0)?;
        let json_dtype = utf8_to_json_dtype(input.dtype())?;
        if input.is_empty() {
            return Ok(Canonical::empty(&DType::Extension(json_dtype)).into_array());
        }

        if let Some(text) = input.as_constant() {
            validate_json_scalar(text)?;
            let json = Scalar::try_extension_ref(json_dtype, text.clone())?;
            return Ok(ConstantArray::new(json, input.len()).into_array());
        }

        let text = validate_json_array(input, ctx)?;

        Ok(ExtensionArray::try_new(json_dtype, text)?.into_array())
    }

    fn execute_step(
        &self,
        options: &Self::Options,
        args: &dyn ExecutionArgs,
        ctx: &mut ExecutionCtx,
    ) -> VortexResult<ScalarFnExecutionResult> {
        require_input!(args, 0 => AnyColumnar);
        self.execute(options, args, ctx)
            .map(ScalarFnExecutionResult::done)
    }

    fn reduce<T: ReduceNode>(&self, _: &Self::Options, node: &T) -> VortexResult<Option<T>> {
        let child = node.child(0);
        if !child
            .scalar_fn()
            .is_some_and(|func| func.is::<JsonToUtf8>())
        {
            return Ok(None);
        }

        // The outer conversion validates the bytes, so it can read the inner input's storage.
        let text = node.new_node(ExtStorage.bind(EmptyOptions), &[child.child(0)])?;
        node.new_node(self.bind(EmptyOptions), &[text]).map(Some)
    }

    fn is_strict(&self, _: &Self::Options) -> bool {
        true
    }
}

/// Resolves the JSON dtype for a UTF-8 input.
fn utf8_to_json_dtype(input: &DType) -> VortexResult<ExtDTypeRef> {
    vortex_ensure!(
        matches!(input, DType::Utf8(_)),
        "Expected UTF-8 text, got {input}"
    );

    Ok(ExtDType::<Json>::try_new(EmptyMetadata, input.nullability())?.erased())
}
