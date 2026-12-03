// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! Conversion from the JSON extension dtype to UTF-8 text.

use std::fmt;
use std::fmt::Formatter;

use vortex_array::AnyColumnar;
use vortex_array::ArrayRef;
use vortex_array::Canonical;
use vortex_array::ExecutionCtx;
use vortex_array::IntoArray;
use vortex_array::arrays::ConstantArray;
use vortex_array::arrays::ExtensionArray;
use vortex_array::arrays::extension::ExtensionArrayExt;
use vortex_array::dtype::DType;
use vortex_array::kernel::SupportsFn;
use vortex_array::require_input;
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

use super::Utf8ToJson;
use super::deserialize_options;
use super::validate_json_array;
use super::validate_json_scalar;
use crate::Json;

/// Returns the original text of each [`Json`] value as UTF-8 after validating it.
///
/// [`Json`] arrays can be constructed directly from unvalidated text, so this function runs
/// the same validation as [`utf8_to_json`], with the same null handling, errors, and null checks
/// that skip validation.
///
/// [`utf8_to_json`]: crate::utf8_to_json()
pub fn json_to_utf8(child: Expression) -> Expression {
    JsonToUtf8.new_expr(EmptyOptions, [child])
}

/// The scalar function behind [`json_to_utf8()`].
#[derive(Clone)]
pub struct JsonToUtf8;

impl ScalarFnVTable for JsonToUtf8 {
    type Options = EmptyOptions;

    fn id(&self) -> ScalarFnId {
        static ID: CachedId = CachedId::new("vortex.json_to_utf8");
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
        write!(f, "json_to_utf8({})", expr.display_child(0))
    }

    fn return_dtype(&self, _: &Self::Options, inputs: &[DType]) -> VortexResult<DType> {
        json_to_utf8_dtype(&inputs[0])
    }

    fn supports(&self, _: SupportsFn<'_>, _: &Self::Options, args: &[DType]) -> bool {
        matches!(args, [DType::Extension(ext)] if ext.is::<Json>())
    }

    fn execute(
        &self,
        _: &Self::Options,
        args: &dyn ExecutionArgs,
        ctx: &mut ExecutionCtx,
    ) -> VortexResult<ArrayRef> {
        let input = args.get(0)?;
        let text_dtype = json_to_utf8_dtype(input.dtype())?;
        if input.is_empty() {
            return Ok(Canonical::empty(&text_dtype).into_array());
        }

        if let Some(json) = input.as_constant() {
            let text = json.as_extension().to_storage_scalar();
            validate_json_scalar(&text)?;
            return Ok(ConstantArray::new(text, input.len()).into_array());
        }

        let json = input.execute::<ExtensionArray>(ctx)?;
        validate_json_array(json.storage_array().clone(), ctx)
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
            .is_some_and(|func| func.is::<Utf8ToJson>())
        {
            return Ok(None);
        }

        // The inner conversion validates the bytes, so the outer conversion can read its storage.
        node.new_node(ExtStorage.bind(EmptyOptions), &[child])
            .map(Some)
    }

    fn is_strict(&self, _: &Self::Options) -> bool {
        true
    }
}

/// Resolves the UTF-8 dtype for a JSON input.
fn json_to_utf8_dtype(input: &DType) -> VortexResult<DType> {
    vortex_ensure!(
        input.as_extension_opt().is_some_and(|ext| ext.is::<Json>()),
        "Expected JSON, got {input}"
    );

    Ok(DType::Utf8(input.nullability()))
}
