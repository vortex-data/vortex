// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! General full-text search scalar functions shared between DataFusion SQL (`ScalarUDF`) and
//! Vortex (`ScalarFnVTable`).
//!
//! Each SQL function (`sb_term`, `sb_all`, `sb_any`, `sb_phrase`, `sb_prefix`, `sb_suffix`,
//! `sb_infix`, `sb_token_re`):
//! - Executes directly over Arrow `Utf8` / `Utf8View` columns when evaluated in DataFusion.
//! - Converts via [`register_fts_expression_rules`] into a Vortex [`FtsMatch`] scalar function
//!   that evaluates directly over Vortex `VarBinView` arrays (when unindexed) OR is claimed as
//!   `IndexExactness::Exact` by [`crate::fts::FtsPostingsIndex`] inside `vortex.indexed`!

use std::fmt;
use std::hash::Hash;
use std::sync::Arc;

use arrow_array::cast::AsArray;
use arrow_array::{Array, BooleanArray};
use arrow_schema::DataType;
use datafusion::prelude::SessionContext;
use datafusion_common::{DataFusionError, Result as DFResult, ScalarValue};
use datafusion_expr::{
    ColumnarValue, ScalarFunctionArgs, ScalarUDF, ScalarUDFImpl, Signature, Volatility,
};
use datafusion_physical_expr::expressions as df_expr;
use datafusion_physical_expr::{PhysicalExprRef, ScalarFunctionExpr};
use regex::Regex;
use vortex::array::arrays::{BoolArray, ConstantArray, VarBinViewArray};
use vortex::array::kernel::SupportsFn;
use vortex::array::scalar_fn::{Arity, ChildName, ExecutionArgs, ScalarFnId, ScalarFnVTable};
use vortex::array::{ArrayRef, ExecutionCtx, IntoArray};
use vortex::buffer::BitBuffer;
use vortex::dtype::{DType, Nullability};
use vortex::error::{VortexResult, vortex_bail};
use vortex::expr::{Expression, ScalarFnExprExt};
use vortex::session::registry::CachedId;
use vortex_datafusion::convert::{
    Child, ConversionRule, ConversionStep, DefaultExpressionConverter, scalar_udf,
};

use crate::fts::tokenize_with_positions;

/// Leaf full-text search predicate carried by Vortex's [`FtsMatch`] scalar function.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub enum FtsLeafPred {
    Term(String),
    All(Vec<String>),
    Any(Vec<String>),
    Phrase(Vec<String>),
    Prefix(String),
    Suffix(String),
    Infix(String),
    TokenRegex(String),
}

impl fmt::Display for FtsLeafPred {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Term(t) => write!(f, "term({t:?})"),
            Self::All(ts) => write!(f, "all({ts:?})"),
            Self::Any(ts) => write!(f, "any({ts:?})"),
            Self::Phrase(ws) => write!(f, "phrase({ws:?})"),
            Self::Prefix(p) => write!(f, "prefix({p:?})"),
            Self::Suffix(s) => write!(f, "suffix({s:?})"),
            Self::Infix(s) => write!(f, "infix({s:?})"),
            Self::TokenRegex(r) => write!(f, "token_re({r:?})"),
        }
    }
}

/// Evaluate `pred` directly against a single string (used by both DataFusion & Vortex fallbacks).
pub fn eval_fts_leaf_str(body: &str, pred: &FtsLeafPred, compiled_re: Option<&Regex>) -> bool {
    match pred {
        FtsLeafPred::Term(term) => {
            let mut hit = false;
            tokenize_with_positions(body, |tok, _| {
                if tok == term.as_str() {
                    hit = true;
                }
            });
            hit
        }
        FtsLeafPred::All(terms) => {
            if terms.is_empty() {
                return true;
            }
            let mut found = vec![false; terms.len()];
            let mut remaining = terms.len();
            tokenize_with_positions(body, |tok, _| {
                if remaining == 0 {
                    return;
                }
                for (i, t) in terms.iter().enumerate() {
                    if !found[i] && tok == t.as_str() {
                        found[i] = true;
                        remaining -= 1;
                    }
                }
            });
            remaining == 0
        }
        FtsLeafPred::Any(terms) => {
            let mut hit = false;
            tokenize_with_positions(body, |tok, _| {
                if !hit && terms.iter().any(|t| tok == t.as_str()) {
                    hit = true;
                }
            });
            hit
        }
        FtsLeafPred::Phrase(words) => {
            if words.is_empty() {
                return true;
            }
            let mut toks = Vec::new();
            tokenize_with_positions(body, |tok, _| toks.push(tok.to_owned()));
            if toks.len() < words.len() {
                return false;
            }
            toks.windows(words.len())
                .any(|w| w.iter().zip(words.iter()).all(|(a, b)| a == b))
        }
        FtsLeafPred::Prefix(p) => {
            let mut hit = false;
            tokenize_with_positions(body, |tok, _| {
                if tok.starts_with(p.as_str()) {
                    hit = true;
                }
            });
            hit
        }
        FtsLeafPred::Suffix(s) => {
            let mut hit = false;
            tokenize_with_positions(body, |tok, _| {
                if tok.ends_with(s.as_str()) {
                    hit = true;
                }
            });
            hit
        }
        FtsLeafPred::Infix(s) => {
            let mut hit = false;
            tokenize_with_positions(body, |tok, _| {
                if tok.contains(s.as_str()) {
                    hit = true;
                }
            });
            hit
        }
        FtsLeafPred::TokenRegex(pat) => {
            let owned;
            let re = match compiled_re {
                Some(r) => r,
                None => {
                    owned = Regex::new(&format!("^(?:{pat})$")).ok();
                    match owned.as_ref() {
                        Some(r) => r,
                        None => return false,
                    }
                }
            };
            let mut hit = false;
            tokenize_with_positions(body, |tok, _| {
                if !hit && re.is_match(tok) {
                    hit = true;
                }
            });
            hit
        }
    }
}

/// Vortex [`ScalarFnVTable`] for full-text search predicates over any `DType::Utf8` column.
#[derive(Clone, Debug)]
pub struct FtsMatch;

impl ScalarFnVTable for FtsMatch {
    type Options = FtsLeafPred;

    fn id(&self) -> ScalarFnId {
        static ID: CachedId = CachedId::new("vortex.fts_match");
        *ID
    }

    fn arity(&self, _options: &Self::Options) -> Arity {
        Arity::Exact(1)
    }

    fn child_name(&self, _options: &Self::Options, child_idx: usize) -> ChildName {
        match child_idx {
            0 => ChildName::from("text"),
            _ => unreachable!("Invalid child index {child_idx} for FtsMatch"),
        }
    }

    fn return_dtype(&self, _options: &Self::Options, arg_dtypes: &[DType]) -> VortexResult<DType> {
        match &arg_dtypes[0] {
            DType::Utf8(_) => Ok(DType::Bool(Nullability::NonNullable)),
            other => vortex_bail!("fts_match requires Utf8, got {other}"),
        }
    }

    fn supports(
        &self,
        _supports: SupportsFn<'_>,
        _options: &Self::Options,
        args: &[DType],
    ) -> bool {
        matches!(args, [DType::Utf8(_)])
    }

    fn is_infallible(&self, pred: &Self::Options) -> bool {
        match pred {
            FtsLeafPred::TokenRegex(pat) => Regex::new(&format!("^(?:{pat})$")).is_ok(),
            _ => true,
        }
    }

    fn execute(
        &self,
        pred: &Self::Options,
        args: &dyn ExecutionArgs,
        ctx: &mut ExecutionCtx,
    ) -> VortexResult<ArrayRef> {
        let input = args.get(0)?;
        let re = match pred {
            FtsLeafPred::TokenRegex(pat) => Some(Regex::new(&format!("^(?:{pat})$")).map_err(|e| {
                vortex::error::vortex_err!("Invalid regex {pat:?}: {e}")
            })?),
            _ => None,
        };
        if let Some(scalar) = input.as_constant() {
            let matched = scalar
                .as_utf8()
                .value()
                .is_some_and(|s| eval_fts_leaf_str(s.as_str(), pred, re.as_ref()));
            return Ok(ConstantArray::new(matched, args.row_count()).into_array());
        }
        let vbv = input.execute::<VarBinViewArray>(ctx)?;
        let bits = BitBuffer::collect_bool(vbv.len(), |i| {
            vbv.is_valid(i, ctx).unwrap_or(false)
                && std::str::from_utf8(vbv.bytes_at(i).as_slice())
                    .is_ok_and(|s| eval_fts_leaf_str(s, pred, re.as_ref()))
        });
        Ok(BoolArray::from(bits).into_array())
    }
}

/// Helper to create a Vortex [`Expression`] applying `FtsMatch(pred)` to `col_expr`.
pub fn fts_match_expr(pred: FtsLeafPred, col_expr: Expression) -> Expression {
    FtsMatch.new_expr(pred, [col_expr])
}

// ---------------------------------------------------------------------------
// DataFusion ScalarUDFs (`sb_term`, `sb_all`, `sb_any`, `sb_phrase`,
// `sb_prefix`, `sb_suffix`, `sb_infix`, `sb_token_re`)
// ---------------------------------------------------------------------------

fn extract_str_scalar(sv: &ScalarValue) -> DFResult<String> {
    match sv {
        ScalarValue::Utf8(Some(s))
        | ScalarValue::Utf8View(Some(s))
        | ScalarValue::LargeUtf8(Some(s)) => Ok(s.to_lowercase()),
        other => Err(DataFusionError::Plan(format!(
            "Expected non-null string literal argument, got {other:?}"
        ))),
    }
}

fn extract_str_list_scalar(sv: &ScalarValue) -> DFResult<Vec<String>> {
    match sv {
        ScalarValue::List(arr) => {
            let values = arr.values();
            let mut out = Vec::with_capacity(values.len());
            if let Some(sa) = values.as_string_opt::<i32>() {
                for i in 0..sa.len() {
                    if !sa.is_null(i) {
                        out.push(sa.value(i).to_lowercase());
                    }
                }
            } else if let Some(sva) = values.as_string_view_opt() {
                for i in 0..sva.len() {
                    if !sva.is_null(i) {
                        out.push(sva.value(i).to_lowercase());
                    }
                }
            } else if let Some(la) = values.as_string_opt::<i64>() {
                for i in 0..la.len() {
                    if !la.is_null(i) {
                        out.push(la.value(i).to_lowercase());
                    }
                }
            } else {
                return Err(DataFusionError::Plan(format!(
                    "Expected string list element type, got {:?}",
                    values.data_type()
                )));
            }
            Ok(out)
        }
        ScalarValue::Utf8(Some(s))
        | ScalarValue::Utf8View(Some(s))
        | ScalarValue::LargeUtf8(Some(s)) => Ok(vec![s.to_lowercase()]),
        other => Err(DataFusionError::Plan(format!(
            "Expected string or list-of-strings literal, got {other:?}"
        ))),
    }
}

fn extract_literal_terms(args: &[PhysicalExprRef]) -> DFResult<Option<Vec<String>>> {
    if args.is_empty() {
        return Ok(None);
    }
    let mut out = Vec::new();
    for arg in args {
        let Some(lit) = arg.downcast_ref::<df_expr::Literal>() else {
            return Ok(None);
        };
        out.extend(extract_str_list_scalar(lit.value())?);
    }
    Ok(Some(out))
}

fn eval_udf_columnar(text_arg: &ColumnarValue, pred: &FtsLeafPred) -> DFResult<ColumnarValue> {
    let re = match pred {
        FtsLeafPred::TokenRegex(pat) => Some(
            Regex::new(&format!("^(?:{pat})$"))
                .map_err(|e| DataFusionError::Execution(format!("Invalid regex {pat:?}: {e}")))?,
        ),
        _ => None,
    };
    match text_arg {
        ColumnarValue::Scalar(sv) => {
            let matched = match sv {
                ScalarValue::Utf8(Some(s))
                | ScalarValue::Utf8View(Some(s))
                | ScalarValue::LargeUtf8(Some(s)) => eval_fts_leaf_str(s, pred, re.as_ref()),
                _ => false,
            };
            Ok(ColumnarValue::Scalar(ScalarValue::Boolean(Some(matched))))
        }
        ColumnarValue::Array(arr) => {
            let out: BooleanArray = if let Some(sa) = arr.as_string_opt::<i32>() {
                (0..sa.len())
                    .map(|i| {
                        Some(!sa.is_null(i) && eval_fts_leaf_str(sa.value(i), pred, re.as_ref()))
                    })
                    .collect()
            } else if let Some(sva) = arr.as_string_view_opt() {
                (0..sva.len())
                    .map(|i| {
                        Some(!sva.is_null(i) && eval_fts_leaf_str(sva.value(i), pred, re.as_ref()))
                    })
                    .collect()
            } else if let Some(la) = arr.as_string_opt::<i64>() {
                (0..la.len())
                    .map(|i| {
                        Some(!la.is_null(i) && eval_fts_leaf_str(la.value(i), pred, re.as_ref()))
                    })
                    .collect()
            } else {
                return Err(DataFusionError::Execution(format!(
                    "FTS UDF expects string array, got {:?}",
                    arr.data_type()
                )));
            };
            Ok(ColumnarValue::Array(Arc::new(out)))
        }
    }
}

macro_rules! define_single_arg_fts_udf {
    ($struct_name:ident, $sql_name:literal, $make_pred:expr) => {
        #[derive(Debug, PartialEq, Eq, Hash)]
        pub struct $struct_name {
            signature: Signature,
        }

        impl $struct_name {
            pub fn new() -> Self {
                Self {
                    signature: Signature::any(2, Volatility::Immutable),
                }
            }
        }

        impl ScalarUDFImpl for $struct_name {
            fn name(&self) -> &str {
                $sql_name
            }
            fn signature(&self) -> &Signature {
                &self.signature
            }
            fn return_type(&self, _arg_types: &[DataType]) -> DFResult<DataType> {
                Ok(DataType::Boolean)
            }
            fn invoke_with_args(&self, args: ScalarFunctionArgs) -> DFResult<ColumnarValue> {
                let ColumnarValue::Scalar(sv) = &args.args[1] else {
                    return Err(DataFusionError::Execution(format!(
                        "{} second argument must be a literal",
                        $sql_name
                    )));
                };
                let pat = extract_str_scalar(sv)?;
                let pred = ($make_pred)(pat);
                eval_udf_columnar(&args.args[0], &pred)
            }
        }
    };
}

macro_rules! define_multi_term_fts_udf {
    ($struct_name:ident, $sql_name:literal, $variant:ident) => {
        #[derive(Debug, PartialEq, Eq, Hash)]
        pub struct $struct_name {
            signature: Signature,
        }

        impl $struct_name {
            pub fn new() -> Self {
                Self {
                    signature: Signature::variadic_any(Volatility::Immutable),
                }
            }
        }

        impl ScalarUDFImpl for $struct_name {
            fn name(&self) -> &str {
                $sql_name
            }
            fn signature(&self) -> &Signature {
                &self.signature
            }
            fn return_type(&self, _arg_types: &[DataType]) -> DFResult<DataType> {
                Ok(DataType::Boolean)
            }
            fn invoke_with_args(&self, args: ScalarFunctionArgs) -> DFResult<ColumnarValue> {
                let mut terms = Vec::new();
                for arg in &args.args[1..] {
                    let ColumnarValue::Scalar(sv) = arg else {
                        return Err(DataFusionError::Execution(format!(
                            "{} term arguments must be literals",
                            $sql_name
                        )));
                    };
                    terms.extend(extract_str_list_scalar(sv)?);
                }
                let pred = FtsLeafPred::$variant(terms);
                eval_udf_columnar(&args.args[0], &pred)
            }
        }
    };
}

define_single_arg_fts_udf!(SbTermUdf, "sb_term", FtsLeafPred::Term);
define_single_arg_fts_udf!(SbPhraseUdf, "sb_phrase", |s: String| {
    let mut words = Vec::new();
    tokenize_with_positions(&s, |tok, _| words.push(tok.to_owned()));
    FtsLeafPred::Phrase(words)
});
define_single_arg_fts_udf!(SbPrefixUdf, "sb_prefix", FtsLeafPred::Prefix);
define_single_arg_fts_udf!(SbSuffixUdf, "sb_suffix", FtsLeafPred::Suffix);
define_single_arg_fts_udf!(SbInfixUdf, "sb_infix", FtsLeafPred::Infix);
define_single_arg_fts_udf!(SbTokenReUdf, "sb_token_re", FtsLeafPred::TokenRegex);
define_multi_term_fts_udf!(SbAllUdf, "sb_all", All);
define_multi_term_fts_udf!(SbAnyUdf, "sb_any", Any);

/// Register all 8 full-text search SQL UDFs on a DataFusion [`SessionContext`].
pub fn register_fts_udfs(ctx: &SessionContext) {
    ctx.register_udf(ScalarUDF::from(SbTermUdf::new()));
    ctx.register_udf(ScalarUDF::from(SbAllUdf::new()));
    ctx.register_udf(ScalarUDF::from(SbAnyUdf::new()));
    ctx.register_udf(ScalarUDF::from(SbPhraseUdf::new()));
    ctx.register_udf(ScalarUDF::from(SbPrefixUdf::new()));
    ctx.register_udf(ScalarUDF::from(SbSuffixUdf::new()));
    ctx.register_udf(ScalarUDF::from(SbInfixUdf::new()));
    ctx.register_udf(ScalarUDF::from(SbTokenReUdf::new()));
}

fn single_str_rule<U: datafusion_expr::ScalarUDFImpl + 'static>(
    make_pred: impl Fn(String) -> FtsLeafPred + Send + Sync + 'static,
) -> impl ConversionRule {
    scalar_udf::<U>(move |call: &ScalarFunctionExpr, _ctx| {
        if call.args().len() != 2 {
            return Ok(None);
        }
        let Some(lit) = call.args()[1].downcast_ref::<df_expr::Literal>() else {
            return Ok(None);
        };
        let pat = extract_str_scalar(lit.value())?;
        let pred = make_pred(pat);
        Ok(Some(ConversionStep::new(
            vec![Child::new(&call.args()[0])],
            move |mut children, _| Ok(Some(fts_match_expr(pred.clone(), children.remove(0)))),
        )))
    })
}

fn multi_term_rule<U: datafusion_expr::ScalarUDFImpl + 'static>(
    make_pred: impl Fn(Vec<String>) -> FtsLeafPred + Send + Sync + 'static,
) -> impl ConversionRule {
    scalar_udf::<U>(move |call: &ScalarFunctionExpr, _ctx| {
        if call.args().len() < 2 {
            return Ok(None);
        }
        let Some(terms) = extract_literal_terms(&call.args()[1..])? else {
            return Ok(None);
        };
        let pred = make_pred(terms);
        Ok(Some(ConversionStep::new(
            vec![Child::new(&call.args()[0])],
            move |mut children, _| Ok(Some(fts_match_expr(pred.clone(), children.remove(0)))),
        )))
    })
}

/// Add all 8 FTS DataFusion->Vortex expression conversion rules to a [`DefaultExpressionConverter`].
pub fn with_fts_expression_rules(
    converter: DefaultExpressionConverter,
) -> DefaultExpressionConverter {
    converter
        .with_rule(single_str_rule::<SbTermUdf>(FtsLeafPred::Term))
        .with_rule(single_str_rule::<SbPhraseUdf>(|s| {
            let mut words = Vec::new();
            tokenize_with_positions(&s, |tok, _| words.push(tok.to_owned()));
            FtsLeafPred::Phrase(words)
        }))
        .with_rule(single_str_rule::<SbPrefixUdf>(FtsLeafPred::Prefix))
        .with_rule(single_str_rule::<SbSuffixUdf>(FtsLeafPred::Suffix))
        .with_rule(single_str_rule::<SbInfixUdf>(FtsLeafPred::Infix))
        .with_rule(single_str_rule::<SbTokenReUdf>(FtsLeafPred::TokenRegex))
        .with_rule(multi_term_rule::<SbAllUdf>(FtsLeafPred::All))
        .with_rule(multi_term_rule::<SbAnyUdf>(FtsLeafPred::Any))
}
