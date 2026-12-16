// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! Convert Substrait extended expressions to Vortex expressions with PyArrow filter semantics.
//!
//! The input uses URI-based extension declarations, as emitted by PyArrow's
//! `Expression.to_substrait`. Use [`decode`] for serialized bytes or [`from_substrait`]
//! for an existing [`ExtendedExpression`]. Both preserve the order of the references.
//!
//! Building the Substrait bindings requires `protoc` on the build host. Decoding
//! requires neither a Python interpreter nor a protobuf compiler.

#![deny(missing_docs)]

mod expression;
mod literal;
mod types;

use std::collections::BTreeMap;

use prost::Message;
use substrait::proto::ExtendedExpression;
use substrait::proto::NamedStruct;
use substrait::proto::expression::Literal;
use substrait::proto::expression_reference::ExprType;
use substrait::proto::extensions::simple_extension_declaration::MappingType;
use vortex_array::scalar::Scalar;
use vortex_error::VortexError;
use vortex_error::VortexResult;
use vortex_error::vortex_bail;
use vortex_error::vortex_ensure;
use vortex_error::vortex_err;
use vortex_expr::Expression;

/// An input feature without a Vortex translation. Bindings can distinguish this
/// error source from malformed protobufs and invalid literal values.
#[derive(Debug, thiserror::Error)]
#[error("Unsupported Substrait {0}")]
pub struct Unsupported(String);

fn unsupported(feature: impl Into<String>) -> VortexError {
    VortexError::external(Unsupported(feature.into()))
}

/// Decode a serialized `ExtendedExpression` in reference order.
pub fn decode(data: &[u8]) -> VortexResult<Vec<Expression>> {
    from_substrait(&ExtendedExpression::decode(data)?)
}

/// Translate a decoded Substrait message, resolving each extension by its declared anchor.
pub fn from_substrait(message: &ExtendedExpression) -> VortexResult<Vec<Expression>> {
    let decoder = Decoder::new(message)?;
    message
        .referred_expr
        .iter()
        .map(|reference| match &reference.expr_type {
            Some(ExprType::Expression(expr)) => decoder.expression(expr),
            Some(ExprType::Measure(_)) => Err(unsupported("aggregate measure")),
            None => vortex_bail!("Missing Substrait expression reference"),
        })
        .collect()
}

/// Decode a standalone serialized `Expression.Literal` without extension declarations.
pub fn decode_literal(data: &[u8]) -> VortexResult<Scalar> {
    Decoder::default().literal(&Literal::decode(data)?)
}

#[derive(Default)]
struct Decoder<'a> {
    base: Option<&'a NamedStruct>,
    functions: BTreeMap<u32, (&'a str, &'a str)>,
    types: BTreeMap<u32, &'a str>,
    variations: BTreeMap<u32, &'a str>,
}

impl<'a> Decoder<'a> {
    fn new(message: &'a ExtendedExpression) -> VortexResult<Self> {
        let mut decoder = Self {
            base: message.base_schema.as_ref(),
            ..Self::default()
        };
        let mut uris = BTreeMap::new();
        for uri in &message.extension_uris {
            vortex_ensure!(
                uris.insert(uri.extension_uri_anchor, uri.uri.as_str())
                    .is_none(),
                "Duplicate Substrait URI anchor"
            );
        }
        for extension in &message.extensions {
            let duplicate = match &extension.mapping_type {
                Some(MappingType::ExtensionFunction(f)) => {
                    let uri = uris.get(&f.extension_uri_reference).ok_or_else(|| {
                        vortex_err!("Unknown Substrait URI anchor {}", f.extension_uri_reference)
                    })?;
                    decoder
                        .functions
                        .insert(f.function_anchor, (*uri, &f.name))
                        .is_some()
                }
                Some(MappingType::ExtensionType(t)) => {
                    decoder.types.insert(t.type_anchor, &t.name).is_some()
                }
                Some(MappingType::ExtensionTypeVariation(v)) => decoder
                    .variations
                    .insert(v.type_variation_anchor, &v.name)
                    .is_some(),
                None => vortex_bail!("Missing Substrait extension declaration"),
            };
            vortex_ensure!(!duplicate, "Duplicate Substrait extension anchor");
        }
        Ok(decoder)
    }
}

#[cfg(test)]
mod tests;
