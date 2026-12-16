// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

use prost::Message;
use substrait::proto::Expression;
use substrait::proto::ExpressionReference;
use substrait::proto::ExtendedExpression;
use substrait::proto::FunctionArgument;
use substrait::proto::expression::Literal;
use substrait::proto::expression::RexType;
use substrait::proto::expression::ScalarFunction;
use substrait::proto::expression::literal::LiteralType;
use substrait::proto::expression_reference::ExprType;
use substrait::proto::extensions::SimpleExtensionDeclaration;
use substrait::proto::extensions::SimpleExtensionUri;
use substrait::proto::extensions::simple_extension_declaration::ExtensionFunction;
use substrait::proto::extensions::simple_extension_declaration::MappingType;
use substrait::proto::function_argument::ArgType;
use vortex_error::VortexResult;
use vortex_expr::lit;
use vortex_expr::not;

use crate::decode;

#[test]
fn decode_sparse_anchors_and_multiple_references() -> VortexResult<()> {
    let value = Expression {
        rex_type: Some(RexType::Literal(Literal {
            literal_type: Some(LiteralType::Boolean(true)),
            ..Default::default()
        })),
    };
    let call = ScalarFunction {
        function_reference: 42,
        arguments: vec![FunctionArgument {
            arg_type: Some(ArgType::Value(value.clone())),
        }],
        ..Default::default()
    };
    let negated = Expression {
        rex_type: Some(RexType::ScalarFunction(call)),
    };
    let message = ExtendedExpression {
        extension_uris: vec![SimpleExtensionUri {
            extension_uri_anchor: 7,
            uri: "https://github.com/substrait-io/substrait/blob/main/extensions/functions_boolean.yaml".into(),
        }],
        extensions: vec![SimpleExtensionDeclaration {
            mapping_type: Some(MappingType::ExtensionFunction(ExtensionFunction {
                extension_uri_reference: 7,
                function_anchor: 42,
                name: "not".into(),
            })),
        }],
        referred_expr: [negated, value]
            .into_iter()
            .map(|expr| ExpressionReference {
                expr_type: Some(ExprType::Expression(expr)),
                ..Default::default()
            })
            .collect(),
        ..Default::default()
    };

    assert_eq!(
        decode(&message.encode_to_vec())?,
        [not(lit(true)), lit(true)]
    );
    Ok(())
}
