// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! Loading expressions written with the legacy `vortex.binary` function.

use std::sync::LazyLock;

use prost::Message;
use vortex_array::proto::expr as pb;
use vortex_array::proto::expr::binary_opts::BinaryOp;
use vortex_error::VortexExpect;
use vortex_error::VortexResult;
use vortex_session::VortexSession;

use crate::Expression;
use crate::proto::ExprSerializeProtoExt;
use crate::root;

static SESSION: LazyLock<VortexSession> = LazyLock::new(VortexSession::empty);

/// Each operator of the legacy `vortex.binary` function loads as the function that now owns
/// it, and serializes again with the id of that function.
#[test]
fn legacy_binary_loads_as_the_new_function() -> VortexResult<()> {
    let cases = [
        (BinaryOp::Eq, "vortex.compare", "="),
        (BinaryOp::NotEq, "vortex.compare", "!="),
        (BinaryOp::Gt, "vortex.compare", ">"),
        (BinaryOp::Gte, "vortex.compare", ">="),
        (BinaryOp::Lt, "vortex.compare", "<"),
        (BinaryOp::Lte, "vortex.compare", "<="),
        (BinaryOp::And, "vortex.boolean", "and"),
        (BinaryOp::Or, "vortex.boolean", "or"),
        (BinaryOp::Add, "vortex.numeric", "+"),
        (BinaryOp::Sub, "vortex.numeric", "-"),
        (BinaryOp::Mul, "vortex.numeric", "*"),
        (BinaryOp::Div, "vortex.numeric", "/"),
    ];
    let operand = root().serialize_proto()?;

    for (op, expected_id, expected_operator) in cases {
        let legacy = pb::Expr {
            id: "vortex.binary".to_string(),
            metadata: Some(pb::BinaryOpts { op: op.into() }.encode_to_vec()),
            children: vec![operand.clone(), operand.clone()],
        };

        let expr = Expression::from_proto(&legacy, &SESSION)?;
        let scalar_fn = expr.as_scalar().vortex_expect("a scalar function");
        assert_eq!(scalar_fn.id().as_ref(), expected_id);
        assert_eq!(scalar_fn.options().to_string(), expected_operator);

        let written = expr.serialize_proto()?;
        assert_eq!(written.id, expected_id);
        assert_eq!(Expression::from_proto(&written, &SESSION)?, expr);
    }

    Ok(())
}
