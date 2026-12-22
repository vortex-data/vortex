// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! Untrusted wire-input fuzzing for IPC and protobuf boundaries.
//!
//! Feeds arbitrary and bit-flipped bytes into `vortex-ipc` message readers and protobuf
//! `Expr`/`Scalar`/`ScalarValue` deserializers, ensuring corrupt inputs return errors rather than
//! panicking or looping infinitely.

#![no_main]

use std::io::Cursor;

use arbitrary::Arbitrary;
use arbitrary::Error::IncorrectFormat;
use arbitrary::Unstructured;
use libfuzzer_sys::Corpus;
use libfuzzer_sys::fuzz_target;
use prost::Message as _;
use vortex::expr::Expression;
use vortex::expr::and;
use vortex::expr::eq;
use vortex::expr::get_item;
use vortex::expr::gt;
use vortex::expr::lit;
use vortex::expr::proto::ExprSerializeProtoExt;
use vortex::expr::root;
use vortex::ipc::messages::BufMessageReader;
use vortex::ipc::messages::DecoderMessage;
use vortex::ipc::messages::EncoderMessage;
use vortex::ipc::messages::MessageEncoder;
use vortex::ipc::messages::SyncMessageReader;
use vortex_array::Canonical;
use vortex_array::VortexSessionExecute;
use vortex_array::dtype::DType;
use vortex_array::dtype::Nullability;
use vortex_array::dtype::PType;
use vortex_array::proto::expr as pb_expr;
use vortex_array::proto::scalar as pb_scalar;
use vortex_array::scalar::Scalar;
use vortex_array::scalar::ScalarValue;
use vortex_array::scalar::arbitrary::random_scalar;
use vortex_fuzz::SESSION;
use vortex_fuzz::array::arbitrary_array;
use vortex_fuzz::init_tracing;

/// Upper bound on rows executed from decoded IPC arrays to avoid slow or large canonicalization in
/// fuzzing. `ArrayParts::decode` intentionally runs before this check so lazy deserializers still
/// see untrusted large `row_count` values and exercise their length/overflow validation.
const MAX_WIRE_ROWS: usize = 4096;
/// Upper bound on rows in generated IPC seed arrays so encoding stays fast and compact.
const MAX_SEED_IPC_ROWS: usize = 32;
/// Upper bound on IPC messages drained from an untrusted stream.
const MAX_IPC_STEPS: usize = 64;
/// Upper bound on raw untrusted payload length generated via [`Arbitrary`].
const MAX_RAW_PAYLOAD_LEN: usize = 4096;

#[derive(Debug)]
enum WireTarget {
    /// `vortex-ipc` message readers.
    Ipc,
    /// Protobuf `Expr` decoding.
    Expr,
    /// Protobuf `Scalar` decoding.
    Scalar,
    /// Protobuf `ScalarValue` decoding against the accompanying [`DType`].
    ScalarValue(DType),
}

impl<'a> Arbitrary<'a> for WireTarget {
    fn arbitrary(u: &mut Unstructured<'a>) -> arbitrary::Result<Self> {
        match u.int_in_range(0u8..=3)? {
            0 => Ok(Self::Ipc),
            1 => Ok(Self::Expr),
            2 => Ok(Self::Scalar),
            3 => Ok(Self::ScalarValue(u.arbitrary()?)),
            _ => unreachable!("range 0..=3"),
        }
    }
}

#[derive(Debug)]
struct FuzzWireSafety {
    target: WireTarget,
    payload: Vec<u8>,
}

impl<'a> Arbitrary<'a> for FuzzWireSafety {
    fn arbitrary(u: &mut Unstructured<'a>) -> arbitrary::Result<Self> {
        let target = WireTarget::arbitrary(u)?;
        let flip = bool::arbitrary(u)?;

        let payload = if flip {
            let seed = seed_bytes(&target, u)?;
            mutate_seed(&seed, u)?
        } else {
            let len = u.int_in_range(0usize..=MAX_RAW_PAYLOAD_LEN)?;
            let available = len.min(u.len());
            u.bytes(available)?.to_vec()
        };

        Ok(Self { target, payload })
    }
}

fn seed_bytes(target: &WireTarget, u: &mut Unstructured<'_>) -> arbitrary::Result<Vec<u8>> {
    match target {
        WireTarget::Ipc => seed_ipc_bytes(u),
        WireTarget::Expr => {
            let dtype: DType = u.arbitrary()?;
            let scalar = random_scalar(u, &dtype, &[])?;
            let expr = and(
                gt(get_item("a", root()), lit(scalar.clone())),
                eq(get_item("b", root()), lit(scalar)),
            );

            Ok(expr
                .serialize_proto()
                .map_err(|_| IncorrectFormat)?
                .encode_to_vec())
        }
        WireTarget::Scalar => {
            let dtype: DType = u.arbitrary()?;
            let scalar = random_scalar(u, &dtype, &[])?;

            Ok(scalar
                .to_proto()
                .map_err(|_| IncorrectFormat)?
                .encode_to_vec())
        }
        WireTarget::ScalarValue(dtype) => {
            let scalar = random_scalar(u, dtype, &[])?;

            Ok(ScalarValue::to_proto_bytes(scalar.value()))
        }
    }
}

fn seed_ipc_bytes(u: &mut Unstructured<'_>) -> arbitrary::Result<Vec<u8>> {
    let array = arbitrary_array(u, 0..=MAX_SEED_IPC_ROWS)?;
    let mut encoder = MessageEncoder::new(SESSION.clone());
    let mut bytes = Vec::new();

    for buf in encoder
        .encode(EncoderMessage::DType(array.dtype()))
        .map_err(|_| IncorrectFormat)?
    {
        bytes.extend_from_slice(buf.as_ref());
    }

    for buf in encoder
        .encode(EncoderMessage::Array(&array))
        .map_err(|_| IncorrectFormat)?
    {
        bytes.extend_from_slice(buf.as_ref());
    }

    Ok(bytes)
}

fn mutate_seed(seed: &[u8], u: &mut Unstructured<'_>) -> arbitrary::Result<Vec<u8>> {
    let mut bytes = seed.to_vec();
    if !bytes.is_empty() {
        let flips = u.int_in_range(1usize..=8)?;
        for _ in 0..flips {
            let idx = u.choose_index(bytes.len())?;
            let bit = u.int_in_range(0u8..=7)?;
            bytes[idx] ^= 1u8 << bit;
        }
        if u.arbitrary::<bool>()? {
            let new_len = u.int_in_range(0usize..=bytes.len())?;
            bytes.truncate(new_len);
        }
    }
    Ok(bytes)
}

/// Exercise the selected wire boundary with untrusted bytes.
///
/// Corrupt inputs must return `Err` cleanly rather than panicking or looping infinitely.
fn run_wire_safety(input: FuzzWireSafety) {
    match input.target {
        WireTarget::Ipc => fuzz_ipc_bytes(&input.payload),
        WireTarget::Expr => fuzz_expr_proto_bytes(&input.payload),
        WireTarget::Scalar => fuzz_scalar_proto_bytes(&input.payload),
        WireTarget::ScalarValue(dtype) => fuzz_scalar_value_proto_bytes(&input.payload, &dtype),
    }
}

fn decode_ipc_message(msg: DecoderMessage, current_dtype: &mut DType) {
    match msg {
        DecoderMessage::DType(fb_dtype) => {
            if let Ok(dtype) = DType::from_flatbuffer(fb_dtype, &SESSION) {
                *current_dtype = dtype;
            }
        }
        DecoderMessage::Array((parts, ctx, row_count)) => {
            if let Ok(array) = parts.decode(current_dtype, row_count, &ctx, &SESSION)
                && row_count <= MAX_WIRE_ROWS
            {
                let mut exec_ctx = SESSION.create_execution_ctx();
                drop(array.execute::<Canonical>(&mut exec_ctx));
            }
        }
        DecoderMessage::Buffer(_) => {}
    }
}

/// Feed untrusted bytes into `vortex-ipc` message readers with a bounded step drain.
fn fuzz_ipc_bytes(bytes: &[u8]) {
    let mut current_dtype = DType::Primitive(PType::I32, Nullability::Nullable);
    for item in BufMessageReader::new(bytes).take(MAX_IPC_STEPS) {
        match item {
            Ok(msg) => decode_ipc_message(msg, &mut current_dtype),
            Err(_) => break,
        }
    }

    let mut sync_dtype = DType::Primitive(PType::I32, Nullability::Nullable);
    for item in SyncMessageReader::new(Cursor::new(bytes)).take(MAX_IPC_STEPS) {
        match item {
            Ok(msg) => decode_ipc_message(msg, &mut sync_dtype),
            Err(_) => break,
        }
    }
}

/// Feed untrusted bytes into protobuf `Expr` decoding and [`Expression::from_proto`].
fn fuzz_expr_proto_bytes(bytes: &[u8]) {
    if let Ok(proto) = pb_expr::Expr::decode(bytes) {
        drop(Expression::from_proto(&proto, &SESSION));
    }
}

fn fuzz_scalar_proto_bytes(bytes: &[u8]) {
    if let Ok(proto) = pb_scalar::Scalar::decode(bytes) {
        drop(Scalar::from_proto(&proto, &SESSION));
    }
}

fn fuzz_scalar_value_proto_bytes(bytes: &[u8], dtype: &DType) {
    drop(ScalarValue::from_proto_bytes(bytes, dtype, &SESSION));
}

fuzz_target!(
    init: init_tracing(),
    |input: FuzzWireSafety| -> Corpus {
    run_wire_safety(input);
    Corpus::Keep
});
