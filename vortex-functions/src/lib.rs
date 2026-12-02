// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! Scalar functions built on the vortex-array scalar function framework that the core array
//! crate does not itself depend on.
//!
//! The scalar functions that canonical arrays, validity, the optimizer and expression analysis
//! rely on (cast, fill_null, mask, binary operators, get_item, pack, literal, ...) live in
//! `vortex_array::scalar_fn::builtin`. This crate holds struct projection and merging ([`select`],
//! [`merge`]), null checks ([`is_null`]), conditionals
//! ([`case_when`], [`zip`]), list functions ([`list_length`], [`list_sum`], [`list_transform`]),
//! [`byte_length`], [`ext_storage`] and [`replace_time_zone`], string functions ([`lower`],
//! [`strpos`]), string and range predicates ([`like`], [`between`], [`list_contains`],
//! [`is_nan`]) and the scan-time [`dynamic`] and
//! [`dynamic_expression`] functions, whose value changes during a scan, along with their
//! expression constructors in [`expr`] and their statistics-based [`pruning`] rewrites.
//!
//! Call [`initialize`] to register them with a session.

use vortex_array::optimizer::kernels::ArrayKernelsExt;
use vortex_array::scalar_fn::ScalarFnId;
use vortex_array::scalar_fn::ScalarFnVTable;
use vortex_array::scalar_fn::builtin::get_item::GetItem;
use vortex_array::scalar_fn::builtin::literal::Literal;
use vortex_array::session::SessionRegisterExt;
use vortex_session::VortexSession;

pub mod between;
pub mod builtins;
pub mod byte_length;
pub mod case_when;
pub mod change_time_unit;
pub mod convert_time_zone;
pub mod date_to_timestamp;
pub mod dynamic;
pub mod dynamic_expression;
pub mod expr;
pub mod ext_storage;
mod field;
mod fill_null;
pub mod is_nan;
pub mod is_null;
pub mod like;
pub mod list_contains;
pub mod list_length;
pub mod list_sum;
pub mod list_transform;
pub mod lower;
pub mod lower_bound;
pub mod merge;
pub mod pruning;
pub mod replace_time_zone;
pub mod select;
pub mod strpos;
pub mod timestamp_to_date;
pub mod timestamp_to_time;
pub mod variant_get;
pub mod variant_pack;
pub mod zip;

#[cfg(test)]
mod tests;

/// Register this crate's scalar functions with the given session.
pub fn initialize(session: &VortexSession) {
    between::initialize(session);
    fill_null::initialize(session);
    like::initialize(session);
    list_contains::initialize(session);
    variant_get::initialize(session);
    zip::initialize(session);
    pruning::initialize(session);
    session.register_scalar_fn(byte_length::ByteLength);
    session.register_scalar_fn(case_when::CaseWhen);
    session.register_scalar_fn(change_time_unit::ChangeTimeUnit);
    session.register_scalar_fn(convert_time_zone::ConvertTimeZone);
    session.register_scalar_fn(date_to_timestamp::DateToTimestamp);
    session.register_scalar_fn(ext_storage::ExtStorage);
    session.register_scalar_fn(is_nan::IsNan);
    session.register_scalar_fn(is_null::IsNull);
    session.register_scalar_fn(list_length::ListLength);
    session.register_scalar_fn(list_sum::ListSum);
    session.register_scalar_fn(lower::Lower);
    session.register_scalar_fn(merge::Merge);
    session.register_scalar_fn(replace_time_zone::ReplaceTimeZone);
    session.register_scalar_fn(select::Select);
    session.register_scalar_fn(strpos::Strpos);
    session.register_scalar_fn(timestamp_to_date::TimestampToDate);
    session.register_scalar_fn(timestamp_to_time::TimestampToTime);
    session.register_scalar_fn(variant_pack::VariantPack);
    // Pruning builds `LowerBound` against this session, though it is not serializable.
    session
        .kernels()
        .register_scalar_fn(lower_bound::LowerBound);
    // Built at runtime rather than deserialized, so registered only to execute.
    session
        .kernels()
        .register_scalar_fn(list_transform::ListTransform);
    session
        .kernels()
        .register_scalar_fn(dynamic::DynamicComparison);
    session
        .kernels()
        .register_scalar_fn(dynamic_expression::DynamicExpression);
}

/// A scalar function has a negative cost if applying it to an array and
/// canonicalizing is cheaper than canonicalizing an array and applying it.
///
/// Example of negative cost expressions are byte_length(), ext_storage(), and get_item() since
/// they don't depend on input size.
///
/// Example of non-negative cost expression is like() as it's linear over
/// individual input.
pub fn is_negative_cost(id: ScalarFnId) -> bool {
    id == ScalarFnVTable::id(&byte_length::ByteLength)
        || id == ScalarFnVTable::id(&ext_storage::ExtStorage)
        || id == ScalarFnVTable::id(&GetItem)
        || id == ScalarFnVTable::id(&Literal)
}
