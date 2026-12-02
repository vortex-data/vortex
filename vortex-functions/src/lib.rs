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
use vortex_array::scalar_fn::session::ScalarFnSessionExt;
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
    session
        .kernels()
        .register_scalar_fn_supports(strpos::Strpos);
    session
        .kernels()
        .register_scalar_fn_supports(byte_length::ByteLength);
    let scalar_fns = session.scalar_fns();
    scalar_fns.register(byte_length::ByteLength);
    scalar_fns.register(case_when::CaseWhen);
    scalar_fns.register(change_time_unit::ChangeTimeUnit);
    scalar_fns.register(convert_time_zone::ConvertTimeZone);
    scalar_fns.register(date_to_timestamp::DateToTimestamp);
    scalar_fns.register(ext_storage::ExtStorage);
    scalar_fns.register(is_nan::IsNan);
    scalar_fns.register(is_null::IsNull);
    scalar_fns.register(list_length::ListLength);
    scalar_fns.register(list_sum::ListSum);
    scalar_fns.register(lower::Lower);
    scalar_fns.register(merge::Merge);
    scalar_fns.register(replace_time_zone::ReplaceTimeZone);
    scalar_fns.register(select::Select);
    scalar_fns.register(strpos::Strpos);
    scalar_fns.register(timestamp_to_date::TimestampToDate);
    scalar_fns.register(timestamp_to_time::TimestampToTime);
    scalar_fns.register(variant_pack::VariantPack);
    session
        .kernels()
        .register_scalar_fn_supports(change_time_unit::ChangeTimeUnit);
    session
        .kernels()
        .register_scalar_fn_supports(timestamp_to_time::TimestampToTime);
    session
        .kernels()
        .register_scalar_fn_supports(replace_time_zone::ReplaceTimeZone);
    session
        .kernels()
        .register_scalar_fn_supports(timestamp_to_date::TimestampToDate);
    session
        .kernels()
        .register_scalar_fn_supports(convert_time_zone::ConvertTimeZone);
    session
        .kernels()
        .register_scalar_fn_supports(date_to_timestamp::DateToTimestamp);
    session.kernels().register_scalar_fn_supports(is_nan::IsNan);
    session.kernels().register_scalar_fn_supports(lower::Lower);
    session.kernels().register_scalar_fn_supports(merge::Merge);
    session
        .kernels()
        .register_scalar_fn_supports(is_null::IsNull);
    session
        .kernels()
        .register_scalar_fn_supports(list_length::ListLength);
    session
        .kernels()
        .register_scalar_fn_supports(select::Select);
    session
        .kernels()
        .register_scalar_fn_supports(list_sum::ListSum);
    session
        .kernels()
        .register_scalar_fn_supports(ext_storage::ExtStorage);
    // Pruning builds `LowerBound` against this session, though it is not serializable.
    session
        .kernels()
        .register_scalar_fn_supports(lower_bound::LowerBound);
    session
        .kernels()
        .register_scalar_fn_supports(case_when::CaseWhen);
    session
        .kernels()
        .register_scalar_fn_supports(variant_pack::VariantPack);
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
