// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

#![deny(missing_docs)]

//! Generic bit-splitting encoding for primitive and wide decimal arrays (`vortex.bit_split`).
//!
//! A [`BitSplitArray`] decomposes each element's raw bit pattern into two or more independently
//! compressed child arrays:
//!
//! - **Primitive arrays**: after an optional cyclic left rotation, the unsigned bit pattern is
//!   split into parts with positive bit widths summing to `ptype.bit_width()`:
//!   ```text
//!   rotated = raw_bits.rotate_left(rotate_left)
//!   rotated = (part[0] << shift[0]) | (part[1] << shift[1]) | ... | part[k - 1]
//!   ```
//!   Each part `i` is stored in the narrowest unsigned integer
//!   [`PType`](vortex_array::dtype::PType) that fits `part_bit_widths[i]` bits (`u8` for `1..=8`,
//!   `u16` for `9..=16`, `u32` for `17..=32`, `u64` for `33..=64`).
//! - **Wide decimal arrays (`i128` / `i256`)**: with `rotate_left = 0` and 64-bit word widths
//!   (`[64, 64]`, `[64, 64, 64]`, or `[64, 64, 64, 64]`), slot 0 holds the signed `i64` most
//!   significant word (optionally narrowed via [`Widen`](vortex_array::arrays::Widen)) and
//!   slots `1..` hold non-nullable `u64` lower words ordered most significant first. Reassembly
//!   sign-extends slot 0 to the decimal's canonical width and shifts in each lower word.
//!
//! In both modes, slot 0 carries the array's nullability and validity; all remaining parts are
//! non-nullable.
//!
//! Rotating by 1 bit left on IEEE-754 floats (or raw BF16 `u16` bit patterns) moves the sign bit
//! next to the mantissa so the exponent sits contiguously in the most significant part, while
//! keeping `+0.0` at `(0, 0)`. This unifies ALP-RD float splits, wide decimal byte-part splits,
//! exponent/sign-mantissa float splits (e.g. VXG3/VXB1/VXF1), byte-stream-split (`rotate_left = 0`,
//! `[8, 8, ...]`), and general integer bit-field splits under a single zero-buffer Vortex encoding.
//!
//! The encoding is a member of the `unstable` edition: its wire format may change. Register it
//! with [`initialize`].

mod array;
mod block;
mod compute;
mod decimal;
mod layout;
mod plugin;
mod rules;
mod split;

#[cfg(test)]
mod prop_tests;

pub use array::BitSplit;
pub use array::BitSplitArray;
pub use array::BitSplitArrayExt;
pub use array::BitSplitArraySlotsExt;
pub use array::BitSplitData;
pub use array::BitSplitSlots;
pub use layout::BitSplitLayout;
pub use layout::max_decimal_lower_parts;
pub use layout::part_ptype;
pub use plugin::BitSplitMetadata;
pub use plugin::bit_split_id;
use vortex_aggregates::is_constant::IsConstant;
use vortex_array::ArrayVTable;
use vortex_array::aggregate_fn::AggregateFnVTable;
use vortex_array::aggregate_fn::session::AggregateFnSessionExt;
use vortex_array::session::SessionRegisterExt;
use vortex_session::VortexSession;

/// Registers the `vortex.bit_split` encoding, its parent rules, compute kernels, and
/// `is_constant` aggregate kernel in `session`.
pub fn initialize(session: &VortexSession) {
    session.register_array(BitSplit, BitSplit);
    compute::initialize(session);
    session.aggregate_fns().register_aggregate_kernel(
        BitSplit.id(),
        Some(IsConstant.id()),
        &compute::is_constant::BitSplitIsConstantKernel,
    );
}
