// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! Elias-Fano and unary encodings for integers.
//!
//! [`Unary`] stores a non-nullable unsigned column as one bit array, writing each value in unary.
//! It takes `len + num_ones` bits, where `num_ones` is the sum of the values, so it suits small
//! values in any order. It is also meant to hold the bucket counts of [`EliasFano`].
//!
//! [`EliasFano`] stores a sorted, non-nullable unsigned column as two children: the number of
//! values in each bucket of high bits, and the low bits of each value. [`elias_fano_encode`]
//! leaves both uncompressed, and the EF scheme in `vortex-btrblocks` encodes them as [`Unary`] and
//! `BitPacked`.
//!
//! None of these encodings is in a file edition or registered by `vortex-file`, so the default
//! writers reject them for now. [`initialize`] registers them in a session.
#![deny(missing_docs)]

use vortex_array::session::SessionRegisterExt;
use vortex_session::VortexSession;

mod elias_fano;
pub use elias_fano::EliasFano;
pub use elias_fano::EliasFanoArray;
pub use elias_fano::EliasFanoArrayExt;
pub use elias_fano::EliasFanoArraySlotsExt;
pub use elias_fano::EliasFanoData;
pub use elias_fano::elias_fano_encode;
pub use elias_fano::elias_fano_lower_bits;

mod unary;
pub use unary::Unary;
pub use unary::UnaryArray;
pub use unary::UnaryData;
pub use unary::unary_encode;

/// Register this crate's encodings in `session`.
pub fn initialize(session: &VortexSession) {
    session.register_array(EliasFano, EliasFano);
    session.register_array(Unary, Unary);
}

#[cfg(test)]
static SESSION: std::sync::LazyLock<VortexSession> = std::sync::LazyLock::new(|| {
    let session = VortexSession::empty();
    initialize(&session);
    vortex_aggregates::initialize(&session);
    session
});

#[cfg(test)]
mod test_support;
