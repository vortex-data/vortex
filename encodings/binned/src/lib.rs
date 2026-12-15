// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! Numeric encoding with a non-nullable byte child for bin IDs and four interleaved
//! streams of residual bits. Integers can use implicit power-of-two bins or learned
//! bins. Floats use learned bins over an order-preserving integer representation.

mod array;

pub use array::BinTable;
pub use array::BinnedData;
pub use binned::DEFAULT_BLOCK_SIZE as DEFAULT_BINNED_BLOCK_SIZE;
