// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

#![deny(missing_docs)]

//! A library for working with custom aligned buffers of sized values.
//!
//! The `vortex-buffer` crate supports zero-copy cloning and slicing with a custom allocator and
//! runtime alignment.
//!
//! * `Buffer<T>` and `BufferMut<T>` provide immutable and mutable typed buffers.
//! * `ByteBuffer` and `ByteBufferMut` are type aliases for `u8` buffers.
//! * `BufferString` is a wrapper around a `ByteBuffer` that enforces utf-8 encoding.
//! * `ConstBuffer<T, const A: usize>` provides similar functionality to `Buffer<T>` except with a
//!   compile-time alignment of `A`.
//! * `buffer!` and `buffer_mut!` macros with the same syntax as the builtin `vec!` macro for
//!   inline construction of buffers.
//! * `BitBuffer` and `BitBufferMut` provide packed bitsets that can be used to store boolean values.
//!
//! You can think of `BufferMut<T>` as similar to a `Vec<T>`, except that any operation that may
//! cause a re-allocation, e.g. extend, will ensure the new allocation maintains the buffer's
//! defined alignment.
//!
//! For example, it's possible to incrementally build a `Buffer<T>` with a 4KB alignment.
//! ```
//! use vortex_buffer::{Alignment, BufferMut};
//!
//! let mut buf = BufferMut::<i32>::empty_aligned(Alignment::new(4096));
//! buf.extend(0i32..1_000);
//! assert_eq!(buf.as_ptr().align_offset(4096), 0)
//! ```
//!
//! ## Comparison
//!
//! | Implementation                   | Zero-copy | Custom Alignment | Typed    |
//! | -------------------------------- | --------- | ---------------- | -------- |
//! | `vortex_buffer::Buffer<T>`       | ✔️        | ✔️               | ✔️       |
//! | `arrow_buffer::ScalarBuffer<T> ` | ✔️        | ❌️️️               | ✔️       |
//! | `bytes::Bytes`                   | ✔️        | ❌️️️               | ❌️️️       |
//! | `Vec<T>`                         | ❌️        | ❌️️               | ✔️       |
//!
//! ## Features
//!
//! The `arrow` feature can be enabled to provide conversion functions to/from Arrow Rust buffers,
//! including `arrow_buffer::Buffer`, `arrow_buffer::ScalarBuffer<T>`, and
//! `arrow_buffer::OffsetBuffer`.

pub use alignment::*;
pub use allocation::*;
pub use bit::*;
pub use buffer::*;
pub use buffer_mut::*;
pub use byte_repr::*;
pub use byte_table::take_bytes;
pub use byte_table::try_take_bytes;
pub use bytes::*;
pub use const_::*;
pub use dispatch::*;
pub use string::*;
mod alignment;
mod allocation;
#[cfg(feature = "arrow")]
mod arrow;
mod bit;
mod buffer;
mod buffer_mut;
mod byte_repr;
mod byte_table;
mod bytes;
mod const_;
mod debug;
mod dispatch;
pub mod filter;
mod macros;
#[cfg(feature = "memmap2")]
mod memmap2;
#[cfg(feature = "serde")]
mod serde;
mod string;
/// Trusted-length iterator trait and adapters for safe pre-allocation.
pub mod trusted_len;

/// An immutable buffer of u8.
pub type ByteBuffer = Buffer<u8>;

/// A mutable buffer of u8.
pub type ByteBufferMut = BufferMut<u8>;

/// A const-aligned buffer of u8.
pub type ConstByteBuffer<const A: usize> = ConstBuffer<u8, A>;

#[cfg(test)]
#[track_caller]
pub(crate) fn assert_panics_with(f: impl FnOnce(), expected: &str) {
    let err =
        std::panic::catch_unwind(std::panic::AssertUnwindSafe(f)).expect_err("expected panic");
    let msg = err
        .downcast_ref::<&str>()
        .copied()
        .or_else(|| err.downcast_ref::<String>().map(String::as_str))
        .unwrap_or_default();
    assert!(
        msg.contains(expected),
        "expected panic containing `{expected}`, got `{msg}`"
    );
}
