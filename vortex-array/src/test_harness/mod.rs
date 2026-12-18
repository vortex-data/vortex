// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! Shared assertions and fixtures for array tests.
//!
//! These helpers are available to this crate's tests and to crates that enable `_test-harness`.

use std::any::Any;
use std::io::Write;
use std::sync::atomic::AtomicUsize;
use std::sync::atomic::Ordering;

use goldenfile::Mint;
use goldenfile::differs::binary_diff;
use itertools::Itertools;
use vortex_buffer::ByteBufferMut;
use vortex_error::VortexResult;
use vortex_error::vortex_err;
use vortex_session::SessionExt;
use vortex_session::SessionVar;
use vortex_session::VortexSession;
use vortex_session::registry::ReadContext;

use crate::ArrayContext;
use crate::ArrayRef;
use crate::ExecutionCtx;
use crate::arrays::BoolArray;
use crate::arrays::bool::BoolArrayExt;
use crate::optimizer::ArrayOptimizer;
use crate::optimizer::mark_decoded_optimized;
use crate::serde::SerializeOptions;
use crate::serde::SerializedArray;

mod device_bytes;
pub use device_bytes::DeviceBytes;

mod ordered_extension;
pub use ordered_extension::ordered_extension_dtype;

mod execution_paths;
pub use execution_paths::ExpectedOutcome;
pub use execution_paths::assert_execution_paths;

#[cfg(not(codspeed))]
pub mod fusion;
#[cfg(not(codspeed))]
pub mod trace;

/// Counts fixed-size list scalar probes across workers that share a test session.
///
/// Call `session.get::<FixedSizeListProbes>()` before the operation under test. Sessions without
/// a registered counter do not record probes.
#[derive(Debug, Default)]
pub struct FixedSizeListProbes(AtomicUsize);

impl SessionVar for FixedSizeListProbes {
    fn as_any(&self) -> &dyn Any {
        self
    }

    fn as_any_mut(&mut self) -> &mut dyn Any {
        self
    }
}

impl FixedSizeListProbes {
    pub(crate) fn record(ctx: &ExecutionCtx) {
        if let Some(probes) = ctx.session().get_opt::<Self>() {
            probes.0.fetch_add(1, Ordering::Relaxed);
        }
    }

    /// Returns the number of probes since registration.
    pub fn count(&self) -> usize {
        self.0.load(Ordering::Relaxed)
    }
}

/// Check that a named metadata matches its previous versioning.
///
/// Goldenfile takes care of checking for equality against a checked-in file.
#[expect(clippy::unwrap_used)]
pub fn check_metadata(name: &str, metadata: &[u8]) {
    let mut mint = Mint::new("goldenfiles/");
    let mut f = mint
        .new_goldenfile_with_differ(name, Box::new(binary_diff))
        .unwrap();
    f.write_all(metadata).unwrap();
}

/// Outputs the indices of the true values in a BoolArray
pub fn to_int_indices(indices_bits: BoolArray, ctx: &mut ExecutionCtx) -> VortexResult<Vec<u64>> {
    let buffer = indices_bits.to_bit_buffer();
    let mask = indices_bits
        .as_ref()
        .validity()?
        .execute_mask(indices_bits.as_ref().len(), ctx)?;
    Ok(buffer
        .iter()
        .enumerate()
        .filter_map(|(idx, v)| (v && mask.value(idx)).then_some(idx as u64))
        .collect_vec())
}

/// Marks a benchmark input as optimized, as decoding marks the arrays that a reader returns.
///
/// Execution optimizes each array that it reaches unless the array is already marked. An input
/// that a benchmark builds with constructors is not marked, so without this call the benchmark
/// also times the optimizer.
///
/// # Panics
///
/// Panics if the optimizer rewrites `array`. Then the benchmark would time an array other than
/// the one it built.
pub fn mark_optimized(array: &ArrayRef, session: &VortexSession) -> VortexResult<()> {
    let optimized = array.optimize_ctx(session)?;
    assert!(
        ArrayRef::ptr_eq(&optimized, array),
        "the optimizer rewrote the benchmark input:\n{}\ninto:\n{}",
        array.display_tree(),
        optimized.display_tree(),
    );

    Ok(())
}

/// Marks each node of a benchmark input as optimized without trying any rule, as decoding does.
///
/// Use this instead of [`mark_optimized`] when the benchmark times a shape that a file can hold
/// but that the optimizer rewrites, such as an extension array over constant storage. Decoding
/// keeps that shape, so the benchmark must keep it too.
pub fn mark_decoded(array: &ArrayRef) {
    for node in array.depth_first_traversal() {
        mark_decoded_optimized(&node);
    }
}

/// Serializes a nullable `array` with a validity child and asserts that decoding it as its
/// non-nullable dtype fails.
pub fn assert_decode_rejects_non_nullable(
    array: &ArrayRef,
    session: &VortexSession,
) -> VortexResult<()> {
    let encoding = array.encoding_id();
    let non_nullable_dtype = array.dtype().as_nonnullable();
    let array_ctx = ArrayContext::empty();
    let serialized = array.serialize(&array_ctx, session, &SerializeOptions::default())?;
    let mut concat = ByteBufferMut::empty();
    for buf in serialized {
        concat.extend_from_slice(buf.as_ref());
    }
    let err = SerializedArray::try_from(concat.freeze())?
        .decode(
            &non_nullable_dtype,
            array.len(),
            &ReadContext::new(array_ctx.to_ids()),
            session,
        )
        .err()
        .ok_or_else(|| {
            vortex_err!(
                "{encoding} decoded a validity child with non-nullable dtype {non_nullable_dtype}"
            )
        })?;
    assert!(
        err.to_string()
            .contains("A validity child requires a nullable dtype"),
        "{encoding}: unexpected error: {err}"
    );
    Ok(())
}
