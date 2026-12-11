// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! Strided delta and strided XOR array encodings for Vortex.
//!
//! When a 1D array is logically a row-major 2D matrix of width `stride` (for example, the flattened
//! elements of a `FixedSizeList(K)`, a constant-stride `List`, or a periodic 1D time-series),
//! adjacent elements in the same column are separated by `stride` positions rather than `1`.
//!
//! - [`StridedDelta`] (`vortex.strided_delta`) stores integer residuals
//!   `delta[i] = val[i].wrapping_sub(val[i - stride])`, cascading the residual array through any
//!   downstream integer encoding (such as ZigZag, BitPacked, FoR, or entropy codecs).
//! - [`StridedXor`] (`vortex.strided_xor`) stores boolean residuals
//!   `xor[i] = bit[i] ^ bit[i - stride]`, cascading the sparse flip bitmap through downstream
//!   boolean encodings (such as `Sparse` or `RunEnd`).

use vortex_array::arrays::Slice;
use vortex_array::arrays::slice::SliceReduceAdaptor;
use vortex_array::optimizer::kernels::ArrayKernelsExt;
use vortex_array::session::SessionRegisterExt;
use vortex_session::VortexSession;

pub mod delta;
pub mod xor;

pub use delta::StridedDelta;
pub use delta::StridedDeltaArray;
pub use delta::StridedDeltaArrayExt;
pub use delta::StridedDeltaArraySlotsExt;
pub use delta::StridedDeltaData;
pub use delta::StridedDeltaMetadata;
pub use delta::StridedDeltaSlots;
pub use delta::strided_delta_decode;
pub use delta::strided_delta_encode;
pub use xor::StridedXor;
pub use xor::StridedXorArray;
pub use xor::StridedXorArrayExt;
pub use xor::StridedXorArraySlotsExt;
pub use xor::StridedXorData;
pub use xor::StridedXorMetadata;
pub use xor::StridedXorSlots;
pub use xor::strided_xor_decode;
pub use xor::strided_xor_encode;

/// Initializes strided delta and strided XOR encodings in the given session.
pub fn initialize(session: &VortexSession) {
    session.register_array(StridedDelta, StridedDelta);
    session.register_array(StridedXor, StridedXor);

    let kernels = session.kernels();
    kernels.register_reduce_parent_rule(
        Slice,
        StridedDelta,
        const { &SliceReduceAdaptor(StridedDelta) },
    );
    kernels.register_reduce_parent_rule(
        Slice,
        StridedXor,
        const { &SliceReduceAdaptor(StridedXor) },
    );
}
