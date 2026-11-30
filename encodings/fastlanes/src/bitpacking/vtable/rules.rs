// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

use vortex_array::arrays::Slice;
use vortex_array::arrays::slice::SliceReduceAdaptor;
use vortex_array::install::Encoding;
use vortex_array::scalar_fn::builtin::cast::Cast;
use vortex_array::scalar_fn::builtin::cast::CastReduceAdaptor;

use crate::BitPacked;

/// Adds the rules that rewrite a parent of a [`BitPacked`] child.
pub(crate) fn register(encoding: Encoding<BitPacked>) -> Encoding<BitPacked> {
    encoding
        .reduce_parent(Cast, const { &CastReduceAdaptor(BitPacked) })
        .reduce_parent(Slice, const { &SliceReduceAdaptor(BitPacked) })
}
