// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! Device buffer fixture for tests that run without a GPU.

use std::any::Any;
use std::ops::Range;
use std::sync::Arc;

use futures::future::BoxFuture;
use vortex_buffer::Alignment;
use vortex_buffer::ByteBuffer;
use vortex_error::VortexResult;
use vortex_error::vortex_bail;

use crate::buffer::DeviceBuffer;

/// A host-backed stand-in for device memory with optional copy failure.
#[derive(Debug, PartialEq, Eq, Hash)]
pub struct DeviceBytes {
    /// Bytes held by this simulated device allocation.
    pub bytes: ByteBuffer,
    /// Whether copying the bytes to host memory fails.
    pub fail_copy: bool,
}

impl DeviceBuffer for DeviceBytes {
    fn as_any(&self) -> &dyn Any {
        self
    }

    fn len(&self) -> usize {
        self.bytes.len()
    }

    fn alignment(&self) -> Alignment {
        self.bytes.alignment()
    }

    fn copy_to_host_sync(&self, alignment: Alignment) -> VortexResult<ByteBuffer> {
        if self.fail_copy {
            vortex_bail!("device copy failed");
        }
        Ok(self.bytes.clone().aligned(alignment))
    }

    fn copy_to_host(
        &self,
        alignment: Alignment,
    ) -> VortexResult<BoxFuture<'static, VortexResult<ByteBuffer>>> {
        let bytes = self.copy_to_host_sync(alignment)?;
        Ok(Box::pin(async { Ok(bytes) }))
    }

    fn slice(&self, range: Range<usize>) -> Arc<dyn DeviceBuffer> {
        Arc::new(Self {
            bytes: self.bytes.slice(range),
            fail_copy: self.fail_copy,
        })
    }

    fn aligned(self: Arc<Self>, alignment: Alignment) -> VortexResult<Arc<dyn DeviceBuffer>> {
        Ok(Arc::new(Self {
            bytes: self.bytes.clone().aligned(alignment),
            fail_copy: self.fail_copy,
        }))
    }
}
