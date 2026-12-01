// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

use std::sync::Arc;

use futures::FutureExt;
use futures::StreamExt;
use futures::future::BoxFuture;
use vortex_array::buffer::BufferHandle;
use vortex_buffer::Alignment;
use vortex_error::VortexResult;
use vortex_error::vortex_bail;

use crate::CoalesceConfig;
use crate::ReadAtRequest;
use crate::ReadAtStream;
use crate::VortexReadAt;
use crate::compat::Compat;
use crate::request::ReadResult;

/// Compatibility adapter for `VortexReadAt` implementations that are based on Tokio.
#[deny(clippy::missing_trait_methods)]
impl<R: VortexReadAt> VortexReadAt for Compat<R> {
    fn uri(&self) -> Option<&Arc<str>> {
        self.inner().uri()
    }

    fn coalesce_config(&self) -> Option<CoalesceConfig> {
        self.inner().coalesce_config()
    }

    fn concurrency(&self) -> usize {
        self.inner().concurrency()
    }

    fn size(&self) -> BoxFuture<'static, VortexResult<u64>> {
        Compat::new(self.inner().size()).boxed()
    }

    fn read_at(
        &self,
        offset: u64,
        length: usize,
        alignment: Alignment,
    ) -> BoxFuture<'static, VortexResult<BufferHandle>> {
        Compat::new(self.inner().read_at(offset, length, alignment)).boxed()
    }

    fn read_suffix(self: Arc<Self>, len: u32) -> BoxFuture<'static, VortexResult<ReadResult>> {
        async move {
            let size = self.size().await?;
            let Some(offset) = size.checked_sub(u64::from(len)) else {
                vortex_bail!("suffix of {len} bytes is longer than the {size}-byte source");
            };
            let bytes = self
                .read_at(offset, usize::try_from(len)?, Alignment::none())
                .await?;
            Ok(ReadResult {
                bytes,
                object_len: Some(size),
            })
        }
        .boxed()
    }

    fn read_ranges(&self, requests: Arc<[ReadAtRequest]>) -> ReadAtStream {
        Compat::new(self.inner().read_ranges(requests)).boxed()
    }
}
