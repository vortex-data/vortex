// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

use std::sync::Arc;

use futures::FutureExt;
use futures::StreamExt;
use futures::future::BoxFuture;
use vortex_array::buffer::BufferHandle;
use vortex_buffer::Alignment;
use vortex_error::VortexResult;

use crate::CacheScope;
use crate::CoalesceConfig;
use crate::CoalescedReadAtRequest;
use crate::CoalescedReadAtStream;
use crate::ReadAtRequest;
use crate::ReadAtStream;
use crate::VortexReadAt;
use crate::compat::Compat;
use crate::filesystem::FileGeneration;

/// Compatibility adapter for `VortexReadAt` implementations that are based on Tokio.
#[deny(clippy::missing_trait_methods)]
impl<R: VortexReadAt> VortexReadAt for Compat<R> {
    fn uri(&self) -> Option<&Arc<str>> {
        self.inner().uri()
    }

    fn cache_scope(&self) -> CacheScope {
        self.inner().cache_scope()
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

    fn generation(&self) -> BoxFuture<'static, VortexResult<Option<FileGeneration>>> {
        Compat::new(self.inner().generation()).boxed()
    }

    fn read_at(
        &self,
        offset: u64,
        length: usize,
        alignment: Alignment,
    ) -> BoxFuture<'static, VortexResult<BufferHandle>> {
        Compat::new(self.inner().read_at(offset, length, alignment)).boxed()
    }

    fn read_ranges(&self, requests: Arc<[ReadAtRequest]>) -> ReadAtStream {
        Compat::new(self.inner().read_ranges(requests)).boxed()
    }

    fn read_coalesced(&self, requests: Arc<[CoalescedReadAtRequest]>) -> CoalescedReadAtStream {
        Compat::new(self.inner().read_coalesced(requests)).boxed()
    }
}
