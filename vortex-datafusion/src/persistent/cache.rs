// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

use datafusion_common::HashMap;
use datafusion_execution::cache::cache_manager::FileMetadata;
use vortex::file::Footer;
use vortex::file::VortexFile;

/// Cached Vortex file metadata stored in DataFusion's [`FileMetadataCache`].
///
/// [`FileMetadataCache`]: datafusion_execution::cache::cache_manager::FileMetadataCache
#[derive(Clone, Debug)]
pub struct CachedVortexMetadata {
    footer: Footer,
}

impl CachedVortexMetadata {
    /// Creates a cached metadata entry from a [`VortexFile`].
    pub fn new(vortex_file: &VortexFile) -> Self {
        Self::from_footer(vortex_file.footer().clone())
    }

    /// Creates a cached metadata entry from a [`Footer`].
    pub fn from_footer(footer: Footer) -> Self {
        Self { footer }
    }

    /// Returns the cached [`Footer`].
    pub fn footer(&self) -> &Footer {
        &self.footer
    }
}

impl From<Footer> for CachedVortexMetadata {
    fn from(footer: Footer) -> Self {
        Self::from_footer(footer)
    }
}

impl FileMetadata for CachedVortexMetadata {
    fn as_any(&self) -> &dyn std::any::Any {
        self
    }

    fn memory_size(&self) -> usize {
        self.footer
            .approx_byte_size()
            // 64KB is not an insane estimate...
            // We just want to avoid returning zero and _never_ being evicted from the cache.
            .unwrap_or(1024 * 64)
    }

    fn extra_info(&self) -> HashMap<String, String> {
        Default::default()
    }
}
