// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

// https://github.com/rust-lang/cargo/pull/11645#issuecomment-1536905941
#![doc = include_str!(concat!("../", env!("CARGO_PKG_README")))]
//! # Rust API Map
//!
//! The `vortex` crate is the batteries-included entry point. It re-exports the core crates under
//! stable module names so Rust users can start here and drill down into the crate that owns a
//! concept:
//!
//! - [`array`](mod@array) contains [`ArrayRef`](array::ArrayRef), canonical arrays, expressions, scalar
//!   functions, statistics, and Arrow conversion.
//! - [`dtype`] and [`scalar`] contain the logical type system and single-value representation.
//! - [`file`](mod@file) contains Vortex file readers and writers when the `files` feature is enabled.
//! - [`layout`] contains serialized layout trees, layout readers, scan builders, and segment
//!   sources/sinks.
//! - [`compressor`] contains the default BtrBlocks-style adaptive compressor.
//! - [`encodings`] exposes maintained encoding crates such as FastLanes, Pco, and Zstd.
//! - [`session`] contains [`VortexSession`], the registry container used to
//!   make array, layout, scalar-function, and runtime plugins available.
//!
//! Most applications should create a default session with [`VortexSessionDefault`]. Lower-level
//! crates expose narrower session builders when you are embedding only part of Vortex.
//!
//! ```rust
//! use vortex::VortexSessionDefault;
//! use vortex::session::VortexSession;
//!
//! let session = VortexSession::default();
//! ```
//!
//! ## Arrays and Compression
//!
//! Arrays are logical values plus a physical encoding. The default compressor chooses an encoding
//! tree that preserves the array's [`DType`](dtype::DType) while often reducing bytes in memory or
//! on disk.
//!
//! ```rust
//! use vortex::VortexSessionDefault;
//! use vortex::array::{IntoArray, VortexSessionExecute};
//! use vortex::array::arrays::PrimitiveArray;
//! use vortex::buffer::buffer;
//! use vortex::compressor::BtrBlocksCompressor;
//! use vortex::session::VortexSession;
//! use vortex::array::validity::Validity;
//!
//! # fn example() -> vortex::error::VortexResult<()> {
//! let session = VortexSession::default();
//! let array = PrimitiveArray::new(buffer![42u64; 1024], Validity::NonNullable).into_array();
//! let compressed = BtrBlocksCompressor::from_session(&session)
//!     .compress(&array, &mut session.create_execution_ctx())?;
//!
//! assert_eq!(compressed.dtype(), array.dtype());
//! assert_eq!(compressed.len(), array.len());
//! # Ok(())
//! # }
//! ```
//!
//! ## Files and Scans
//!
//! Vortex files store a layout tree plus segment bytes. Read and write APIs hang off the session
//! via extension traits, and scans use expressions for projection and filtering.
//!
//! ```rust,no_run
//! use vortex::VortexSessionDefault;
//! use vortex::array::{IntoArray, stream::ArrayStreamExt};
//! use vortex::array::arrays::PrimitiveArray;
//! use vortex::expr::{gt, lit, root};
//! use vortex::array::validity::Validity;
//! use vortex::buffer::{ByteBufferMut, buffer};
//! use vortex::file::{OpenOptionsSessionExt, WriteOptionsSessionExt};
//! use vortex::session::VortexSession;
//!
//! # async fn example() -> vortex::error::VortexResult<()> {
//! let session = VortexSession::default();
//! let array = PrimitiveArray::new(buffer![0u64, 1, 2, 3, 4], Validity::NonNullable);
//!
//! let mut bytes = ByteBufferMut::empty();
//! session
//!     .write_options()
//!     .write(&mut bytes, array.into_array().to_array_stream())
//!     .await?;
//!
//! let file = session
//!     .open_options()
//!     .open_buffer(bytes)?;
//! let filter = gt(root(), lit(2u64))
//!     .bind(file.dtype())?
//!     .optimize_recursive()?;
//! let filtered = file
//!     .scan()?
//!     .with_filter(filter)
//!     .into_array_stream()?
//!     .read_all()
//!     .await?;
//!
//! assert_eq!(filtered.len(), 2);
//! # Ok(())
//! # }
//! ```

// vortex::compute is deprecated and will be ported over to expressions.
pub use vortex_aggregates as aggregates;
pub use vortex_array::aggregate_fn;
use vortex_array::aggregate_fn::session::AggregateFnSession;
pub use vortex_array::compute;
use vortex_array::dtype::session::DTypeSession;
pub mod expr {
    //! Expression trees, their optimizer, and the analyses and rewrites built on them.
    #[doc(no_inline)]
    pub use vortex_expr::*;
    #[doc(no_inline)]
    pub use vortex_functions::expr::*;
    #[doc(no_inline)]
    pub use vortex_temporal::expr::*;

    /// Statistics, stat expressions, and statistics-based pruning rewrites.
    pub mod stats {
        pub use vortex_array::stats::IntersectionResult;
        pub use vortex_array::stats::IsConstant;
        pub use vortex_array::stats::IsSorted;
        pub use vortex_array::stats::IsStrictSorted;
        pub use vortex_array::stats::LowerBound;
        pub use vortex_array::stats::Max;
        pub use vortex_array::stats::Min;
        pub use vortex_array::stats::NaNCount;
        pub use vortex_array::stats::NullCount;
        pub use vortex_array::stats::Precision;
        pub use vortex_array::stats::Stat;
        pub use vortex_array::stats::StatBound;
        pub use vortex_array::stats::StatType;
        pub use vortex_array::stats::StatsProvider;
        pub use vortex_array::stats::StatsProviderExt;
        pub use vortex_array::stats::Sum;
        pub use vortex_array::stats::UncompressedSizeInBytes;
        pub use vortex_array::stats::UpperBound;
        #[doc(no_inline)]
        pub use vortex_expr::stats::*;
    }

    /// Constructors for expressions whose children have already been bound and type-checked.
    pub mod bound {
        #[doc(no_inline)]
        pub use vortex_expr::bound::*;
        #[doc(no_inline)]
        pub use vortex_functions::expr::bound::*;
        #[doc(no_inline)]
        pub use vortex_temporal::expr::bound_replace_time_zone as replace_time_zone;
    }
}
use vortex_array::memory::MemorySession;
use vortex_array::optimizer::kernels::KernelSession;
pub use vortex_array::scalar_fn;
use vortex_array::scalar_fn::session::ScalarFnSession;
use vortex_array::session::ArraySession;
use vortex_btrblocks::CompressionSession;
use vortex_expr::stats::session::StatsSession;
pub use vortex_functions as functions;
use vortex_io::session::RuntimeSession;
use vortex_layout::session::LayoutSession;
use vortex_session::VortexSession;

// Glob re-exports are marked `#[doc(no_inline)]` so rustdoc links to each subcrate's own docs
// instead of rendering a second copy of it here, which roughly doubled the size of the workspace
// docs (and, through `vortex_array`'s `pub use smallvec`, copied the whole `alloc` crate).

/// Core array APIs, canonical arrays, expressions, scalar functions, statistics, and Arrow
/// conversion.
pub mod array {
    #[doc(no_inline)]
    pub use vortex_array::*;

    // TODO(connor): We should probably manually pull up everything we need besides these 3 modules.
    // Note that there `vortex::dtype`, `vortex::extension`, and `vortex::scalar` are all exported
    // twice.
}

/// Arrow interoperability: conversion between Vortex and Apache Arrow arrays, types, and
/// schemas.
pub mod arrow {
    #[doc(no_inline)]
    pub use vortex_arrow::*;
}

/// Aligned buffers and byte buffers used by arrays, layouts, IPC, and file IO.
pub mod buffer {
    #[doc(no_inline)]
    pub use vortex_buffer::*;
}

/// Default adaptive compression APIs based on the maintained BtrBlocks-style compressor.
pub mod compressor {
    pub use vortex_btrblocks::BtrBlocksCompressor;
    pub use vortex_btrblocks::BtrBlocksCompressorBuilder;
    pub use vortex_btrblocks::CompressionSession;
    pub use vortex_btrblocks::CompressionSessionExt;
    pub use vortex_btrblocks::Scheme;
    pub use vortex_btrblocks::SchemeId;
}

/// Vortex editions: versioned sets of serialized components.
pub mod editions;

pub mod dtype {
    #[doc(no_inline)]
    pub use vortex_array::dtype::*;
}

/// Error and result types shared across Vortex crates.
pub mod error {
    #[doc(no_inline)]
    pub use vortex_error::*;
}

/// Built-in temporal extension dtypes.
pub mod extension {
    /// Temporal extension dtypes and metadata.
    pub mod datetime {
        #[doc(no_inline)]
        pub use vortex_temporal::datetime::*;
    }
}

/// Temporal extension arrays, types, operations, and expression constructors.
pub mod temporal {
    #[doc(no_inline)]
    pub use vortex_temporal::*;
}

#[cfg(feature = "files")]
/// Vortex file readers, writers, open options, write options, and file-format footer APIs.
pub mod file {
    #[doc(no_inline)]
    pub use vortex_file::*;
}

/// Traits for reading and writing Vortex types as flatbuffers, plus the generated bindings for the
/// core array and dtype schemas.
///
/// Bindings for the other schemas live alongside the types they describe, in
/// `layout::flatbuffers`, `file::flatbuffers` and `ipc::flatbuffers`.
pub mod flatbuffers {
    #[doc(no_inline)]
    pub use vortex_array::flatbuffers::*;
}

/// Async and blocking IO abstractions used by file readers and writers.
pub mod io {
    #[doc(no_inline)]
    pub use vortex_io::*;
}

/// Cloud object store integration: URL resolution and OpenDAL-backed services.
#[cfg(feature = "object_store_registry")]
pub mod cloud {
    #[doc(no_inline)]
    pub use vortex_cloud::*;
}

/// IPC serialization helpers for Vortex arrays.
pub mod ipc {
    #[doc(no_inline)]
    pub use vortex_ipc::*;
}

/// Serialized layout trees, layout readers, scan builders, and segment sources/sinks.
pub mod layout {
    #[doc(no_inline)]
    pub use vortex_layout::*;
}

/// Selection masks used by array and scan operations.
pub mod mask {
    #[doc(no_inline)]
    pub use vortex_mask::*;
}

/// Metrics traits and default metrics registry implementations.
pub mod metrics {
    #[doc(no_inline)]
    pub use vortex_metrics::*;
}

/// Generated protocol buffer bindings used by Vortex metadata.
pub mod proto {
    #[doc(no_inline)]
    pub use vortex_array::proto::*;
}

/// Scalar values and typed scalar views.
pub mod scalar {
    #[doc(no_inline)]
    pub use vortex_array::scalar::*;
}

/// Data-source abstractions for scan integrations.
pub mod scan {
    #[doc(no_inline)]
    pub use vortex_scan::*;
}

/// Session registries and session extension traits.
pub mod session {
    #[doc(no_inline)]
    pub use vortex_session::*;
}

/// Small utility types used across Vortex crates.
pub mod utils {
    #[doc(no_inline)]
    pub use vortex_utils::*;
}

/// Maintained array encoding and extension dtype crates.
pub mod encodings {
    /// Adaptive Lossless floating-point encodings.
    pub mod alp {
        #[doc(no_inline)]
        pub use vortex_alp::*;
    }

    /// Numeric encoding with learned or implicit power-of-two bins.
    pub mod binned {
        #[doc(no_inline)]
        pub use vortex_binned::*;
    }

    /// Byte-per-value boolean encoding.
    pub mod bytebool {
        #[doc(no_inline)]
        pub use vortex_bytebool::*;
    }

    /// Date/time decomposition encodings.
    pub mod datetime_parts {
        #[doc(no_inline)]
        pub use vortex_datetime_parts::*;
    }

    /// Decimal byte-part decomposition encodings.
    pub mod decimal_byte_parts {
        #[doc(no_inline)]
        pub use vortex_decimal_byte_parts::*;
    }

    /// Elias-Fano and unary integer encodings.
    pub mod elias_fano {
        #[doc(no_inline)]
        pub use vortex_elias_fano::*;
    }

    /// Enum extension dtype: an ordered, fixed variant list over `u32` codes.
    pub mod enums {
        #[doc(no_inline)]
        pub use vortex_enum::*;
    }

    /// FastLanes integer encodings: bit-packing, delta, frame-of-reference, and RLE.
    pub mod fastlanes {
        #[doc(no_inline)]
        pub use vortex_fastlanes::*;
    }

    /// Fast Static Symbol Table string encoding.
    pub mod fsst {
        #[doc(no_inline)]
        pub use vortex_fsst::*;
    }

    #[cfg(feature = "parquet-variant")]
    /// Parquet Variant array encoding.
    pub mod parquet_variant {
        #[doc(no_inline)]
        pub use vortex_parquet_variant::*;
    }

    /// Pco numeric compression encoding.
    pub mod pco {
        #[doc(no_inline)]
        pub use vortex_pco::*;
    }

    /// PIVCO-Huffman wavelet-tree byte encoding for `u8` columns (`unstable` edition).
    pub mod pivco {
        #[doc(no_inline)]
        pub use vortex_pivco::*;
    }

    /// Arrow-compatible run-end encoding.
    pub mod runend {
        #[doc(no_inline)]
        pub use vortex_array::arrays::runend::*;
    }

    /// Fixed-step sequence encoding.
    pub mod sequence {
        #[doc(no_inline)]
        pub use vortex_sequence::*;
    }

    /// Sparse fill-value-plus-patches encoding.
    pub mod sparse {
        #[doc(no_inline)]
        pub use vortex_sparse::*;
    }

    /// UUID extension dtype, with Arrow canonical `arrow.uuid` interoperability.
    pub mod uuid {
        #[doc(no_inline)]
        pub use vortex_uuid::*;
    }

    /// Zig-zag integer transform encoding.
    pub mod zigzag {
        #[doc(no_inline)]
        pub use vortex_zigzag::*;
    }

    #[cfg(feature = "zstd")]
    /// Zstd-backed binary/string compression encodings.
    pub mod zstd {
        #[doc(no_inline)]
        pub use vortex_zstd::*;
    }
}

/// Extension trait to create a default Vortex session.
pub trait VortexSessionDefault {
    /// Creates a default Vortex session with standard arrays, layouts, scalar functions,
    /// optimizer kernels, expressions, aggregate functions, compression schemes, and runtime
    /// support.
    fn default() -> VortexSession;
}

impl VortexSessionDefault for VortexSession {
    fn default() -> VortexSession {
        let session = VortexSession::empty()
            .with::<DTypeSession>()
            .with::<ArraySession>()
            .with::<KernelSession>()
            .with::<LayoutSession>()
            .with::<ScalarFnSession>()
            .with::<StatsSession>()
            .with::<AggregateFnSession>()
            .with::<MemorySession>()
            .with::<CompressionSession>()
            .with::<RuntimeSession>();
        vortex_expr::initialize(&session);
        vortex_aggregates::initialize(&session);
        vortex_functions::initialize(&session);
        vortex_layout::initialize(&session);
        vortex_scan::initialize(&session);
        vortex_temporal::initialize(&session);
        #[cfg(feature = "parquet-variant")]
        vortex_parquet_variant::initialize(&session);
        vortex_uuid::initialize(&session);
        vortex_enum::initialize(&session);
        vortex_elias_fano::initialize(&session);
        editions::register_default_editions(&session);
        editions::enable_default_editions(&session);

        #[cfg(feature = "files")]
        let session = {
            // `MultiFileSession` holds a `moka` cache whose clock reads `std::time::Instant::now()`
            // when constructed. `Instant` is unsupported on `wasm32` and panics with "time not
            // implemented on this platform". Multi-file scanning is not available on wasm anyway, so
            // only register this session variable on non-wasm targets.
            #[cfg(all(not(target_arch = "wasm32"), feature = "multi"))]
            let session = session.with::<file::multi::MultiFileSession>();
            // Default encodings are registered everywhere (if the `files` feature is enabled).
            file::register_default_encodings(&session);
            session
        };

        session
    }
}

/// These tests are included in the getting started documentation, so be mindful of which imports
/// to keep inside the test functions, and which to just use from the outer scope. The examples
/// get too verbose if we include _everything_.
#[cfg(test)]
mod test {
    use std::path::PathBuf;
    use std::sync::Arc;

    use rstest::rstest;
    use vortex_aggregates::stat_aggregate_fn;
    use vortex_array::ArrayRef;
    use vortex_array::ExecutionCtx;
    use vortex_array::IntoArray;
    use vortex_array::VortexSessionExecute;
    use vortex_array::arrays::ExtensionArray;
    use vortex_array::arrays::FixedSizeListArray;
    use vortex_array::arrays::ListArray;
    use vortex_array::arrays::PrimitiveArray;
    use vortex_array::arrays::StructArray;
    use vortex_array::arrays::extension::ExtensionArrayExt;
    use vortex_array::assert_arrays_eq;
    use vortex_array::dtype::FieldNames;
    use vortex_array::stats::Precision;
    use vortex_array::stats::Stat;
    use vortex_array::stats::StatsProvider;
    use vortex_array::stream::ArrayStreamExt;
    use vortex_array::validity::Validity;
    use vortex_btrblocks::BtrBlocksCompressorBuilder;
    use vortex_buffer::ByteBufferMut;
    use vortex_buffer::buffer;
    use vortex_error::VortexResult;
    use vortex_expr::gt;
    use vortex_expr::lit;
    use vortex_expr::root;
    use vortex_file::OpenOptionsSessionExt;
    use vortex_file::VortexFile;
    use vortex_file::WriteOptionsSessionExt;
    use vortex_file::WriteStrategyBuilder;
    use vortex_functions::expr::select;
    use vortex_layout::layouts::flat::writer::FlatLayoutStrategy;
    use vortex_layout::layouts::zoned::Zoned;
    use vortex_layout::layouts::zoned::writer::ZonedLayoutOptions;
    use vortex_layout::layouts::zoned::writer::ZonedStrategy;
    use vortex_session::VortexSession;
    use vortex_uuid::Uuid;
    use vortex_uuid::UuidMetadata;

    use crate as vortex;
    use crate::VortexSessionDefault;

    #[test]
    fn convert() -> anyhow::Result<()> {
        // [convert]
        use std::fs::File;

        use arrow_array::RecordBatchReader;
        use parquet::arrow::arrow_reader::ParquetRecordBatchReaderBuilder;
        use vortex::array::arrays::ChunkedArray;
        use vortex::arrow::ArrowSessionExt;
        use vortex::session::VortexSession;

        let session = VortexSession::default();

        let reader = ParquetRecordBatchReaderBuilder::try_new(File::open(
            "../docs/_static/example.parquet",
        )?)?
        .build()?;

        let dtype = session
            .arrow()
            .from_arrow_schema(reader.schema().as_ref())?;
        let chunks: Vec<_> = reader
            .map(|record_batch| {
                let batch = record_batch?;
                let schema = batch.schema();
                session.arrow().from_arrow_record_batch(batch, &schema)
            })
            .collect::<VortexResult<_>>()?;
        let vortex_array = ChunkedArray::try_new(chunks, dtype)?.into_array();
        // [convert]

        assert_eq!(vortex_array.len(), 1000);

        Ok(())
    }

    #[test]
    fn compress() -> VortexResult<()> {
        // [compress]
        use vortex::compressor::BtrBlocksCompressor;

        let array = PrimitiveArray::new(buffer![42u64; 100_000], Validity::NonNullable);

        // You can compress an array in-memory with the BtrBlocks compressor
        let session = VortexSession::default();
        let compressed = BtrBlocksCompressor::from_session(&session).compress(
            &array.clone().into_array(),
            &mut session.create_execution_ctx(),
        )?;
        println!(
            "BtrBlocks size: {} / {}",
            compressed.nbytes(),
            array.clone().into_array().nbytes()
        );
        // [compress]

        assert_arrays_eq!(compressed, array, &mut session.create_execution_ctx());

        Ok(())
    }

    #[tokio::test]
    async fn read_write() -> VortexResult<()> {
        let session = VortexSession::default();

        // [write]
        let array = PrimitiveArray::new(buffer![0u64, 1, 2, 3, 4], Validity::NonNullable);

        // Write a Vortex file with the default compression and layout strategy.
        let path = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("example.vortex");

        session
            .write_options()
            .write(
                &mut tokio::fs::File::create(&path).await?,
                array.into_array().to_array_stream(),
            )
            .await?;

        // [write]

        // [read]
        let file = session.open_options().open_path(path.clone()).await?;
        let filter = gt(root(), lit(2u64))
            .bind(file.dtype())?
            .optimize_recursive()?;
        let array = file
            .scan()?
            .with_filter(filter)
            .into_array_stream()?
            .read_all()
            .await?;

        assert_eq!(array.len(), 2);

        // [read]

        assert_arrays_eq!(
            array,
            PrimitiveArray::from_iter([3u64, 4]),
            &mut session.create_execution_ctx()
        );

        std::fs::remove_file(&path)?;

        Ok(())
    }

    #[tokio::test]
    async fn compact_read_write() -> VortexResult<()> {
        let session = VortexSession::default();

        // [compact write]
        let array = PrimitiveArray::new(buffer![0u64, 1, 2, 3, 4], Validity::NonNullable);

        let path = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("example_compact.vortex");

        session
            .write_options()
            .with_strategy(
                WriteStrategyBuilder::from_session(&session)
                    .with_btrblocks_builder(
                        BtrBlocksCompressorBuilder::from_session(&session).with_compact(),
                    )
                    .build(),
            )
            .write(
                &mut tokio::fs::File::create(&path).await?,
                array.clone().into_array().to_array_stream(),
            )
            .await?;

        // [compact read]
        let recovered_array = session
            .open_options()
            .open_path(path.clone())
            .await?
            .scan()?
            .into_array_stream()?
            .read_all()
            .await?;

        assert_arrays_eq!(recovered_array, array, &mut session.create_execution_ctx());

        std::fs::remove_file(&path)?;

        Ok(())
    }

    #[tokio::test]
    async fn projection_read_write() -> VortexResult<()> {
        let session = VortexSession::default();

        // Build a simple two-column struct array: { id: u64, value: u64 }
        let ids = PrimitiveArray::new(buffer![1u64, 2, 3, 4, 5], Validity::NonNullable);
        let values = PrimitiveArray::new(buffer![10u64, 20, 30, 40, 50], Validity::NonNullable);

        let array = StructArray::try_new(
            FieldNames::from(["id", "value"]),
            vec![ids.into_array(), values.into_array()],
            5,
            Validity::NonNullable,
        )?
        .into_array();

        // Write a Vortex file containing both columns.
        let path = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("example_projection.vortex");

        session
            .write_options()
            .write(
                &mut tokio::fs::File::create(&path).await?,
                array.into_array().to_array_stream(),
            )
            .await?;

        // Read the file back, but project down to just the "value" column.
        let file = session.open_options().open_path(path.clone()).await?;
        let projection = select(["value"], root())
            .bind(file.dtype())?
            .optimize_recursive()?;
        let projected = file
            .scan()?
            .with_projection(projection)
            .into_array_stream()?
            .read_all()
            .await?;

        // Projection keeps the same number of rows but only one column.
        let expected = StructArray::from_fields(&[(
            "value",
            PrimitiveArray::from_iter([10u64, 20, 30, 40, 50]).into_array(),
        )])?;
        assert_arrays_eq!(projected, expected, &mut session.create_execution_ctx());

        std::fs::remove_file(&path)?;

        Ok(())
    }

    /// `VortexSession::default()` must wire up the UUID extension dtype and its Arrow plugins,
    /// which live in the separate `vortex-uuid` crate.
    #[test]
    fn default_session_initializes_uuid() -> VortexResult<()> {
        use std::sync::Arc;

        use arrow_array::Array as _;
        use arrow_array::ArrayRef as ArrowArrayRef;
        use arrow_array::FixedSizeBinaryArray;
        use arrow_array::cast::AsArray as _;
        use arrow_schema::DataType;
        use arrow_schema::Field;
        use arrow_schema::extension::Uuid as ArrowUuid;
        use vortex_array::dtype::extension::ExtVTable;
        use vortex_array::dtype::session::DTypeSessionExt;
        use vortex_arrow::ArrowSessionExt;
        use vortex_arrow::ExecuteArrowExt;
        use vortex_uuid::Uuid;

        let session = VortexSession::default();

        // The dtype resolves by id, as it must for a file carrying a `vortex.uuid` column.
        assert!(session.dtypes().registry().get(&Uuid.id()).is_some());

        // The Arrow importer and exporter are registered too, so `arrow.uuid` round-trips.
        let mut field = Field::new("id", DataType::FixedSizeBinary(16), false);
        field.try_with_extension_type(ArrowUuid)?;
        let arrow_array: ArrowArrayRef = Arc::new(FixedSizeBinaryArray::try_from_iter(
            [*b"0123456789abcdef", *b"fedcba9876543210"].into_iter(),
        )?);

        let array = session.arrow().from_arrow_array(arrow_array, &field)?;
        assert!(array.dtype().as_extension().is::<Uuid>());

        let mut ctx = session.create_execution_ctx();
        let exported = array.execute_arrow(None, &mut ctx)?;
        let fsb = exported.as_fixed_size_binary();
        assert_eq!(fsb.len(), 2);
        assert_eq!(fsb.value(0), b"0123456789abcdef");
        assert_eq!(fsb.value(1), b"fedcba9876543210");
        Ok(())
    }

    /// Caches the exact min and max of `rows`, whose first row is the least and last the greatest.
    fn cache_bounds(rows: &ArrayRef, ctx: &mut ExecutionCtx) -> VortexResult<()> {
        for (stat, row) in [(Stat::Min, 0), (Stat::Max, rows.len() - 1)] {
            let value = rows.execute_scalar(row, ctx)?.into_value();
            let value = value.expect("the rows fixtures hold no nulls");

            rows.statistics().set(stat, Precision::Exact(value));
        }

        Ok(())
    }

    fn fixed_size_list_rows(ctx: &mut ExecutionCtx) -> VortexResult<ArrayRef> {
        let bytes = buffer![0u8..32].into_array();
        let rows = FixedSizeListArray::try_new(bytes, 16, Validity::NonNullable, 2)?.into_array();
        cache_bounds(&rows, ctx)?;

        Ok(rows)
    }

    fn list_rows(ctx: &mut ExecutionCtx) -> VortexResult<ArrayRef> {
        let bytes = buffer![0u8..32].into_array();
        let offsets = buffer![0u32, 16, 32].into_array();
        let rows = ListArray::try_new(bytes, offsets, Validity::NonNullable, ctx)?.into_array();
        cache_bounds(&rows, ctx)?;

        Ok(rows)
    }

    /// UUIDs over the storage of [`fixed_size_list_rows`], which keeps its cached bounds.
    fn uuid_rows(ctx: &mut ExecutionCtx) -> VortexResult<ArrayRef> {
        let storage = fixed_size_list_rows(ctx)?;
        let uuids = ExtensionArray::try_new_from_vtable(Uuid, UuidMetadata::default(), storage)?;

        Ok(uuids.into_array())
    }

    /// The list array of `rows`: the storage of an extension, or else `rows` itself.
    fn list_storage(rows: &ArrayRef, ctx: &mut ExecutionCtx) -> VortexResult<ArrayRef> {
        if !rows.dtype().is_extension() {
            return Ok(rows.clone());
        }

        let extension = rows.clone().execute::<ExtensionArray>(ctx)?;

        Ok(extension.storage_array().clone())
    }

    /// Writes `rows` as one zoned column with the default statistics and reopens the file.
    async fn write_zoned_and_reopen(
        session: &VortexSession,
        rows: &ArrayRef,
    ) -> VortexResult<VortexFile> {
        let strategy = ZonedStrategy::new(
            FlatLayoutStrategy::default(),
            FlatLayoutStrategy::default(),
            ZonedLayoutOptions::default(),
        );

        let mut buffer = ByteBufferMut::empty();
        session
            .write_options()
            .include_nested_statistics()
            .with_strategy(Arc::new(strategy))
            .write(&mut buffer, rows.to_array_stream())
            .await?;

        session.open_options().open_buffer(buffer)
    }

    /// The same 16 bytes per row record a min and max only as a UUID. A list keeps its cached
    /// bounds in memory, but the file stores them nowhere.
    #[rstest]
    #[case::uuid(uuid_rows, true)]
    #[case::fixed_size_list(fixed_size_list_rows, false)]
    #[case::list(list_rows, false)]
    #[tokio::test]
    async fn default_bounds_cover_uuids_but_not_lists(
        #[case] rows: fn(&mut ExecutionCtx) -> VortexResult<ArrayRef>,
        #[case] expect_bounds: bool,
    ) -> VortexResult<()> {
        let session = VortexSession::default();
        let mut ctx = session.create_execution_ctx();
        let rows = rows(&mut ctx)?;

        let file = write_zoned_and_reopen(&session, &rows).await?;
        let (file_stats, _) = file.file_stats().expect("default file statistics").get(0);
        let zoned = file.footer().layout().as_opt::<Zoned>();
        let zone_aggregates = zoned.expect("root zone map").zone_maps()[0].aggregate_fns();
        let read = file.scan()?.into_array_stream()?.read_all().await?;

        let cached_lists = list_storage(&rows, &mut ctx)?;
        let read_lists = list_storage(&read, &mut ctx)?;
        for stat in [Stat::Min, Stat::Max] {
            let aggregate = stat_aggregate_fn(stat).expect("min and max are aggregates");

            assert_eq!(file_stats.get(&aggregate).is_exact(), expect_bounds);
            assert_eq!(zone_aggregates.contains(&aggregate), expect_bounds);
            assert!(read_lists.statistics().get(stat).is_absent());
            assert!(cached_lists.statistics().get(stat).is_exact());
        }

        assert_arrays_eq!(read, rows, &mut ctx);

        Ok(())
    }
}
