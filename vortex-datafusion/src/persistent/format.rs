// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

use std::fmt::Debug;
use std::fmt::Formatter;
use std::sync::Arc;

use arrow_schema::DataType;
use arrow_schema::Fields;
use arrow_schema::Schema;
use arrow_schema::SchemaRef;
use async_trait::async_trait;
use datafusion_catalog::Session;
use datafusion_common::ColumnStatistics;
use datafusion_common::DataFusionError;
use datafusion_common::GetExt;
use datafusion_common::Result as DFResult;
use datafusion_common::ScalarValue as DFScalarValue;
use datafusion_common::Statistics;
use datafusion_common::config::ConfigExtension;
use datafusion_common::config::ConfigField;
use datafusion_common::extensions_options;
use datafusion_common::internal_datafusion_err;
use datafusion_common::not_impl_err;
use datafusion_common::parsers::CompressionTypeVariant;
use datafusion_common::stats::Precision as DFPrecision;
use datafusion_common_runtime::SpawnedTask;
use datafusion_datasource::TableSchema;
use datafusion_datasource::file::FileSource;
use datafusion_datasource::file_compression_type::FileCompressionType;
use datafusion_datasource::file_format::FileFormat;
use datafusion_datasource::file_format::FileFormatFactory;
use datafusion_datasource::file_scan_config::FileScanConfig;
use datafusion_datasource::file_scan_config::FileScanConfigBuilder;
use datafusion_datasource::file_sink_config::FileSinkConfig;
use datafusion_datasource::sink::DataSinkExec;
use datafusion_datasource::source::DataSourceExec;
use datafusion_execution::cache::cache_manager::CachedFileMetadataEntry;
use datafusion_expr::dml::InsertOp;
use datafusion_physical_expr::LexRequirement;
use datafusion_physical_plan::ExecutionPlan;
use futures::FutureExt;
use futures::StreamExt as _;
use futures::TryStreamExt as _;
use futures::stream;
use object_store::ObjectMeta;
use object_store::ObjectStore;
use object_store::path::Path;
use vortex::VortexSessionDefault;
use vortex::aggregate_fn::AggregateFnVTableExt;
use vortex::aggregate_fn::EmptyOptions;
use vortex::aggregates::is_constant::IsConstant;
use vortex::array::memory::MemorySessionExt;
use vortex::dtype::DType;
use vortex::dtype::FieldPath;
use vortex::dtype::PType;
use vortex::error::VortexExpect;
use vortex::error::VortexResult;
use vortex::error::vortex_err;
use vortex::expr::stats::Precision;
use vortex::expr::stats::Stat;
use vortex::file::EOF_SIZE;
use vortex::file::MAX_POSTSCRIPT_SIZE;
use vortex::file::OpenOptionsSessionExt;
use vortex::file::VORTEX_FILE_EXTENSION;
use vortex::io::object_store::ObjectStoreReadAt;
use vortex::io::session::RuntimeSessionExt;
use vortex::scalar::Scalar;
use vortex::scalar::ScalarValue as VortexScalarValue;
use vortex::session::VortexSession;
use vortex_arrow::ArrowSessionExt;

use super::cache::CacheScope;
use super::cache::CachedVortexMetadata;
use super::cache::FooterPrefix;
use super::cache::is_cached_metadata_valid;
use super::cache::join_prefix;
use super::sink::VortexSink;
use super::source::VortexSource;
use crate::PrecisionExt as _;
use crate::convert::ExpressionConverter;
use crate::convert::TryToDataFusion;
use crate::convert::stats::constant_distinct_count;
use crate::convert::stats::is_nan_free;

const DEFAULT_FOOTER_INITIAL_READ_SIZE_BYTES: usize = MAX_POSTSCRIPT_SIZE as usize + EOF_SIZE;

/// DataFusion [`FileFormat`] implementation for `.vortex` files.
///
/// Most applications do not construct `VortexFormat` directly. Instead, they
/// register [`VortexFormatFactory`] with a [`SessionContext`] and let
/// DataFusion instantiate `VortexFormat` as tables are planned.
///
/// Construct `VortexFormat` directly when you are wiring a [`ListingTable`] by
/// hand and need to pass a file format into [`ListingOptions`].
///
/// # Example
///
/// ```no_run
/// use std::sync::Arc;
///
/// use datafusion::datasource::listing::ListingOptions;
/// use datafusion::datasource::listing::ListingTable;
/// use datafusion::datasource::listing::ListingTableConfig;
/// use datafusion::datasource::listing::ListingTableUrl;
/// use datafusion::prelude::SessionContext;
/// use tempfile::tempdir;
/// use vortex::VortexSessionDefault;
/// use vortex::session::VortexSession;
/// use vortex_datafusion::VortexFormat;
///
/// # #[tokio::main]
/// # async fn main() -> Result<(), Box<dyn std::error::Error>> {
/// let ctx = SessionContext::new();
/// let dir = tempdir()?;
///
/// let format = Arc::new(VortexFormat::new(VortexSession::default()));
/// let table_url = ListingTableUrl::parse(dir.path().to_str().unwrap())?;
/// let config = ListingTableConfig::new(table_url)
///     .with_listing_options(
///         ListingOptions::new(format),
///     )
///     .infer_schema(&ctx.state())
///     .await?;
///
/// let table = ListingTable::try_new(config)?;
/// # let _ = table;
/// # Ok(())
/// # }
/// ```
///
/// [`SessionContext`]: https://docs.rs/datafusion/latest/datafusion/prelude/struct.SessionContext.html
/// [`ListingTable`]: https://docs.rs/datafusion/latest/datafusion/datasource/listing/struct.ListingTable.html
/// [`ListingOptions`]: https://docs.rs/datafusion/latest/datafusion/datasource/listing/struct.ListingOptions.html
pub struct VortexFormat {
    session: VortexSession,
    opts: VortexTableOptions,
    expression_converter: Option<Arc<dyn ExpressionConverter>>,
    footer_prefix: Option<FooterPrefix>,
}

impl Debug for VortexFormat {
    fn fmt(&self, f: &mut Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("VortexFormat")
            .field("opts", &self.opts)
            .field(
                "has_expression_converter",
                &self.expression_converter.is_some(),
            )
            .field("has_footer_prefix", &self.footer_prefix.is_some())
            .finish()
    }
}

extensions_options! {
    /// Options to configure [`VortexFormat`] and [`VortexSource`].
    ///
    /// The API follows DataFusion's built-in Parquet and JSON format factories:
    /// a format factory may carry customized defaults, the session may carry
    /// format defaults, and `CREATE EXTERNAL TABLE ... OPTIONS(...)` can
    /// override individual fields for one table.
    ///
    /// [`FileFormatFactory::create`] builds the `VortexTableOptions` copied into
    /// each [`VortexFormat`] as follows:
    ///
    /// 1. If the factory has explicit options from
    ///    [`VortexFormatFactory::with_options`] or
    ///    [`VortexFormatFactory::new_with_options`], start from that complete
    ///    `VortexTableOptions` value. This matches
    ///    [`ParquetFormatFactory::new_with_options`] and
    ///    [`JsonFormatFactory::new_with_options`]: factory options replace
    ///    session defaults; they are not merged with them field-by-field.
    /// 2. If the factory does not have explicit options, read the session's
    ///    `vortex` extension at the time `create` is called. This is the value
    ///    changed by `SET vortex.<option> = ...`.
    /// 3. If the session has no `vortex` extension, start from
    ///    `VortexTableOptions::default()`.
    /// 4. Apply table `OPTIONS(...)` last. Each option overwrites only its
    ///    matching field, so per-table settings can override either the factory
    ///    options or the session/default value.
    ///
    /// In SQL, session settings use the `vortex.` prefix. Table options use the
    /// field names directly, the same style as Parquet or JSON table options:
    ///
    /// ```text
    /// SET vortex.predicate_pushdown = false;
    ///
    /// CREATE EXTERNAL TABLE t (x BIGINT)
    /// STORED AS vortex
    /// LOCATION 's3://bucket/path/'
    /// OPTIONS(predicate_pushdown 'true');
    /// ```
    ///
    /// # Example
    ///
    /// ```rust
    /// use vortex_datafusion::{VortexFormatFactory, VortexTableOptions};
    ///
    /// let mut options = VortexTableOptions::default();
    /// options.predicate_pushdown = true;
    /// options.projection_pushdown = true;
    /// options.scan_concurrency = Some(8);
    ///
    /// let factory = VortexFormatFactory::new().with_options(options);
    /// # let _ = factory;
    /// ```
    ///
    /// [`SessionConfig`]: https://docs.rs/datafusion/latest/datafusion/prelude/struct.SessionConfig.html
    /// [`ParquetFormatFactory::new_with_options`]: https://docs.rs/datafusion/latest/datafusion/datasource/file_format/parquet/struct.ParquetFormatFactory.html#method.new_with_options
    /// [`JsonFormatFactory::new_with_options`]: https://docs.rs/datafusion/latest/datafusion/datasource/file_format/json/struct.JsonFormatFactory.html#method.new_with_options
    pub struct VortexTableOptions {
        /// Use the planner-driven V2 scan executor for supported layouts.
        ///
        /// Disabled by default. Select V2 before creating a table with
        /// `SET vortex.scan_v2 = true` (with the `vortex` options extension registered),
        /// or for one table with `OPTIONS(scan_v2 'true')`. In Rust, set
        /// `VortexTableOptions { scan_v2: true, ..Default::default() }` on the factory.
        pub scan_v2: bool, default = false
        /// The number of bytes to read when parsing a file footer.
        ///
        /// Values smaller than `MAX_POSTSCRIPT_SIZE + EOF_SIZE` will be clamped to that minimum
        /// during footer parsing.
        pub footer_initial_read_size_bytes: usize, default = DEFAULT_FOOTER_INITIAL_READ_SIZE_BYTES
        /// Whether to enable projection pushdown into the underlying Vortex scan.
        ///
        /// When enabled, projection expressions may be partially evaluated during
        /// the scan. When disabled, Vortex reads only the referenced columns and
        /// all expressions are evaluated after the scan.
        ///
        /// Disabled by default.
        pub projection_pushdown: bool, default = false
        /// Whether to enable predicate pushdown into the underlying Vortex scan.
        ///
        /// When enabled, supported filters are evaluated during the scan. When
        /// disabled, DataFusion evaluates filters after the scan, while
        /// `VortexSource` can still use the full predicate for file pruning.
        ///
        /// Enabled by default.
        pub predicate_pushdown: bool, default = true
        /// The intra-partition scan concurrency, controlling the number of row splits to process
        /// concurrently per-thread within each file. The V2 scan instead bounds the chunks in
        /// flight within each file in total.
        ///
        /// This does not affect the overall parallelism
        /// across partitions, which is controlled by DataFusion's execution configuration.
        ///
        /// Leave as `None` to use Vortex's scan default. Override per session
        /// with `SET vortex.scan_concurrency = <n>`, or per table with
        /// `OPTIONS(scan_concurrency '<n>')`.
        pub scan_concurrency: Option<usize>, default = None
    }
}

impl ConfigExtension for VortexTableOptions {
    const PREFIX: &'static str = "vortex";
}

/// Registration entry point for the file-backed Vortex integration.
///
/// `VortexFormatFactory` is the type most applications use. Register it with a
/// DataFusion session, and DataFusion will create [`VortexFormat`] values for
/// `CREATE EXTERNAL TABLE`, [`ListingTable`], and URL-table scans.
///
/// The factory stores a [`VortexSession`] and optional factory-level
/// [`VortexTableOptions`]. When options are set on the factory they act like
/// customized format defaults, matching DataFusion's Parquet and JSON factory
/// APIs. Otherwise, `VortexFormatFactory::create` uses the session's `vortex`
/// options. In both cases, table `OPTIONS(...)` are applied last for the table
/// being created.
///
/// # Example
///
/// ```no_run
/// use std::sync::Arc;
///
/// use datafusion::datasource::provider::DefaultTableFactory;
/// use datafusion::execution::SessionStateBuilder;
/// use datafusion_common::GetExt;
/// use vortex_datafusion::{VortexFormatFactory, VortexTableOptions};
///
/// let mut options = VortexTableOptions::default();
/// options.predicate_pushdown = true;
/// options.projection_pushdown = true;
///
/// let factory = Arc::new(VortexFormatFactory::new().with_options(options));
///
/// let mut state_builder = SessionStateBuilder::new()
///     .with_default_features()
///     .with_table_factory(
///         factory.get_ext().to_uppercase(),
///         Arc::new(DefaultTableFactory::new()),
///     );
///
/// if let Some(file_formats) = state_builder.file_formats() {
///     file_formats.push(factory.clone() as _);
/// }
/// ```
///
/// [`ListingTable`]: https://docs.rs/datafusion/latest/datafusion/datasource/listing/struct.ListingTable.html
pub struct VortexFormatFactory {
    session: VortexSession,
    options: Option<VortexTableOptions>,
    expression_converter: Option<Arc<dyn ExpressionConverter>>,
}

impl Debug for VortexFormatFactory {
    fn fmt(&self, f: &mut Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("VortexFormatFactory")
            .field("session", &self.session)
            .field("options", &self.options)
            .field(
                "has_expression_converter",
                &self.expression_converter.is_some(),
            )
            .finish()
    }
}

impl GetExt for VortexFormatFactory {
    fn get_ext(&self) -> String {
        VORTEX_FILE_EXTENSION.to_string()
    }
}

impl VortexFormatFactory {
    /// Creates a factory with a default [`VortexSession`] and no factory-level
    /// options.
    ///
    /// Formats created by this factory start from the session's `vortex`
    /// options, or from [`VortexTableOptions::default`] if the session does not
    /// contain them. Table-level `OPTIONS(...)` are still applied last.
    #[expect(
        clippy::new_without_default,
        reason = "FormatFactory defines `default` method, so having `Default` implementation is confusing"
    )]
    pub fn new() -> Self {
        Self {
            session: VortexSession::default(),
            options: None,
            expression_converter: None,
        }
    }

    /// Creates a factory with an explicit session and session-driven table options.
    ///
    /// Formats created by this factory start from the DataFusion session's `vortex` options,
    /// falling back to [`VortexTableOptions::default`]. Table-level `OPTIONS(...)` are still
    /// applied last.
    pub fn new_with_session(session: VortexSession) -> Self {
        Self {
            session,
            options: None,
            expression_converter: None,
        }
    }

    /// Creates a factory with an explicit session and factory-level options.
    ///
    /// The supplied options become the complete starting value for every
    /// [`VortexFormat`] created by this factory. Session `SET vortex.*` values
    /// are ignored for these formats, matching DataFusion's built-in
    /// `new_with_options` factories. Table-level `OPTIONS(...)` are still
    /// applied last.
    pub fn new_with_options(session: VortexSession, options: VortexTableOptions) -> Self {
        Self {
            session,
            options: Some(options),
            expression_converter: None,
        }
    }

    /// Sets factory-level options.
    ///
    /// This is the usual way to customize Vortex defaults for every table
    /// created through the factory. These options replace, rather than merge
    /// with, session `SET vortex.*` values. Table-level `OPTIONS(...)` are still
    /// applied last.
    ///
    /// # Example
    ///
    /// ```rust
    /// use vortex_datafusion::{VortexFormatFactory, VortexTableOptions};
    ///
    /// let mut options = VortexTableOptions::default();
    /// options.predicate_pushdown = true;
    /// options.projection_pushdown = true;
    ///
    /// let factory = VortexFormatFactory::new().with_options(options);
    /// # let _ = factory;
    /// ```
    pub fn with_options(mut self, options: VortexTableOptions) -> Self {
        self.options = Some(options);
        self
    }

    /// Sets the [`ExpressionConverter`] used by formats and sources created by this factory.
    pub fn with_expression_converter(
        mut self,
        expression_converter: Arc<dyn ExpressionConverter>,
    ) -> Self {
        self.expression_converter = Some(expression_converter);
        self
    }
}

impl FileFormatFactory for VortexFormatFactory {
    #[expect(clippy::disallowed_types, reason = "required by trait signature")]
    fn create(
        &self,
        state: &dyn Session,
        format_options: &std::collections::HashMap<String, String>,
    ) -> DFResult<Arc<dyn FileFormat>> {
        // This mirrors DataFusion's Parquet/JSON file-format factories:
        //
        // 1. Factory options are a complete customized default when present.
        // 2. Without factory options, use the session's `vortex` extension
        //    (`SET vortex.* = ...`), falling back to built-in defaults.
        // 3. Table-level `CREATE EXTERNAL TABLE ... OPTIONS(...)` values apply
        //    last. DataFusion prefixes file-format options with `format.`
        //    before passing them to this factory; SQL users write the field
        //    name directly, e.g. `OPTIONS(predicate_pushdown 'false')`.
        let mut opts = self
            .options
            .clone()
            .or_else(|| {
                state
                    .config_options()
                    .extensions
                    .get::<VortexTableOptions>()
                    .cloned()
            })
            .unwrap_or_default();
        for (key, value) in format_options {
            if let Some(key) = key.strip_prefix("format.") {
                ConfigField::set(&mut opts, key, value)?;
            } else {
                tracing::trace!("Ignoring option '{key}'");
            }
        }

        let mut format = VortexFormat::new_with_options(self.session.clone(), opts);
        if let Some(expression_converter) = &self.expression_converter {
            format = format.with_expression_converter(Arc::clone(expression_converter));
        }
        Ok(Arc::new(format))
    }

    fn default(&self) -> Arc<dyn FileFormat> {
        let mut format = VortexFormat::new(self.session.clone());
        if let Some(expression_converter) = &self.expression_converter {
            format = format.with_expression_converter(Arc::clone(expression_converter));
        }
        Arc::new(format)
    }
}

impl VortexFormat {
    /// Creates a format with default [`VortexTableOptions`].
    ///
    /// Prefer [`VortexFormatFactory`] when registering with a session. Construct
    /// `VortexFormat` directly when building [`ListingOptions`] manually.
    ///
    /// [`ListingOptions`]: https://docs.rs/datafusion/latest/datafusion/datasource/listing/struct.ListingOptions.html
    pub fn new(session: VortexSession) -> Self {
        Self::new_with_options(session, VortexTableOptions::default())
    }

    /// Creates a format with explicit [`VortexTableOptions`].
    pub fn new_with_options(session: VortexSession, opts: VortexTableOptions) -> Self {
        Self {
            session,
            opts,
            expression_converter: None,
            footer_prefix: None,
        }
    }

    /// Share cached footers for `view` with readers reporting `store` and `prefix` (as well as
    /// direct reads of the joined path in `store`).
    ///
    /// `view` must expose exactly `prefix` in `store` with the same metadata access. Other stores
    /// passed to inference or scans retain their own identity. This mapping also propagates into
    /// [`VortexSource`] instances created by [`FileFormat::file_source`]. Reads always go through
    /// `view` when it is the supplied store.
    pub fn with_footer_prefix(
        mut self,
        view: &Arc<dyn ObjectStore>,
        store: &Arc<dyn ObjectStore>,
        prefix: Arc<Path>,
    ) -> Self {
        self.footer_prefix = Some(FooterPrefix::new(view, store, prefix));
        self
    }

    fn footer_target(&self, store: &Arc<dyn ObjectStore>) -> (CacheScope, Option<Arc<Path>>) {
        match &self.footer_prefix {
            Some(footer_prefix) => footer_prefix.resolve(store),
            None => (CacheScope::object_store(store), None),
        }
    }

    /// Returns the format-specific configuration that will be copied into the
    /// [`VortexSource`] created for a scan.
    pub fn options(&self) -> &VortexTableOptions {
        &self.opts
    }

    /// Sets the [`ExpressionConverter`] used by every [`VortexSource`] created by this format.
    pub fn with_expression_converter(
        mut self,
        expression_converter: Arc<dyn ExpressionConverter>,
    ) -> Self {
        self.expression_converter = Some(expression_converter);
        self
    }
}

#[async_trait]
impl FileFormat for VortexFormat {
    fn compression_type(&self) -> Option<FileCompressionType> {
        None
    }

    fn get_ext(&self) -> String {
        VORTEX_FILE_EXTENSION.to_string()
    }

    fn get_ext_with_compression(
        &self,
        file_compression_type: &FileCompressionType,
    ) -> DFResult<String> {
        match file_compression_type.get_variant() {
            CompressionTypeVariant::UNCOMPRESSED => Ok(self.get_ext()),
            _ => Err(DataFusionError::Internal(
                "Vortex does not support file level compression.".into(),
            )),
        }
    }

    async fn infer_schema(
        &self,
        state: &dyn Session,
        store: &Arc<dyn ObjectStore>,
        objects: &[ObjectMeta],
    ) -> DFResult<SchemaRef> {
        let file_metadata_cache = state.runtime_env().cache_manager.get_file_metadata_cache();

        let (store_scope, footer_prefix) = self.footer_target(store);
        let mut file_schemas = stream::iter(objects.iter().cloned())
            .map(|object| {
                let store_scope = store_scope.clone();
                let footer_prefix = footer_prefix.clone();
                let store = Arc::clone(store);
                let session = self.session.clone();
                let opts = self.opts.clone();
                let cache = Arc::clone(&file_metadata_cache);

                SpawnedTask::spawn(async move {
                    let cache_key = join_prefix(footer_prefix.as_deref(), &object.location);
                    // Check if we have entry metadata for this file
                    if let Some(entry) = cache.get(cache_key.as_ref())
                        && is_cached_metadata_valid(&entry, &object)
                        && let Some(cached_vortex) = entry
                            .file_metadata
                            .as_any()
                            .downcast_ref::<CachedVortexMetadata>()
                        && cached_vortex.matches_scope(&store_scope)
                    {
                        let inferred_schema = session
                            .arrow()
                            .to_arrow_schema(cached_vortex.footer().dtype())?;
                        return VortexResult::Ok((object.location, inferred_schema));
                    }

                    // Not entry or invalid - open the file
                    let reader = Arc::new(ObjectStoreReadAt::new_with_allocator(
                        Arc::clone(&store),
                        object.location.clone(),
                        session.handle(),
                        session.allocator(),
                    ));

                    let vxf = session
                        .open_options()
                        .with_initial_read_size(opts.footer_initial_read_size_bytes)
                        .with_file_size(object.size)
                        .open_read(reader)
                        .await?;

                    // Cache the metadata
                    let cached_metadata = Arc::new(CachedVortexMetadata::new(&vxf, store_scope));
                    let entry = CachedFileMetadataEntry::new(object.clone(), cached_metadata);
                    cache.put(cache_key.as_ref(), entry);

                    let inferred_schema = session.arrow().to_arrow_schema(vxf.dtype())?;
                    VortexResult::Ok((object.location, inferred_schema))
                })
                .map(|f| f.vortex_expect("Failed to spawn infer_schema"))
            })
            .buffer_unordered(
                state
                    .config_options()
                    .execution
                    .meta_fetch_concurrency
                    .get(),
            )
            .try_collect::<Vec<_>>()
            .await
            .map_err(|e| DataFusionError::Execution(format!("Failed to infer schema: {e}")))?;

        // Get consistent order of schemas for `Schema::try_merge`, as some filesystems don't have deterministic listing orders
        file_schemas.sort_by(|(l1, _), (l2, _)| l1.cmp(l2));
        let file_schemas = file_schemas.into_iter().map(|(_, schema)| schema);

        Ok(Arc::new(Schema::try_merge(file_schemas)?))
    }

    #[tracing::instrument(skip_all, fields(location = object.location.as_ref()))]
    async fn infer_stats(
        &self,
        state: &dyn Session,
        store: &Arc<dyn ObjectStore>,
        table_schema: SchemaRef,
        object: &ObjectMeta,
    ) -> DFResult<Statistics> {
        let object = object.clone();
        let (store_scope, footer_prefix) = self.footer_target(store);
        let store = Arc::clone(store);
        let session = self.session.clone();
        let opts = self.opts.clone();
        let file_metadata_cache = state.runtime_env().cache_manager.get_file_metadata_cache();

        SpawnedTask::spawn(async move {
            let cache_key = join_prefix(footer_prefix.as_deref(), &object.location);
            // Try to get entry metadata first
            let cached_metadata = file_metadata_cache
                .get(cache_key.as_ref())
                .filter(|entry| is_cached_metadata_valid(entry, &object))
                .and_then(|entry| {
                    entry
                        .file_metadata
                        .as_any()
                        .downcast_ref::<CachedVortexMetadata>()
                        .filter(|m| m.matches_scope(&store_scope))
                        .map(|m| {
                            (
                                m.footer().dtype().clone(),
                                m.footer().statistics().cloned(),
                                m.footer().row_count(),
                            )
                        })
                });

            let (_dtype, file_stats, row_count) = match cached_metadata {
                Some(metadata) => metadata,
                None => {
                    // Not entry - open the file
                    let reader = Arc::new(ObjectStoreReadAt::new_with_allocator(
                        Arc::clone(&store),
                        object.location.clone(),
                        session.handle(),
                        session.allocator(),
                    ));

                    let vxf = session
                        .open_options()
                        .with_initial_read_size(opts.footer_initial_read_size_bytes)
                        .with_file_size(object.size)
                        .open_read(reader)
                        .await
                        .map_err(|e| {
                            DataFusionError::Execution(format!(
                                "Failed to open Vortex file {}: {e}",
                                object.location
                            ))
                        })?;

                    // Cache the metadata
                    let file_metadata = Arc::new(CachedVortexMetadata::new(&vxf, store_scope));
                    let entry = CachedFileMetadataEntry::new(object.clone(), file_metadata);
                    file_metadata_cache.put(cache_key.as_ref(), entry);

                    (
                        vxf.dtype().clone(),
                        vxf.file_stats().cloned(),
                        vxf.row_count(),
                    )
                }
            };

            // Evaluate the statistics for each column that we are able to return to DataFusion.
            let Some(file_stats) = file_stats else {
                // If the file has no column stats, the best we can do is return a row count.
                return Ok(Statistics {
                    num_rows: DFPrecision::Exact(
                        usize::try_from(row_count)
                            .map_err(|_| vortex_err!("Row count overflow"))
                            .vortex_expect("Row count overflow"),
                    ),
                    total_byte_size: DFPrecision::Absent,
                    column_statistics: vec![
                        ColumnStatistics::default();
                        table_schema.fields().len()
                    ],
                });
            };

            let mut column_statistics = Vec::with_capacity(table_schema.fields().len());

            for field in table_schema.fields().iter() {
                // If the column does not exist, continue. This can happen if the schema has evolved
                // but we have not yet updated the Vortex file.
                let Some((aggregates, stats_dtype)) =
                    file_stats.get_by_path(&FieldPath::from_name(field.name().as_str()))
                else {
                    // The default sets all statistics to `Precision<Absent>`.
                    column_statistics.push(ColumnStatistics::default());
                    continue;
                };
                let mut stats_set = aggregates.to_stats_set();
                // `IsConstant` has no aggregate behind its stat slot, so `to_stats_set` omits it.
                if let Some(is_constant) = aggregates
                    .get(&IsConstant.bind(EmptyOptions))
                    .as_exact()
                    .and_then(|is_constant| bool::try_from(&is_constant).ok())
                {
                    stats_set.set(Stat::IsConstant, Precision::exact(is_constant));
                }
                let stats_set = &stats_set;

                let nan_free = is_nan_free(stats_set, stats_dtype);
                let bound = |stat| {
                    if nan_free {
                        scalar_stat_to_df(stat, stats_set.get(stat), stats_dtype, field.data_type())
                    } else {
                        DFPrecision::Absent
                    }
                };
                let min = bound(Stat::Min);
                let max = bound(Stat::Max);

                let null_count = stats_set
                    .get_as::<usize>(Stat::NullCount, &PType::U64.into())
                    .to_df();
                let distinct_count =
                    constant_distinct_count(stats_set, stats_dtype, &null_count, &min, &max);

                column_statistics.push(ColumnStatistics {
                    null_count,
                    min_value: min,
                    max_value: max,
                    sum_value: DFPrecision::Absent,
                    distinct_count,
                    // See `stats_set_to_df` for why the uncompressed size is not reported.
                    byte_size: DFPrecision::Absent,
                })
            }

            Ok(Statistics {
                num_rows: DFPrecision::Exact(
                    usize::try_from(row_count)
                        .map_err(|_| vortex_err!("Row count overflow"))
                        .vortex_expect("Row count overflow"),
                ),
                total_byte_size: DFPrecision::Absent,
                column_statistics,
            })
        })
        .await
        .vortex_expect("Failed to spawn infer_stats")
    }

    async fn create_physical_plan(
        &self,
        state: &dyn Session,
        file_scan_config: FileScanConfig,
    ) -> DFResult<Arc<dyn ExecutionPlan>> {
        let mut source = file_scan_config
            .file_source()
            .downcast_ref::<VortexSource>()
            .cloned()
            .ok_or_else(|| internal_datafusion_err!("Expected VortexSource"))?;

        source = source
            .with_file_metadata_cache(state.runtime_env().cache_manager.get_file_metadata_cache());
        if let Some(footer_prefix) = &self.footer_prefix {
            source = source.with_footer_prefix(footer_prefix.clone());
        }

        // DataFusion loses distinct counts through get_field. When both sides of a
        // join have the same row estimate, the narrower projection can still win.
        let schema = file_scan_config.projected_schema()?;
        let builder = if schema
            .fields()
            .iter()
            .any(|field| matches!(field.data_type(), DataType::Struct(_)))
        {
            let mut stats = file_scan_config.statistics();
            let threshold = state
                .config_options()
                .optimizer
                .hash_join_single_partition_threshold_rows;
            let mut builder = FileScanConfigBuilder::from(file_scan_config);
            if let Some(size) = projected_struct_bytes(&schema, &stats, threshold) {
                stats.total_byte_size = DFPrecision::Inexact(size);
                builder = builder.with_statistics(stats);
            }
            builder
        } else {
            FileScanConfigBuilder::from(file_scan_config)
        };
        let conf = builder.with_source(Arc::new(source)).build();

        Ok(DataSourceExec::from_data_source(conf))
    }

    async fn create_writer_physical_plan(
        &self,
        input: Arc<dyn ExecutionPlan>,
        _state: &dyn Session,
        conf: FileSinkConfig,
        order_requirements: Option<LexRequirement>,
    ) -> DFResult<Arc<dyn ExecutionPlan>> {
        if conf.insert_op != InsertOp::Append {
            return not_impl_err!("Overwrites are not implemented yet for Vortex");
        }

        let schema = Arc::clone(conf.output_schema());
        let sink = Arc::new(VortexSink::new(conf, schema, self.session.clone()));

        Ok(Arc::new(DataSinkExec::new(input, sink, order_requirements)) as _)
    }

    fn file_source(&self, table_schema: TableSchema) -> Arc<dyn FileSource> {
        let mut source =
            VortexSource::new(table_schema, self.session.clone()).with_options(self.opts.clone());
        if let Some(expression_converter) = &self.expression_converter {
            source = source.with_expression_converter(Arc::clone(expression_converter));
        }
        if let Some(footer_prefix) = &self.footer_prefix {
            source = source.with_footer_prefix(footer_prefix.clone());
        }
        Arc::new(source) as _
    }
}

/// Estimate just the inline Arrow buffers. Views have a fixed 16-byte descriptor,
/// but their external bytes and the validity bitmaps are not counted.
fn projected_struct_bytes(schema: &Schema, stats: &Statistics, threshold: usize) -> Option<usize> {
    fn width(fields: &Fields) -> Option<usize> {
        fields.iter().try_fold(0usize, |total, field| {
            let bytes = match field.data_type() {
                DataType::Struct(children) => width(children)?,
                DataType::Utf8View | DataType::BinaryView => 16,
                dtype => dtype.primitive_width()?,
            };
            total.checked_add(bytes)
        })
    }

    // Preserve row-based broadcast decisions for small scans and avoid extrapolating
    // unfiltered input sizes to a filtered scan.
    let DFPrecision::Exact(rows) = stats.num_rows else {
        return None;
    };
    if rows < threshold || stats.total_byte_size != DFPrecision::Absent {
        return None;
    }
    rows.checked_mul(width(schema.fields())?)
}

fn scalar_stat_to_df(
    stat: Stat,
    value: Precision<VortexScalarValue>,
    stats_dtype: &DType,
    target_dtype: &DataType,
) -> DFPrecision<DFScalarValue> {
    let Some(stat_dtype) = stat.dtype(stats_dtype) else {
        return DFPrecision::Absent;
    };

    value
        .and_then(|stat_value| {
            let scalar = Scalar::try_new(stat_dtype, Some(stat_value))
                .ok()?
                .try_to_df()
                .ok()?;
            scalar.cast_to(target_dtype).ok()
        })
        .to_df()
}

#[cfg(test)]
mod tests {
    use std::sync::atomic::AtomicBool;
    use std::sync::atomic::Ordering;

    use arrow_array::Int32Array;
    use arrow_array::record_batch;
    use arrow_schema::DataType;
    use arrow_schema::Field;
    use arrow_schema::TimeUnit;
    use datafusion::datasource::listing::ListingTable;
    use datafusion_common::ScalarValue;
    use datafusion_datasource::PartitionedFile;
    use datafusion_execution::object_store::ObjectStoreUrl;
    use datafusion_physical_expr::PhysicalExpr;
    use datafusion_physical_expr::projection::ProjectionExprs;
    use object_store::ObjectStoreExt;
    use object_store::memory::InMemory;
    use object_store::prefix::PrefixStore;
    use rstest::rstest;
    use vortex::array::stats::StatsSet;
    use vortex::dtype::Nullability;
    use vortex::expr::Expression;
    use vortex::extension::datetime::TimeUnit as VortexTimeUnit;
    use vortex::extension::datetime::Timestamp;
    use vortex::metrics::MetricValue;

    use super::*;
    use crate::common_tests::TestSessionContext;
    use crate::convert::DefaultExpressionConverter;
    use crate::convert::ProcessedProjection;
    use crate::convert::scalar_from_df;

    #[test]
    fn estimate_nested_projection_size_only_for_large_scans() {
        let labels = Field::new_struct(
            "labels",
            vec![Field::new("name", DataType::Utf8View, true)],
            true,
        );
        let schema = Schema::new(vec![labels, Field::new("ts", DataType::Int64, false)]);
        let mut stats = Statistics::new_unknown(&schema).with_num_rows(DFPrecision::Exact(100));
        assert_eq!(projected_struct_bytes(&schema, &stats, 100), Some(2400));
        assert_eq!(projected_struct_bytes(&schema, &stats, 101), None);
        stats.num_rows = DFPrecision::Inexact(100);
        assert_eq!(projected_struct_bytes(&schema, &stats, 100), None);
    }

    #[tokio::test]
    async fn schema_cache_matches_rebuilt_prefix_views() -> anyhow::Result<()> {
        let ctx = TestSessionContext::default();
        let state = ctx.session.state();
        let cache = state.runtime_env().cache_manager.get_file_metadata_cache();
        let view = |root: &Arc<dyn ObjectStore>, prefix: &str| -> Arc<dyn ObjectStore> {
            Arc::new(PrefixStore::new(Arc::clone(root), Path::from(prefix)))
        };
        let format = |view: &Arc<dyn ObjectStore>, root: &Arc<dyn ObjectStore>, prefix: &str| {
            VortexFormat::new(VortexSession::default()).with_footer_prefix(
                view,
                root,
                Arc::new(Path::from(prefix)),
            )
        };
        let batch_a = record_batch!(("a", Int32, vec![1]))?;
        ctx.write_arrow_batch("tenant/a.vortex", &batch_a).await?;
        ctx.write_arrow_batch(
            "other_tenant/a.vortex",
            &record_batch!(("b", Int32, vec![2]))?,
        )
        .await?;

        let path = Path::from("a.vortex");
        let root_meta = ctx.store.head(&Path::from("tenant/a.vortex")).await?;
        let first = view(&ctx.store, "tenant");
        let objects = [first.head(&path).await?];
        let first_format = format(&first, &ctx.store, "tenant");
        first_format.infer_schema(&state, &first, &objects).await?;

        let other_tenant = view(&ctx.store, "other_tenant");
        format(&other_tenant, &ctx.store, "other_tenant")
            .infer_schema(&state, &other_tenant, &[other_tenant.head(&path).await?])
            .await?;
        let cached = cache
            .get(&Path::from("tenant/a.vortex"))
            .ok_or_else(|| anyhow::anyhow!("tenant footer evicted by other_tenant"))?;

        // `file_source` propagates the prefix so scans reuse the inferred footer.
        let source = first_format
            .file_source(TableSchema::from(batch_a.schema()))
            .downcast_ref::<VortexSource>()
            .ok_or_else(|| anyhow::anyhow!("expected VortexSource"))?
            .clone()
            .with_file_metadata_cache(Arc::clone(&cache));
        let config = FileScanConfigBuilder::new(
            ObjectStoreUrl::local_filesystem(),
            Arc::new(source.clone()),
        )
        .build();
        source
            .create_file_opener(Arc::clone(&first), &config, 0)?
            .open(PartitionedFile::from(objects[0].clone()))?
            .await?
            .try_collect::<Vec<_>>()
            .await?;
        assert!(Arc::ptr_eq(
            &cached.file_metadata,
            &cache
                .get(&Path::from("tenant/a.vortex"))
                .ok_or_else(|| anyhow::anyhow!("tenant footer missing after scan"))?
                .file_metadata
        ));
        let scan_bytes: u64 = source
            .metrics_registry()
            .snapshot()
            .into_iter()
            .filter(|m| m.name() == "vortex.io.read.total_size")
            .map(|m| match m.value() {
                MetricValue::Counter(counter) => counter.value(),
                _ => 0,
            })
            .sum();
        assert!(scan_bytes < objects[0].size);

        first.delete(&path).await?;
        drop(first);

        let rebuilt = view(&ctx.store, "tenant");
        let matching = format(&rebuilt, &ctx.store, "tenant");
        let schema = matching.infer_schema(&state, &rebuilt, &objects).await?;
        assert_eq!(schema.field(0).name(), "a");
        assert_eq!(
            matching
                .infer_stats(&state, &rebuilt, Arc::clone(&schema), &objects[0])
                .await?
                .num_rows,
            DFPrecision::Exact(1)
        );
        assert_eq!(
            VortexFormat::new(VortexSession::default())
                .infer_schema(&state, &ctx.store, &[root_meta])
                .await?
                .field(0)
                .name(),
            "a"
        );

        let other_root: Arc<dyn ObjectStore> = Arc::new(InMemory::new());
        for (root, prefix) in [(&ctx.store, "another"), (&other_root, "tenant")] {
            let other = view(root, prefix);
            assert!(
                format(&other, root, prefix)
                    .infer_schema(&state, &other, &objects)
                    .await
                    .is_err()
            );
            assert!(
                matching
                    .infer_schema(&state, &other, &objects)
                    .await
                    .is_err()
            );
        }
        Ok(())
    }

    #[test]
    fn lossy_bound_cast_does_not_prove_constant() -> VortexResult<()> {
        let dtype = DType::Extension(
            Timestamp::new(VortexTimeUnit::Nanoseconds, Nullability::Nullable).erased(),
        );
        let mut stats = StatsSet::of(Stat::Min, Precision::exact(1_001i64));
        stats.set(Stat::Max, Precision::exact(1_999i64));
        stats.set(Stat::NullCount, Precision::exact(0u64));
        let target_dtype = DataType::Timestamp(TimeUnit::Microsecond, None);
        let min = scalar_stat_to_df(Stat::Min, stats.get(Stat::Min), &dtype, &target_dtype);
        let max = scalar_stat_to_df(Stat::Max, stats.get(Stat::Max), &dtype, &target_dtype);

        assert_eq!(
            min,
            DFPrecision::Exact(ScalarValue::TimestampMicrosecond(Some(1), None))
        );
        assert_eq!(min, max);
        assert_eq!(
            constant_distinct_count(&stats, &dtype, &DFPrecision::Exact(0), &min, &max),
            DFPrecision::Absent
        );
        Ok(())
    }

    #[rstest]
    #[case::timestamp_upscale(
        ScalarValue::TimestampMillisecond(Some(1_234), None),
        ScalarValue::TimestampMicrosecond(Some(1_234_000), None)
    )]
    #[case::timestamp_downscale(
        ScalarValue::TimestampNanosecond(Some(-1_234_567), None),
        ScalarValue::TimestampMicrosecond(Some(-1_234), None)
    )]
    #[case::timestamp_timezone(
        ScalarValue::TimestampSecond(Some(123), Some("UTC".into())),
        ScalarValue::TimestampMillisecond(Some(123_000), Some("UTC".into()))
    )]
    #[case::date_upscale(ScalarValue::Date32(Some(2)), ScalarValue::Date64(Some(172_800_000)))]
    #[case::date_downscale(ScalarValue::Date64(Some(-172_800_000)), ScalarValue::Date32(Some(-2)))]
    #[case::time_upscale(
        ScalarValue::Time32Second(Some(123)),
        ScalarValue::Time64Nanosecond(Some(123_000_000_000))
    )]
    #[case::time_downscale(
        ScalarValue::Time64Microsecond(Some(1_234_567)),
        ScalarValue::Time32Millisecond(Some(1_234))
    )]
    #[case::decimal_scale(
        ScalarValue::Decimal32(Some(123), 5, 2),
        ScalarValue::Decimal32(Some(1_230), 6, 3)
    )]
    #[case::integer_widening(ScalarValue::Int32(Some(123)), ScalarValue::Int64(Some(123)))]
    #[case::string_view(ScalarValue::Utf8(Some("value".into())), ScalarValue::Utf8View(Some("value".into())))]
    #[case::decimal_width(
        ScalarValue::Decimal32(Some(123), 5, 2),
        ScalarValue::Decimal128(Some(123), 5, 2)
    )]
    fn test_scalar_stat_to_df_cast(
        #[case] value: ScalarValue,
        #[case] expected: ScalarValue,
        #[values(Stat::Min, Stat::Max)] stat: Stat,
        #[values(true, false)] exact: bool,
    ) -> VortexResult<()> {
        let session = VortexSession::default();
        let scalar = scalar_from_df(&value, &session)?;
        let value = scalar
            .value()
            .cloned()
            .ok_or_else(|| vortex_err!("expected non-null scalar"))?;
        let target_dtype = expected.data_type();
        let (value, expected) = if exact {
            (Precision::Exact(value), DFPrecision::Exact(expected))
        } else {
            (Precision::Inexact(value), DFPrecision::Inexact(expected))
        };

        assert_eq!(
            scalar_stat_to_df(stat, value, scalar.dtype(), &target_dtype),
            expected
        );
        Ok(())
    }

    #[rstest]
    #[case::timestamp_overflow(
        ScalarValue::TimestampSecond(Some(10_000_000_000), None),
        DataType::Timestamp(TimeUnit::Nanosecond, None)
    )]
    #[case::timestamp_underflow(
        ScalarValue::TimestampSecond(Some(-10_000_000_000), None),
        DataType::Timestamp(TimeUnit::Nanosecond, None)
    )]
    #[case::integer_overflow(ScalarValue::Int64(Some(i64::MAX)), DataType::Int32)]
    #[case::unsupported(ScalarValue::Boolean(Some(true)), DataType::Date32)]
    fn test_scalar_stat_to_df_failed_cast(
        #[case] value: ScalarValue,
        #[case] target_dtype: DataType,
        #[values(Stat::Min, Stat::Max)] stat: Stat,
    ) -> VortexResult<()> {
        let session = VortexSession::default();
        let scalar = scalar_from_df(&value, &session)?;
        let value = scalar
            .value()
            .cloned()
            .ok_or_else(|| vortex_err!("expected non-null scalar"))?;
        assert_eq!(
            scalar_stat_to_df(stat, Precision::Exact(value), scalar.dtype(), &target_dtype),
            DFPrecision::Absent
        );
        Ok(())
    }

    #[derive(Default)]
    struct ExpressionConverterCalls {
        try_convert: AtomicBool,
    }

    impl ExpressionConverterCalls {
        fn reset(&self) {
            self.try_convert.store(false, Ordering::Relaxed);
        }
    }

    struct TestExpressionConverter {
        inner: DefaultExpressionConverter,
        calls: Arc<ExpressionConverterCalls>,
    }

    impl TestExpressionConverter {
        fn new(session: VortexSession, calls: Arc<ExpressionConverterCalls>) -> Self {
            Self {
                inner: DefaultExpressionConverter::new(session),
                calls,
            }
        }
    }

    impl ExpressionConverter for TestExpressionConverter {
        fn try_convert(
            &self,
            expr: &Arc<dyn PhysicalExpr>,
            schema: &Schema,
        ) -> DFResult<Option<Expression>> {
            self.calls.try_convert.store(true, Ordering::Relaxed);
            self.inner.try_convert(expr, schema)
        }

        fn split_projection(
            &self,
            source_projection: ProjectionExprs,
            input_schema: &Schema,
            output_schema: &Schema,
        ) -> DFResult<ProcessedProjection> {
            self.inner
                .split_projection(source_projection, input_schema, output_schema)
        }
    }

    fn expression_converter_test_schema() -> Arc<Schema> {
        Arc::new(Schema::new(vec![Field::new("a", DataType::Int32, false)]))
    }

    fn assert_plumbs_expression_converter(
        format: &dyn FileFormat,
        converter: &Arc<dyn ExpressionConverter>,
    ) -> anyhow::Result<()> {
        let source = format.file_source(TableSchema::from(expression_converter_test_schema()));
        let source = source
            .downcast_ref::<VortexSource>()
            .ok_or_else(|| anyhow::anyhow!("expected VortexSource"))?;
        assert!(Arc::ptr_eq(&source.expression_converter, converter));
        Ok(())
    }

    #[tokio::test]
    async fn create_table() -> anyhow::Result<()> {
        let ctx = TestSessionContext::default();

        ctx.session
            .sql(
                "CREATE EXTERNAL TABLE my_tbl \
                (c1 VARCHAR NOT NULL, c2 INT NOT NULL) \
                STORED AS vortex  \
                LOCATION 'table/'",
            )
            .await?;

        assert!(ctx.session.table_exist("my_tbl")?);

        Ok(())
    }

    #[rstest]
    #[tokio::test]
    async fn configure_format_source(#[values(false, true)] scan_v2: bool) -> anyhow::Result<()> {
        let ctx = TestSessionContext::default();

        ctx.session
            .sql(
                &format!("CREATE EXTERNAL TABLE my_tbl \
                (c1 VARCHAR NOT NULL, c2 INT NOT NULL) \
                STORED AS vortex \
                LOCATION 'table/' \
                OPTIONS( footer_initial_read_size_bytes '12345', predicate_pushdown 'false', scan_concurrency '3', scan_v2 '{scan_v2}' );"),
            )
            .await?
            .collect()
            .await?;

        let provider = ctx.session.table_provider("my_tbl").await?;
        let table = provider
            .downcast_ref::<ListingTable>()
            .ok_or_else(|| anyhow::anyhow!("expected ListingTable"))?;
        let format = table
            .options()
            .format
            .downcast_ref::<VortexFormat>()
            .ok_or_else(|| anyhow::anyhow!("expected VortexFormat"))?;
        assert_eq!(format.options().footer_initial_read_size_bytes, 12345);
        assert!(!format.options().predicate_pushdown);
        assert_eq!(format.options().scan_concurrency, Some(3));
        assert_eq!(format.options().scan_v2, scan_v2);
        Ok(())
    }

    #[rstest]
    #[tokio::test]
    async fn session_scan_version(#[values(false, true)] scan_v2: bool) -> anyhow::Result<()> {
        let factory = Arc::new(VortexFormatFactory::new());
        let ctx = TestSessionContext::new_with_factory(Arc::clone(&factory));
        ctx.session
            .state_ref()
            .write()
            .config_mut()
            .options_mut()
            .extensions
            .insert(VortexTableOptions::default());

        for enabled in [scan_v2, !scan_v2] {
            ctx.session
                .sql(&format!("SET vortex.scan_v2 = {enabled}"))
                .await?
                .collect()
                .await?;
            let format = factory.create(&ctx.session.state(), &Default::default())?;
            let format = format
                .downcast_ref::<VortexFormat>()
                .ok_or_else(|| anyhow::anyhow!("expected VortexFormat"))?;
            assert_eq!(format.options().scan_v2, enabled);
        }
        Ok(())
    }

    #[test]
    fn format_plumbs_footer_initial_read_size() {
        let mut opts = VortexTableOptions::default();
        ConfigField::set(&mut opts, "footer_initial_read_size_bytes", "12345").unwrap();

        let format = VortexFormat::new_with_options(VortexSession::default(), opts);
        assert_eq!(format.options().footer_initial_read_size_bytes, 12345);
    }

    #[test]
    fn format_plumbs_source_options() -> anyhow::Result<()> {
        let opts = VortexTableOptions {
            scan_v2: true,
            projection_pushdown: true,
            predicate_pushdown: false,
            scan_concurrency: Some(3),
            ..Default::default()
        };
        let format = VortexFormat::new_with_options(VortexSession::default(), opts.clone());
        let table_schema = TableSchema::from(Arc::new(Schema::empty()));

        let source = format.file_source(table_schema);
        let source = source
            .downcast_ref::<VortexSource>()
            .ok_or_else(|| anyhow::anyhow!("expected VortexSource"))?;

        assert_eq!(
            source.options().projection_pushdown,
            opts.projection_pushdown
        );
        assert_eq!(source.options().predicate_pushdown, opts.predicate_pushdown);
        assert_eq!(source.options().scan_concurrency, opts.scan_concurrency);
        assert_eq!(source.options().scan_v2, opts.scan_v2);
        Ok(())
    }

    #[test]
    fn format_plumbs_expression_converter() -> anyhow::Result<()> {
        let session = VortexSession::default();
        let converter: Arc<dyn ExpressionConverter> = Arc::new(TestExpressionConverter::new(
            session.clone(),
            Arc::default(),
        ));
        let format = VortexFormat::new(session).with_expression_converter(Arc::clone(&converter));

        assert_plumbs_expression_converter(&format, &converter)
    }

    #[test]
    fn factory_plumbs_expression_converter() -> anyhow::Result<()> {
        let converter: Arc<dyn ExpressionConverter> = Arc::new(TestExpressionConverter::new(
            VortexSession::default(),
            Arc::default(),
        ));
        let factory = VortexFormatFactory::new().with_expression_converter(Arc::clone(&converter));
        let ctx = TestSessionContext::default();

        let format = factory.create(&ctx.session.state(), &Default::default())?;
        assert_plumbs_expression_converter(format.as_ref(), &converter)?;

        let format = FileFormatFactory::default(&factory);
        assert_plumbs_expression_converter(format.as_ref(), &converter)
    }

    #[tokio::test]
    async fn external_table_query_uses_factory_expression_converter() -> anyhow::Result<()> {
        let calls = Arc::new(ExpressionConverterCalls::default());
        let converter = Arc::new(TestExpressionConverter::new(
            VortexSession::default(),
            Arc::clone(&calls),
        ));
        let factory = Arc::new(VortexFormatFactory::new().with_expression_converter(converter));
        let ctx = TestSessionContext::new_with_factory(factory);

        ctx.session
            .sql(
                "CREATE EXTERNAL TABLE numbers (a INT NOT NULL) \
                 STORED AS vortex LOCATION '/expression-converter/'",
            )
            .await?;
        ctx.session
            .sql("INSERT INTO numbers VALUES (1), (2), (3)")
            .await?
            .collect()
            .await?;

        calls.reset();
        let batches = ctx
            .session
            .sql("SELECT a FROM numbers WHERE a > 1 ORDER BY a")
            .await?
            .collect()
            .await?;

        assert!(calls.try_convert.load(Ordering::Relaxed));
        let mut values = Vec::new();
        for batch in batches {
            let array = batch
                .column(0)
                .as_any()
                .downcast_ref::<Int32Array>()
                .ok_or_else(|| anyhow::anyhow!("expected Int32 result column"))?;
            values.extend(array.values().iter().copied());
        }
        assert_eq!(values, vec![2, 3]);
        Ok(())
    }
}
