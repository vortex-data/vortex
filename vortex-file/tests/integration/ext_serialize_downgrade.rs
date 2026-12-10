// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! Integration tests for edition-aware [`ExtPlugin`] serialization hooks.

use std::num::NonZeroUsize;
use std::sync::Arc;

use futures::TryStreamExt;
use futures::pin_mut;
use vortex_array::ArrayContext;
use vortex_array::ArrayRef;
use vortex_array::EmptyMetadata;
use vortex_array::IntoArray;
use vortex_array::VTable;
use vortex_array::VortexSessionExecute;
use vortex_array::aggregate_fn::AggregateFnRef;
use vortex_array::arrays::ChunkedArray;
use vortex_array::arrays::Constant;
use vortex_array::arrays::ConstantArray;
use vortex_array::arrays::ExtensionArray;
use vortex_array::arrays::FixedSizeBinary;
use vortex_array::arrays::FixedSizeBinaryArray;
use vortex_array::arrays::FixedSizeListArray;
use vortex_array::arrays::PrimitiveArray;
use vortex_array::arrays::StructArray;
use vortex_array::arrays::fixed_size_list::FixedSizeListArraySlotsExt;
use vortex_array::assert_arrays_eq;
use vortex_array::dtype::DType;
use vortex_array::dtype::FieldPath;
use vortex_array::dtype::Nullability;
use vortex_array::dtype::PType;
use vortex_array::dtype::extension::ExtDType;
use vortex_array::dtype::extension::ExtDTypeRef;
use vortex_array::dtype::extension::ExtId;
use vortex_array::dtype::extension::ExtPlugin;
use vortex_array::dtype::extension::ExtVTable;
use vortex_array::dtype::session::DTypeSessionExt;
use vortex_array::proto::scalar as pb;
use vortex_array::scalar::PValue;
use vortex_array::scalar::Scalar;
use vortex_array::scalar::ScalarValue;
use vortex_array::serde::ArrayChildren;
use vortex_array::session::ArraySessionExt;
use vortex_array::stats::Precision;
use vortex_array::stats::Stat;
use vortex_array::validity::Validity;
use vortex_buffer::ByteBuffer;
use vortex_buffer::ByteBufferMut;
use vortex_buffer::buffer;
use vortex_edition::ComponentKind;
use vortex_edition::Edition;
use vortex_edition::EditionId;
use vortex_edition::EditionInclusion;
use vortex_edition::EditionSessionExt;
use vortex_error::VortexExpect;
use vortex_error::VortexResult;
use vortex_error::vortex_bail;
use vortex_error::vortex_ensure;
use vortex_error::vortex_ensure_eq;
use vortex_error::vortex_err;
use vortex_file::OpenOptionsSessionExt;
use vortex_file::WriteOptionsSessionExt;
use vortex_io::session::RuntimeSession;
use vortex_layout::layouts::chunked::writer::ChunkedLayoutStrategy;
use vortex_layout::layouts::file_stats::AggregateStats;
use vortex_layout::layouts::flat::writer::FlatLayoutStrategy;
use vortex_layout::layouts::table::TableStrategy;
use vortex_layout::layouts::zoned::writer::ZonedLayoutOptions;
use vortex_layout::layouts::zoned::writer::ZonedStrategy;
use vortex_layout::session::LayoutSession;
use vortex_layout::session::LayoutSessionExt;
use vortex_session::VortexSession;
use vortex_session::registry::CachedId;
use vortex_sparse::Sparse;

const WIDTH: u32 = 4;
const BYTE_LEN: usize = WIDTH as usize;
const TEST_EDITION: EditionId = EditionId::new("test", 2026, 12, 0);

#[derive(Clone, Debug, Default, Eq, Hash, PartialEq)]
struct DowngradingId;

impl ExtVTable for DowngradingId {
    type Metadata = EmptyMetadata;
    type StoredMetadata = EmptyMetadata;
    type NativeValue<'a> = &'a ScalarValue;

    fn id(&self) -> ExtId {
        static ID: CachedId = CachedId::new("test.downgrading_id");
        *ID
    }

    fn serialize_metadata(&self, _metadata: &Self::Metadata) -> VortexResult<Vec<u8>> {
        Ok(vec![])
    }

    fn deserialize_metadata(&self, metadata: &[u8]) -> VortexResult<Self::StoredMetadata> {
        vortex_ensure!(
            metadata.is_empty(),
            "test.downgrading_id metadata must be empty"
        );
        Ok(EmptyMetadata)
    }

    fn metadata_from_storage(
        &self,
        stored_metadata: Self::StoredMetadata,
        _storage_dtype: &DType,
    ) -> VortexResult<Self::Metadata> {
        Ok(stored_metadata)
    }

    fn storage_dtype(_metadata: &Self::Metadata) -> DType {
        DType::FixedSizeBinary(WIDTH, Nullability::NonNullable)
    }

    fn validate_metadata(_metadata: &Self::Metadata) -> VortexResult<()> {
        Ok(())
    }

    fn unpack_native<'a>(
        _ext_dtype: &'a ExtDType<Self>,
        storage_value: &'a ScalarValue,
    ) -> VortexResult<Self::NativeValue<'a>> {
        Ok(storage_value)
    }
}

#[derive(Clone, Debug, Default, Eq, Hash, PartialEq)]
struct LegacyId;

impl ExtVTable for LegacyId {
    type Metadata = EmptyMetadata;
    type StoredMetadata = EmptyMetadata;
    type NativeValue<'a> = &'a ScalarValue;

    fn id(&self) -> ExtId {
        ExtVTable::id(&DowngradingId)
    }

    fn serialize_metadata(&self, _metadata: &Self::Metadata) -> VortexResult<Vec<u8>> {
        Ok(vec![])
    }

    fn deserialize_metadata(&self, metadata: &[u8]) -> VortexResult<Self::StoredMetadata> {
        vortex_ensure!(
            metadata.is_empty(),
            "test.downgrading_id metadata must be empty"
        );
        Ok(EmptyMetadata)
    }

    fn metadata_from_storage(
        &self,
        stored_metadata: Self::StoredMetadata,
        _storage_dtype: &DType,
    ) -> VortexResult<Self::Metadata> {
        Ok(stored_metadata)
    }

    fn storage_dtype(_metadata: &Self::Metadata) -> DType {
        legacy_storage_dtype(Nullability::NonNullable)
    }

    fn validate_metadata(_metadata: &Self::Metadata) -> VortexResult<()> {
        Ok(())
    }

    fn unpack_native<'a>(
        _ext_dtype: &'a ExtDType<Self>,
        storage_value: &'a ScalarValue,
    ) -> VortexResult<Self::NativeValue<'a>> {
        Ok(storage_value)
    }
}

#[derive(Debug)]
struct DowngradingIdPlugin;

impl ExtPlugin for DowngradingIdPlugin {
    fn id(&self) -> ExtId {
        ExtVTable::id(&DowngradingId)
    }

    fn deserialize(&self, data: &[u8], storage_dtype: DType) -> VortexResult<ExtDTypeRef> {
        let metadata = ExtVTable::deserialize_metadata(&DowngradingId, data)?;
        let nullability = storage_dtype.nullability();
        let modern = DType::FixedSizeBinary(WIDTH, nullability);
        let legacy = legacy_storage_dtype(nullability);
        vortex_ensure!(
            storage_dtype == modern || storage_dtype == legacy,
            "unexpected storage dtype for test.downgrading_id: {storage_dtype}"
        );
        Ok(ExtDType::try_with_vtable(DowngradingId, metadata, nullability)?.erased())
    }

    fn deserialize_storage(
        &self,
        ext_dtype: &ExtDTypeRef,
        children: &dyn ArrayChildren,
        len: usize,
        session: &VortexSession,
    ) -> VortexResult<ArrayRef> {
        let storage_dtype = ext_dtype.storage_dtype();
        match children.get(0, storage_dtype, len) {
            Ok(storage) => Ok(storage),
            Err(err) => {
                let legacy_dtype = legacy_storage_dtype(storage_dtype.nullability());
                match children.get(0, &legacy_dtype, len) {
                    Ok(legacy_array) => upgrade_legacy_storage(legacy_array, session),
                    Err(legacy_err) => Err(vortex_err!(
                        "failed to decode storage as {storage_dtype} ({err}) or {legacy_dtype} ({legacy_err})"
                    )),
                }
            }
        }
    }

    fn deserialize_scalar(
        &self,
        ext_dtype: &ExtDTypeRef,
        value: &pb::ScalarValue,
        session: &VortexSession,
    ) -> VortexResult<Option<ScalarValue>> {
        let storage_dtype = ext_dtype.storage_dtype();
        match ScalarValue::from_proto(value, storage_dtype, session) {
            Ok(scalar) => Ok(scalar),
            Err(err) => {
                let legacy_dtype = legacy_storage_dtype(storage_dtype.nullability());
                match ScalarValue::from_proto(value, &legacy_dtype, session) {
                    Ok(legacy_scalar) => legacy_scalar.map(upgrade_legacy_scalar).transpose(),
                    Err(legacy_err) => Err(vortex_err!(
                        "failed to decode scalar as {storage_dtype} ({err}) or {legacy_dtype} ({legacy_err})"
                    )),
                }
            }
        }
    }

    fn serialize_storage_dtype(&self, ext_dtype: &ExtDTypeRef, ctx: &ArrayContext) -> DType {
        if ctx.permits(&FixedSizeBinary.id()) {
            ext_dtype.storage_dtype().clone()
        } else {
            legacy_storage_dtype(ext_dtype.storage_dtype().nullability())
        }
    }

    fn serialize_storage(
        &self,
        _ext_dtype: &ExtDTypeRef,
        storage: &ArrayRef,
        ctx: &ArrayContext,
        session: &VortexSession,
    ) -> VortexResult<ArrayRef> {
        if ctx.permits(&FixedSizeBinary.id()) {
            return Ok(storage.clone());
        }
        downgrade_to_legacy_storage(storage, session)
    }

    fn serialize_scalar(
        &self,
        _ext_dtype: &ExtDTypeRef,
        value: Option<&ScalarValue>,
        ctx: &ArrayContext,
    ) -> VortexResult<Option<ScalarValue>> {
        if ctx.permits(&FixedSizeBinary.id()) {
            return Ok(value.cloned());
        }
        value.map(downgrade_to_legacy_scalar).transpose()
    }
}

fn legacy_storage_dtype(nullability: Nullability) -> DType {
    DType::FixedSizeList(
        Arc::new(DType::Primitive(PType::U8, Nullability::NonNullable)),
        WIDTH,
        nullability,
    )
}

fn upgrade_legacy_storage(array: ArrayRef, session: &VortexSession) -> VortexResult<ArrayRef> {
    let mut ctx = session.create_execution_ctx();
    let list = array.execute::<FixedSizeListArray>(&mut ctx)?;
    let bytes = list
        .elements()
        .clone()
        .execute::<PrimitiveArray>(&mut ctx)?
        .buffer_handle()
        .try_to_host_sync()?;

    let validity = list.validity()?;
    let len = list.len();
    Ok(FixedSizeBinaryArray::try_new(bytes, WIDTH, validity, len)?.into_array())
}

fn downgrade_to_legacy_storage(
    array: &ArrayRef,
    session: &VortexSession,
) -> VortexResult<ArrayRef> {
    if let Some(constant) = array.as_opt::<Constant>() {
        let legacy_dtype = legacy_storage_dtype(constant.dtype().nullability());
        let legacy_value = constant
            .scalar()
            .value()
            .map(downgrade_to_legacy_scalar)
            .transpose()?;
        let legacy_scalar = Scalar::try_new(legacy_dtype, legacy_value)?;
        return Ok(ConstantArray::new(legacy_scalar, constant.len()).into_array());
    }

    let mut ctx = session.create_execution_ctx();
    let binary = array.clone().execute::<FixedSizeBinaryArray>(&mut ctx)?;
    let elements = PrimitiveArray::from_buffer_handle(
        binary.buffer_handle().clone(),
        PType::U8,
        Validity::NonNullable,
    );
    Ok(FixedSizeListArray::try_new(
        elements.into_array(),
        WIDTH,
        binary.validity()?,
        binary.len(),
    )?
    .into_array())
}

fn upgrade_legacy_scalar(value: ScalarValue) -> VortexResult<ScalarValue> {
    let ScalarValue::Tuple(elements) = value else {
        vortex_bail!("legacy storage requires a tuple scalar, got {value:?}");
    };
    vortex_ensure_eq!(elements.len(), BYTE_LEN, "legacy scalar length mismatch");

    let mut bytes = [0u8; BYTE_LEN];
    for (byte, element) in bytes.iter_mut().zip(elements) {
        let Some(ScalarValue::Primitive(PValue::U8(v))) = element else {
            vortex_bail!("legacy byte must be non-null u8, got {element:?}");
        };
        *byte = v;
    }
    Ok(ScalarValue::Binary(ByteBuffer::copy_from(bytes)))
}

fn downgrade_to_legacy_scalar(value: &ScalarValue) -> VortexResult<ScalarValue> {
    let ScalarValue::Binary(bytes) = value else {
        vortex_bail!("modern storage requires a binary scalar, got {value:?}");
    };
    vortex_ensure_eq!(bytes.len(), BYTE_LEN, "modern scalar length mismatch");

    let elements = bytes
        .iter()
        .map(|&byte| Some(ScalarValue::Primitive(PValue::U8(byte))))
        .collect();
    Ok(ScalarValue::Tuple(elements))
}

#[derive(Clone, Copy)]
enum PluginMode {
    Downgrading,
    LegacyOnly,
    ModernOnly,
}

fn build_session(mode: PluginMode, permit_fixed_size_binary: bool) -> VortexResult<VortexSession> {
    let session = VortexSession::empty()
        .with::<LayoutSession>()
        .with::<RuntimeSession>();
    vortex_file::register_default_encodings(&session);
    match mode {
        PluginMode::Downgrading => session.dtypes().register(DowngradingIdPlugin),
        PluginMode::LegacyOnly => session.dtypes().register(LegacyId),
        PluginMode::ModernOnly => session.dtypes().register(DowngradingId),
    }

    let editions = session.editions();
    editions.declare_edition(Edition {
        id: TEST_EDITION,
        immutable: true,
        min_library_version: None,
    })?;

    let array_ids = session
        .arrays()
        .registry()
        .read(|map| map.keys().copied().collect::<Vec<_>>());
    for id in array_ids {
        if !permit_fixed_size_binary && id == FixedSizeBinary.id() {
            continue;
        }
        editions.declare_inclusion(EditionInclusion::new(
            ComponentKind::Array,
            &id,
            TEST_EDITION,
        ))?;
    }

    let layout_ids = session
        .layouts()
        .registry()
        .read(|map| map.keys().copied().collect::<Vec<_>>());
    for id in layout_ids {
        editions.declare_inclusion(EditionInclusion::new(
            ComponentKind::Layout,
            &id,
            TEST_EDITION,
        ))?;
    }

    editions.declare_inclusion(EditionInclusion::new(
        ComponentKind::DType,
        &ExtVTable::id(&DowngradingId),
        TEST_EDITION,
    ))?;

    for id in [
        "vortex.bounded_max",
        "vortex.bounded_min",
        "vortex.max",
        "vortex.min",
        "vortex.nan_count",
        "vortex.null_count",
    ] {
        editions.declare_inclusion(EditionInclusion::new(
            ComponentKind::Aggregate,
            id,
            TEST_EDITION,
        ))?;
    }

    session.enable_edition(TEST_EDITION)?;
    Ok(session)
}

fn pruning_aggregate_fns() -> Vec<AggregateFnRef> {
    [Stat::Min, Stat::Max, Stat::NullCount, Stat::NaNCount]
        .into_iter()
        .filter_map(vortex_aggregates::stat_aggregate_fn)
        .collect()
}

fn stat_value(aggregates: &AggregateStats, stat: Stat) -> Precision<ScalarValue> {
    let aggregate_fn = vortex_aggregates::stat_aggregate_fn(stat)
        .vortex_expect("test only uses stats with an aggregate fn");
    aggregates.get(&aggregate_fn).and_then(Scalar::into_value)
}

fn legacy_tuple(bytes: [u8; BYTE_LEN]) -> ScalarValue {
    ScalarValue::Tuple(
        bytes
            .into_iter()
            .map(|b| Some(ScalarValue::Primitive(PValue::U8(b))))
            .collect(),
    )
}

fn sample_table(session: &VortexSession) -> VortexResult<ArrayRef> {
    let nullable_ext =
        ExtDType::try_with_vtable(DowngradingId, EmptyMetadata, Nullability::Nullable)?.erased();
    let non_null_ext =
        ExtDType::try_with_vtable(DowngradingId, EmptyMetadata, Nullability::NonNullable)?.erased();

    let ext_storage = FixedSizeBinaryArray::from_option_iter(
        [
            Some([0u8, 0, 0, 1]),
            None,
            Some([0u8, 0, 0, 5]),
            Some([0u8, 0, 0, 3]),
        ],
        WIDTH,
    )
    .into_array();
    let ext_col = ExtensionArray::new(nullable_ext.clone(), ext_storage).into_array();

    let const_scalar = Scalar::extension_ref(
        non_null_ext,
        Scalar::fixed_size_binary(
            ByteBuffer::copy_from([0u8, 0, 0, 9]),
            Nullability::NonNullable,
        ),
    );
    let const_col = ConstantArray::new(const_scalar, 4).into_array();

    let patch_storage = FixedSizeBinaryArray::from_option_iter([Some([0u8, 0, 0, 8])], WIDTH);
    let patch_values =
        ExtensionArray::new(nullable_ext.clone(), patch_storage.into_array()).into_array();
    let fill_scalar = Scalar::extension_ref(
        nullable_ext,
        Scalar::fixed_size_binary(ByteBuffer::copy_from([0u8, 0, 0, 2]), Nullability::Nullable),
    );
    let mut ctx = session.create_execution_ctx();
    let sparse_col =
        Sparse::try_new(buffer![2u32].into_array(), patch_values, 4, fill_scalar, &mut ctx)?
            .into_array();

    Ok(StructArray::from_fields(&[
        ("ext", ext_col),
        ("constant", const_col),
        ("sparse", sparse_col),
    ])?
    .into_array())
}

async fn write_zoned_file(session: &VortexSession, array: ArrayRef) -> VortexResult<ByteBuffer> {
    let strategy = TableStrategy::new(
        Arc::new(FlatLayoutStrategy::default()),
        Arc::new(ZonedStrategy::new(
            ChunkedLayoutStrategy::new(FlatLayoutStrategy::default()),
            FlatLayoutStrategy::default(),
            ZonedLayoutOptions {
                block_size: NonZeroUsize::new(2).vortex_expect("non-zero block size"),
                ..Default::default()
            },
        )),
    );

    let mut buffer = ByteBufferMut::empty();
    session
        .write_options()
        .with_strategy(Arc::new(strategy))
        .with_file_statistics(pruning_aggregate_fns())
        .write(&mut buffer, array.to_array_stream())
        .await?;
    Ok(buffer.freeze())
}

async fn read_all_rows(session: &VortexSession, bytes: ByteBuffer) -> VortexResult<ArrayRef> {
    let file = session.open_options().open_buffer(bytes)?;
    let dtype = file.dtype().clone();
    let stream = file.scan()?.into_stream()?;
    pin_mut!(stream);
    let chunks: Vec<ArrayRef> = stream.try_collect().await?;
    Ok(ChunkedArray::try_new(chunks, dtype)?.into_array())
}

fn assert_field_storage_dtypes(dtype: &DType, expected_legacy: bool) {
    let fields = dtype
        .as_struct_fields_opt()
        .vortex_expect("table dtype must be a struct");
    for field_dtype in fields.fields() {
        let DType::Extension(ext_dtype) = field_dtype else {
            panic!("expected extension field, got {field_dtype}");
        };
        let expected_storage = if expected_legacy {
            legacy_storage_dtype(ext_dtype.storage_dtype().nullability())
        } else {
            DType::FixedSizeBinary(WIDTH, ext_dtype.storage_dtype().nullability())
        };
        assert_eq!(ext_dtype.storage_dtype(), &expected_storage);
    }
}

#[tokio::test]
async fn downgrading_ext_plugin_writes_legacy_format_and_roundtrips() -> VortexResult<()> {
    let restricted_writer = build_session(PluginMode::Downgrading, false)?;
    let expected = sample_table(&restricted_writer)?;
    let bytes = write_zoned_file(&restricted_writer, expected.clone()).await?;

    // A legacy-only reader decodes the file using the raw wire schema, arrays, embedded scalars,
    // and statistics, verifying all four paths emitted legacy FixedSizeList(u8, 4).
    let wire_reader = build_session(PluginMode::LegacyOnly, false)?;
    let wire_file = wire_reader.open_options().open_buffer(bytes.clone())?;
    assert_field_storage_dtypes(wire_file.dtype(), true);

    let wire_stats = wire_file
        .footer()
        .statistics()
        .vortex_expect("file statistics should be present");
    let (ext_wire_stats, _) = wire_stats
        .get_by_path(&FieldPath::from_name("ext"))
        .vortex_expect("ext stats should be present");
    assert_eq!(
        stat_value(ext_wire_stats, Stat::Min),
        Precision::exact(legacy_tuple([0, 0, 0, 1]))
    );
    assert_eq!(
        stat_value(ext_wire_stats, Stat::Max),
        Precision::exact(legacy_tuple([0, 0, 0, 5]))
    );

    let wire_rows = read_all_rows(&wire_reader, bytes.clone()).await?;
    assert_eq!(wire_rows.len(), 4);

    // A modern reader with the plugin registered upgrades schema, arrays, scalars, and stats.
    let modern_reader = build_session(PluginMode::Downgrading, true)?;
    let modern_file = modern_reader.open_options().open_buffer(bytes.clone())?;
    assert_field_storage_dtypes(modern_file.dtype(), false);

    let modern_stats = modern_file
        .footer()
        .statistics()
        .vortex_expect("file statistics should be present");
    let (ext_modern_stats, _) = modern_stats
        .get_by_path(&FieldPath::from_name("ext"))
        .vortex_expect("ext stats should be present");
    assert_eq!(
        stat_value(ext_modern_stats, Stat::Min),
        Precision::exact(ScalarValue::Binary(ByteBuffer::copy_from([0u8, 0, 0, 1])))
    );
    assert_eq!(
        stat_value(ext_modern_stats, Stat::Max),
        Precision::exact(ScalarValue::Binary(ByteBuffer::copy_from([0u8, 0, 0, 5])))
    );

    let modern_rows = read_all_rows(&modern_reader, bytes).await?;
    assert_arrays_eq!(modern_rows, expected, &mut modern_reader.create_execution_ctx());

    Ok(())
}

#[tokio::test]
async fn downgrading_ext_plugin_preserves_modern_format_when_permitted() -> VortexResult<()> {
    let modern_writer = build_session(PluginMode::Downgrading, true)?;
    let expected = sample_table(&modern_writer)?;
    let bytes = write_zoned_file(&modern_writer, expected.clone()).await?;

    let wire_reader = build_session(PluginMode::ModernOnly, true)?;
    let wire_file = wire_reader.open_options().open_buffer(bytes.clone())?;
    assert_field_storage_dtypes(wire_file.dtype(), false);

    let wire_stats = wire_file
        .footer()
        .statistics()
        .vortex_expect("file statistics should be present");
    let (ext_wire_stats, _) = wire_stats
        .get_by_path(&FieldPath::from_name("ext"))
        .vortex_expect("ext stats should be present");
    assert_eq!(
        stat_value(ext_wire_stats, Stat::Min),
        Precision::exact(ScalarValue::Binary(ByteBuffer::copy_from([0u8, 0, 0, 1])))
    );
    assert_eq!(
        stat_value(ext_wire_stats, Stat::Max),
        Precision::exact(ScalarValue::Binary(ByteBuffer::copy_from([0u8, 0, 0, 5])))
    );

    let modern_rows = read_all_rows(&modern_writer, bytes).await?;
    assert_arrays_eq!(modern_rows, expected, &mut modern_writer.create_execution_ctx());

    Ok(())
}
