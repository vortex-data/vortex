// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

use vortex_array::Array;
use vortex_array::ArrayId;
use vortex_array::ArrayParts;
use vortex_array::ArrayRef;
use vortex_array::ArrayView;
use vortex_array::Canonical;
use vortex_array::EmptyArrayData;
use vortex_array::ExecutionCtx;
use vortex_array::ExecutionResult;
use vortex_array::IntoArray;
use vortex_array::arrays::VariantArray;
use vortex_array::buffer::BufferHandle;
use vortex_array::builders::ArrayBuilder;
use vortex_array::builders::VariantBuilder;
use vortex_array::dtype::DType;
use vortex_array::dtype::Nullability;
use vortex_array::proto::dtype as pb;
use vortex_array::vtable::VTable;
use vortex_array::vtable::child_to_validity;
use vortex_error::VortexResult;
use vortex_error::vortex_ensure;
use vortex_error::vortex_ensure_eq;
use vortex_error::vortex_err;
use vortex_error::vortex_panic;
use vortex_session::registry::CachedId;

use crate::array::ParquetVariantArraySlotsExt;
use crate::array::ParquetVariantSlots;
use crate::array::core_storage_without_typed_value;
use crate::array::logical_shredded_from_parquet_typed_value;
use crate::builder::StorageBuilder;

mod plugin;

/// VTable for Arrow's canonical `arrow.parquet.variant` extension storage.
///
/// `ParquetVariantArray` preserves semi-structured data stored as Parquet Variant values in a
/// lossless form and supports both unshredded and shredded layouts. Its storage matches the
/// canonical extension type contract:
/// - `metadata` is always present and non-nullable.
/// - `value` stores unshredded variant bytes when present.
/// - `typed_value` stores shredded data when present.
///
/// At least one of `value` or `typed_value` must be present. `typed_value` may be a primitive,
/// list, or struct, with nested shredded children following the same recursive rules as the
/// Arrow canonical extension type docs.
///
/// Row values are interpreted according to the [Parquet Variant shredding] rules:
///
/// | `value`  | `typed_value` | Meaning |
/// |----------|---------------|---------|
/// | null     | null          | Missing value; only valid for shredded object fields. |
/// | non-null | null          | Unshredded value decoded from `metadata` and `value`. |
/// | null     | non-null      | Perfectly shredded value decoded from `typed_value`. |
/// | non-null | non-null      | Partially shredded object; merge shredded fields with raw-only fields from `value`. |
///
/// The final row is only valid for object shredding. Duplicate field names between `value` and
/// `typed_value` are invalid writer output.
///
/// [Parquet Variant shredding]: https://github.com/apache/parquet-format/blob/master/VariantShredding.md#value-shredding
#[derive(Debug, Clone)]
pub struct ParquetVariant;

#[derive(Clone, prost::Message)]
struct ParquetVariantMetadataProto {
    /// Whether the un-shredded `value` child is present.
    #[prost(bool, tag = "1")]
    pub(crate) has_value: bool,
    /// DType of the shredded `typed_value`, if present.
    #[prost(message, optional, tag = "2")]
    pub(crate) typed_value_dtype: Option<pb::DType>,
    /// Whether the `value` child is nullable.
    #[prost(bool, tag = "3")]
    pub(crate) value_nullable: bool,
}

/// A [`ParquetVariant`]-encoded Vortex array.
pub type ParquetVariantArray = Array<ParquetVariant>;

impl VTable for ParquetVariant {
    type TypedArrayData = EmptyArrayData;
    type OperationsVTable = Self;
    type ValidityVTable = Self;

    fn id(&self) -> ArrayId {
        static ID: CachedId = CachedId::new("vortex.parquet.variant");
        *ID
    }

    fn validate(
        &self,
        _data: &Self::TypedArrayData,
        dtype: &DType,
        len: usize,
        slots: &[Option<ArrayRef>],
    ) -> VortexResult<()> {
        vortex_ensure_eq!(slots.len(), ParquetVariantSlots::COUNT);
        let validity = child_to_validity(
            slots[ParquetVariantSlots::VALIDITY_CHILD].as_ref(),
            dtype.nullability(),
        );
        let metadata = slots[ParquetVariantSlots::METADATA]
            .as_ref()
            .ok_or_else(|| vortex_err!("ParquetVariantArray metadata slot"))?;
        let value = slots[ParquetVariantSlots::VALUE].as_ref();
        let typed_value = slots[ParquetVariantSlots::TYPED_VALUE].as_ref();

        vortex_ensure!(
            matches!(dtype, DType::Variant(_)),
            "Expected Variant DType, found {dtype}"
        );
        vortex_ensure!(
            value.is_some() || typed_value.is_some(),
            "at least one of value or typed_value must be present"
        );
        vortex_ensure_eq!(
            dtype.nullability(),
            validity.nullability(),
            "variant dtype nullability must match validity nullability"
        );
        vortex_ensure_eq!(
            metadata.dtype(),
            &DType::Binary(Nullability::NonNullable),
            "metadata dtype must be non-nullable binary"
        );
        vortex_ensure_eq!(
            metadata.len(),
            len,
            "metadata length must match array length"
        );

        if let Some(validity_len) = validity.maybe_len() {
            vortex_ensure_eq!(validity_len, len, "validity length must match array length");
        }
        if let Some(value) = value {
            vortex_ensure!(
                matches!(value.dtype(), DType::Binary(_)),
                "value dtype must be binary, found {}",
                value.dtype()
            );
            vortex_ensure_eq!(value.len(), len, "value length must match array length");
        }
        if let Some(typed_value) = typed_value {
            vortex_ensure_eq!(
                typed_value.len(),
                len,
                "typed_value length must match array length"
            );
        }
        Ok(())
    }

    fn nbuffers(_array: ArrayView<'_, Self>) -> usize {
        0
    }

    fn buffer(_array: ArrayView<'_, Self>, idx: usize) -> BufferHandle {
        vortex_panic!("ParquetVariantArray buffer index {idx} out of bounds")
    }

    fn buffer_name(_array: ArrayView<'_, Self>, _idx: usize) -> Option<String> {
        None
    }

    fn with_buffers(
        &self,
        array: ArrayView<'_, Self>,
        buffers: &[BufferHandle],
    ) -> VortexResult<ArrayParts<Self>> {
        vortex_array::vtable::with_empty_buffers(self, array, buffers)
    }

    fn slot_name(_array: ArrayView<'_, Self>, idx: usize) -> String {
        ParquetVariantSlots::NAMES[idx].to_string()
    }

    fn execute(array: Array<Self>, ctx: &mut ExecutionCtx) -> VortexResult<ExecutionResult> {
        let shredded = array
            .typed_value()
            .cloned()
            .map(|typed_value| {
                logical_shredded_from_parquet_typed_value(array.metadata(), typed_value, ctx)
            })
            .transpose()?;
        let core_storage = core_storage_without_typed_value(&array)?;
        Ok(ExecutionResult::done(
            VariantArray::try_new(core_storage, shredded)?.into_array(),
        ))
    }

    /// Storage without a shredded child joins the storage appended before it, so that a chunked
    /// Variant builds one storage array. A shredded child executes to the canonical shredded
    /// child first, which the builder concatenates on its own.
    fn append_to_builder(
        array: ArrayView<'_, Self>,
        builder: &mut dyn ArrayBuilder,
        ctx: &mut ExecutionCtx,
    ) -> VortexResult<()> {
        if array.typed_value().is_none()
            && array.value().is_some()
            && let Some(builder) = builder.as_any_mut().downcast_mut::<VariantBuilder>()
        {
            return builder.append_storage(array.dtype(), StorageBuilder::new, |storage| {
                storage.append(array)
            });
        }
        array
            .array()
            .clone()
            .execute::<Canonical>(ctx)?
            .into_array()
            .append_to_builder(builder, ctx)
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;
    use std::sync::LazyLock;

    use arrow_array::ArrayRef as ArrowArrayRef;
    use arrow_array::Int32Array;
    use arrow_array::StringArray;
    use arrow_array::StructArray;
    use arrow_array::builder::BinaryViewBuilder;
    use arrow_schema::DataType;
    use arrow_schema::Field;
    use parquet_variant_compute::ShreddedSchemaBuilder;
    use parquet_variant_compute::VariantArray as ArrowVariantArray;
    use parquet_variant_compute::json_to_variant;
    use parquet_variant_compute::shred_variant;
    use rstest::fixture;
    use rstest::rstest;
    use vortex_array::ArrayContext;
    use vortex_array::ArrayEq;
    use vortex_array::ArrayRef;
    use vortex_array::Canonical;
    use vortex_array::EqMode;
    use vortex_array::IntoArray;
    use vortex_array::VortexSessionExecute;
    use vortex_array::aggregate_fn::fns::all_non_distinct::variant_scalars_equal;
    use vortex_array::arrays::ChunkedArray;
    use vortex_array::arrays::PrimitiveArray;
    use vortex_array::arrays::VarBinViewArray;
    use vortex_array::arrays::VariantArray;
    use vortex_array::arrays::variant::VariantArraySlotsExt;
    use vortex_array::assert_arrays_eq;
    use vortex_array::dtype::DType;
    use vortex_array::dtype::Nullability;
    use vortex_array::dtype::PType;
    use vortex_array::dtype::session::DTypeSessionExt;
    use vortex_array::serde::SerializeOptions;
    use vortex_array::serde::SerializedArray;
    use vortex_array::session::ArraySessionExt;
    use vortex_array::stream::ArrayStreamExt;
    use vortex_array::validity::Validity;
    use vortex_arrow::ArrowSessionExt;
    use vortex_arrow::ExecuteArrowExt;
    use vortex_buffer::BitBuffer;
    use vortex_buffer::ByteBufferMut;
    use vortex_buffer::buffer;
    use vortex_edition::ComponentKind;
    use vortex_edition::Edition;
    use vortex_edition::EditionId;
    use vortex_edition::EditionInclusion;
    use vortex_edition::EditionSessionExt;
    use vortex_error::VortexResult;
    use vortex_error::vortex_err;
    use vortex_file::OpenOptionsSessionExt;
    use vortex_file::WriteOptionsSessionExt;
    use vortex_io::session::RuntimeSession;
    use vortex_layout::layouts::flat::writer::FlatLayoutStrategy;
    use vortex_layout::session::LayoutSession;
    use vortex_layout::session::LayoutSessionExt;
    use vortex_session::VortexSession;
    use vortex_session::registry::ReadContext;

    use crate::ParquetVariant;
    use crate::array::ParquetVariantArraySlotsExt;

    static SESSION: LazyLock<VortexSession> = LazyLock::new(|| {
        let session = VortexSession::empty();
        crate::initialize(&session);
        session
    });

    fn roundtrip(array: ArrayRef) -> VortexResult<ArrayRef> {
        let dtype = array.dtype().clone();
        let len = array.len();

        let session = VortexSession::empty();
        session.arrays().register(ParquetVariant);

        let ctx = ArrayContext::empty();
        let serialized = array.serialize(&ctx, &session, &SerializeOptions::default())?;

        let mut concat = ByteBufferMut::empty();
        for buf in serialized {
            concat.extend_from_slice(buf.as_ref());
        }
        let concat = concat.freeze();

        let parts = SerializedArray::try_from(concat)?;
        parts.decode(&dtype, len, &ReadContext::new(ctx.to_ids()), &session)
    }

    #[fixture]
    fn typed_value_variant_array() -> VortexResult<ArrayRef> {
        let mut metadata = BinaryViewBuilder::new();
        for _ in 0..3 {
            metadata.append_value(b"\x01\x00");
        }
        let metadata: ArrowArrayRef = Arc::new(metadata.finish());
        let typed_value: ArrowArrayRef = Arc::new(Int32Array::from(vec![10, 20, 30]));
        let arrow_storage = StructArray::try_new(
            vec![
                Arc::new(Field::new("metadata", DataType::BinaryView, false)),
                Arc::new(Field::new("typed_value", DataType::Int32, false)),
            ]
            .into(),
            vec![metadata, typed_value],
            None,
        )?;

        ParquetVariant::from_arrow_variant(
            &ArrowVariantArray::try_new(&arrow_storage)?,
            &SESSION.arrow(),
        )
    }

    #[fixture]
    fn parquet_variant_file_session() -> VortexResult<VortexSession> {
        const TEST_EDITION: EditionId = EditionId::new("test", 2026, 7, 0);

        let session = VortexSession::empty()
            .with::<LayoutSession>()
            .with::<RuntimeSession>();
        vortex_file::register_default_encodings(&session);
        session.arrays().register(ParquetVariant);
        let editions = session.editions();
        editions.declare_edition(Edition {
            id: TEST_EDITION,
            immutable: true,
            min_library_version: None,
        })?;
        let component_ids = [
            (
                ComponentKind::Array,
                session
                    .arrays()
                    .registry()
                    .read(|map| map.keys().copied().collect::<Vec<_>>()),
            ),
            (
                ComponentKind::Layout,
                session
                    .layouts()
                    .registry()
                    .read(|map| map.keys().copied().collect::<Vec<_>>()),
            ),
            (
                ComponentKind::DType,
                session
                    .dtypes()
                    .registry()
                    .read(|map| map.keys().copied().collect::<Vec<_>>()),
            ),
        ];
        for (kind, ids) in component_ids {
            for id in ids {
                editions.declare_inclusion(EditionInclusion::new(kind, &id, TEST_EDITION))?;
            }
        }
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

    #[test]
    fn test_execute_exposes_typed_value_as_canonical_shredded() -> VortexResult<()> {
        let metadata =
            VarBinViewArray::from_iter_bin([b"\x01\x00", b"\x01\x00", b"\x01\x00"]).into_array();
        let typed_value =
            PrimitiveArray::from_option_iter([Some(10i32), None, Some(30)]).into_array();

        let parquet_variant =
            ParquetVariant::try_new(Validity::NonNullable, metadata, None, Some(typed_value))?;
        assert!(parquet_variant.typed_value().is_some());
        let mut ctx = SESSION.create_execution_ctx();

        let Canonical::Variant(variant) = parquet_variant
            .into_array()
            .execute::<Canonical>(&mut ctx)?
        else {
            return Err(vortex_err!("expected canonical variant"));
        };

        let core_storage = variant
            .core_storage()
            .as_opt::<ParquetVariant>()
            .ok_or_else(|| vortex_err!("expected parquet variant core storage"))?;
        assert!(core_storage.typed_value().is_none());
        let shredded = variant
            .shredded()
            .ok_or_else(|| vortex_err!("expected canonical shredded child"))?;
        assert_eq!(
            shredded.dtype(),
            &DType::Primitive(PType::I32, Nullability::Nullable)
        );
        assert_arrays_eq!(
            shredded,
            PrimitiveArray::from_option_iter([Some(10), None, Some(30)]),
            &mut ctx
        );

        Ok(())
    }

    #[rstest]
    #[tokio::test]
    async fn test_file_roundtrip_typed_value_variant_with_statistics(
        #[from(typed_value_variant_array)] expected: VortexResult<ArrayRef>,
        parquet_variant_file_session: VortexResult<VortexSession>,
    ) -> VortexResult<()> {
        let expected = expected?;
        let parquet_variant_file_session = parquet_variant_file_session?;

        let mut bytes = ByteBufferMut::empty();
        parquet_variant_file_session
            .write_options()
            .with_strategy(Arc::new(FlatLayoutStrategy::default()))
            .write(&mut bytes, expected.to_array_stream())
            .await?;

        let actual = parquet_variant_file_session
            .open_options()
            .open_buffer(bytes)?
            .scan()?
            .into_array_stream()?
            .read_all()
            .await?;

        assert_arrays_eq!(actual, expected, &mut SESSION.create_execution_ctx());
        Ok(())
    }

    fn mixed_shredding_variant_array() -> VortexResult<ArrayRef> {
        // Each chunk shreds a different path. The other field stays in
        // raw storage, so reading back a row must recover both halves of the object.
        let mut chunks = Vec::new();
        for (rows, path, dtype) in [
            (
                [r#"{"a":42,"left_only":"first"}"#, r#"{"a":null}"#],
                "a",
                DataType::Int32,
            ),
            (
                [r#"{"b":"hello","right_only":"second"}"#, r#"{"b":"only"}"#],
                "b",
                DataType::Utf8,
            ),
            (
                [r#"{"c":true,"third_only":17}"#, r#"{"c":false}"#],
                "c",
                DataType::Boolean,
            ),
        ] {
            let strings: ArrowArrayRef = Arc::new(StringArray::from(rows.to_vec()));
            let schema = ShreddedSchemaBuilder::new()
                .with_path(path, &dtype)?
                .build();
            let shredded = shred_variant(&json_to_variant(&strings)?, &schema)?;
            let chunk = ParquetVariant::from_arrow_variant(&shredded, &SESSION.arrow())?;
            chunks.push(chunk);
        }
        let dtype = chunks[0].dtype().clone();
        ChunkedArray::try_new(chunks, dtype).map(IntoArray::into_array)
    }

    #[rstest]
    #[case::single_schema(typed_value_variant_array(), None)]
    #[case::mixed_schemas(mixed_shredding_variant_array(), Some(["a", "b", "c"]))]
    #[tokio::test]
    async fn test_file_roundtrip_typed_value_variant_with_zoned_strategy(
        #[case] expected: VortexResult<ArrayRef>,
        #[case] expected_fields: Option<[&str; 3]>,
        parquet_variant_file_session: VortexResult<VortexSession>,
    ) -> VortexResult<()> {
        let expected = expected?;
        let parquet_variant_file_session = parquet_variant_file_session?;
        let write_strategy =
            vortex_file::WriteStrategyBuilder::from_session(&parquet_variant_file_session).build();

        let mut bytes = ByteBufferMut::empty();
        parquet_variant_file_session
            .write_options()
            .with_strategy(write_strategy)
            .write(&mut bytes, expected.to_array_stream())
            .await?;

        let actual = parquet_variant_file_session
            .open_options()
            .open_buffer(bytes)?
            .scan()?
            .into_array_stream()?
            .read_all()
            .await?;

        let mut ctx = SESSION.create_execution_ctx();
        assert_arrays_eq!(actual, expected, &mut ctx);
        if let Some(names) = expected_fields {
            // Probe the original chunks directly so the expected objects never pass through
            // schema unification. This distinguishes a missing key from a present Variant null.
            for row in 0..expected.len() {
                assert!(variant_scalars_equal(
                    &actual.execute_scalar(row, &mut ctx)?,
                    &expected.execute_scalar(row, &mut ctx)?,
                ));
            }
            let variant = actual.execute::<VariantArray>(&mut ctx)?;
            let shredded = variant
                .shredded()
                .ok_or_else(|| vortex_err!("missing shredded fields"))?;
            let fields = shredded.dtype().as_struct_fields();
            assert_eq!(fields.nfields(), names.len());
            for name in names {
                assert!(fields.field(name).is_some_and(|dtype| dtype.is_nullable()));
            }
        }
        Ok(())
    }

    /// Chunks that shred `a` as an object and as an integer cannot share a shredded `a`, so a
    /// file read keeps the integer chunk with its own shredding in the core storage of `a`.
    /// Exporting the column to Arrow must still concatenate that core storage.
    #[rstest]
    #[tokio::test]
    async fn test_file_roundtrip_conflicting_nested_shredding_exports_to_arrow(
        parquet_variant_file_session: VortexResult<VortexSession>,
    ) -> VortexResult<()> {
        let session = parquet_variant_file_session?;
        let mut chunks = Vec::new();
        for (row, path, dtype) in [
            (r#"{"a":{"x":7,"y":"z"}}"#, "a.x", DataType::Int64),
            (r#"{"a":42,"extra":0}"#, "a", DataType::Int32),
        ] {
            let strings: ArrowArrayRef = Arc::new(StringArray::from(vec![None, Some(row)]));
            let schema = ShreddedSchemaBuilder::new()
                .with_path(path, &dtype)?
                .build();
            let shredded = shred_variant(&json_to_variant(&strings)?, &schema)?;
            chunks.push(ParquetVariant::from_arrow_variant_nullable(
                &shredded,
                &SESSION.arrow(),
            )?);
        }
        let dtype = DType::Variant(Nullability::Nullable);
        let expected = ChunkedArray::try_new(chunks, dtype.clone())?.into_array();

        let mut bytes = ByteBufferMut::empty();
        session
            .write_options()
            .with_strategy(
                vortex_file::WriteStrategyBuilder::from_session(&session)
                    .with_row_block_size(2)
                    .build(),
            )
            .write(&mut bytes, expected.to_array_stream())
            .await?;
        let actual = session
            .open_options()
            .open_buffer(bytes)?
            .scan()?
            .into_array_stream()?
            .read_all()
            .await?;

        let mut ctx = SESSION.create_execution_ctx();
        let field = SESSION.arrow().to_arrow_field("v", &dtype)?;
        let exported = actual.execute_arrow(Some(&field), &mut ctx)?;
        let restored = SESSION.arrow().from_arrow_array(exported, &field)?;
        assert_eq!(restored.len(), expected.len());
        for row in 0..expected.len() {
            assert!(variant_scalars_equal(
                &restored.execute_scalar(row, &mut ctx)?,
                &expected.execute_scalar(row, &mut ctx)?,
            ));
        }
        Ok(())
    }

    /// Reading chunks that shred different fields back from a file unifies their shredded
    /// objects, so each row lacks the fields of the other chunk. Exporting to Arrow must keep
    /// them missing rather than present with a Variant null, which names a field that the row's
    /// metadata does not hold.
    #[rstest]
    #[tokio::test]
    async fn test_file_roundtrip_mixed_shredding_exports_missing_fields_to_arrow(
        parquet_variant_file_session: VortexResult<VortexSession>,
    ) -> VortexResult<()> {
        let session = parquet_variant_file_session?;
        crate::initialize(&session);

        let rows = ["[]", r#"{"a":[{"x":2},{"y":4},null]}"#];
        let mut chunks = Vec::new();
        for (row, path, dtype) in [
            (rows[0], "b", DataType::Boolean),
            (rows[1], "a", DataType::Utf8),
        ] {
            let strings: ArrowArrayRef = Arc::new(StringArray::from(vec![row]));
            let schema = ShreddedSchemaBuilder::new()
                .with_path(path, &dtype)?
                .build();
            let shredded = shred_variant(&json_to_variant(&strings)?, &schema)?;
            chunks.push(ParquetVariant::from_arrow_variant_nullable(
                &shredded,
                &session.arrow(),
            )?);
        }
        let input =
            ChunkedArray::try_new(chunks, DType::Variant(Nullability::Nullable))?.into_array();

        let strategy = vortex_file::WriteStrategyBuilder::from_session(&session)
            .with_row_block_size(2)
            .build();
        let mut bytes = ByteBufferMut::empty();
        session
            .write_options()
            .with_strategy(strategy)
            .write(&mut bytes, input.to_array_stream())
            .await?;
        let actual = session
            .open_options()
            .open_buffer(bytes)?
            .scan()?
            .into_array_stream()?
            .read_all()
            .await?;

        let field = session.arrow().to_arrow_field("v", actual.dtype())?;
        let exported = actual.execute_arrow(Some(&field), &mut session.create_execution_ctx())?;
        let exported = ArrowVariantArray::try_new(exported.as_ref())?;

        let strings: ArrowArrayRef = Arc::new(StringArray::from(rows.to_vec()));
        let expected = json_to_variant(&strings)?;
        assert_eq!(exported.len(), expected.len());
        for row in 0..expected.len() {
            assert_eq!(exported.try_value(row)?, expected.try_value(row)?);
        }
        Ok(())
    }

    #[rstest]
    fn test_serde_roundtrip_typed_value_variant() -> VortexResult<()> {
        let outer_metadata =
            VarBinViewArray::from_iter_bin([b"\x01\x00", b"\x01\x00", b"\x01\x00"]).into_array();

        let inner_metadata =
            VarBinViewArray::from_iter_bin([b"\x01\x00", b"\x01\x00", b"\x01\x00"]).into_array();
        let inner_value = VarBinViewArray::from_iter_bin([b"\x02", b"\x03", b"\x04"]).into_array();
        let inner_pv = ParquetVariant::try_new(
            Validity::NonNullable,
            inner_metadata,
            Some(inner_value),
            None,
        )?;
        let typed_value = VariantArray::try_new(inner_pv.into_array(), None)?.into_array();

        let outer_pv = ParquetVariant::try_new(
            Validity::NonNullable,
            outer_metadata,
            None,
            Some(typed_value),
        )?;
        let array = outer_pv.into_array();
        let decoded = roundtrip(array.clone())?;

        assert!(array.array_eq(&decoded, EqMode::Value));
        let decoded_pv = decoded
            .as_opt::<ParquetVariant>()
            .ok_or_else(|| vortex_err!("expected parquet variant array"))?;
        let typed = decoded_pv
            .typed_value()
            .ok_or_else(|| vortex_err!("expected typed_value child"))?;
        assert_eq!(typed.dtype(), &DType::Variant(Nullability::NonNullable));
        Ok(())
    }

    #[rstest]
    fn test_serde_roundtrip_with_nullable_validity() -> VortexResult<()> {
        let metadata =
            VarBinViewArray::from_iter_bin([b"\x01\x00", b"\x01\x00", b"\x01\x00"]).into_array();
        let value = VarBinViewArray::from_iter_bin([b"\x10", b"\x11", b"\x12"]).into_array();
        let validity = Validity::from(BitBuffer::from_iter([true, false, true]));

        let pv = ParquetVariant::try_new(validity, metadata, Some(value), None)?;
        let array = pv.into_array();
        let decoded = roundtrip(array.clone())?;

        assert!(array.array_eq(&decoded, EqMode::Value));
        assert_eq!(decoded.dtype(), &DType::Variant(Nullability::Nullable));
        let decoded_pv = decoded
            .as_opt::<ParquetVariant>()
            .ok_or_else(|| vortex_err!("expected parquet variant array"))?;
        assert!(decoded_pv.value().is_some());
        assert!(decoded_pv.typed_value().is_none());
        Ok(())
    }

    #[rstest]
    fn test_serde_roundtrip_typed_value_int32() -> VortexResult<()> {
        let outer_metadata =
            VarBinViewArray::from_iter_bin([b"\x01\x00", b"\x01\x00", b"\x01\x00"]).into_array();
        let typed_value = buffer![10i32, 20, 30].into_array();

        let outer_pv = ParquetVariant::try_new(
            Validity::NonNullable,
            outer_metadata,
            None,
            Some(typed_value),
        )?;
        let array = outer_pv.into_array();
        let decoded = roundtrip(array.clone())?;

        assert!(array.array_eq(&decoded, EqMode::Value));
        let decoded_pv = decoded
            .as_opt::<ParquetVariant>()
            .ok_or_else(|| vortex_err!("expected parquet variant array"))?;
        let typed = decoded_pv
            .typed_value()
            .ok_or_else(|| vortex_err!("expected typed_value child"))?;
        assert_eq!(
            typed.dtype(),
            &DType::Primitive(PType::I32, Nullability::NonNullable)
        );
        Ok(())
    }

    /// Shreds `rows` into Parquet Variant storage, with `path` typed as `dtype`.
    fn shredded_chunk(
        rows: &[Option<&str>],
        path: &str,
        dtype: &DataType,
    ) -> VortexResult<ArrayRef> {
        let strings: ArrowArrayRef = Arc::new(StringArray::from(rows.to_vec()));
        let original = json_to_variant(&strings)?;
        let shredded = if path.is_empty() {
            shred_variant(&original, dtype)?
        } else {
            shred_variant(
                &original,
                &ShreddedSchemaBuilder::new().with_path(path, dtype)?.build(),
            )?
        };
        ParquetVariant::from_arrow_variant_nullable(&shredded, &SESSION.arrow())
    }

    /// Chunks that shred the same path as incompatible types are read back as one Variant whose
    /// core storage keeps the incompatible chunk with its own shredded child. Chunks that shred
    /// different fields share the union of their fields, so a residual object can hold a field
    /// that another chunk shreds. Arrow export must still produce every row.
    #[rstest]
    #[case::nested_field(
        shredded_chunk(&[None], "a", &DataType::Int32),
        shredded_chunk(
            &[Some(r#"{"a":[],"b":{}}"#), Some(r#"{"b":false}"#)],
            "a[*].x",
            &DataType::Int32,
        ),
    )]
    #[case::top_level(
        shredded_chunk(&[Some("3")], "", &DataType::Int32),
        shredded_chunk(&[Some(r#""hello""#); 2], "", &DataType::Utf8),
    )]
    #[case::residual_field_shredded_in_other_chunk(
        shredded_chunk(&[Some(r#"{"a":"x","b":null}"#), None], "a.x", &DataType::Int64),
        shredded_chunk(&[Some(r#"{"a":{"x":7,"y":"z"}}"#)], "b", &DataType::Boolean),
    )]
    #[tokio::test]
    async fn test_file_roundtrip_incompatible_shredding_exports_to_arrow(
        #[case] first: VortexResult<ArrayRef>,
        #[case] second: VortexResult<ArrayRef>,
        parquet_variant_file_session: VortexResult<VortexSession>,
    ) -> VortexResult<()> {
        let session = parquet_variant_file_session?;
        let dtype = DType::Variant(Nullability::Nullable);
        let expected = ChunkedArray::try_new([first?, second?], dtype.clone())?.into_array();
        let strategy = vortex_file::WriteStrategyBuilder::from_session(&session).build();

        let mut bytes = ByteBufferMut::empty();
        session
            .write_options()
            .with_strategy(strategy)
            .write(&mut bytes, expected.to_array_stream())
            .await?;
        let actual = session
            .open_options()
            .open_buffer(bytes)?
            .scan()?
            .into_array_stream()?
            .read_all()
            .await?;

        let field = SESSION.arrow().to_arrow_field("v", &dtype)?;
        let mut ctx = SESSION.create_execution_ctx();
        let exported = actual.execute_arrow(Some(&field), &mut ctx)?;
        let restored = SESSION.arrow().from_arrow_array(exported, &field)?;
        assert_eq!(restored.len(), expected.len());
        for row in 0..expected.len() {
            assert!(variant_scalars_equal(
                &restored.execute_scalar(row, &mut ctx)?,
                &expected.execute_scalar(row, &mut ctx)?,
            ));
        }
        Ok(())
    }
}
