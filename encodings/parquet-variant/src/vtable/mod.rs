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
    mod shredding;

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
    use vortex_array::MaskFuture;
    use vortex_array::VortexSessionExecute;
    use vortex_array::aggregate_fn::fns::all_non_distinct::variant_scalars_equal;
    use vortex_array::arrays::Chunked;
    use vortex_array::arrays::ChunkedArray;
    use vortex_array::arrays::ConstantArray;
    use vortex_array::arrays::PiecewiseSequenceArray;
    use vortex_array::arrays::PrimitiveArray;
    use vortex_array::arrays::StructArray as VxStruct;
    use vortex_array::arrays::VarBinViewArray;
    use vortex_array::arrays::VariantArray;
    use vortex_array::arrays::chunked::ChunkedArrayExt;
    use vortex_array::arrays::variant::VariantArraySlotsExt;
    use vortex_array::assert_arrays_eq;
    use vortex_array::dtype::DType;
    use vortex_array::dtype::Nullability;
    use vortex_array::dtype::PType;
    use vortex_array::dtype::session::DTypeSessionExt;
    use vortex_array::expr::BoundExpression;
    use vortex_array::serde::SerializeOptions;
    use vortex_array::serde::SerializedArray;
    use vortex_array::session::ArraySessionExt;
    use vortex_array::stream::ArrayStreamAdapter;
    use vortex_array::stream::ArrayStreamExt;
    use vortex_array::test_harness::assert_decode_rejects_non_nullable;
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
    use vortex_expr::ArrayExprExt;
    use vortex_expr::and;
    use vortex_expr::gt;
    use vortex_expr::lit;
    use vortex_expr::root;
    use vortex_file::OpenOptionsSessionExt;
    use vortex_file::WriteOptionsSessionExt;
    use vortex_file::v2::ScanDriver;
    use vortex_functions::expr::variant_get;
    use vortex_functions::variant_get::VariantPath;
    use vortex_functions::variant_get::VariantPathElement;
    use vortex_io::runtime::tokio::TokioRuntime;
    use vortex_io::session::RuntimeSession;
    use vortex_layout::VTable;
    use vortex_layout::layouts::chunked::writer::ChunkedLayoutStrategy;
    use vortex_layout::layouts::flat::writer::FlatLayoutStrategy;
    use vortex_layout::layouts::table::TableStrategy;
    use vortex_layout::layouts::variant::Variant as VariantLayoutEncoding;
    use vortex_layout::scan::v2::ScanBuilder;
    use vortex_layout::segments::CountingSegmentSource;
    use vortex_layout::session::LayoutSession;
    use vortex_layout::session::LayoutSessionExt;
    use vortex_mask::Mask;
    use vortex_session::VortexSession;
    use vortex_session::registry::ReadContext;

    use crate::ParquetVariant;
    use crate::array::ParquetVariantArraySlotsExt;
    use crate::unify_variant_shredding;

    static SESSION: LazyLock<VortexSession> = LazyLock::new(|| {
        let session = VortexSession::empty();
        crate::initialize(&session);
        session
    });

    #[rstest]
    #[tokio::test]
    async fn repeated_variant_predicates_respect_sparse_masks(
        parquet_variant_file_session: VortexResult<VortexSession>,
    ) -> VortexResult<()> {
        let session = parquet_variant_file_session?;
        crate::initialize(&session);
        let rows: Vec<_> = (0..1000)
            .map(|i| match i % 3 {
                0 => r#"{"a":12,"b":11}"#,
                1 => r#"{"a":0,"b":11}"#,
                _ => r#"{"a":12}"#,
            })
            .collect();
        let json: ArrowArrayRef = Arc::new(StringArray::from(rows));
        let input = ParquetVariant::from_arrow_variant(&json_to_variant(&json)?, &session.arrow())?;
        let field = |name| {
            variant_get(
                root(),
                VariantPath::field(name),
                Some(DType::Primitive(PType::I32, Nullability::Nullable)),
            )
        };
        let mut bytes = ByteBufferMut::empty();
        session
            .write_options()
            .with_strategy(Arc::new(FlatLayoutStrategy::default()))
            .write(&mut bytes, input.to_array_stream())
            .await?;
        let file = session.open_options().open_buffer(bytes)?;
        let reader = file.layout_reader()?;
        let predicate =
            and(gt(field("a"), lit(0i32)), gt(field("b"), lit(0i32))).bind(file.dtype())?;
        for selected in [0, 10, 1000] {
            let keep = |i| i % 100 < selected / 10;
            let mask = Mask::from_iter((0..1000).map(keep));
            let result = reader
                .filter_evaluation(&(0..1000), &predicate, MaskFuture::ready(mask))?
                .await?;
            assert_eq!(
                result,
                Mask::from_iter((0..1000).map(|i| keep(i) && i % 3 == 0))
            );
        }

        Ok(())
    }

    async fn scan_v2(
        session: &VortexSession,
        file: &vortex_file::VortexFile,
        projection: BoundExpression,
    ) -> VortexResult<ArrayRef> {
        let scan = ScanBuilder::new(session.clone(), file.scan_file()).with_projection(projection);
        let driver = ScanDriver::new(TokioRuntime::current(), 2, true);
        ArrayStreamAdapter::new(scan.dtype().clone(), driver.run(scan))
            .read_all()
            .await
    }

    #[rstest]
    #[case::coalesced_nullable_v1([true, true, true, false], &[3, 1], false, true, false)]
    #[case::coalesced_nullable_v2([true, true, true, false], &[3, 1], false, true, true)]
    #[case::alternating_non_null_v1([true, false, true, false], &[1, 1, 1, 1], false, false, false)]
    #[case::nested_overlap_non_null_v2([true, false, true, false], &[1, 1, 1, 1], true, false, true)]
    #[tokio::test]
    async fn projected_field_reads_residual_only_for_incomplete_chunks(
        #[case] complete: [bool; 4],
        #[case] run_lengths: &[usize],
        #[case] nested_overlap: bool,
        #[case] nullable: bool,
        #[case] v2: bool,
        parquet_variant_file_session: VortexResult<VortexSession>,
    ) -> VortexResult<()> {
        const ROWS: u8 = 4;
        let session = parquet_variant_file_session?;
        crate::initialize(&session);
        let mut chunks = Vec::new();
        for (chunk, complete) in (0..).zip(complete) {
            // Keep a shredded value under a SQL-null core, and a distinct fallback in each run.
            let rows: Vec<_> = (0..ROWS)
                .map(|row| {
                    if nullable && row == 0 {
                        None
                    } else if complete {
                        Some(r#"{"extra":true}"#.to_owned())
                    } else if nested_overlap {
                        Some(r#"{"z":{"residual":true}}"#.to_owned())
                    } else {
                        Some(format!(r#"{{"a":{}}}"#, chunk * ROWS + row))
                    }
                })
                .collect();
            let json: ArrowArrayRef = Arc::new(StringArray::from(rows));
            let core =
                ParquetVariant::from_arrow_variant(&json_to_variant(&json)?, &session.arrow())?;
            assert_eq!(core.dtype().is_nullable(), nullable);
            let nested = VxStruct::from_fields(&[(
                "n",
                ConstantArray::new(1i32, usize::from(ROWS)).into_array(),
            )])?
            .into_array();
            let shredded = VxStruct::from_fields(&[
                (
                    "a",
                    PrimitiveArray::from_option_iter((0..ROWS).map(|row| {
                        ((nullable && row == 0) || complete || nested_overlap)
                            .then_some(i32::from(chunk * ROWS + row))
                    }))
                    .into_array(),
                ),
                ("b", nested.clone()),
                ("z", nested),
            ])?
            .into_array();
            chunks.push(VariantArray::try_new(core, Some(shredded))?.into_array());
        }
        let dtype = chunks[0].dtype().clone();
        let chunks = ChunkedArray::try_new(chunks, dtype)?.into_array();
        let leaf = Arc::new(ChunkedLayoutStrategy::new(FlatLayoutStrategy::default()));
        let strategy = TableStrategy::new(Arc::<ChunkedLayoutStrategy>::clone(&leaf), leaf);
        let mut bytes = ByteBufferMut::empty();
        session
            .write_options()
            .with_strategy(Arc::new(strategy))
            .write(&mut bytes, chunks.to_array_stream())
            .await?;
        let file = session.open_options().open_buffer(bytes)?;
        let source = Arc::new(CountingSegmentSource::new(file.segment_source()));
        let file = file.with_segment_source(Arc::<CountingSegmentSource>::clone(&source));
        let runs = file.footer().layout().children()?;
        assert_eq!(runs.len(), run_lengths.len());
        let extract = variant_get(
            root(),
            VariantPath::field("a"),
            Some(DType::Primitive(PType::I32, Nullability::Nullable)),
        );
        let projection = extract.bind(file.dtype())?;
        let actual = if v2 {
            scan_v2(&session, &file, projection).await?
        } else {
            file.scan()?
                .with_projection(projection)
                .into_array_stream()?
                .read_all()
                .await?
        };
        assert_arrays_eq!(
            actual,
            PrimitiveArray::from_option_iter(
                (0..ROWS * u8::try_from(complete.len())?)
                    .map(|row| (!nullable || !row.is_multiple_of(ROWS)).then_some(i32::from(row)))
            ),
            &mut session.create_execution_ctx()
        );
        let requested = source.requested_segments();
        let mut start = 0;
        for (run, &length) in runs.iter().zip(run_lengths) {
            assert!(run.is::<VariantLayoutEncoding>());
            assert_eq!(run.row_count(), u64::try_from(length)? * u64::from(ROWS));
            let core = &run.children()?[0];
            let mut segments = Vec::new();
            for layout in core.depth_first_traversal() {
                segments.extend(layout?.segment_ids());
            }
            assert!(!segments.is_empty());
            for id in segments {
                assert_eq!(
                    requested.contains(&id),
                    !complete[start],
                    "core segment {id}"
                );
            }
            start += length;
        }
        Ok(())
    }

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

    #[test]
    fn test_decode_rejects_validity_child_on_non_nullable_dtype() -> VortexResult<()> {
        let metadata = VarBinViewArray::from_iter_bin([b"\x01\x00", b"\x01\x00"]).into_array();
        let value = VarBinViewArray::from_iter_nullable_bin([Some(b"\x00"), None]).into_array();
        let array = ParquetVariant::try_new(
            Validity::from_iter([true, false]),
            metadata,
            Some(value),
            None,
        )?
        .into_array();
        assert_decode_rejects_non_nullable(&array, &SESSION)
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
        file_session_with_layout_edition(true)
    }

    fn file_session_with_layout_edition(include_variant: bool) -> VortexResult<VortexSession> {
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
                if !include_variant
                    && kind == ComponentKind::Layout
                    && id == VariantLayoutEncoding.id()
                {
                    continue;
                }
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
            "vortex.variant_keys",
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
        let raw: ArrowArrayRef = Arc::new(StringArray::from(vec![r#"{"a":77,"raw_only":true}"#]));
        let mut chunks = vec![ParquetVariant::from_arrow_variant(
            &json_to_variant(&raw)?,
            &SESSION.arrow(),
        )?];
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

    /// The write's edition selects the physical layout. Both layouts preserve shredded
    /// and residual fields when reading the whole Variant or projecting a path.
    #[rstest]
    #[tokio::test]
    async fn test_file_roundtrip_shredded_object_across_editions(
        #[values(false, true)] include_variant: bool,
    ) -> VortexResult<()> {
        // Build with the opposite layout permission to exercise the edition of the actual write.
        let builder_session = file_session_with_layout_edition(!include_variant)?;
        let strategy = vortex_file::WriteStrategyBuilder::from_session(&builder_session).build();
        let session = file_session_with_layout_edition(include_variant)?;
        crate::initialize(&session);

        // Only some events have a `commit`, and `commit.rev` stays in its residual value.
        let json: ArrowArrayRef = Arc::new(StringArray::from(vec![
            r#"{"kind":"commit","n":1,"commit":{"collection":"post","rev":7}}"#,
            r#"{"kind":"identity","n":2}"#,
            r#"{"kind":"commit","n":3,"commit":{"collection":"like","rev":8}}"#,
        ]));
        let shredding = ShreddedSchemaBuilder::new()
            .with_path("kind", &DataType::Utf8)?
            .with_path("commit.collection", &DataType::Utf8)?
            .build();
        let shredded = shred_variant(&json_to_variant(&json)?, &shredding)?;
        let expected = ParquetVariant::from_arrow_variant(&shredded, &session.arrow())?;

        let mut bytes = ByteBufferMut::empty();
        session
            .write_options()
            .with_strategy(strategy)
            .write(&mut bytes, expected.to_array_stream())
            .await?;
        let bytes = bytes.freeze();
        let file = session.open_options().open_buffer(bytes.clone())?;
        // Open a second handle so ScanV2 starts with unloaded Variant dtype segments.
        let v2_file = session.open_options().open_buffer(bytes)?;
        let layout = file.footer().layout();
        assert!(layout.dtype().is_variant());
        assert_eq!(layout.is::<VariantLayoutEncoding>(), include_variant);

        let utf8 = DType::Utf8(Nullability::Nullable);
        let i64 = DType::Primitive(PType::I64, Nullability::Nullable);
        let mut ctx = session.create_execution_ctx();
        let actual = file.scan()?.into_array_stream()?.read_all().await?;
        let actual_v2 = scan_v2(&session, &v2_file, root().bind(v2_file.dtype())?).await?;
        for (path, dtype) in [
            // A shredded leaf, and a leaf of a shredded object.
            (VariantPath::field("kind"), utf8.clone()),
            (
                VariantPath::new([
                    VariantPathElement::field("commit"),
                    VariantPathElement::field("collection"),
                ]),
                utf8,
            ),
            // A field in the residual value of a shredded object, and one in the core storage.
            (
                VariantPath::new([
                    VariantPathElement::field("commit"),
                    VariantPathElement::field("rev"),
                ]),
                i64.clone(),
            ),
            (VariantPath::field("n"), i64),
        ] {
            let extraction = variant_get(root(), path.clone(), Some(dtype));
            let extracted = expected
                .clone()
                .apply(&extraction)?
                .execute::<ArrayRef>(&mut ctx)?;

            // Extracting from the Variant read back by both scan engines.
            for full in [&actual, &actual_v2] {
                assert_arrays_eq!(
                    full.clone()
                        .apply(&extraction)?
                        .execute::<ArrayRef>(&mut ctx)?,
                    extracted,
                    &mut ctx
                );
            }
            // Extracting in both scan engines, which read the column that holds the path.
            let projection = extraction.bind(file.dtype())?;
            let scanned = file
                .scan()?
                .with_projection(projection.clone())
                .into_array_stream()?
                .read_all()
                .await?;
            assert_arrays_eq!(scanned, extracted, &mut ctx);
            let scanned_v2 = scan_v2(&session, &v2_file, projection).await?;
            assert_arrays_eq!(scanned_v2, extracted, &mut ctx);
        }
        Ok(())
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

    #[test]
    fn interleaved_take_merges_compatible_variant_storage() -> VortexResult<()> {
        let mut ctx = SESSION.create_execution_ctx();
        let raw = shredded_chunk(
            &[
                Some(r#"{"k":"one"}"#),
                None,
                Some(r#"{"k":"two"}"#),
                Some(r#"{"k":"three"}"#),
            ],
            "k",
            &DataType::Utf8,
        )?;
        let typed = raw.clone().execute::<VariantArray>(&mut ctx)?;
        // A layout reader can already have canonicalized the unshredded core.
        let core = VariantArray::try_new(typed.core_storage().clone(), None)?;
        let wrapped =
            VariantArray::try_new(core.into_array(), typed.shredded().cloned())?.into_array();
        let input = ChunkedArray::from_iter([wrapped.slice(0..2)?, wrapped.slice(2..4)?]);
        let nullable = PrimitiveArray::from_option_iter([
            Some(3u64),
            Some(0),
            None,
            Some(2),
            Some(1),
            Some(3),
        ])
        .into_array();
        let pieces = PiecewiseSequenceArray::try_new(
            buffer![0u64, 2, 1, 3].into_array(),
            ConstantArray::new(1u64, 4).into_array(),
            ConstantArray::new(1u64, 4).into_array(),
            4,
        )?
        .into_array();
        // Both primitive takes visit every row, but only the first preserves local order.
        let interleaved = buffer![0u64, 2, 1, 3].into_array();
        let reversed = buffer![1u64, 3, 0, 2].into_array();
        for indices in [nullable, pieces, interleaved, reversed] {
            let taken = input
                .take(indices.clone())?
                .execute::<VariantArray>(&mut ctx)?;
            // The final reorder can leave a lazy take over the merged storage.
            let core = taken
                .core_storage()
                .clone()
                .execute::<VariantArray>(&mut ctx)?;
            assert!(core.core_storage().is::<ParquetVariant>());
            // Compatible physical columns should grow with source chunks, not output runs.
            for child in taken.as_ref().depth_first_traversal() {
                if let Some(chunks) = child.as_opt::<Chunked>() {
                    assert!(chunks.nchunks() <= input.nchunks());
                }
            }
            assert_arrays_eq!(taken, raw.take(indices)?, &mut ctx);
        }
        Ok(())
    }

    /// Arrow export rejects un-unified conflicting or shadowed shredding, and preserves every row
    /// once `unify_variant_shredding` has been applied.
    #[rstest]
    #[case::conflicting_object_and_scalar(
        shredded_chunk(&[None, Some(r#"{"a":{"x":7,"y":"z"}}"#)], "a.x", &DataType::Int64),
        shredded_chunk(&[None, Some(r#"{"a":42,"extra":0}"#)], "a", &DataType::Int32),
        Some(2),
        true,
    )]
    #[case::missing_field(
        shredded_chunk(&[Some("[]")], "b", &DataType::Boolean),
        shredded_chunk(&[Some(r#"{"a":[{"x":2},{"y":4},null]}"#)], "a", &DataType::Utf8),
        Some(2),
        false,
    )]
    #[case::nested_field(
        shredded_chunk(&[None], "a", &DataType::Int32),
        shredded_chunk(
            &[Some(r#"{"a":[],"b":{}}"#), Some(r#"{"b":false}"#)],
            "a[*].x",
            &DataType::Int32,
        ),
        None,
        true,
    )]
    #[case::residual_field_shredded_elsewhere(
        shredded_chunk(&[Some(r#"{"a":{"x":7,"y":"z"}}"#)], "b", &DataType::Boolean),
        shredded_chunk(&[Some("{}")], "a.x", &DataType::Int64),
        Some(8),
        true,
    )]
    #[case::top_level(
        shredded_chunk(&[Some("3")], "", &DataType::Int32),
        shredded_chunk(&[Some(r#""hello""#); 2], "", &DataType::Utf8),
        None,
        true,
    )]
    #[tokio::test]
    async fn test_file_roundtrip_mixed_shredding_exports_to_arrow(
        #[case] first: VortexResult<ArrayRef>,
        #[case] second: VortexResult<ArrayRef>,
        #[case] row_block_size: Option<usize>,
        #[case] requires_unify: bool,
        parquet_variant_file_session: VortexResult<VortexSession>,
    ) -> VortexResult<()> {
        let session = parquet_variant_file_session?;
        let dtype = DType::Variant(Nullability::Nullable);
        let expected = ChunkedArray::try_new([first?, second?], dtype.clone())?.into_array();
        let mut strategy = vortex_file::WriteStrategyBuilder::from_session(&session);
        if let Some(size) = row_block_size {
            strategy = strategy.with_row_block_size(size);
        }

        let mut bytes = ByteBufferMut::empty();
        session
            .write_options()
            .with_strategy(strategy.build())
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
        if requires_unify {
            let err = actual
                .clone()
                .execute_arrow(Some(&field), &mut ctx)
                .unwrap_err();
            assert!(err.to_string().contains("unify_variant_shredding"), "{err}");
        }
        let unified = unify_variant_shredding(actual, &mut ctx)?;
        let exported = unified.execute_arrow(Some(&field), &mut ctx)?;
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
