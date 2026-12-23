// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! Arrow schema downgrading and `RecordBatch` conversion for the web explorer.

use std::sync::Arc;

use arrow_array::RecordBatch;
use arrow_array::RecordBatchOptions;
use arrow_array::cast::AsArray;
use arrow_array::make_array;
use arrow_buffer::NullBuffer;
use arrow_schema::DataType;
use arrow_schema::Field;
use arrow_schema::FieldRef;
use arrow_schema::Schema;
use vortex::array::ArrayRef;
use vortex::array::VortexSessionExecute;
use vortex::array::dtype::DType;
use vortex::error::VortexResult;
use vortex::session::VortexSession;
use vortex_arrow::ArrowSessionExt;
use vortex_arrow::ExecuteArrowExt;

fn downgrade_field(field: &FieldRef) -> FieldRef {
    let downgraded = downgrade_arrow_type(field.data_type().clone());
    if downgraded == *field.data_type() {
        Arc::clone(field)
    } else {
        Arc::new(field.as_ref().clone().with_data_type(downgraded))
    }
}

/// Downgrade Arrow types that the JS `apache-arrow` library cannot decode accurately.
///
/// `*View` types become `Large*`, and `Decimal32`/`Decimal64` widen to `Decimal128` because
/// Arrow JS 21.2.0 formats 8-byte decimals through `BigUint64Array`, losing the sign bit.
pub(crate) fn downgrade_arrow_type(dt: DataType) -> DataType {
    match dt {
        DataType::Utf8View => DataType::LargeUtf8,
        DataType::BinaryView => DataType::LargeBinary,
        DataType::Decimal32(precision, scale) | DataType::Decimal64(precision, scale) => {
            DataType::Decimal128(precision, scale)
        }
        DataType::Struct(fields) => DataType::Struct(fields.iter().map(downgrade_field).collect()),
        DataType::List(field) => DataType::List(downgrade_field(&field)),
        DataType::LargeList(field) => DataType::LargeList(downgrade_field(&field)),
        DataType::FixedSizeList(field, size) => {
            DataType::FixedSizeList(downgrade_field(&field), size)
        }
        DataType::Map(entries, keys_sorted) => {
            DataType::Map(downgrade_field(&entries), keys_sorted)
        }
        other => other,
    }
}

/// Create an Arrow Schema from a Vortex DType, with view types downgraded.
///
/// Top-level `DType::Struct` values are flattened into columns; when the struct itself is
/// nullable, each top-level field is marked nullable so top-level struct nulls can be merged
/// into every child column when building a `RecordBatch`.
pub(crate) fn dtype_to_schema(
    session: &VortexSession,
    dtype: &DType,
    default_name: &str,
) -> VortexResult<Schema> {
    let (schema, force_nullable) = match dtype {
        DType::Struct(_, nullability) => (
            session.arrow().to_arrow_schema(dtype)?,
            nullability.is_nullable(),
        ),
        other => (
            Schema::new(vec![session.arrow().to_arrow_field(default_name, other)?]),
            false,
        ),
    };
    Ok(Schema::new_with_metadata(
        schema
            .fields()
            .iter()
            .map(|field| {
                let downgraded = downgrade_field(field);
                if force_nullable && !downgraded.is_nullable() {
                    Arc::new(downgraded.as_ref().clone().with_nullable(true))
                } else {
                    downgraded
                }
            })
            .collect::<Vec<_>>(),
        schema.metadata().clone(),
    ))
}

/// Convert a Vortex ArrayRef into an Arrow RecordBatch using the given schema.
///
/// Always executes against an explicit target type to ensure view types are avoided.
pub(crate) fn array_to_record_batch(
    session: &VortexSession,
    array: ArrayRef,
    dtype: &DType,
    schema: &Arc<Schema>,
) -> VortexResult<RecordBatch> {
    let target = match dtype {
        DType::Struct(..) => Field::new(
            "",
            DataType::Struct(schema.fields().clone()),
            array.dtype().is_nullable(),
        ),
        _ => schema
            .field(0)
            .as_ref()
            .clone()
            .with_nullable(array.dtype().is_nullable()),
    };
    let mut ctx = session.create_execution_ctx();
    let arrow = array.execute_arrow(Some(&target), &mut ctx)?;
    if matches!(dtype, DType::Struct(..)) {
        let row_count = arrow.len();
        let (_fields, columns, nulls) = arrow.as_struct().clone().into_parts();
        let columns = match nulls.filter(|n| n.null_count() > 0) {
            Some(struct_nulls) => columns
                .into_iter()
                .map(|col| {
                    if matches!(col.data_type(), DataType::Null) {
                        return col;
                    }
                    let merged = NullBuffer::union(Some(&struct_nulls), col.nulls());
                    // SAFETY: `col` is already a valid Arrow array from `execute_arrow` with the
                    // same length as `struct_nulls`, and `merged` only restricts validity without
                    // unmasking any previously null slot. Skipping re-validation also preserves
                    // Vortex `VarBinArray` exports that may hold non-UTF-8 bytes in null slots.
                    let data =
                        unsafe { col.to_data().into_builder().nulls(merged).build_unchecked() };
                    make_array(data)
                })
                .collect(),
            None => columns,
        };
        let options = RecordBatchOptions::default().with_row_count(Some(row_count));
        Ok(RecordBatch::try_new_with_options(
            Arc::clone(schema),
            columns,
            &options,
        )?)
    } else {
        Ok(RecordBatch::try_new(Arc::clone(schema), vec![arrow])?)
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use arrow_array::Array;
    use arrow_array::Decimal128Array;
    use arrow_array::cast::AsArray;
    use arrow_ipc::writer::StreamWriter;
    use arrow_schema::DataType;
    use arrow_schema::Field;
    use arrow_schema::Fields;
    use vortex::VortexSessionDefault;
    use vortex::array::IntoArray;
    use vortex::array::arrays::DecimalArray;
    use vortex::array::arrays::ExtensionArray;
    use vortex::array::arrays::FixedSizeListArray;
    use vortex::array::arrays::ListViewArray;
    use vortex::array::arrays::NullArray;
    use vortex::array::arrays::PrimitiveArray;
    use vortex::array::arrays::StructArray;
    use vortex::array::arrays::VarBinArray;
    use vortex::array::arrays::VarBinViewArray;
    use vortex::array::dtype::DecimalDType;
    use vortex::array::dtype::Nullability;
    use vortex::array::dtype::extension::ExtDType;
    use vortex::array::validity::Validity;
    use vortex::buffer::ByteBuffer;
    use vortex::buffer::buffer;
    use vortex::encodings::uuid::Uuid;
    use vortex::encodings::uuid::UuidMetadata;
    use vortex::error::VortexResult;
    use vortex::session::VortexSession;

    use super::*;

    #[test]
    fn test_downgrade_arrow_type_recurses_through_containers() {
        let item_utf8 = Arc::new(Field::new("item", DataType::Utf8View, true));
        let item_bin = Arc::new(Field::new("item", DataType::BinaryView, false));

        assert_eq!(
            downgrade_arrow_type(DataType::List(Arc::clone(&item_utf8))),
            DataType::List(Arc::new(Field::new("item", DataType::LargeUtf8, true)))
        );
        assert_eq!(
            downgrade_arrow_type(DataType::LargeList(Arc::clone(&item_bin))),
            DataType::LargeList(Arc::new(Field::new("item", DataType::LargeBinary, false)))
        );
        assert_eq!(
            downgrade_arrow_type(DataType::FixedSizeList(Arc::clone(&item_utf8), 3)),
            DataType::FixedSizeList(Arc::new(Field::new("item", DataType::LargeUtf8, true)), 3)
        );

        let map_entries = Arc::new(Field::new(
            "entries",
            DataType::Struct(Fields::from(vec![
                Field::new("key", DataType::Utf8View, false),
                Field::new("value", DataType::BinaryView, true),
            ])),
            false,
        ));
        assert_eq!(
            downgrade_arrow_type(DataType::Map(map_entries, true)),
            DataType::Map(
                Arc::new(Field::new(
                    "entries",
                    DataType::Struct(Fields::from(vec![
                        Field::new("key", DataType::LargeUtf8, false),
                        Field::new("value", DataType::LargeBinary, true),
                    ])),
                    false,
                )),
                true,
            )
        );
    }

    #[test]
    fn test_array_to_record_batch_flattens_nullable_struct_with_nulls() -> VortexResult<()> {
        let session = VortexSession::default();
        let ints = PrimitiveArray::from_iter([1i32, 2, 3, 4]).into_array();
        let strs = VarBinViewArray::from_iter_nullable_str([Some("x"), Some("y"), None, Some("w")])
            .into_array();
        let nulls = NullArray::new(4).into_array();
        let struct_array = StructArray::try_new(
            ["a", "b", "c"].into(),
            vec![ints, strs, nulls],
            4,
            Validity::from_iter([true, false, true, true]),
        )?
        .into_array();
        let dtype = struct_array.dtype().clone();

        let schema = Arc::new(dtype_to_schema(&session, &dtype, "value")?);
        assert_eq!(schema.fields().len(), 3);
        assert_eq!(schema.field(0).name(), "a");
        assert!(schema.field(0).is_nullable());
        assert_eq!(schema.field(1).name(), "b");
        assert!(schema.field(1).is_nullable());
        assert_eq!(schema.field(1).data_type(), &DataType::LargeUtf8);
        assert_eq!(schema.field(2).name(), "c");
        assert!(schema.field(2).is_nullable());

        let batch = array_to_record_batch(&session, struct_array, &dtype, &schema)?;
        assert_eq!(batch.num_rows(), 4);
        assert_eq!(batch.num_columns(), 3);

        let col_a = batch
            .column(0)
            .as_primitive::<arrow_array::types::Int32Type>();
        assert_eq!(col_a.null_count(), 1);
        assert!(col_a.is_valid(0));
        assert!(col_a.is_null(1));
        assert!(col_a.is_valid(2));
        assert!(col_a.is_valid(3));

        let col_b = batch.column(1).as_string::<i64>();
        assert_eq!(col_b.null_count(), 2);
        assert!(col_b.is_valid(0));
        assert!(col_b.is_null(1));
        assert!(col_b.is_null(2));
        assert!(col_b.is_valid(3));

        assert_eq!(batch.column(2).data_type(), &DataType::Null);
        assert_eq!(batch.column(2).logical_null_count(), 4);

        let mut ipc_buf = Vec::new();
        let mut writer = StreamWriter::try_new(&mut ipc_buf, &schema)?;
        writer.write(&batch)?;
        writer.finish()?;
        assert!(!ipc_buf.is_empty());
        Ok(())
    }

    #[test]
    fn test_array_to_record_batch_flattens_sliced_nullable_struct() -> VortexResult<()> {
        let session = VortexSession::default();
        let a = PrimitiveArray::from_iter([10i32, 20, 30, 40]).into_array();
        let b = VarBinViewArray::from_iter_str(["a", "b", "c", "d"]).into_array();
        let struct_array = StructArray::try_new(
            ["a", "b"].into(),
            vec![a, b],
            4,
            Validity::from_iter([true, true, false, true]),
        )?
        .into_array();
        let sliced = struct_array.slice(1..4)?;
        let dtype = sliced.dtype().clone();

        let schema = Arc::new(dtype_to_schema(&session, &dtype, "value")?);
        let batch = array_to_record_batch(&session, sliced, &dtype, &schema)?;
        assert_eq!(batch.num_rows(), 3);
        assert_eq!(batch.num_columns(), 2);

        let col_a = batch
            .column(0)
            .as_primitive::<arrow_array::types::Int32Type>();
        assert!(col_a.is_valid(0));
        assert_eq!(col_a.value(0), 20);
        assert!(col_a.is_null(1));
        assert!(col_a.is_valid(2));
        assert_eq!(col_a.value(2), 40);

        let col_b = batch.column(1).as_string::<i64>();
        assert!(col_b.is_valid(0));
        assert_eq!(col_b.value(0), "b");
        assert!(col_b.is_null(1));
        assert!(col_b.is_valid(2));
        assert_eq!(col_b.value(2), "d");

        Ok(())
    }

    #[test]
    fn test_array_to_record_batch_unwraps_non_nullable_struct() -> VortexResult<()> {
        let session = VortexSession::default();
        let elements = VarBinViewArray::from_iter_str(["a", "b", "c", "d"]).into_array();
        let fsl = FixedSizeListArray::try_new(elements, 2, Validity::NonNullable, 2)?.into_array();
        let list_elements = VarBinViewArray::from_iter_str(["p", "q"]).into_array();
        let mut ctx = session.create_execution_ctx();
        let list_view = ListViewArray::try_new(
            list_elements,
            PrimitiveArray::new(buffer![0u32, 1], Validity::NonNullable).into_array(),
            PrimitiveArray::new(buffer![1u32, 1], Validity::NonNullable).into_array(),
            Validity::NonNullable,
            &mut ctx,
        )?
        .into_array();
        let root = StructArray::try_new(
            ["fsl", "lv"].into(),
            vec![fsl, list_view],
            2,
            Validity::NonNullable,
        )?
        .into_array();
        let dtype = root.dtype().clone();

        let schema = Arc::new(dtype_to_schema(&session, &dtype, "value")?);
        assert_eq!(schema.fields().len(), 2);
        assert_eq!(
            schema.field(0).data_type(),
            &DataType::FixedSizeList(
                Arc::new(Field::new_list_field(DataType::LargeUtf8, false)),
                2
            )
        );
        assert_eq!(
            schema.field(1).data_type(),
            &DataType::List(Arc::new(Field::new_list_field(DataType::LargeUtf8, false)))
        );

        let batch = array_to_record_batch(&session, root, &dtype, &schema)?;
        assert_eq!(batch.num_rows(), 2);
        assert_eq!(batch.num_columns(), 2);
        Ok(())
    }

    #[test]
    fn test_array_to_record_batch_handles_varbin_invalid_utf8_in_null_slot() -> VortexResult<()> {
        let session = VortexSession::default();
        let offsets = PrimitiveArray::from_iter([0u32, 1, 2, 3]).into_array();
        let bytes = ByteBuffer::from(vec![b'a', 0xff, b'b']);
        let mut ctx = session.create_execution_ctx();
        let strings = VarBinArray::try_new(
            offsets,
            bytes,
            DType::Utf8(Nullability::Nullable),
            Validity::from_iter([true, false, true]),
            &mut ctx,
        )?
        .into_array();
        let struct_array = StructArray::try_new(
            ["s"].into(),
            vec![strings],
            3,
            Validity::from_iter([true, true, false]),
        )?
        .into_array();
        let dtype = struct_array.dtype().clone();

        let schema = Arc::new(dtype_to_schema(&session, &dtype, "value")?);
        let batch = array_to_record_batch(&session, struct_array, &dtype, &schema)?;
        let col = batch.column(0).as_string::<i64>();
        assert_eq!(col.len(), 3);
        assert!(col.is_valid(0));
        assert_eq!(col.value(0), "a");
        assert!(col.is_null(1));
        assert!(col.is_null(2));
        Ok(())
    }

    #[test]
    fn test_array_to_record_batch_preserves_direct_extension_metadata() -> VortexResult<()> {
        let session = VortexSession::default();
        let uuid_dtype =
            ExtDType::<Uuid>::try_new(UuidMetadata::default(), Nullability::NonNullable)?.erased();
        let storage = FixedSizeListArray::try_new(
            PrimitiveArray::from_iter([0u8; 16]).into_array(),
            16,
            Validity::NonNullable,
            1,
        )?
        .into_array();
        let array = ExtensionArray::try_new(uuid_dtype, storage)?.into_array();
        let dtype = array.dtype().clone();

        let schema = Arc::new(dtype_to_schema(&session, &dtype, "value")?);
        assert_eq!(
            schema
                .field(0)
                .metadata()
                .get("ARROW:extension:name")
                .map(String::as_str),
            Some("arrow.uuid")
        );

        let batch = array_to_record_batch(&session, array, &dtype, &schema)?;
        assert_eq!(batch.num_rows(), 1);
        assert_eq!(batch.num_columns(), 1);
        assert_eq!(batch.column(0).data_type(), &DataType::FixedSizeBinary(16));
        Ok(())
    }

    #[test]
    fn test_array_to_record_batch_widens_small_decimals_for_js() -> VortexResult<()> {
        let session = VortexSession::default();
        let mut ctx = session.create_execution_ctx();
        let neg_dec64 = DecimalArray::new(
            buffer![-1i64, 42i64],
            DecimalDType::new(10, 0),
            Validity::NonNullable,
            &mut ctx,
        )
        .into_array();
        let nested_dec32 = StructArray::try_new(
            ["amount"].into(),
            vec![
                DecimalArray::new(
                    buffer![-125i32, 300i32],
                    DecimalDType::new(9, 2),
                    Validity::NonNullable,
                    &mut ctx,
                )
                .into_array(),
            ],
            2,
            Validity::NonNullable,
        )?
        .into_array();
        let root = StructArray::try_new(
            ["balance", "nested"].into(),
            vec![neg_dec64, nested_dec32],
            2,
            Validity::NonNullable,
        )?
        .into_array();
        let dtype = root.dtype().clone();

        let schema = Arc::new(dtype_to_schema(&session, &dtype, "value")?);
        assert_eq!(
            schema.field_with_name("balance")?.data_type(),
            &DataType::Decimal128(10, 0)
        );
        assert_eq!(
            schema.field_with_name("nested")?.data_type(),
            &DataType::Struct(Fields::from(vec![Field::new(
                "amount",
                DataType::Decimal128(9, 2),
                false,
            )]))
        );

        let batch = array_to_record_batch(&session, root, &dtype, &schema)?;
        let balance = batch
            .column(0)
            .as_any()
            .downcast_ref::<Decimal128Array>()
            .expect("Decimal128Array");
        assert_eq!(balance.value(0), -1);
        assert_eq!(balance.value(1), 42);

        let nested_col = batch.column(1).as_struct();
        let amount = nested_col
            .column(0)
            .as_any()
            .downcast_ref::<Decimal128Array>()
            .expect("Decimal128Array");
        assert_eq!(amount.value(0), -125);
        assert_eq!(amount.value(1), 300);
        Ok(())
    }
}
