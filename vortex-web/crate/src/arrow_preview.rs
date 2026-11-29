// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! Arrow schema downgrading and `RecordBatch` conversion for the web explorer.

use std::sync::Arc;

use arrow_array::RecordBatch;
use arrow_array::RecordBatchOptions;
use arrow_array::cast::AsArray;
use arrow_schema::DataType;
use arrow_schema::Field;
use arrow_schema::FieldRef;
use arrow_schema::Schema;
use vortex::array::ArrayRef;
use vortex::array::VortexSessionExecute;
use vortex::array::dtype::DType;
use vortex::array::dtype::Nullability;
use vortex::error::VortexResult;
use vortex::error::vortex_ensure;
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

/// Downgrade Arrow `*View` types to their non-view equivalents so the JS
/// `apache-arrow` library can decode them.
pub(crate) fn downgrade_arrow_type(dt: DataType) -> DataType {
    match dt {
        DataType::Utf8View => DataType::LargeUtf8,
        DataType::BinaryView => DataType::LargeBinary,
        DataType::Struct(fields) => DataType::Struct(fields.iter().map(downgrade_field).collect()),
        DataType::List(field) | DataType::ListView(field) => {
            DataType::List(downgrade_field(&field))
        }
        DataType::LargeList(field) | DataType::LargeListView(field) => {
            DataType::LargeList(downgrade_field(&field))
        }
        DataType::FixedSizeList(field, size) => {
            DataType::FixedSizeList(downgrade_field(&field), size)
        }
        DataType::Dictionary(key, value) => {
            DataType::Dictionary(key, Box::new(downgrade_arrow_type(*value)))
        }
        DataType::Map(entries, keys_sorted) => {
            DataType::Map(downgrade_field(&entries), keys_sorted)
        }
        DataType::RunEndEncoded(run_ends, values) => {
            DataType::RunEndEncoded(run_ends, downgrade_field(&values))
        }
        DataType::Union(fields, mode) => DataType::Union(
            fields
                .iter()
                .map(|(tag, field)| (tag, downgrade_field(field)))
                .collect(),
            mode,
        ),
        other => other,
    }
}

/// Returns whether `dtype` should be flattened into top-level `RecordBatch` columns.
///
/// Arrow `RecordBatch` has no top-level null bitmap, so nullable structs stay wrapped as a single
/// struct column to preserve top-level nulls without panicking.
fn is_unwrapped_struct(dtype: &DType) -> bool {
    matches!(dtype, DType::Struct(_, Nullability::NonNullable))
}

/// Create an Arrow Schema from a Vortex DType, with view types downgraded.
pub(crate) fn dtype_to_schema(
    session: &VortexSession,
    dtype: &DType,
    default_name: &str,
) -> VortexResult<Schema> {
    let schema = if is_unwrapped_struct(dtype) {
        session.arrow().to_arrow_schema(dtype)?
    } else {
        Schema::new(vec![session.arrow().to_arrow_field(default_name, dtype)?])
    };
    Ok(Schema::new_with_metadata(
        schema
            .fields()
            .iter()
            .map(downgrade_field)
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
    let data_type = if is_unwrapped_struct(dtype) {
        DataType::Struct(schema.fields().clone())
    } else {
        schema.field(0).data_type().clone()
    };
    let target = Field::new("", data_type, array.dtype().is_nullable());
    let mut ctx = session.create_execution_ctx();
    let arrow = array.execute_arrow(Some(&target), &mut ctx)?;
    if is_unwrapped_struct(dtype) {
        let row_count = arrow.len();
        let (_fields, columns, nulls) = arrow.as_struct().clone().into_parts();
        vortex_ensure!(
            nulls.is_none_or(|n| n.null_count() == 0),
            "non-nullable struct unexpectedly produced top-level nulls"
        );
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
    use arrow_array::cast::AsArray;
    use arrow_ipc::writer::StreamWriter;
    use arrow_schema::DataType;
    use arrow_schema::Field;
    use arrow_schema::Fields;
    use arrow_schema::UnionFields;
    use arrow_schema::UnionMode;
    use vortex::VortexSessionDefault;
    use vortex::array::IntoArray;
    use vortex::array::arrays::FixedSizeListArray;
    use vortex::array::arrays::ListViewArray;
    use vortex::array::arrays::PrimitiveArray;
    use vortex::array::arrays::StructArray;
    use vortex::array::arrays::VarBinViewArray;
    use vortex::array::validity::Validity;
    use vortex::buffer::buffer;
    use vortex::error::VortexResult;
    use vortex::session::VortexSession;

    use super::*;

    #[test]
    fn test_downgrade_arrow_type_recurses_through_containers() {
        let item_utf8 = Arc::new(Field::new("item", DataType::Utf8View, true));
        let item_bin = Arc::new(Field::new("item", DataType::BinaryView, false));

        assert_eq!(
            downgrade_arrow_type(DataType::FixedSizeList(Arc::clone(&item_utf8), 3)),
            DataType::FixedSizeList(Arc::new(Field::new("item", DataType::LargeUtf8, true)), 3)
        );
        assert_eq!(
            downgrade_arrow_type(DataType::Dictionary(
                Box::new(DataType::Int32),
                Box::new(DataType::Utf8View),
            )),
            DataType::Dictionary(Box::new(DataType::Int32), Box::new(DataType::LargeUtf8))
        );
        assert_eq!(
            downgrade_arrow_type(DataType::ListView(Arc::clone(&item_utf8))),
            DataType::List(Arc::new(Field::new("item", DataType::LargeUtf8, true)))
        );
        assert_eq!(
            downgrade_arrow_type(DataType::LargeListView(Arc::clone(&item_bin))),
            DataType::LargeList(Arc::new(Field::new("item", DataType::LargeBinary, false)))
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

        let run_ends = Arc::new(Field::new("run_ends", DataType::Int32, false));
        let values = Arc::new(Field::new("values", DataType::Utf8View, true));
        assert_eq!(
            downgrade_arrow_type(DataType::RunEndEncoded(Arc::clone(&run_ends), values)),
            DataType::RunEndEncoded(
                run_ends,
                Arc::new(Field::new("values", DataType::LargeUtf8, true)),
            )
        );

        let union_fields = UnionFields::try_new(
            vec![0, 1],
            vec![
                Field::new("a", DataType::Utf8View, true),
                Field::new("b", DataType::Int64, false),
            ],
        )
        .unwrap();
        let expected_union_fields = UnionFields::try_new(
            vec![0, 1],
            vec![
                Field::new("a", DataType::LargeUtf8, true),
                Field::new("b", DataType::Int64, false),
            ],
        )
        .unwrap();
        assert_eq!(
            downgrade_arrow_type(DataType::Union(union_fields, UnionMode::Dense)),
            DataType::Union(expected_union_fields, UnionMode::Dense)
        );
    }

    #[test]
    fn test_array_to_record_batch_handles_nullable_struct_with_nulls() -> VortexResult<()> {
        let session = VortexSession::default();
        let a = PrimitiveArray::from_iter([1i32, 2, 3]).into_array();
        let b = VarBinViewArray::from_iter_str(["x", "y", "z"]).into_array();
        let struct_array = StructArray::try_new(
            ["a", "b"].into(),
            vec![a, b],
            3,
            Validity::from_iter([true, false, true]),
        )?
        .into_array();
        let dtype = struct_array.dtype().clone();

        let schema = Arc::new(dtype_to_schema(&session, &dtype, "value")?);
        assert_eq!(schema.fields().len(), 1);
        assert_eq!(schema.field(0).name(), "value");
        assert!(schema.field(0).is_nullable());

        let batch = array_to_record_batch(&session, struct_array, &dtype, &schema)?;
        assert_eq!(batch.num_rows(), 3);
        assert_eq!(batch.num_columns(), 1);
        let col = batch.column(0).as_struct();
        assert_eq!(col.null_count(), 1);
        assert!(col.is_valid(0));
        assert!(col.is_null(1));
        assert!(col.is_valid(2));
        assert_eq!(col.column(1).data_type(), &DataType::LargeUtf8);

        let mut ipc_buf = Vec::new();
        let mut writer = StreamWriter::try_new(&mut ipc_buf, &schema)?;
        writer.write(&batch)?;
        writer.finish()?;
        assert!(!ipc_buf.is_empty());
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
}
