// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! Fixups applied to Arrow data on its way out to Java.
//!
//! arrow-java (19.0.0, pinned in `java/gradle/libs.versions.toml`) implements only part of the
//! C Data Interface, so a few Arrow constructs that Vortex produces cannot cross the boundary
//! as-is. Each fixup here compensates for one such gap and can be deleted when the Java
//! dependency catches up.

use std::sync::Arc;

use arrow_array::Array;
use arrow_array::RecordBatch;
use arrow_array::array::make_array;
use arrow_data::ArrayData;
use arrow_data::transform::MutableArrayData;
use arrow_schema::DataType;
use arrow_schema::FieldRef;
use arrow_schema::Schema;
use arrow_schema::UnionFields;
use vortex::dtype::DType;
use vortex::error::VortexResult;
use vortex::session::VortexSession;
use vortex_arrow::ArrowSessionExt;

/// Convert a Vortex [`DType`] to an Arrow [`Schema`] compatible with arrow-java.
///
/// arrow-java maps `Decimal32` and `Decimal64` imported over the C Data Interface onto
/// `DecimalVector`, which reads 16 bytes per row. Widen both to `Decimal128` so Java and
/// Spark scans receive 16-byte buffers matching their vector stride.
pub(crate) fn to_java_arrow_schema(session: &VortexSession, dtype: &DType) -> VortexResult<Schema> {
    let schema = session.arrow().to_arrow_schema(dtype)?;
    let fields = schema
        .fields()
        .iter()
        .map(widen_small_decimal_field)
        .collect::<Vec<_>>();
    Ok(Schema::new_with_metadata(fields, schema.metadata().clone()))
}

fn widen_small_decimal_field(field: &FieldRef) -> FieldRef {
    let widened = widen_small_decimal_type(field.data_type().clone());
    if widened == *field.data_type() {
        Arc::clone(field)
    } else {
        Arc::new(field.as_ref().clone().with_data_type(widened))
    }
}

fn widen_small_decimal_type(dt: DataType) -> DataType {
    match dt {
        DataType::Decimal32(precision, scale) | DataType::Decimal64(precision, scale) => {
            DataType::Decimal128(precision, scale)
        }
        DataType::Struct(fields) => {
            DataType::Struct(fields.iter().map(widen_small_decimal_field).collect())
        }
        DataType::List(field) => DataType::List(widen_small_decimal_field(&field)),
        DataType::LargeList(field) => DataType::LargeList(widen_small_decimal_field(&field)),
        DataType::ListView(field) => DataType::ListView(widen_small_decimal_field(&field)),
        DataType::LargeListView(field) => {
            DataType::LargeListView(widen_small_decimal_field(&field))
        }
        DataType::FixedSizeList(field, size) => {
            DataType::FixedSizeList(widen_small_decimal_field(&field), size)
        }
        DataType::Map(entries, keys_sorted) => {
            DataType::Map(widen_small_decimal_field(&entries), keys_sorted)
        }
        DataType::Dictionary(key, value) => {
            DataType::Dictionary(key, Box::new(widen_small_decimal_type(*value)))
        }
        DataType::RunEndEncoded(run_ends, values) => {
            DataType::RunEndEncoded(run_ends, widen_small_decimal_field(&values))
        }
        DataType::Union(fields, mode) => {
            let widened = fields
                .iter()
                .map(|(id, field)| (id, widen_small_decimal_field(field)))
                .collect::<UnionFields>();
            DataType::Union(widened, mode)
        }
        other => other,
    }
}

/// Copy any column carrying a non-zero array offset into an offset-0 equivalent because
/// arrow-java's C Data importer ignores `offset`.
pub(crate) fn rebase_offsets(batch: RecordBatch) -> VortexResult<RecordBatch> {
    let mut rebased = false;
    let columns = batch
        .columns()
        .iter()
        .map(|column| {
            let data = column.to_data();
            if carries_offset(&data) {
                rebased = true;
                // `concat` of a single array will not do this: it short-circuits to
                // `slice(0, len)`, which keeps the offset.
                let len = data.len();
                let mut copy = MutableArrayData::new(vec![&data], false, len);
                copy.try_extend(0, 0, len)?;
                Ok(make_array(copy.freeze()))
            } else {
                Ok(Arc::clone(column))
            }
        })
        .collect::<VortexResult<Vec<_>>>()?;

    if !rebased {
        return Ok(batch);
    }
    Ok(RecordBatch::try_new(batch.schema(), columns)?)
}

/// Whether `data` or any of its descendants carries a non-zero offset.
fn carries_offset(data: &ArrayData) -> bool {
    data.offset() != 0 || data.child_data().iter().any(carries_offset)
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use arrow_schema::DataType;
    use vortex::VortexSessionDefault;
    use vortex::dtype::DType;
    use vortex::dtype::DecimalDType;
    use vortex::dtype::Nullability;
    use vortex::dtype::StructFields;
    use vortex::error::VortexResult;
    use vortex::session::VortexSession;

    use super::to_java_arrow_schema;

    #[test]
    fn small_decimals_widen_to_decimal128_for_java() -> VortexResult<()> {
        let session = VortexSession::default();
        let dec32 = DType::Decimal(DecimalDType::new(9, 2), Nullability::Nullable);
        let dec64 = DType::Decimal(DecimalDType::new(18, 4), Nullability::NonNullable);
        let dec128 = DType::Decimal(DecimalDType::new(38, 6), Nullability::NonNullable);
        let dec256 = DType::Decimal(DecimalDType::new(50, 2), Nullability::NonNullable);
        let nested = DType::List(Arc::new(dec32.clone()), Nullability::Nullable);

        let dtype = DType::Struct(
            StructFields::new(
                ["d32", "d64", "d128", "d256", "list"].into(),
                vec![dec32, dec64, dec128, dec256, nested],
            ),
            Nullability::NonNullable,
        );

        let schema = to_java_arrow_schema(&session, &dtype)?;
        assert_eq!(
            schema.field_with_name("d32")?.data_type(),
            &DataType::Decimal128(9, 2)
        );
        assert_eq!(
            schema.field_with_name("d64")?.data_type(),
            &DataType::Decimal128(18, 4)
        );
        assert_eq!(
            schema.field_with_name("d128")?.data_type(),
            &DataType::Decimal128(38, 6)
        );
        assert_eq!(
            schema.field_with_name("d256")?.data_type(),
            &DataType::Decimal256(50, 2)
        );
        match schema.field_with_name("list")?.data_type() {
            DataType::List(item) => {
                assert_eq!(item.data_type(), &DataType::Decimal128(9, 2));
            }
            other => panic!("expected List, got {other:?}"),
        }
        Ok(())
    }
}
