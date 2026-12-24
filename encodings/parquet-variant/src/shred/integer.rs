// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! Arrow can fit other integer widths and scale-zero decimals into integer columns.
//! Keep these values in the residual so untyped reads preserve their original type.

use std::sync::Arc;

use arrow_array::Array;
use arrow_array::ArrayRef;
use arrow_array::BinaryViewArray;
use arrow_array::ListArray;
use arrow_array::StructArray;
use arrow_array::cast::AsArray;
use arrow_array::make_array;
use arrow_buffer::NullBufferBuilder;
use arrow_schema::DataType;
use parquet_variant::Variant;
use parquet_variant::VariantBuilder;
use parquet_variant_compute::VariantArray;
use vortex_error::VortexResult;
use vortex_error::vortex_err;

pub(super) fn preserve_integer_types(
    input: &VariantArray,
    shredded: VariantArray,
) -> VortexResult<VariantArray> {
    let Some(mut columns) = IntegerColumns::new(shredded.inner())? else {
        return Ok(shredded);
    };
    let mut changed = false;
    for row in 0..input.len() {
        if input.is_valid(row) {
            changed |= columns.observe(row, input.try_value(row)?)?;
        }
    }
    if !changed {
        return Ok(shredded);
    }
    Ok(VariantArray::try_new(&columns.restore(shredded.inner())?)?)
}

/// Visit only paths to integer columns and record implicit casts in column order.
enum IntegerColumns<'a> {
    Leaf(&'a ArrayRef, Vec<(usize, std::ops::Range<usize>)>, Vec<u8>),
    Object(Vec<(usize, &'a str, Self)>),
    List(&'a ListArray, Box<Self>),
}

impl<'a> IntegerColumns<'a> {
    fn new(wrapper: &'a StructArray) -> VortexResult<Option<Self>> {
        let typed = wrapper
            .column_by_name("typed_value")
            .ok_or_else(|| vortex_err!("missing typed_value in shredded Variant"))?;
        Ok(match typed.data_type() {
            dtype if dtype.is_signed_integer() => Some(Self::Leaf(typed, Vec::new(), Vec::new())),
            DataType::Struct(fields) => {
                let mut children = Vec::new();
                for (idx, field) in fields.iter().enumerate() {
                    if let Some(child) = Self::new(typed.as_struct().column(idx).as_struct())? {
                        children.push((idx, field.name().as_str(), child));
                    }
                }
                (!children.is_empty()).then_some(Self::Object(children))
            }
            DataType::List(_) => {
                let list = typed.as_list::<i32>();
                Self::new(list.values().as_struct())?.map(|child| Self::List(list, Box::new(child)))
            }
            _ => None,
        })
    }

    fn observe(&mut self, row: usize, value: Variant<'_, '_>) -> VortexResult<bool> {
        let mut changed = false;
        match (self, value) {
            (Self::Leaf(typed, updates, payload), value) if typed.is_valid(row) => {
                if matches!(
                    (typed.data_type(), &value),
                    (DataType::Int8, Variant::Int8(_))
                        | (DataType::Int16, Variant::Int16(_))
                        | (DataType::Int32, Variant::Int32(_))
                        | (DataType::Int64, Variant::Int64(_))
                ) {
                    return Ok(false);
                }
                let mut builder = VariantBuilder::new();
                builder.try_append_value(value)?;
                let start = payload.len();
                payload.extend_from_slice(&builder.try_finish()?.1);
                updates.push((row, start..payload.len()));
                changed = true;
            }
            (Self::Object(children), Variant::Object(object)) => {
                for (_, name, child) in children {
                    if let Some(value) = object.get(name) {
                        changed |= child.observe(row, value)?;
                    }
                }
            }
            (Self::List(list, child), Variant::List(values)) => {
                let start = usize::try_from(list.value_offsets()[row])?;
                for (index, value) in values.iter_try().enumerate() {
                    changed |= child.observe(start + index, value?)?;
                }
            }
            _ => {}
        }
        Ok(changed)
    }

    fn restore(self, wrapper: &StructArray) -> VortexResult<StructArray> {
        let (fields, mut columns, nulls) = wrapper.clone().into_parts();
        let (idx, _) = fields
            .find("typed_value")
            .ok_or_else(|| vortex_err!("missing typed_value in shredded Variant"))?;
        columns[idx] = match self {
            Self::Leaf(typed, updates, payload) => {
                if updates.is_empty() {
                    return Ok(wrapper.clone());
                }
                let (value_idx, _) = fields
                    .find("value")
                    .ok_or_else(|| vortex_err!("missing value in shredded Variant"))?;
                let residual = columns[value_idx].as_binary_view();
                let mut updates = updates.iter().peekable();
                let mut valid = NullBufferBuilder::new(typed.len());
                let values = BinaryViewArray::from_iter((0..typed.len()).map(|row| {
                    if let Some((_, range)) = updates.next_if(|(i, _)| *i == row) {
                        valid.append_null();
                        Some(&payload[range.clone()])
                    } else {
                        valid.append(typed.is_valid(row));
                        residual.is_valid(row).then(|| residual.value(row))
                    }
                }));
                columns[value_idx] = Arc::new(values);
                let data = typed
                    .to_data()
                    .into_builder()
                    .nulls(valid.finish())
                    .build()?;
                make_array(data)
            }
            Self::Object(children) => {
                let (fields, mut values, nulls) = columns[idx].as_struct().clone().into_parts();
                for (i, _, child) in children {
                    values[i] = Arc::new(child.restore(values[i].as_struct())?);
                }
                Arc::new(StructArray::try_new(fields, values, nulls)?)
            }
            Self::List(list, child) => {
                let (field, offsets, values, nulls) = list.clone().into_parts();
                let values = Arc::new(child.restore(values.as_struct())?);
                Arc::new(ListArray::try_new(field, offsets, values, nulls)?)
            }
        };
        Ok(StructArray::try_new(fields, columns, nulls)?)
    }
}
