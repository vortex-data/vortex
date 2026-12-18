// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

use std::iter;
use std::ops::RangeInclusive;
use std::sync::Arc;

use arbitrary::Arbitrary;
use arbitrary::Error::IncorrectFormat;
use arbitrary::Error::NotEnoughData;
use arbitrary::Result;
use arbitrary::Unstructured;
use vortex_buffer::BitBuffer;
use vortex_buffer::Buffer;
use vortex_buffer::ByteBuffer;
use vortex_error::VortexExpect;

use crate::ArrayRef;
use crate::IntoArray;
use crate::arrays::BoolArray;
use crate::arrays::ChunkedArray;
use crate::arrays::FixedSizeBinaryArray;
use crate::arrays::NullArray;
use crate::arrays::Primitive;
use crate::arrays::PrimitiveArray;
use crate::arrays::StructArray;
use crate::arrays::UnionArray;
use crate::arrays::VarBinArray;
use crate::arrays::VarBinViewArray;
use crate::arrays::primitive::PrimitiveArrayExt;
use crate::builders::ArrayBuilder;
use crate::builders::DecimalBuilder;
use crate::builders::ExtensionBuilder;
use crate::builders::FixedSizeListBuilder;
use crate::builders::ListViewBuilder;
use crate::builders::MapBuilder;
use crate::dtype::DType;
use crate::dtype::IntegerPType;
use crate::dtype::MapDType;
use crate::dtype::NativePType;
use crate::dtype::Nullability;
use crate::dtype::OffsetBuilderPType;
use crate::dtype::PType;
use crate::dtype::UnionVariants;
use crate::scalar::Scalar;
use crate::scalar::arbitrary::ExtScalarGen;
use crate::scalar::arbitrary::random_scalar;
use crate::validity::Validity;

/// Largest number of rows in a chunk whose length the caller did not set.
const MAX_RANDOM_CHUNK_LEN: usize = 20;

/// A wrapper type to implement `Arbitrary` for `ArrayRef`.
#[derive(Clone, Debug)]
pub struct ArbitraryArray(pub ArrayRef);

/// Trait for generating arbitrary values with a caller-provided configuration.
pub trait ArbitraryWith<'a, C>: Sized {
    /// Generate an arbitrary value using the provided configuration.
    fn arbitrary_with_config(u: &mut Unstructured<'a>, config: &C) -> Result<Self>;
}

/// Configuration for arbitrary array generation.
#[derive(Clone, Debug)]
pub struct ArbitraryArrayConfig<'g> {
    /// Dtype of the generated array.
    pub dtype: DType,
    /// Inclusive range for the total array length.
    pub len: RangeInclusive<usize>,
    /// Extension scalar generators
    pub ext_generators: &'g [ExtScalarGen],
}

impl<'a> ArbitraryWith<'a, ArbitraryArrayConfig<'_>> for ArbitraryArray {
    fn arbitrary_with_config(
        u: &mut Unstructured<'a>,
        config: &ArbitraryArrayConfig<'_>,
    ) -> Result<Self> {
        if config.len.is_empty() {
            return Err(IncorrectFormat);
        }

        // Wide values can exhaust the input before we finish a chunk. For variable-width and
        // zero-width values, keep the row count bounded by the number of input bytes.
        let bytes_per_row = config.dtype.element_size().unwrap_or(1).max(1);
        let input_rows = u.len() / bytes_per_row;

        let min_len = *config.len.start();
        let max_len = input_rows.clamp(min_len, *config.len.end());
        let len = u.int_in_range(min_len..=max_len)?;

        random_array(u, &config.dtype, Some(len), config.ext_generators).map(ArbitraryArray)
    }
}

fn chunk_rows(u: &mut Unstructured, chunk_len: Option<usize>) -> Result<usize> {
    match chunk_len {
        Some(len) => Ok(len),
        None => u.int_in_range(0..=MAX_RANDOM_CHUNK_LEN),
    }
}

fn split_number_into_parts(n: usize, parts: usize) -> Vec<usize> {
    let reminder = n % parts;
    let division = (n - reminder) / parts;
    iter::repeat_n(division, parts - reminder)
        .chain(iter::repeat_n(division + 1, reminder))
        .collect()
}

/// Creates a random array with a random number of chunks.
fn random_array(
    u: &mut Unstructured,
    dtype: &DType,
    len: Option<usize>,
    ext_generators: &[ExtScalarGen],
) -> Result<ArrayRef> {
    let num_chunks = if contains_union(dtype) {
        1
    } else {
        u.int_in_range(1..=3)?
    };
    let chunk_lens = len.map(|l| split_number_into_parts(l, num_chunks));
    let mut chunks = (0..num_chunks)
        .map(|i| {
            let chunk_len = chunk_lens.as_ref().map(|c| c[i]);
            random_array_chunk(u, dtype, chunk_len, ext_generators)
        })
        .collect::<Result<Vec<_>>>()?;

    if chunks.len() == 1 {
        Ok(chunks.remove(0))
    } else {
        let dtype = chunks[0].dtype().clone();
        Ok(ChunkedArray::try_new(chunks, dtype)
            .vortex_expect("operation should succeed in arbitrary impl")
            .into_array())
    }
}

/// Creates a random array chunk.
fn random_array_chunk(
    u: &mut Unstructured<'_>,
    dtype: &DType,
    chunk_len: Option<usize>,
    ext_generators: &[ExtScalarGen],
) -> Result<ArrayRef> {
    match dtype {
        DType::FixedSizeBinary(byte_width, n) => {
            random_fixed_size_binary(u, *byte_width, *n, chunk_len)
        }
        DType::Null => Ok(NullArray::new(
            chunk_len
                .map(Ok)
                .unwrap_or_else(|| u.int_in_range(0..=100))?,
        )
        .into_array()),
        DType::Bool(n) => random_bool(u, *n, chunk_len),
        DType::Primitive(ptype, n) => match ptype {
            PType::U8 => random_primitive::<u8>(u, *n, chunk_len),
            PType::U16 => random_primitive::<u16>(u, *n, chunk_len),
            PType::U32 => random_primitive::<u32>(u, *n, chunk_len),
            PType::U64 => random_primitive::<u64>(u, *n, chunk_len),
            PType::I8 => random_primitive::<i8>(u, *n, chunk_len),
            PType::I16 => random_primitive::<i16>(u, *n, chunk_len),
            PType::I32 => random_primitive::<i32>(u, *n, chunk_len),
            PType::I64 => random_primitive::<i64>(u, *n, chunk_len),
            PType::F16 => {
                let prim = random_primitive::<u16>(u, *n, chunk_len)?
                    .as_::<Primitive>()
                    .reinterpret_cast(PType::F16)
                    .into_array();
                Ok(prim)
            }
            PType::F32 => random_primitive::<f32>(u, *n, chunk_len),
            PType::F64 => random_primitive::<f64>(u, *n, chunk_len),
        },
        d @ DType::Decimal(decimal, n) => {
            let elem_len = chunk_rows(u, chunk_len)?;
            let mut builder = DecimalBuilder::new_in(
                *decimal,
                *n,
                vortex_buffer::BufferAllocatorRef::static_ref(),
            );
            for _ in 0..elem_len {
                let scalar = random_scalar(u, d, ext_generators)?;
                builder
                    .append_scalar(&scalar)
                    .vortex_expect("random scalar has the builder's decimal dtype");
            }
            Ok(builder.finish())
        }
        DType::Utf8(n) => random_string(u, *n, chunk_len),
        DType::Binary(n) => random_bytes(u, *n, chunk_len),
        DType::List(elem_dtype, null) => {
            random_list(u, elem_dtype, *null, chunk_len, ext_generators)
        }
        DType::FixedSizeList(elem_dtype, list_size, null) => {
            random_fixed_size_list(u, elem_dtype, *list_size, *null, chunk_len, ext_generators)
        }
        DType::Map(map_dtype, nullability) => random_map(
            u,
            map_dtype.clone(),
            *nullability,
            chunk_len,
            ext_generators,
        ),
        DType::Struct(sdt, n) => {
            let first_array = sdt
                .fields()
                .next()
                .map(|d| random_array(u, &d, chunk_len, ext_generators))
                .transpose()?;
            let resolved_len = first_array
                .as_ref()
                .map(|a| a.len())
                .or(chunk_len)
                .map(Ok)
                .unwrap_or_else(|| u.int_in_range(0..=100))?;
            let children = first_array
                .into_iter()
                .map(Ok)
                .chain(
                    sdt.fields()
                        .skip(1)
                        .map(|d| random_array(u, &d, Some(resolved_len), ext_generators)),
                )
                .collect::<Result<Vec<_>>>()?;
            Ok(StructArray::try_new(
                sdt.names().clone(),
                children,
                resolved_len,
                random_validity(u, *n, resolved_len)?,
            )
            .vortex_expect("operation should succeed in arbitrary impl")
            .into_array())
        }
        DType::Union(variants, n) => random_union(u, variants, *n, chunk_len, ext_generators),
        dtype @ DType::Extension(ext_dtype) => {
            let elem_len = chunk_rows(u, chunk_len)?;
            let allocator = vortex_buffer::BufferAllocatorRef::static_ref();
            let mut builder =
                ExtensionBuilder::with_capacity_in(ext_dtype.clone(), elem_len, allocator);
            for _ in 0..elem_len {
                let scalar = random_scalar(u, dtype, ext_generators)?;
                builder.append_scalar(&scalar).vortex_expect("append");
            }
            Ok(builder.finish())
        }
        DType::Variant(_) => Err(IncorrectFormat),
    }
}

fn contains_union(dtype: &DType) -> bool {
    match dtype {
        DType::Union(..) => true,
        DType::Struct(fields, _) => fields.fields().any(|field| contains_union(&field)),
        DType::List(element, _) | DType::FixedSizeList(element, ..) => contains_union(element),
        DType::Map(map, _) => {
            contains_union(&map.key_dtype()) || contains_union(&map.value_dtype())
        }
        DType::Extension(ext_dtype) => contains_union(ext_dtype.storage_dtype()),
        _ => false,
    }
}

fn random_union(
    u: &mut Unstructured,
    variants: &UnionVariants,
    nullability: Nullability,
    chunk_len: Option<usize>,
    ext_generators: &[ExtScalarGen],
) -> Result<ArrayRef> {
    let len = chunk_rows(u, chunk_len)?;
    let type_ids = (0..len)
        .map(|_| u.choose(variants.type_ids()).copied())
        .collect::<Result<Buffer<u8>>>()?;
    let type_ids = PrimitiveArray::new(type_ids, random_validity(u, nullability, len)?);
    let children = (0..variants.len())
        .map(|index| {
            let dtype = variants
                .variant_by_index(index)
                .vortex_expect("variant index");
            random_array_chunk(u, &dtype, Some(len), ext_generators)
        })
        .collect::<Result<Vec<_>>>()?;
    let array = UnionArray::try_new(type_ids.into_array(), variants.clone(), children)
        .vortex_expect("union creation")
        .into_array();
    Ok(array)
}

fn random_map(
    u: &mut Unstructured,
    map_dtype: MapDType,
    nullability: Nullability,
    chunk_len: Option<usize>,
    ext_generators: &[ExtScalarGen],
) -> Result<ArrayRef> {
    let array_length = chunk_rows(u, chunk_len)?;
    let key_dtype = map_dtype.key_dtype();
    let value_dtype = map_dtype.value_dtype();
    let dtype = DType::Map(map_dtype.clone(), nullability);
    let mut builder = MapBuilder::<u64, u64>::with_capacity_in(
        map_dtype,
        nullability,
        array_length,
        vortex_buffer::BufferAllocatorRef::static_ref(),
    );

    for _ in 0..array_length {
        if nullability == Nullability::Nullable && u.arbitrary::<bool>()? {
            builder.append_null();
        } else {
            let entry_count = u.int_in_range(0..=20)?;
            let entries = (0..entry_count)
                .map(|_| {
                    let key = random_scalar(u, &key_dtype, ext_generators)?;
                    let value = random_scalar(u, &value_dtype, ext_generators)?;
                    Ok((key, value))
                })
                .collect::<Result<Vec<_>>>()?;
            let scalar = Scalar::try_map(dtype.clone(), entries)
                .vortex_expect("generated map scalar should be valid");
            builder
                .append_scalar(&scalar)
                .vortex_expect("generated map scalar should append");
        }
    }

    Ok(builder.finish_into_map().into_array())
}

fn random_fixed_size_list(
    u: &mut Unstructured,
    elem_dtype: &Arc<DType>,
    list_size: u32,
    null: Nullability,
    chunk_len: Option<usize>,
    ext_generators: &[ExtScalarGen],
) -> Result<ArrayRef> {
    let array_length = chunk_rows(u, chunk_len)?;

    let mut builder = FixedSizeListBuilder::with_capacity_in(
        Arc::clone(elem_dtype),
        list_size,
        null,
        array_length,
        vortex_buffer::BufferAllocatorRef::static_ref(),
    );

    for _ in 0..array_length {
        if null == Nullability::Nullable && u.arbitrary::<bool>()? {
            builder.append_null();
        } else {
            let scalar = random_list_scalar(u, elem_dtype, list_size, null, ext_generators)?;
            builder
                .append_value(scalar.as_list())
                .vortex_expect("can append value");
        }
    }

    Ok(builder.finish())
}

fn random_list(
    u: &mut Unstructured,
    elem_dtype: &Arc<DType>,
    null: Nullability,
    chunk_len: Option<usize>,
    ext_generators: &[ExtScalarGen],
) -> Result<ArrayRef> {
    let array_length = chunk_rows(u, chunk_len)?;
    // Worst-case total elements: each list can have up to 20 elements.
    let max_total_elements = array_length as u64 * 20;

    match u.int_in_range(0..=3)? {
        0 if i32::max_value_as_u64() >= max_total_elements => {
            random_list_with_offset_type::<i32>(u, elem_dtype, null, array_length, ext_generators)
        }
        1 if u32::max_value_as_u64() >= max_total_elements => {
            random_list_with_offset_type::<u32>(u, elem_dtype, null, array_length, ext_generators)
        }
        // i64 and u64 always fit; also the fallback for when narrower types don't.
        _ => {
            if u.arbitrary::<bool>()? {
                random_list_with_offset_type::<i64>(
                    u,
                    elem_dtype,
                    null,
                    array_length,
                    ext_generators,
                )
            } else {
                random_list_with_offset_type::<u64>(
                    u,
                    elem_dtype,
                    null,
                    array_length,
                    ext_generators,
                )
            }
        }
    }
}

/// Creates a random list array with the given [`OffsetBuilderPType`] for the internal offsets child.
fn random_list_with_offset_type<O: OffsetBuilderPType>(
    u: &mut Unstructured,
    elem_dtype: &Arc<DType>,
    null: Nullability,
    array_length: usize,
    ext_generators: &[ExtScalarGen],
) -> Result<ArrayRef> {
    let mut builder = ListViewBuilder::<O, O>::with_capacity_in(
        Arc::clone(elem_dtype),
        null,
        10,
        vortex_buffer::BufferAllocatorRef::static_ref(),
    );

    for _ in 0..array_length {
        if null == Nullability::Nullable && u.arbitrary::<bool>()? {
            builder.append_null();
        } else {
            let list_size = u.int_in_range(0..=20)?;
            builder
                .append_value(
                    random_list_scalar(u, elem_dtype, list_size, null, ext_generators)?.as_list(),
                )
                .vortex_expect("can append value");
        }
    }

    Ok(builder.finish())
}

/// Creates a random list scalar with the specified list size.
fn random_list_scalar(
    u: &mut Unstructured,
    elem_dtype: &Arc<DType>,
    list_size: u32,
    null: Nullability,
    ext_generators: &[ExtScalarGen],
) -> Result<Scalar> {
    let elems = (0..list_size)
        .map(|_| random_scalar(u, elem_dtype, ext_generators))
        .collect::<Result<Vec<_>>>()?;
    Ok(Scalar::list(Arc::clone(elem_dtype), elems, null))
}

fn random_string(
    u: &mut Unstructured,
    nullability: Nullability,
    len: Option<usize>,
) -> Result<ArrayRef> {
    match nullability {
        Nullability::NonNullable => {
            let v = arbitrary_vec_of_len::<String>(u, len)?;
            Ok(match u.int_in_range(0..=1)? {
                0 => VarBinArray::from_vec(v, DType::Utf8(Nullability::NonNullable)).into_array(),
                1 => VarBinViewArray::from_iter_str(v).into_array(),
                _ => unreachable!(),
            })
        }
        Nullability::Nullable => {
            let v = arbitrary_vec_of_len::<Option<String>>(u, len)?;
            Ok(match u.int_in_range(0..=1)? {
                0 => VarBinArray::from_iter(v, DType::Utf8(Nullability::Nullable)).into_array(),
                1 => VarBinViewArray::from_iter_nullable_str(v).into_array(),
                _ => unreachable!(),
            })
        }
    }
}

fn random_bytes(
    u: &mut Unstructured,
    nullability: Nullability,
    len: Option<usize>,
) -> Result<ArrayRef> {
    match nullability {
        Nullability::NonNullable => {
            let v = arbitrary_vec_of_len::<Vec<u8>>(u, len)?;
            Ok(match u.int_in_range(0..=1)? {
                0 => VarBinArray::from_vec(v, DType::Binary(Nullability::NonNullable)).into_array(),
                1 => VarBinViewArray::from_iter_bin(v).into_array(),
                _ => unreachable!(),
            })
        }
        Nullability::Nullable => {
            let v = arbitrary_vec_of_len::<Option<Vec<u8>>>(u, len)?;
            Ok(match u.int_in_range(0..=1)? {
                0 => VarBinArray::from_iter(v, DType::Binary(Nullability::Nullable)).into_array(),
                1 => VarBinViewArray::from_iter_nullable_bin(v).into_array(),
                _ => unreachable!(),
            })
        }
    }
}

fn random_primitive<'a, T: Arbitrary<'a> + NativePType>(
    u: &mut Unstructured<'a>,
    nullability: Nullability,
    len: Option<usize>,
) -> Result<ArrayRef> {
    let v = arbitrary_vec_of_len::<T>(u, len)?;
    let validity = random_validity(u, nullability, v.len())?;
    Ok(PrimitiveArray::new(Buffer::copy_from(v), validity).into_array())
}

fn random_fixed_size_binary(
    u: &mut Unstructured,
    byte_width: u32,
    nullability: Nullability,
    len: Option<usize>,
) -> Result<ArrayRef> {
    let len = len.map(Ok).unwrap_or_else(|| u.int_in_range(0..=100))?;
    let values_len = len.checked_mul(byte_width as usize).ok_or(NotEnoughData)?;
    let values = ByteBuffer::copy_from(u.bytes(values_len)?);
    let validity = random_validity(u, nullability, len)?;
    Ok(
        FixedSizeBinaryArray::try_new(values, byte_width, validity, len)
            .vortex_expect("random fixed-size binary values match their length")
            .into_array(),
    )
}

fn random_bool(
    u: &mut Unstructured,
    nullability: Nullability,
    len: Option<usize>,
) -> Result<ArrayRef> {
    let v = arbitrary_vec_of_len(u, len)?;
    let validity = random_validity(u, nullability, v.len())?;
    Ok(BoolArray::new(BitBuffer::from(v), validity).into_array())
}

pub fn random_validity(
    u: &mut Unstructured,
    nullability: Nullability,
    len: usize,
) -> Result<Validity> {
    match nullability {
        Nullability::NonNullable => Ok(Validity::NonNullable),
        Nullability::Nullable => Ok(match u.int_in_range(0..=2)? {
            0 => Validity::AllValid,
            1 => Validity::AllInvalid,
            2 => Validity::from_iter(arbitrary_vec_of_len::<bool>(u, Some(len))?),
            _ => unreachable!(),
        }),
    }
}

fn arbitrary_vec_of_len<'a, T: Arbitrary<'a>>(
    u: &mut Unstructured<'a>,
    len: Option<usize>,
) -> Result<Vec<T>> {
    len.map(|l| (0..l).map(|_| T::arbitrary(u)).collect::<Result<Vec<_>>>())
        .unwrap_or_else(|| Vec::<T>::arbitrary(u))
}
