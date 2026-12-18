// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

use std::sync::Arc;

use arrow_array::ArrayRef as ArrowArrayRef;
use arrow_array::ArrowNativeTypeOp;
use arrow_array::DictionaryArray;
use arrow_array::cast::AsArray;
use arrow_array::new_empty_array;
use arrow_array::types::*;
use arrow_buffer::ArrowNativeType;
use arrow_schema::DataType;
use arrow_schema::Field;
use vortex_array::AnyCanonical;
use vortex_array::ArrayRef;
use vortex_array::ArrayVTable;
use vortex_array::ExecutionCtx;
use vortex_array::IntoArray;
use vortex_array::arrays::Chunked;
use vortex_array::arrays::ChunkedArray;
use vortex_array::arrays::Constant;
use vortex_array::arrays::ConstantArray;
use vortex_array::arrays::Dict;
use vortex_array::arrays::DictArray;
use vortex_array::arrays::PrimitiveArray;
use vortex_array::arrays::RunEnd;
use vortex_array::arrays::chunked::ChunkedArrayExt;
use vortex_array::arrays::dict::DictArraySlotsExt;
use vortex_array::builtins::ArrayBuiltins;
use vortex_array::dtype::DType;
use vortex_array::dtype::IntegerPType;
use vortex_array::dtype::NativePType;
use vortex_array::dtype::Nullability;
use vortex_array::match_each_integer_ptype;
use vortex_array::matcher::Matcher;
use vortex_array::validity::Validity;
use vortex_buffer::BitBufferMut;
use vortex_buffer::BufferMut;
use vortex_error::VortexError;
use vortex_error::VortexExpect;
use vortex_error::VortexResult;
use vortex_error::vortex_bail;
use vortex_error::vortex_ensure;
use vortex_mask::AllOr;
use vortex_mask::Mask;

use crate::ArrowExport;
use crate::ArrowExportOptions;
use crate::ArrowSession;
use crate::ArrowTypeKind;
use crate::ExecuteArrowExt;
use crate::executor::primitive::canonical_primitive_to_arrow;

mod run_end;

/// Registers the Dict, Constant, Chunked and RunEnd dictionary exporters.
pub(super) fn register_dictionary_exporters(session: &ArrowSession) {
    let kind = ArrowTypeKind::of(&DataType::Dictionary(
        Box::new(DataType::Int32),
        Box::new(DataType::Null),
    ));
    session.register_builtin_encoding_exporter(kind, Dict.id(), export_dictionary);
    session.register_builtin_encoding_exporter(kind, Constant.id(), export_dictionary);
    session.register_builtin_encoding_exporter(kind, Chunked.id(), export_dictionary);
    session.register_builtin_encoding_exporter(kind, RunEnd.id(), run_end::export_run_end);
}

/// Export a dictionary, a constant, or a chunked array to a dictionary target by joining its
/// leaves (see [`to_dictionary`]).
fn export_dictionary(
    array: ArrayRef,
    data_type: &DataType,
    options: &ArrowExportOptions,
    ctx: &mut ExecutionCtx,
) -> VortexResult<ArrowExport> {
    let DataType::Dictionary(codes_type, values_type) = data_type else {
        vortex_bail!("expected a dictionary target, got {data_type}");
    };
    let values_field = Field::new(
        "",
        values_type.as_ref().clone(),
        array.dtype().is_nullable(),
    );
    to_arrow_dictionary(array, codes_type, &values_field, options, ctx).map(ArrowExport::Exported)
}

/// Matches the encodings [`to_arrow_dictionary`] joins into an Arrow dictionary without decoding:
/// dictionaries, constants, and chunks of them. The registered dictionary exporters and the
/// canonical fallback share this join.
struct ArrowDictExportable;

impl Matcher for ArrowDictExportable {
    type Match<'a> = &'a ArrayRef;

    fn try_match(array: &ArrayRef) -> Option<Self::Match<'_>> {
        (array.is::<Dict>() || array.is::<Constant>() || array.is::<Chunked>()).then_some(array)
    }
}

pub(super) fn to_arrow_dictionary(
    array: ArrayRef,
    codes_type: &DataType,
    values_field: &Field,
    options: &ArrowExportOptions,
    ctx: &mut ExecutionCtx,
) -> VortexResult<ArrowArrayRef> {
    match codes_type {
        DataType::Int8 => to_dictionary::<Int8Type>(array, values_field, options, ctx),
        DataType::Int16 => to_dictionary::<Int16Type>(array, values_field, options, ctx),
        DataType::Int32 => to_dictionary::<Int32Type>(array, values_field, options, ctx),
        DataType::Int64 => to_dictionary::<Int64Type>(array, values_field, options, ctx),
        DataType::UInt8 => to_dictionary::<UInt8Type>(array, values_field, options, ctx),
        DataType::UInt16 => to_dictionary::<UInt16Type>(array, values_field, options, ctx),
        DataType::UInt32 => to_dictionary::<UInt32Type>(array, values_field, options, ctx),
        DataType::UInt64 => to_dictionary::<UInt64Type>(array, values_field, options, ctx),
        _ => vortex_bail!("Unsupported dictionary codes type: {:?}", codes_type),
    }
}

/// Export `array` to an Arrow dictionary with keys of type `K`.
///
/// A dictionary, a constant, or a chunked array whose leaves are all dictionaries or constants
/// exports as one join of its leaves: their values are appended, and the codes of each leaf are
/// shifted past the values before it, so nothing is decoded or hashed. A constant contributes one
/// value, or none if it is null. Values are not deduplicated, which Arrow dictionaries permit.
///
/// A single dictionary hands over its codes and values whenever its valid codes fit `K`, even if
/// it has more values than `K` can index.
///
/// Any other array, joined leaves with more values than `K` can index, sparse joined leaves whose
/// values Arrow can hash, and joined values that do not convert to the values field are decoded
/// and hashed into a dictionary by Arrow.
fn to_dictionary<K: ArrowDictionaryKeyType>(
    array: ArrayRef,
    values_field: &Field,
    options: &ArrowExportOptions,
    ctx: &mut ExecutionCtx,
) -> VortexResult<ArrowArrayRef>
where
    K::Native: NativePType,
{
    let dtype = array.dtype().clone();
    let len = array.len();

    // Keep the executed leaves for either the join or the decode. Visit every leaf even after
    // ruling out the join, since decoding also uses dictionary codes as indices. `pending` holds
    // the remaining arrays in reverse row order, including chunks revealed by execution.
    let mut pending = vec![array];
    let mut leaves = Vec::new();
    let mut num_values = 0usize;
    let mut joinable = true;
    // Sparse leaves, such as small slices of a large dictionary, decode their rows when Arrow can
    // hash them, rather than export every value of every leaf.
    let max_joined_values = arrow_packs_dictionary(values_field.data_type()).then(|| {
        len.saturating_mul(SPARSE_VALUES_PER_ROW)
            .max(SPARSE_MIN_VALUES)
    });
    while let Some(leaf) = pending.pop() {
        // Keep an existing empty dictionary: canonicalization can discard its codes, and Arrow
        // cannot repack every extension's storage type into a dictionary.
        let leaf = if ArrowDictExportable::matches(&leaf) {
            leaf
        } else {
            leaf.execute_until::<ArrowDictExportable>(ctx)?
        };
        if let Some(chunked) = leaf.as_opt::<Chunked>() {
            let start = pending.len();
            pending.extend(chunked.non_empty_chunks().cloned());
            pending[start..].reverse();
            continue;
        }
        let leaf_values = if let Some(dict) = leaf.as_opt::<Dict>() {
            Some(dict.values().len())
        } else {
            leaf.as_opt::<Constant>()
                .map(|constant| usize::from(!constant.scalar().is_null()))
        };
        leaves.push(leaf);
        // A single dictionary may have more values than `K` can index, and is not sparse
        // relative to itself, so the count only rules out a join once a second leaf arrives.
        // Dictionaries over huge constant values can overflow the count while having few rows.
        if !joinable {
            continue;
        }
        joinable = leaf_values.is_some_and(|leaf_values| {
            let Some(joined) = num_values.checked_add(leaf_values) else {
                return false;
            };
            num_values = joined;
            leaves.len() == 1
                || (keys_index::<K>(num_values)
                    && max_joined_values.is_none_or(|max| num_values <= max))
        });
    }

    if let [leaf] = leaves.as_slice()
        && let Some(dict) = leaf.as_opt::<Dict>()
        && (dict.codes().dtype().as_ptype() == K::Native::PTYPE || !keys_index::<K>(num_values))
    {
        // Hand over matching codes without copying. Even when K cannot index all the values,
        // the codes actually used may fit. A checked cast preserves those indices.
        let codes = dict.codes().clone().execute::<PrimitiveArray>(ctx)?;
        let key_dtype = DType::Primitive(K::Native::PTYPE, codes.dtype().nullability());
        if let Ok(codes) = codes
            .into_array()
            .cast(key_dtype)
            .and_then(|codes| codes.execute::<PrimitiveArray>(ctx))
            && let Ok(values) =
                dict.values()
                    .clone()
                    .execute_arrow_with_options(Some(values_field), options, ctx)
        {
            let codes = canonical_primitive_to_arrow::<K>(codes, ctx)?;
            let dict = DictionaryArray::<K>::try_new(codes.as_primitive::<K>().clone(), values)?;
            return Ok(Arc::new(dict));
        }
        // The rows may still export if only an unused value failed to convert or if repacking
        // the referenced values brings the codes into range.
        joinable = false;
    }

    let leaves = leaves
        .into_iter()
        .map(|leaf| check_dictionary(leaf, ctx))
        .collect::<VortexResult<Vec<_>>>()?;
    if !joinable {
        return decode_to_dictionary::<K>(leaves, dtype, values_field, options, ctx);
    }

    let mut codes = BufferMut::<K::Native>::with_capacity(len);
    // The validity of joined leaves is concatenated, and a single leaf keeps its own.
    let mut validity = Validity::from(dtype.nullability());
    let mut joined_validity =
        (dtype.is_nullable() && leaves.len() > 1).then(|| BitBufferMut::with_capacity(len));
    let mut values = Vec::with_capacity(leaves.len());
    let mut base = 0usize;
    for leaf in &leaves {
        if let Some(dict) = leaf.as_opt::<Dict>() {
            let leaf_codes = dict.codes().clone().execute::<PrimitiveArray>(ctx)?;
            match_each_integer_ptype!(leaf_codes.ptype(), |P| {
                append_codes::<P, K>(&leaf_codes.to_buffer::<P>(), base, &mut codes)
            });
            let leaf_validity = leaf_codes.as_ref().validity()?;
            match &mut joined_validity {
                Some(joined) => {
                    append_mask(joined, &leaf_validity.execute_mask(leaf_codes.len(), ctx)?);
                }
                None => validity = leaf_validity,
            }
            base += dict.values().len();
            values.push(dict.values().clone());
        } else {
            let constant = leaf.as_::<Constant>();
            let valid = !constant.scalar().is_null();
            let code = if valid {
                K::Native::usize_as(base)
            } else {
                K::Native::ZERO
            };
            codes.push_n(code, constant.len());
            match &mut joined_validity {
                Some(joined) => joined.append_n(valid, constant.len()),
                None if !valid => validity = Validity::AllInvalid,
                None => {}
            }
            if valid {
                base += 1;
                values.push(ConstantArray::new(constant.scalar().clone(), 1).into_array());
            }
        }
    }
    if let Some(joined) = joined_validity {
        validity = Validity::from_bit_buffer(joined.freeze(), Nullability::Nullable);
    }

    let codes =
        canonical_primitive_to_arrow::<K>(PrimitiveArray::new(codes.freeze(), validity), ctx)?;
    let Ok(values) = export_values(values, &dtype, values_field, options, ctx) else {
        return decode_to_dictionary::<K>(leaves, dtype, values_field, options, ctx);
    };
    // SAFETY: check_dictionary checked each valid source code against its own values before the
    // shift. Constant codes point at their value, and keys_index bounds the result to K.
    let dict =
        unsafe { DictionaryArray::<K>::new_unchecked(codes.as_primitive::<K>().clone(), values) };
    Ok(Arc::new(dict))
}

/// Check source indices before they can be narrowed, shifted, or used to decode a leaf.
fn check_dictionary(leaf: ArrayRef, ctx: &mut ExecutionCtx) -> VortexResult<ArrayRef> {
    let dict = match leaf.try_downcast::<Dict>() {
        Ok(dict) => dict,
        Err(leaf) => return Ok(leaf),
    };
    let codes = dict.codes().clone().execute::<PrimitiveArray>(ctx)?;
    let validity = codes.as_ref().validity()?.execute_mask(codes.len(), ctx)?;
    let num_values = dict.values().len();
    let in_bounds = match_each_integer_ptype!(codes.ptype(), |P| {
        codes_in_bounds(&codes.to_buffer::<P>(), &validity, num_values)
    });
    vortex_ensure!(
        in_bounds,
        "Dictionary code out of bounds for {num_values} values"
    );

    // Reuse the checked codes if getting them required executing an encoded array.
    if ArrayRef::ptr_eq(codes.as_ref(), dict.codes()) {
        return Ok(dict.into_array());
    }
    Ok(DictArray::try_new(codes.into_array(), dict.values().clone())?.into_array())
}

fn codes_in_bounds<P: IntegerPType>(codes: &[P], validity: &Mask, num_values: usize) -> bool {
    let in_bounds = |code: P| code.to_usize().is_some_and(|index| index < num_values);
    match validity.bit_buffer() {
        AllOr::All => codes.iter().copied().all(in_bounds),
        AllOr::None => true,
        AllOr::Some(bits) => bits.set_indices().all(|i| in_bounds(codes[i])),
    }
}

/// Convert the joined `values` of the leaves to the values field.
fn export_values(
    mut values: Vec<ArrayRef>,
    dtype: &DType,
    values_field: &Field,
    options: &ArrowExportOptions,
    ctx: &mut ExecutionCtx,
) -> VortexResult<ArrowArrayRef> {
    match values.len() {
        0 => Ok(new_empty_array(values_field.data_type())),
        1 => values
            .swap_remove(0)
            .execute_arrow_with_options(Some(values_field), options, ctx),
        _ => {
            let values = values
                .into_iter()
                .map(|values| values.cast(dtype.clone()))
                .collect::<VortexResult<Vec<_>>>()?;
            ChunkedArray::try_new(values, dtype.clone())?
                .into_array()
                .execute_arrow_with_options(Some(values_field), options, ctx)
        }
    }
}

/// Joined leaves with more than this many values per row decode their rows instead, when Arrow
/// can hash them.
///
/// The join copies every value of every leaf, while decoding gathers and hashes each row once, and
/// hashing a row costs a few value copies. Joined values also stay allocated for as long as the
/// consumer holds the Arrow dictionary.
const SPARSE_VALUES_PER_ROW: usize = 4;

/// Joined leaves with at most this many values always join, however few rows they have: copying
/// them is cheap, and the dictionary keeps the values and the codes of its leaves as they are.
const SPARSE_MIN_VALUES: usize = 1 << 16;

/// Whether `decode_to_dictionary` can hash decoded values of `data_type` into a dictionary
/// (via `arrow_cast`'s dictionary packing, plus `Duration` reinterpreted through `Int64`).
fn arrow_packs_dictionary(data_type: &DataType) -> bool {
    matches!(
        data_type,
        DataType::Int8
            | DataType::Int16
            | DataType::Int32
            | DataType::Int64
            | DataType::UInt8
            | DataType::UInt16
            | DataType::UInt32
            | DataType::UInt64
            | DataType::Float16
            | DataType::Float32
            | DataType::Float64
            | DataType::Decimal32(..)
            | DataType::Decimal64(..)
            | DataType::Decimal128(..)
            | DataType::Decimal256(..)
            | DataType::Date32
            | DataType::Date64
            | DataType::Time32(_)
            | DataType::Time64(_)
            | DataType::Timestamp(..)
            | DataType::Duration(_)
            | DataType::Utf8
            | DataType::LargeUtf8
            | DataType::Utf8View
            | DataType::Binary
            | DataType::LargeBinary
            | DataType::BinaryView
            | DataType::FixedSizeBinary(_)
            | DataType::Struct(_)
    )
}

/// Whether keys of type `K` can index `num_values` values.
fn keys_index<K: ArrowDictionaryKeyType>(num_values: usize) -> bool {
    num_values == 0 || K::Native::from_usize(num_values - 1).is_some()
}

/// Append `codes` shifted by `base`, converted to keys of type `K`.
///
/// Null codes are shifted like the rest instead of being zeroed, which keeps the loop branch-free.
/// Arrow only requires valid keys to index the values, and the export of a single dictionary has
/// always passed its null codes through unchanged. A null code may hold any value, so the shift
/// and the conversion wrap.
fn append_codes<P: IntegerPType, K: ArrowDictionaryKeyType>(
    codes: &[P],
    base: usize,
    out: &mut BufferMut<K::Native>,
) {
    // Truncating `base` and each code to the key width before adding them gives the same key as
    // adding in `usize`, and keeps the loop in the key width.
    let base = K::Native::usize_as(base);
    out.reserve(codes.len());
    for (dst, &code) in out.spare_capacity_mut().iter_mut().zip(codes) {
        dst.write(K::Native::usize_as(code.as_()).add_wrapping(base));
    }
    // SAFETY: the loop above initialized the first `codes.len()` spare elements.
    unsafe { out.set_len(out.len() + codes.len()) };
}

fn append_mask(validity: &mut BitBufferMut, mask: &Mask) {
    match mask.bit_buffer() {
        AllOr::All => validity.append_n(true, mask.len()),
        AllOr::None => validity.append_n(false, mask.len()),
        AllOr::Some(bits) => validity.append_buffer(bits),
    }
}

/// Decode `leaves`, the leaves of an array that cannot be joined, and hash them into a dictionary.
fn decode_to_dictionary<K: ArrowDictionaryKeyType>(
    leaves: Vec<ArrayRef>,
    dtype: DType,
    values_field: &Field,
    options: &ArrowExportOptions,
    ctx: &mut ExecutionCtx,
) -> VortexResult<ArrowArrayRef> {
    let array = if leaves.len() == 1 {
        leaves.into_iter().next().vortex_expect("one leaf")
    } else {
        // SAFETY: the leaves of a chunked array have its dtype.
        unsafe { ChunkedArray::new_unchecked(leaves, dtype) }
            .into_array()
            .execute_until::<AnyCanonical>(ctx)?
    };
    // Arrow hides this functionality inside the cast module!
    let array = array.execute_arrow_with_options(Some(values_field), options, ctx)?;
    if matches!(values_field.data_type(), DataType::Duration(_)) {
        // `arrow_cast` does not pack `Duration` directly into a dictionary, even though it
        // shares `Int64`'s physical layout. Reinterpret to `Int64`, pack, and reinterpret the
        // deduplicated dictionary values back to `Duration`.
        let i64_values = arrow_cast::cast(&array, &DataType::Int64)?;
        let i64_dict = arrow_cast::cast(
            &i64_values,
            &DataType::Dictionary(Box::new(K::DATA_TYPE), Box::new(DataType::Int64)),
        )?;
        return arrow_cast::cast(
            &i64_dict,
            &DataType::Dictionary(
                Box::new(K::DATA_TYPE),
                Box::new(values_field.data_type().clone()),
            ),
        )
        .map_err(VortexError::from);
    }
    arrow_cast::cast(
        &array,
        &DataType::Dictionary(
            Box::new(K::DATA_TYPE),
            Box::new(values_field.data_type().clone()),
        ),
    )
    .map_err(VortexError::from)
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;
    use std::sync::LazyLock;

    use arrow_array::DictionaryArray as ArrowDictArray;
    use arrow_array::Int32Array;
    use arrow_array::StringArray;
    use arrow_array::UInt8Array;
    use arrow_array::cast::AsArray;
    use arrow_array::types::Int32Type;
    use arrow_array::types::UInt8Type;
    use arrow_array::types::UInt32Type;
    use arrow_schema::DataType;
    use arrow_schema::Field;
    use arrow_schema::TimeUnit as ArrowTimeUnit;
    use rstest::rstest;
    use vortex_array::ArrayVTable;
    use vortex_array::ExecutionCtx;
    use vortex_array::IntoArray;
    use vortex_array::VortexSessionExecute;
    use vortex_array::arrays::BoolArray;
    use vortex_array::arrays::ChunkedArray;
    use vortex_array::arrays::ConstantArray;
    use vortex_array::arrays::DictArray;
    use vortex_array::arrays::ExtensionArray;
    use vortex_array::arrays::FixedSizeListArray;
    use vortex_array::arrays::Primitive;
    use vortex_array::arrays::PrimitiveArray;
    use vortex_array::arrays::VarBinViewArray;
    use vortex_array::builtins::ArrayBuiltins;
    use vortex_array::dtype::DType;
    use vortex_array::dtype::Nullability::NonNullable;
    use vortex_array::dtype::Nullability::Nullable;
    use vortex_array::dtype::PType;
    use vortex_array::scalar::Scalar;
    use vortex_array::scalar_fn::builtin::mask::Mask;
    use vortex_array::validity::Validity;
    use vortex_buffer::buffer;
    use vortex_error::VortexResult;
    use vortex_session::VortexSession;
    use vortex_temporal::datetime::Duration;
    use vortex_temporal::datetime::TimeUnit;

    use crate::ArrowExport;
    use crate::ArrowExportOptions;
    use crate::ArrowSessionExt;
    use crate::ArrowTypeKind;
    use crate::ExecuteArrowExt;
    use crate::ext_metadata::set_arrow_extension_name;

    #[track_caller]
    fn check_fixed_size_list_dictionary_round_trip(len: usize) -> VortexResult<()> {
        let mut ctx = SESSION.create_execution_ctx();
        let values = FixedSizeListArray::try_new(
            PrimitiveArray::from_iter(0..i32::try_from(len * 2)?).into_array(),
            2,
            Validity::NonNullable,
            len,
        )?
        .into_array();
        let source = DictArray::try_new(
            PrimitiveArray::from_iter(0..u32::try_from(len)?).into_array(),
            values,
        )?
        .into_array();
        let arrow = SESSION.arrow();
        let values_field = arrow.to_arrow_field("item", source.dtype())?;
        let field = Field::new(
            "dict",
            dict_type(DataType::Int32, values_field.data_type().clone()),
            false,
        );

        let exported = source.clone().execute_arrow(Some(&field), &mut ctx)?;
        assert_eq!(exported.data_type(), field.data_type());
        let imported = arrow.from_arrow_array(exported, &field)?;
        vortex_array::assert_arrays_eq!(imported, source, &mut ctx);

        Ok(())
    }

    static SESSION: LazyLock<VortexSession> = LazyLock::new(|| {
        let session = VortexSession::empty();
        vortex_temporal::initialize(&session);
        session
    });

    fn dict_type(codes: DataType, values: DataType) -> DataType {
        DataType::Dictionary(Box::new(codes), Box::new(values))
    }

    fn execute(
        array: vortex_array::ArrayRef,
        dt: &DataType,
    ) -> VortexResult<arrow_array::ArrayRef> {
        let field = Field::new("", dt.clone(), array.dtype().is_nullable());
        array.execute_arrow(Some(&field), &mut SESSION.create_execution_ctx())
    }

    fn dict_basic_input() -> vortex_array::ArrayRef {
        DictArray::try_new(
            buffer![0u8, 1, 0].into_array(),
            VarBinViewArray::from_iter_str(["a", "b"]).into_array(),
        )
        .expect("valid dictionary input")
        .into_array()
    }

    fn dict_with_null_codes_input() -> vortex_array::ArrayRef {
        let validity = Validity::from_iter([true, false, true]);
        DictArray::try_new(
            PrimitiveArray::new(buffer![0u8, u8::MAX, 1], validity).into_array(),
            VarBinViewArray::from_iter_str(["a", "b"]).into_array(),
        )
        .expect("valid dictionary input with null codes")
        .into_array()
    }

    #[rstest]
    #[case::constant_null(
        ConstantArray::new(Scalar::null(DType::Utf8(Nullable)), 4).into_array(),
        dict_type(DataType::UInt32, DataType::Utf8),
        Arc::new(vec![None::<&str>, None, None, None].into_iter().collect::<ArrowDictArray<UInt32Type>>()) as arrow_array::ArrayRef,
    )]
    #[case::constant_non_null(
        ConstantArray::new(Scalar::from("hello"), 5).into_array(),
        dict_type(DataType::UInt32, DataType::Utf8),
        Arc::new(vec![Some("hello"); 5].into_iter().collect::<ArrowDictArray<UInt32Type>>()) as arrow_array::ArrayRef,
    )]
    #[case::dict_basic(
        dict_basic_input(),
        dict_type(DataType::UInt8, DataType::Utf8),
        Arc::new(vec![Some("a"), Some("b"), Some("a")].into_iter().collect::<ArrowDictArray<UInt8Type>>()) as arrow_array::ArrayRef,
    )]
    #[case::dict_with_null_codes(
        dict_with_null_codes_input(),
        dict_type(DataType::UInt8, DataType::Utf8),
        Arc::new(vec![Some("a"), None, Some("b")].into_iter().collect::<ArrowDictArray<UInt8Type>>()) as arrow_array::ArrayRef,
    )]
    #[case::dict_with_null_codes_widened(
        dict_with_null_codes_input(),
        dict_type(DataType::Int32, DataType::Utf8),
        Arc::new(vec![Some("a"), None, Some("b")].into_iter().collect::<ArrowDictArray<Int32Type>>()) as arrow_array::ArrayRef,
    )]
    #[case::varbinview_fallback(
        [Some("a"), None, Some("a"), Some("b"), Some("a")].into_iter().collect::<VarBinViewArray>().into_array(),
        dict_type(DataType::UInt8, DataType::Utf8),
        Arc::new(vec![Some("a"), None, Some("a"), Some("b"), Some("a")].into_iter().collect::<ArrowDictArray<UInt8Type>>()) as arrow_array::ArrayRef,
    )]
    fn to_arrow_dictionary(
        #[case] input: vortex_array::ArrayRef,
        #[case] target_type: DataType,
        #[case] expected: arrow_array::ArrayRef,
    ) -> VortexResult<()> {
        let actual = execute(input, &target_type)?;
        assert_eq!(expected.as_ref(), actual.as_ref());
        Ok(())
    }

    fn utf8_dict(codes: &[u8], values: &[&str]) -> VortexResult<vortex_array::ArrayRef> {
        Ok(DictArray::try_new(
            PrimitiveArray::from_iter(codes.iter().copied()).into_array(),
            VarBinViewArray::from_iter_str(values).into_array(),
        )?
        .into_array())
    }

    #[test]
    fn dict_with_out_of_bounds_code_fails() -> VortexResult<()> {
        let dict = utf8_dict(&[0, 5], &["a", "b"])?;
        assert!(execute(dict, &dict_type(DataType::UInt8, DataType::Utf8)).is_err());
        Ok(())
    }

    #[rstest]
    #[case::points_into_next_chunk(1)]
    #[case::wraps_to_zero(256)]
    fn joined_code_must_index_its_own_values(#[case] code: u16) -> VortexResult<()> {
        let first = DictArray::try_new(
            buffer![code].into_array(),
            VarBinViewArray::from_iter_str(["a"]).into_array(),
        )?
        .into_array();
        let dtype = first.dtype().clone();
        let chunks = ChunkedArray::try_new(vec![first, utf8_dict(&[0], &["b"])?], dtype)?;
        let target = dict_type(DataType::UInt8, DataType::Utf8);
        assert!(execute(chunks.into_array(), &target).is_err());
        Ok(())
    }

    #[test]
    fn decode_fallback_checks_remaining_dicts() -> VortexResult<()> {
        let flat = VarBinViewArray::from_iter_str(["a", "b"]).into_array();
        let dtype = flat.dtype().clone();
        let chunks = ChunkedArray::try_new(vec![flat, utf8_dict(&[1], &["c"])?], dtype)?;
        let target = dict_type(DataType::UInt8, DataType::Utf8);
        assert!(execute(chunks.into_array(), &target).is_err());
        Ok(())
    }

    #[test]
    fn chunked_dicts_join_without_hashing() -> VortexResult<()> {
        // The first dictionary's values are nullable, and the second's are not, so its values are
        // cast to the chunked dtype before they are joined.
        let nullable_values = ["a", "b"]
            .into_iter()
            .map(Some)
            .collect::<VarBinViewArray>();
        let chunks = vec![
            DictArray::try_new(
                PrimitiveArray::from_iter([0u8, 1, 0]).into_array(),
                nullable_values.into_array(),
            )?
            .into_array(),
            ConstantArray::new(Scalar::null(DType::Utf8(Nullable)), 2).into_array(),
            DictArray::try_new(
                PrimitiveArray::from_option_iter([Some(1u8), None]).into_array(),
                VarBinViewArray::from_iter_str(["c", "a"]).into_array(),
            )?
            .into_array(),
        ];
        let chunked = ChunkedArray::try_new(chunks, DType::Utf8(Nullable))?.into_array();

        let actual = execute(chunked, &dict_type(DataType::UInt32, DataType::Utf8))?;

        // Two values per dictionary and none for the null constant: appended, not deduplicated.
        assert_eq!(actual.as_any_dictionary().values().len(), 4);
        let flat = arrow_cast::cast(&actual, &DataType::Utf8)?;
        let expected = StringArray::from(vec![
            Some("a"),
            Some("b"),
            Some("a"),
            None,
            None,
            Some("a"),
            None,
        ]);
        assert_eq!(flat.as_ref(), &expected as &dyn arrow_array::Array);
        Ok(())
    }

    /// A chunk of chunks, as a scan concatenating chunked batches produces, joins like its
    /// leaves instead of decoding and hashing its values.
    #[test]
    fn nested_chunked_dicts_join_without_hashing() -> VortexResult<()> {
        let inner = ChunkedArray::try_new(
            vec![
                utf8_dict(&[0, 1], &["a", "b"])?,
                utf8_dict(&[1, 1], &["a", "b"])?,
            ],
            DType::Utf8(NonNullable),
        )?;
        let chunked = ChunkedArray::try_new(
            vec![inner.into_array(), utf8_dict(&[1, 0], &["a", "b"])?],
            DType::Utf8(NonNullable),
        )?
        .into_array();

        let actual = execute(chunked, &dict_type(DataType::UInt32, DataType::Utf8))?;

        // Each leaf's two values are appended, not deduplicated.
        assert_eq!(actual.as_any_dictionary().values().len(), 6);
        let flat = arrow_cast::cast(&actual, &DataType::Utf8)?;
        let expected = StringArray::from(vec!["a", "b", "b", "b", "b", "a"]);
        assert_eq!(flat.as_ref(), &expected as &dyn arrow_array::Array);
        Ok(())
    }

    /// Chunks that cannot be joined are decoded and hashed: a chunk that is not a dictionary, and
    /// dictionaries with more values together than the key type can index.
    #[rstest]
    #[case::decoded_chunk(
        DataType::Int32,
        Ok(VarBinViewArray::from_iter_str(["b", "c"]).into_array()),
        vec!["a", "b", "b", "c"],
        3
    )]
    #[case::too_many_values(
        DataType::Int8,
        utf8_dict(&[0, 1, 2], &[["a", "b"].as_slice(), &["x"; 125]].concat()),
        vec!["a", "b", "a", "b", "x"],
        3
    )]
    fn unjoinable_chunks_decode_and_hash(
        #[case] key_type: DataType,
        #[case] second: VortexResult<vortex_array::ArrayRef>,
        #[case] expected: Vec<&str>,
        #[case] distinct: usize,
    ) -> VortexResult<()> {
        let first = utf8_dict(&[0, 1], &["a", "b"])?;
        let dtype = first.dtype().clone();
        let chunked = ChunkedArray::try_new(vec![first, second?], dtype)?.into_array();

        let actual = execute(chunked, &dict_type(key_type, DataType::Utf8))?;

        // Hashing leaves each distinct value once.
        assert_eq!(actual.as_any_dictionary().values().len(), distinct);
        let flat = arrow_cast::cast(&actual, &DataType::Utf8)?;
        assert_eq!(
            flat.as_ref(),
            &StringArray::from(expected) as &dyn arrow_array::Array
        );
        Ok(())
    }

    /// `Int8` keys index at most 128 values: chunks with exactly that many join, and one more
    /// value decodes and hashes them.
    #[rstest]
    #[case::joins_at_max(124, 128)]
    #[case::hashes_past_max(125, 3)]
    fn int8_keys_join_up_to_max_index(
        #[case] padding: usize,
        #[case] exported_values: usize,
    ) -> VortexResult<()> {
        let first = utf8_dict(&[0, 1], &["a", "b"])?;
        let second = utf8_dict(
            &[0, 1, 2],
            &[["a", "b"].as_slice(), &vec!["x"; padding]].concat(),
        )?;
        let dtype = first.dtype().clone();
        let chunked = ChunkedArray::try_new(vec![first, second], dtype)?.into_array();

        let actual = execute(chunked, &dict_type(DataType::Int8, DataType::Utf8))?;

        assert_eq!(actual.as_any_dictionary().values().len(), exported_values);
        let flat = arrow_cast::cast(&actual, &DataType::Utf8)?;
        assert_eq!(
            flat.as_ref(),
            &StringArray::from(vec!["a", "b", "a", "b", "x"]) as &dyn arrow_array::Array
        );
        Ok(())
    }

    /// A single dictionary hands over its codes and values even when it has more values than the
    /// key type can index, as long as its codes fit the key type. Arrow cannot hash these values.
    #[rstest]
    #[case::same_ptype(PrimitiveArray::from_iter([0i8, 1, 0]).into_array())]
    #[case::cast_codes(PrimitiveArray::from_option_iter([Some(0u32), None, Some(1)]).into_array())]
    fn single_dict_hands_over_codes_past_key_range(
        #[case] codes: vortex_array::ArrayRef,
    ) -> VortexResult<()> {
        let mut ctx = SESSION.create_execution_ctx();
        let values = FixedSizeListArray::try_new(
            PrimitiveArray::from_iter(0..258i32).into_array(),
            2,
            Validity::NonNullable,
            129,
        )?
        .into_array();
        let source = DictArray::try_new(codes, values)?.into_array();
        let arrow = SESSION.arrow();
        let values_field = arrow.to_arrow_field("item", source.dtype())?;
        let field = Field::new(
            "dict",
            dict_type(DataType::Int8, values_field.data_type().clone()),
            source.dtype().is_nullable(),
        );

        let exported = source.clone().execute_arrow(Some(&field), &mut ctx)?;

        assert_eq!(exported.as_any_dictionary().values().len(), 129);
        let imported = arrow.from_arrow_array(exported, &field)?;
        vortex_array::assert_arrays_eq!(imported, source, &mut ctx);
        Ok(())
    }

    /// A single dictionary whose valid codes do not fit the key type is decoded and hashed.
    #[test]
    fn single_dict_hashes_codes_past_key_range() -> VortexResult<()> {
        let values = (0..201).map(|i| format!("v{i}")).collect::<Vec<_>>();
        let values = values.iter().map(String::as_str).collect::<Vec<_>>();
        let dict = utf8_dict(&[0, 200, 0], &values)?;

        let actual = execute(dict, &dict_type(DataType::Int8, DataType::Utf8))?;

        assert_eq!(actual.as_any_dictionary().values().len(), 2);
        let flat = arrow_cast::cast(&actual, &DataType::Utf8)?;
        assert_eq!(
            flat.as_ref(),
            &StringArray::from(vec!["v0", "v200", "v0"]) as &dyn arrow_array::Array
        );
        Ok(())
    }

    /// A joined value that no row uses may not convert to the target value type; the rows are
    /// then decoded instead, which only convert the values in use.
    #[test]
    fn unused_value_outside_target_type_decodes_rows() -> VortexResult<()> {
        let chunk = |codes: &[u8], values: &[i8]| -> VortexResult<vortex_array::ArrayRef> {
            Ok(DictArray::try_new(
                PrimitiveArray::from_iter(codes.iter().copied()).into_array(),
                PrimitiveArray::from_iter(values.iter().copied()).into_array(),
            )?
            .into_array())
        };
        let chunked = ChunkedArray::try_new(
            vec![chunk(&[0], &[1, -1])?, chunk(&[0], &[2])?],
            DType::Primitive(PType::I8, NonNullable),
        )?
        .into_array();

        let actual = execute(chunked, &dict_type(DataType::UInt8, DataType::UInt8))?;

        let flat = arrow_cast::cast(&actual, &DataType::UInt8)?;
        assert_eq!(
            flat.as_ref(),
            &UInt8Array::from(vec![1, 2]) as &dyn arrow_array::Array
        );
        Ok(())
    }

    /// A leaf that only becomes chunked when executed, here a mask over chunked dictionaries,
    /// joins its chunks instead of decoding and hashing the whole array.
    #[test]
    fn chunks_revealed_by_execution_join() -> VortexResult<()> {
        let inner = ChunkedArray::try_new(
            vec![
                utf8_dict(&[0, 1], &["a", "b"])?,
                utf8_dict(&[1, 0], &["a", "b"])?,
            ],
            DType::Utf8(NonNullable),
        )?;
        let masked = Mask::try_new(
            inner.into_array(),
            BoolArray::from_iter([true, false, true, true]).into_array(),
        )?
        .into_array();
        let dtype = masked.dtype().clone();
        let tail = utf8_dict(&[1], &["a", "b"])?.cast(dtype.clone())?;
        let chunked = ChunkedArray::try_new(vec![masked, tail], dtype)?.into_array();

        let actual = execute(chunked, &dict_type(DataType::UInt32, DataType::Utf8))?;

        // Each leaf's two values are appended, not deduplicated.
        assert_eq!(actual.as_any_dictionary().values().len(), 6);
        let flat = arrow_cast::cast(&actual, &DataType::Utf8)?;
        let expected = StringArray::from(vec![Some("a"), None, Some("b"), Some("a"), Some("b")]);
        assert_eq!(flat.as_ref(), &expected as &dyn arrow_array::Array);
        Ok(())
    }

    /// Slices of a dictionary keep all of its values. Joining sparse slices would export far more
    /// values than rows, so their rows are decoded and hashed instead.
    #[test]
    fn sparse_dict_slices_hash_rows() -> VortexResult<()> {
        let dict = DictArray::try_new(
            PrimitiveArray::from_iter(0..70_000u32).into_array(),
            PrimitiveArray::from_iter((0..70_000i32).map(|i| i % 3)).into_array(),
        )?
        .into_array();
        let chunked = ChunkedArray::try_new(
            vec![dict.slice(0..2)?, dict.slice(69_998..70_000)?],
            dict.dtype().clone(),
        )?
        .into_array();

        let actual = execute(chunked, &dict_type(DataType::Int32, DataType::Int32))?;

        assert_eq!(actual.as_any_dictionary().values().len(), 3);
        let flat = arrow_cast::cast(&actual, &DataType::Int32)?;
        assert_eq!(
            flat.as_ref(),
            &Int32Array::from(vec![0, 1, 2, 0]) as &dyn arrow_array::Array
        );
        Ok(())
    }

    /// Sparse slices still join when Arrow cannot hash their values.
    #[test]
    fn sparse_dict_slices_join_unhashable_values() -> VortexResult<()> {
        let mut ctx = SESSION.create_execution_ctx();
        let values = FixedSizeListArray::try_new(
            PrimitiveArray::from_iter(0..140_000i32).into_array(),
            2,
            Validity::NonNullable,
            70_000,
        )?
        .into_array();
        let dict =
            DictArray::try_new(PrimitiveArray::from_iter(0..70_000u32).into_array(), values)?
                .into_array();
        let source = ChunkedArray::try_new(
            vec![dict.slice(0..2)?, dict.slice(69_998..70_000)?],
            dict.dtype().clone(),
        )?
        .into_array();
        let arrow = SESSION.arrow();
        let values_field = arrow.to_arrow_field("item", source.dtype())?;
        let field = Field::new(
            "dict",
            dict_type(DataType::Int32, values_field.data_type().clone()),
            false,
        );

        let exported = source.clone().execute_arrow(Some(&field), &mut ctx)?;

        assert_eq!(exported.as_any_dictionary().values().len(), 140_000);
        let imported = arrow.from_arrow_array(exported, &field)?;
        vortex_array::assert_arrays_eq!(imported, source, &mut ctx);
        Ok(())
    }

    /// Dictionaries over huge constant values can have more values together than `usize` counts,
    /// even when they have few rows. Their rows are decoded and hashed.
    #[test]
    fn value_count_overflow_hashes_rows() -> VortexResult<()> {
        let dict = || -> VortexResult<vortex_array::ArrayRef> {
            Ok(DictArray::try_new(
                PrimitiveArray::from_iter([0u64, 1]).into_array(),
                ConstantArray::new(7i32, usize::MAX / 2 + 1).into_array(),
            )?
            .into_array())
        };
        let chunked = ChunkedArray::try_new(
            vec![dict()?, dict()?],
            DType::Primitive(PType::I32, NonNullable),
        )?
        .into_array();

        let actual = execute(chunked, &dict_type(DataType::UInt64, DataType::Int32))?;

        assert_eq!(actual.as_any_dictionary().values().len(), 1);
        let flat = arrow_cast::cast(&actual, &DataType::Int32)?;
        assert_eq!(
            flat.as_ref(),
            &Int32Array::from(vec![7; 4]) as &dyn arrow_array::Array
        );
        Ok(())
    }

    #[test]
    fn mask_wrapped_dict_exports() -> VortexResult<()> {
        // Dictionary behind a lazy `mask` scalar-fn — the shape a scan produces when a row
        // mask is applied to a dict-encoded column.
        let dict = DictArray::try_new(
            buffer![0u8, 1, 0].into_array(),
            VarBinViewArray::from_iter_str(["a", "b"]).into_array(),
        )?;
        let mask = BoolArray::from_iter([true, false, true]);
        let masked = Mask::try_new(dict.into_array(), mask.into_array())?.into_array();

        let actual = execute(masked, &dict_type(DataType::UInt8, DataType::Utf8))?;
        let flat = arrow_cast::cast(&actual, &DataType::Utf8)?;

        let expected = StringArray::from(vec![Some("a"), None, Some("a")]);
        assert_eq!(flat.as_ref(), &expected as &dyn arrow_array::Array);
        Ok(())
    }

    fn marker_export(
        _array: vortex_array::ArrayRef,
        _data_type: &DataType,
        _options: &ArrowExportOptions,
        _ctx: &mut ExecutionCtx,
    ) -> VortexResult<ArrowExport> {
        let marker = ArrowDictArray::<Int32Type>::try_new(
            Int32Array::from(vec![0, 0, 0]),
            Arc::new(Int32Array::from(vec![42])),
        )?;
        Ok(ArrowExport::Exported(Arc::new(marker)))
    }

    fn marker_session() -> VortexSession {
        let session = VortexSession::empty();
        session.arrow().register_encoding_exporter(
            ArrowTypeKind::of(&dict_type(DataType::Int32, DataType::Null)),
            Primitive.id(),
            marker_export,
        );
        session
    }

    #[test]
    fn registered_exporter_exports_top_level_dictionary() -> VortexResult<()> {
        let session = marker_session();
        let mut ctx = session.create_execution_ctx();
        let field = Field::new("d", dict_type(DataType::Int32, DataType::Int32), false);
        let actual = PrimitiveArray::from_iter([1i32, 2, 3])
            .into_array()
            .execute_arrow(Some(&field), &mut ctx)?;

        let values = actual.as_any_dictionary().values();
        assert_eq!(
            values.as_ref(),
            &Int32Array::from(vec![42]) as &dyn arrow_array::Array
        );
        Ok(())
    }

    #[test]
    fn extension_named_dictionary_field_skips_exporters() -> VortexResult<()> {
        let session = marker_session();
        let mut ctx = session.create_execution_ctx();
        let mut field = Field::new("d", dict_type(DataType::Int32, DataType::Int32), false);
        set_arrow_extension_name(&mut field, "test.unregistered");
        let actual = PrimitiveArray::from_iter([1i32, 2, 3])
            .into_array()
            .execute_arrow(Some(&field), &mut ctx)?;

        let flat = arrow_cast::cast(&actual, &DataType::Int32)?;
        assert_eq!(
            flat.as_ref(),
            &Int32Array::from(vec![1, 2, 3]) as &dyn arrow_array::Array
        );
        Ok(())
    }

    #[test]
    fn mask_wrapped_dict_keeps_its_values() -> VortexResult<()> {
        let dict = DictArray::try_new(
            buffer![0u8, 1, 0].into_array(),
            VarBinViewArray::from_iter_str(["a", "b"]).into_array(),
        )?;
        let mask = BoolArray::from_iter([true, false, true]);
        let masked = Mask::try_new(dict.into_array(), mask.into_array())?.into_array();

        let actual = execute(masked, &dict_type(DataType::UInt8, DataType::Utf8))?;
        assert_eq!(actual.as_any_dictionary().values().len(), 2);
        Ok(())
    }

    #[rstest]
    #[case::empty(0)]
    #[case::nonempty(3)]
    fn fixed_size_list_values_round_trip(#[case] len: usize) -> VortexResult<()> {
        check_fixed_size_list_dictionary_round_trip(len)
    }

    #[rstest]
    #[case::seconds(TimeUnit::Seconds, ArrowTimeUnit::Second)]
    #[case::milliseconds(TimeUnit::Milliseconds, ArrowTimeUnit::Millisecond)]
    #[case::microseconds(TimeUnit::Microseconds, ArrowTimeUnit::Microsecond)]
    #[case::nanoseconds(TimeUnit::Nanoseconds, ArrowTimeUnit::Nanosecond)]
    fn sparse_duration_dict_slices_repack_to_arrow_dictionary(
        #[case] unit: TimeUnit,
        #[case] arrow_unit: ArrowTimeUnit,
    ) -> VortexResult<()> {
        let mut ctx = SESSION.create_execution_ctx();
        let duration_values = ExtensionArray::try_new(
            Duration::new(unit, NonNullable).erased(),
            PrimitiveArray::from_iter((0..70_000i64).map(|i| i % 3)).into_array(),
        )?
        .into_array();
        let dict = DictArray::try_new(
            PrimitiveArray::from_iter(0..70_000u32).into_array(),
            duration_values,
        )?
        .into_array();
        let source = ChunkedArray::try_new(
            vec![dict.slice(0..2)?, dict.slice(69_998..70_000)?],
            dict.dtype().clone(),
        )?
        .into_array();

        let field = Field::new(
            "duration_dict",
            dict_type(DataType::Int32, DataType::Duration(arrow_unit)),
            false,
        );
        let exported = source.clone().execute_arrow(Some(&field), &mut ctx)?;
        assert_eq!(exported.data_type(), field.data_type());
        // Arrow packs Duration values into a deduplicated dictionary rather than joining 140k rows.
        assert_eq!(exported.as_any_dictionary().values().len(), 3);

        let imported = SESSION.arrow().from_arrow_array(exported, &field)?;
        vortex_array::assert_arrays_eq!(imported, source, &mut ctx);
        Ok(())
    }

    #[test]
    fn plain_duration_exports_to_arrow_dictionary() -> VortexResult<()> {
        let mut ctx = SESSION.create_execution_ctx();
        let source = ExtensionArray::try_new(
            Duration::new(TimeUnit::Milliseconds, Nullable).erased(),
            PrimitiveArray::from_option_iter([Some(10i64), None, Some(10), Some(20)]).into_array(),
        )?
        .into_array();

        let field = Field::new(
            "duration_dict",
            dict_type(
                DataType::Int32,
                DataType::Duration(ArrowTimeUnit::Millisecond),
            ),
            true,
        );
        let exported = source.clone().execute_arrow(Some(&field), &mut ctx)?;
        assert_eq!(exported.data_type(), field.data_type());
        assert_eq!(exported.as_any_dictionary().values().len(), 2);

        let imported = SESSION.arrow().from_arrow_array(exported, &field)?;
        vortex_array::assert_arrays_eq!(imported, source, &mut ctx);
        Ok(())
    }
}
