// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! Extracts a path of object fields from unshredded Parquet Variant storage, reading the
//! [Variant encoding] in place.
//!
//! This covers the extractions a scan runs most: a string or number under a few object
//! fields, and structs and lists of them. Reading the bytes in place skips what the general
//! `variant_get` kernel does for every row and every path: building an Arrow array of the
//! storage, a `Variant` over each row, and a `Variant` over each object on the way down. A struct
//! reads the fields of each object in one pass, so it extracts several paths at once.
//!
//! Numeric payloads and strings are read directly from their bytes. Other primitive values are
//! decoded for conversion with the same cast semantics as the general kernel. The caller falls
//! back to that kernel if [`extract`] encounters an unsupported target or malformed bytes.
//!
//! [Variant encoding]: https://github.com/apache/parquet-format/blob/master/VariantEncoding.md

mod boolean;

use std::cmp::Ordering;
use std::sync::Arc;

use arrow_array::types::Decimal128Type;
use arrow_cast::cast::single_decimal_to_float_lossy;
use parquet_variant::Variant;
use parquet_variant::VariantDecimal16;
use vortex_array::ArrayRef;
use vortex_array::IntoArray;
use vortex_array::arrays::ListArray;
use vortex_array::arrays::PrimitiveArray;
use vortex_array::arrays::StructArray;
use vortex_array::arrays::VarBinViewArray;
use vortex_array::arrays::varbinview::BinaryView;
use vortex_array::arrays::varbinview::ResolvedViews;
use vortex_array::builders::ArrayBuilder;
use vortex_array::builders::BoolBuilder;
use vortex_array::dtype::DType;
use vortex_array::dtype::FieldName;
use vortex_array::dtype::FieldNames;
use vortex_array::dtype::NativePType;
use vortex_array::dtype::Nullability;
use vortex_array::match_each_native_ptype;
use vortex_array::validity::Validity;
use vortex_buffer::BitBufferMut;
use vortex_buffer::BufferAllocatorRef;
use vortex_buffer::BufferMut;
use vortex_buffer::ByteBufferMut;
use vortex_error::VortexResult;
use vortex_mask::Mask;

/// Extracts `path`, a path of object fields, from each row of unshredded storage as `dtype`.
///
/// `metadata` and `value` are the storage children, and `valid` the rows that hold a value. Each
/// value converts to `dtype` as the general kernel converts it, and a missing path, or a row
/// without a value, is a null. Returns `None` if [`covers`] does not cover `dtype`, if the bytes
/// are not what the encoding says they are, or if a dictionary holds a name of the path twice.
pub(crate) fn extract(
    metadata: &VarBinViewArray,
    value: &VarBinViewArray,
    valid: &Mask,
    path: &[&str],
    dtype: &DType,
) -> Option<ArrayRef> {
    let mut names = path
        .iter()
        .copied()
        .map(FieldName::from)
        .collect::<Vec<_>>();
    let mut builder = Builder::new(dtype, &mut names, value.len())?;
    let mut cache = FieldCache::new(&names);
    let (metadata, value) = (metadata.resolved_views(), value.resolved_views());

    let depth = path.len();
    match &mut builder {
        Builder::Bool(bools) => append_rows(bools, &mut cache, &metadata, &value, valid, depth)?,
        Builder::Binary(bytes) => append_rows(bytes, &mut cache, &metadata, &value, valid, depth)?,
        Builder::Utf8(utf8) => append_rows(utf8, &mut cache, &metadata, &value, valid, depth)?,
        Builder::Numeric(builder) => {
            builder.append_rows(&mut cache, &metadata, &value, valid, depth)?
        }
        nested => append_rows(nested, &mut cache, &metadata, &value, valid, depth)?,
    }

    builder.finish()
}

/// Whether [`extract`] covers extracting values as `dtype`.
///
/// It covers strings, primitive numbers, and structs and lists of them. The fields of a struct and
/// the elements of a list must be nullable, as a value that does not convert is a null. A struct
/// without fields is left to the general kernel, which cannot build one.
/// Binary and boolean leaves are also supported at every depth.
pub(crate) fn covers(dtype: &DType) -> bool {
    match dtype {
        DType::Utf8(_) | DType::Primitive(..) => true,
        DType::Struct(fields, _) => {
            fields.nfields() > 0
                && fields
                    .fields()
                    .all(|field| field.is_nullable() && covers(&field))
        }
        DType::List(element, _) => element.is_nullable() && covers(element),
        DType::Bool(_) | DType::Binary(_) => true,
        _ => false,
    }
}

/// Follows the first `depth` names of the cached names from `value`.
///
/// Returns `Some(None)` if the path does not exist in the value, and `None` for bytes that are
/// cut short.
fn follow<'v>(
    names: &Names<'_, '_>,
    mut value: &'v [u8],
    depth: usize,
) -> Option<Option<&'v [u8]>> {
    for name in 0..depth {
        // A value that is not an object has no fields.
        let Some(object) = Object::new(value)? else {
            return Some(None);
        };
        match object.field(names, name)? {
            Some(field) => value = field,
            None => return Some(None),
        }
    }
    Some(Some(value))
}

/// A dictionary without names. A primitive value has no fields, so it never reads the dictionary.
const EMPTY_METADATA: &[u8] = &[0x01, 0, 0];

/// Decodes the primitive `value` for a conversion of the general kernel. Returns `None` for bytes
/// that do not decode.
fn decode(value: &[u8]) -> Option<Variant<'static, '_>> {
    Variant::try_new(EMPTY_METADATA, value).ok()
}

/// Appends a converted value or a null if the value does not convert.
trait Append {
    /// Appends `value`, converted to the builder's dtype. Returns `None` for bytes that are cut
    /// short or do not decode.
    fn append(&mut self, names: &Names<'_, '_>, value: &[u8]) -> Option<()>;

    fn append_null(&mut self);
}

/// Appends the extracted value of each row of the storage to `builder`.
///
/// Generic over the builder, so that the loop of a string or numeric target is compiled for
/// that builder alone.
fn append_rows<'m, B: Append + ?Sized>(
    builder: &mut B,
    cache: &mut FieldCache<'_, 'm>,
    metadata: &ResolvedViews<'m>,
    value: &ResolvedViews<'_>,
    valid: &Mask,
    depth: usize,
) -> Option<()> {
    for idx in 0..value.len() {
        if !valid.value(idx) {
            builder.append_null();
            continue;
        }
        let names = cache.resolve(metadata, idx)?;
        match follow(&names, value.bytes(idx), depth)? {
            Some(value) => builder.append(&names, value)?,
            None => builder.append_null(),
        }
    }
    Some(())
}

/// Builds an extracted array of any dtype that [`covers`] covers.
enum Builder {
    Bool(BoolBuilder),
    Binary(BinaryBuilder),
    Utf8(Utf8Builder),
    Numeric(Box<dyn NumericColumn>),
    /// Reads each field from the field of the object of the same name.
    Struct {
        names: FieldNames,
        /// The builder of each field, with the index of its name in the [`FieldCache`].
        fields: Vec<(usize, Builder)>,
        validity: BitBufferMut,
    },
    /// Reads each element from the element of the array.
    List {
        offsets: BufferMut<u64>,
        elements: Box<Builder>,
        validity: BitBufferMut,
    },
}

impl Builder {
    /// A builder of `dtype`, which adds the field names of the structs in `dtype` to `names`.
    ///
    /// Returns `None` if [`covers`] does not cover `dtype`.
    fn new(dtype: &DType, names: &mut Vec<FieldName>, capacity: usize) -> Option<Self> {
        if !covers(dtype) {
            return None;
        }
        Some(match dtype {
            DType::Bool(_) => Self::Bool(BoolBuilder::with_capacity_in(
                Nullability::Nullable,
                capacity,
                BufferAllocatorRef::static_ref(),
            )),
            DType::Binary(_) => Self::Binary(BinaryBuilder::new(capacity)),
            DType::Utf8(_) => Self::Utf8(Utf8Builder::new(capacity)),
            DType::Primitive(ptype, _) => match_each_native_ptype!(ptype, |T| {
                Self::Numeric(Box::new(NumericBuilder::<T>::new(capacity)))
            }),
            DType::Struct(struct_fields, _) => {
                let mut fields = Vec::with_capacity(struct_fields.nfields());
                for (name, field_dtype) in struct_fields.names().iter().zip(struct_fields.fields())
                {
                    names.push(name.clone());
                    let name = names.len() - 1;
                    fields.push((name, Self::new(&field_dtype, names, capacity)?));
                }
                Self::Struct {
                    names: struct_fields.names().clone(),
                    fields,
                    validity: BitBufferMut::with_capacity(capacity),
                }
            }
            DType::List(element, _) => {
                let mut offsets = BufferMut::with_capacity(capacity + 1);
                offsets.push(0);
                Self::List {
                    offsets,
                    elements: Box::new(Self::new(element, names, capacity)?),
                    validity: BitBufferMut::with_capacity(capacity),
                }
            }
            _ => return None,
        })
    }

    /// Returns `None` if the variable-length values do not fit the offsets of one buffer.
    fn finish(self) -> Option<ArrayRef> {
        Some(match self {
            Self::Bool(mut builder) => builder.finish_into_bool().into_array(),
            Self::Binary(builder) => builder.finish()?,
            Self::Utf8(builder) => builder.finish()?,
            Self::Numeric(builder) => builder.finish(),
            Self::Struct {
                names,
                fields,
                validity,
            } => {
                let len = validity.len();
                let fields = fields
                    .into_iter()
                    .map(|(_, field)| field.finish())
                    .collect::<Option<Vec<_>>>()?;
                StructArray::try_new(names, fields, len, Validity::from(validity.freeze()))
                    .ok()?
                    .into_array()
            }
            Self::List {
                offsets,
                elements,
                validity,
            } => {
                let elements = elements.finish()?;
                let offsets = PrimitiveArray::new(offsets.freeze(), Validity::NonNullable);
                // SAFETY: the offsets start at zero and grow by the number of elements each list
                // appended, so they end at the number of elements, and there is one more offset
                // than there are validity bits.
                unsafe {
                    ListArray::new_unchecked(
                        elements,
                        offsets.into_array(),
                        Validity::from(validity.freeze()),
                    )
                }
                .into_array()
            }
        })
    }
}

impl Append for Builder {
    fn append(&mut self, names: &Names<'_, '_>, value: &[u8]) -> Option<()> {
        match self {
            Self::Bool(builder) => builder.append(names, value),
            Self::Binary(builder) => builder.append(names, value),
            Self::Utf8(builder) => builder.append(names, value),
            Self::Numeric(builder) => builder.append(names, value),
            Self::Struct {
                fields: builders,
                validity,
                ..
            } => {
                let object = Object::new(value)?;
                for (name, builder) in builders.iter_mut() {
                    // Every field of a value that is not an object is null, as is the struct.
                    let field = match &object {
                        Some(object) => object.field(names, *name)?,
                        None => None,
                    };
                    match field {
                        Some(field) => builder.append(names, field)?,
                        None => builder.append_null(),
                    }
                }
                validity.append(object.is_some());
                Some(())
            }
            Self::List {
                offsets,
                elements,
                validity,
            } => {
                let list = Elements::new(value)?;
                let len = list.as_ref().map_or(0, |list| list.len);
                for idx in 0..len {
                    let element = list.as_ref().and_then(|list| list.element(idx))?;
                    elements.append(names, element)?;
                }
                let end = offsets.last().copied().unwrap_or_default();
                offsets.push(end + u64::try_from(len).ok()?);
                validity.append(list.is_some());
                Some(())
            }
        }
    }

    fn append_null(&mut self) {
        match self {
            Self::Bool(builder) => ArrayBuilder::append_null(builder),
            Self::Binary(builder) => builder.append_null(),
            Self::Utf8(builder) => builder.append_null(),
            Self::Numeric(builder) => builder.append_null(),
            Self::Struct {
                fields, validity, ..
            } => {
                for (_, field) in fields {
                    field.append_null();
                }
                validity.append(false);
            }
            Self::List {
                offsets, validity, ..
            } => {
                let end = offsets.last().copied().unwrap_or_default();
                offsets.push(end);
                validity.append(false);
            }
        }
    }
}

fn length_prefixed_bytes(payload: &[u8]) -> Option<&[u8]> {
    let (length, bytes) = payload.split_at_checked(4)?;
    bytes.get(..read_uint(length, 4)?)
}

type Utf8Builder = ViewBuilder<true>;
type BinaryBuilder = ViewBuilder<false>;

struct ViewBuilder<const UTF8: bool> {
    views: BufferMut<BinaryView>,
    bytes: ByteBufferMut,
    validity: BitBufferMut,
}

impl<const UTF8: bool> ViewBuilder<UTF8> {
    fn new(capacity: usize) -> Self {
        Self {
            views: BufferMut::with_capacity(capacity),
            bytes: ByteBufferMut::empty(),
            validity: BitBufferMut::with_capacity(capacity),
        }
    }

    #[inline]
    fn push(&mut self, value: Option<&[u8]>) {
        self.validity.append(value.is_some());
        let bytes = value.unwrap_or_default();
        // Inlined views ignore the offset. For external views, finish checks that the offsets fit.
        let offset = u32::try_from(self.bytes.len()).unwrap_or(u32::MAX);
        if bytes.len() > BinaryView::MAX_INLINED_SIZE {
            self.bytes.extend_from_slice(bytes);
        }
        self.views.push(BinaryView::make_view(bytes, 0, offset));
    }

    /// Returns `None` if the variable-length values do not fit the offsets of one buffer.
    fn finish(self) -> Option<ArrayRef> {
        u32::try_from(self.bytes.len()).ok()?;
        let dtype = if UTF8 {
            DType::Utf8(Nullability::Nullable)
        } else {
            DType::Binary(Nullability::Nullable)
        };
        // SAFETY: each view is inline or points to bytes copied into the single backing buffer.
        // The UTF-8 path validates the bytes before appending them.
        let array = unsafe {
            VarBinViewArray::new_unchecked(
                self.views.freeze(),
                Arc::from([self.bytes.freeze()]),
                dtype,
                Validity::from(self.validity.freeze()),
            )
        };
        Some(array.into_array())
    }
}

impl<const UTF8: bool> Append for ViewBuilder<UTF8> {
    #[inline]
    fn append(&mut self, _names: &Names<'_, '_>, value: &[u8]) -> Option<()> {
        let header = *value.first()?;
        let payload = &value[1..];
        let bytes = match (header & BASIC_TYPE_MASK, header >> 2) {
            (SHORT_STRING, len) if UTF8 => Some(payload.get(..usize::from(len))?),
            (PRIMITIVE, LONG_STRING) if UTF8 => Some(length_prefixed_bytes(payload)?),
            (PRIMITIVE, BINARY) if !UTF8 => Some(length_prefixed_bytes(payload)?),
            (OBJECT | ARRAY, _) => None,
            _ => {
                // Let the general kernel handle malformed encodings even on a type mismatch.
                decode(value)?;
                None
            }
        };
        if UTF8 && let Some(bytes) = bytes {
            utf8(bytes)?;
        }
        self.push(bytes);
        Some(())
    }

    #[inline]
    fn append_null(&mut self) {
        self.push(None);
    }
}

/// Dispatch once per batch for a numeric target. Struct and list children use `Append` per value.
trait NumericColumn: Append {
    fn append_rows<'m>(
        &mut self,
        cache: &mut FieldCache<'_, 'm>,
        metadata: &ResolvedViews<'m>,
        value: &ResolvedViews<'_>,
        valid: &Mask,
        depth: usize,
    ) -> Option<()> {
        append_rows(self, cache, metadata, value, valid, depth)
    }

    fn finish(self: Box<Self>) -> ArrayRef;
}

struct NumericBuilder<T> {
    values: BufferMut<T>,
    validity: BitBufferMut,
}

impl<T: NativePType> NumericBuilder<T> {
    fn new(capacity: usize) -> Self {
        Self {
            values: BufferMut::with_capacity(capacity),
            validity: BitBufferMut::with_capacity(capacity),
        }
    }

    #[inline]
    fn push(&mut self, value: Option<T>) {
        self.values.push(value.unwrap_or_default());
        self.validity.append(value.is_some());
    }
}

impl<T: NativePType> NumericColumn for NumericBuilder<T> {
    fn finish(self: Box<Self>) -> ArrayRef {
        PrimitiveArray::new(self.values.freeze(), Validity::from(self.validity.freeze()))
            .into_array()
    }
}

impl<T: NativePType> Append for NumericBuilder<T> {
    #[inline]
    fn append(&mut self, _names: &Names<'_, '_>, value: &[u8]) -> Option<()> {
        let header = *value.first()?;
        let payload = &value[1..];
        let number = match (header & BASIC_TYPE_MASK, header >> 2) {
            (PRIMITIVE, INT8) => T::from(i8::from_le_bytes(array(payload)?)),
            (PRIMITIVE, INT16) => T::from(i16::from_le_bytes(array(payload)?)),
            (PRIMITIVE, INT32) => T::from(i32::from_le_bytes(array(payload)?)),
            (PRIMITIVE, INT64) => T::from(i64::from_le_bytes(array(payload)?)),
            (PRIMITIVE, FLOAT) => T::from(f32::from_le_bytes(array(payload)?)),
            (PRIMITIVE, DOUBLE) => T::from(f64::from_le_bytes(array(payload)?)),
            (OBJECT | ARRAY, _) => None,
            _ => match decode(value)? {
                Variant::BooleanFalse => T::from(0),
                Variant::BooleanTrue => T::from(1),
                other => other.as_decimal16().and_then(decimal_as_number),
            },
        };
        self.push(number);
        Some(())
    }

    #[inline]
    fn append_null(&mut self) {
        self.push(None);
    }
}

/// Integer targets truncate toward zero. Floating targets go through the same rounded f64 as
/// parquet-rs, including for decimals beyond the exact integer range of f64.
fn decimal_as_number<T: NativePType>(decimal: VariantDecimal16) -> Option<T> {
    let unscaled = decimal.integer();
    let scale = decimal.scale();
    if T::PTYPE.is_float() {
        T::from(single_decimal_to_float_lossy::<Decimal128Type, _>(
            &|i| i as f64,
            unscaled,
            i32::from(scale),
        ))
    } else {
        T::from(unscaled / 10i128.checked_pow(u32::from(scale))?)
    }
}

fn utf8(bytes: &[u8]) -> Option<&str> {
    std::str::from_utf8(bytes).ok()
}

/// An id that is not in any dictionary: the ids of an object are at most four bytes wide.
const ABSENT: usize = usize::MAX;

/// The names of a path in the dictionary of one row.
struct Names<'c, 'm> {
    names: &'c [FieldName],
    /// The dictionary id of each name. [`ABSENT`] is the id of a name that the dictionary does
    /// not hold.
    ids: &'c [usize],
    has_any: bool,
    metadata: Metadata<'m>,
}

/// The dictionary id of each of a list of names, for the metadata of the rows seen most recently.
///
/// Few rows have a metadata of their own: the rows of a table share a handful of shapes, and
/// the metadata child is dictionary encoded, so that rows with the same metadata have the same
/// view. Resolving the names once for each view lets the search in every object compare ids
/// before it compares names.
struct FieldCache<'a, 'm> {
    names: &'a [FieldName],
    /// The view of each metadata the cache holds, with its dictionary, the start of its ids in
    /// `ids`, and whether any id was present.
    views: Vec<(u128, Metadata<'m>, usize, bool)>,
    /// The ids of the names, one run of `names.len()` ids for each entry of `views`. [`ABSENT`]
    /// is the id of a name that the dictionary does not hold.
    ids: Vec<usize>,
}

impl<'a, 'm> FieldCache<'a, 'm> {
    /// The number of metadata views the cache holds before it starts again.
    const CAPACITY: usize = 16;

    fn new(names: &'a [FieldName]) -> Self {
        Self {
            names,
            views: Vec::with_capacity(Self::CAPACITY),
            ids: Vec::with_capacity(Self::CAPACITY * names.len()),
        }
    }

    /// The dictionary id of each name for row `idx` of `metadata`.
    ///
    /// Returns `None` if the metadata does not decode, or if its dictionary holds one of the
    /// names more than once, which leaves the extraction to the general kernel.
    fn resolve(&mut self, metadata: &ResolvedViews<'m>, idx: usize) -> Option<Names<'_, 'm>> {
        let view = metadata.views()[idx].as_u128();
        let len = self.names.len();

        let (dictionary, start, has_any) =
            match self.views.iter().find(|(cached, ..)| *cached == view) {
                Some(&(_, dictionary, start, has_any)) => (dictionary, start, has_any),
                None => {
                    if self.views.len() == Self::CAPACITY {
                        self.views.clear();
                        self.ids.clear();
                    }

                    let dictionary = Metadata::new(metadata.bytes(idx))?;
                    let start = self.ids.len();
                    self.ids.resize(start + len, ABSENT);
                    fill(self.names, &mut self.ids[start..], &dictionary)?;
                    let has_any = self.ids[start..].iter().any(|&id| id != ABSENT);
                    self.views.push((view, dictionary, start, has_any));
                    (dictionary, start, has_any)
                }
            };

        Some(Names {
            names: self.names,
            ids: &self.ids[start..start + len],
            has_any,
            metadata: dictionary,
        })
    }
}

/// Returns whether `value` encodes an object with at least one field, or `None` if its header is
/// truncated.
pub(crate) fn is_non_empty_object(value: &[u8]) -> Option<bool> {
    Object::new(value).map(|object| object.is_some_and(|obj| obj.len > 0))
}

/// Returns whether the Variant dictionary `metadata` holds any field name in `names`, or `None` if
/// `metadata` does not decode.
pub(crate) fn metadata_contains_any(metadata: &[u8], names: &[FieldName]) -> Option<bool> {
    let dictionary = Metadata::new(metadata)?;
    let mut offsets = dictionary.offsets.chunks_exact(dictionary.offset_size);
    let mut start = read_uint(offsets.next()?, dictionary.offset_size)?;
    for end in offsets.take(dictionary.len) {
        let end = read_uint(end, dictionary.offset_size)?;
        let len = end.checked_sub(start)?;
        let entry = dictionary.names.get(start..end)?;
        if names
            .iter()
            .any(|field| field.as_ref().len() == len && field.as_ref().as_bytes() == entry)
        {
            return Some(true);
        }
        start = end;
    }
    Some(false)
}

/// Returns the indices in `active` whose `value` is an object holding a field in `names`, calling
/// `fallback` only when a row's bytes cannot be probed in place.
pub(crate) fn find_object_field_conflicts(
    metadata: &ResolvedViews<'_>,
    value: &ResolvedViews<'_>,
    active: &Mask,
    names: &[FieldName],
    mut fallback: impl FnMut(usize) -> VortexResult<bool>,
) -> VortexResult<Vec<usize>> {
    let mut cache = FieldCache::new(names);
    let mut conflicts = Vec::new();
    let mut check_row = |row: usize| -> VortexResult<()> {
        let has_conflict = match probe_object_conflict(&mut cache, metadata, value.bytes(row), row)
        {
            Some(conflict) => conflict,
            None => fallback(row)?,
        };
        if has_conflict {
            conflicts.push(row);
        }
        Ok(())
    };
    match active {
        Mask::AllTrue(len) => (0..*len).try_for_each(&mut check_row)?,
        Mask::AllFalse(_) => {}
        Mask::Values(values) => values.bit_buffer().set_indices().try_for_each(check_row)?,
    }
    Ok(conflicts)
}

fn probe_object_conflict<'m>(
    cache: &mut FieldCache<'_, 'm>,
    metadata: &ResolvedViews<'m>,
    value: &[u8],
    row: usize,
) -> Option<bool> {
    let Some(object) = Object::new(value)? else {
        return Some(false);
    };
    if object.len == 0 {
        return Some(false);
    }
    let names = cache.resolve(metadata, row)?;
    if !names.has_any {
        return Some(false);
    }
    for idx in 0..names.names.len() {
        if names.ids[idx] != ABSENT && object.field(&names, idx)?.is_some() {
            return Some(true);
        }
    }
    Some(false)
}

/// Writes the dictionary id of each name in `names` to `ids`.
///
/// Returns `None` if the metadata does not decode, or if its dictionary holds one of the names
/// more than once.
fn fill(names: &[FieldName], ids: &mut [usize], metadata: &Metadata<'_>) -> Option<()> {
    // Every row of a table without a dictionary over its metadata misses the cache, so this loop
    // is hot. Each offset is read once, and the bytes of a name are compared only with names of
    // the same length.
    let mut offsets = metadata.offsets.chunks_exact(metadata.offset_size);
    let mut start = read_uint(offsets.next()?, metadata.offset_size)?;
    for (id, end) in offsets.take(metadata.len).enumerate() {
        let end = read_uint(end, metadata.offset_size)?;
        let len = end.checked_sub(start)?;
        for (field, found) in names.iter().zip(ids.iter_mut()) {
            let field = field.as_ref().as_bytes();
            if field.len() == len && metadata.names.get(start..end)? == field {
                if *found != ABSENT {
                    return None;
                }
                *found = id;
            }
        }
        start = end;
    }

    Some(())
}

/// The first `N` bytes of `bytes`.
#[inline]
fn array<const N: usize>(bytes: &[u8]) -> Option<[u8; N]> {
    bytes.get(..N)?.try_into().ok()
}

/// Reads a little-endian unsigned integer of `width` bytes, at most four.
#[inline]
fn read_uint(bytes: &[u8], width: usize) -> Option<usize> {
    // The width is one byte far more often than not, and a fixed-width read is a single load
    // where copying a variable number of bytes is a call.
    Some(match width {
        1 => usize::from(*bytes.first()?),
        2 => usize::from(u16::from_le_bytes(array(bytes)?)),
        3 => {
            let [low, mid, high] = array(bytes)?;
            usize::from(low) | usize::from(mid) << 8 | usize::from(high) << 16
        }
        4 => usize::try_from(u32::from_le_bytes(array(bytes)?)).ok()?,
        _ => return None,
    })
}

/// The two low bits of a value's first byte, its basic type.
const BASIC_TYPE_MASK: u8 = 0b11;
const PRIMITIVE: u8 = 0;
const SHORT_STRING: u8 = 1;
const OBJECT: u8 = 2;
const ARRAY: u8 = 3;

/// Primitive type ids, the six high bits of a primitive value's first byte.
const INT8: u8 = 3;
const INT16: u8 = 4;
const INT32: u8 = 5;
const INT64: u8 = 6;
const DOUBLE: u8 = 7;
const FLOAT: u8 = 14;
const LONG_STRING: u8 = 16;
const BINARY: u8 = 15;

/// The dictionary of field names of a Variant value.
#[derive(Clone, Copy)]
struct Metadata<'a> {
    /// The number of names.
    len: usize,
    /// The width in bytes of an offset.
    offset_size: usize,
    /// The offsets of the names, one more than there are names.
    offsets: &'a [u8],
    /// The names, back to back.
    names: &'a [u8],
}

impl<'a> Metadata<'a> {
    fn new(bytes: &'a [u8]) -> Option<Self> {
        let header = *bytes.first()?;
        let offset_size = usize::from(header >> 6) + 1;
        let len = read_uint(bytes.get(1..)?, offset_size)?;
        let offsets_start = 1 + offset_size;
        let names_start = offsets_start + (len + 1) * offset_size;
        Some(Self {
            len,
            offset_size,
            offsets: bytes.get(offsets_start..names_start)?,
            names: bytes.get(names_start..)?,
        })
    }

    /// The name with dictionary id `id`, or `None` if the dictionary does not hold it.
    #[inline]
    fn name(&self, id: usize) -> Option<&'a [u8]> {
        let offset = |idx: usize| {
            read_uint(
                self.offsets.get(idx * self.offset_size..)?,
                self.offset_size,
            )
        };
        self.names.get(offset(id)?..offset(id.checked_add(1)?)?)
    }
}

/// An object value: its field ids, sorted by field name, and the offsets of the field values.
struct Object<'a> {
    len: usize,
    id_size: usize,
    offset_size: usize,
    ids: &'a [u8],
    offsets: &'a [u8],
    values: &'a [u8],
}

impl<'a> Object<'a> {
    /// Reads the object header of `value`, or returns `Some(None)` if it is not an object.
    fn new(value: &'a [u8]) -> Option<Option<Self>> {
        let header = *value.first()?;
        if header & BASIC_TYPE_MASK != OBJECT {
            return Some(None);
        }
        let header = header >> 2;
        let offset_size = usize::from(header & 0b11) + 1;
        let id_size = usize::from((header >> 2) & 0b11) + 1;
        let len_size = if header & 0b1_0000 != 0 { 4 } else { 1 };

        let len = read_uint(value.get(1..)?, len_size)?;
        let ids_start = 1 + len_size;
        let offsets_start = ids_start + len * id_size;
        let values_start = offsets_start + (len + 1) * offset_size;
        Some(Some(Self {
            len,
            id_size,
            offset_size,
            ids: value.get(ids_start..offsets_start)?,
            offsets: value.get(offsets_start..values_start)?,
            values: value.get(values_start..)?,
        }))
    }

    /// The value of the field with name `name` of `names`, or `Some(None)` if the object has no
    /// such field.
    ///
    /// Searches the fields by name in halves, as Arrow does, so that an object whose fields are
    /// not sorted by name reads as it reads in Arrow. Two ids name the same field only if they are
    /// equal: [`fill`] gives up on a dictionary that holds a name of the path twice.
    #[inline]
    fn field(&self, names: &Names<'_, '_>, name: usize) -> Option<Option<&'a [u8]>> {
        let id = names.ids[name];
        if id == ABSENT {
            return Some(None);
        }
        let name = names.names[name].as_ref().as_bytes();

        let (mut start, mut end) = (0, self.len);
        while start < end {
            let mid = start + (end - start) / 2;
            let field = read_uint(self.ids.get(mid * self.id_size..)?, self.id_size)?;
            let ordering = if field == id {
                Ordering::Equal
            } else {
                let field = names.metadata.name(field)?;
                // Most names differ in their first byte, which saves a call to compare the rest.
                field
                    .first()
                    .cmp(&name.first())
                    .then_with(|| field.cmp(name))
            };

            match ordering {
                Ordering::Equal => {
                    let offset = read_uint(
                        self.offsets.get(mid * self.offset_size..)?,
                        self.offset_size,
                    )?;
                    return Some(Some(self.values.get(offset..)?));
                }
                Ordering::Greater => end = mid,
                Ordering::Less => start = mid + 1,
            }
        }

        Some(None)
    }
}

/// An array value: the offsets of its elements, which follow one another.
struct Elements<'a> {
    len: usize,
    offset_size: usize,
    offsets: &'a [u8],
    values: &'a [u8],
}

impl<'a> Elements<'a> {
    /// Reads the array header of `value`, or returns `Some(None)` if it is not an array.
    fn new(value: &'a [u8]) -> Option<Option<Self>> {
        let header = *value.first()?;
        if header & BASIC_TYPE_MASK != ARRAY {
            return Some(None);
        }
        let header = header >> 2;
        let offset_size = usize::from(header & 0b11) + 1;
        let len_size = if header & 0b100 != 0 { 4 } else { 1 };

        let len = read_uint(value.get(1..)?, len_size)?;
        let offsets_start = 1 + len_size;
        let values_start = offsets_start + (len + 1) * offset_size;
        Some(Some(Self {
            len,
            offset_size,
            offsets: value.get(offsets_start..values_start)?,
            values: value.get(values_start..)?,
        }))
    }

    /// The value of element `idx`, which ends where the next element starts, as Arrow reads it.
    /// Returns `None` if the offsets decrease or point past the values.
    fn element(&self, idx: usize) -> Option<&'a [u8]> {
        let offset = |idx: usize| {
            read_uint(
                self.offsets.get(idx * self.offset_size..)?,
                self.offset_size,
            )
        };
        self.values.get(offset(idx)?..offset(idx + 1)?)
    }
}

#[cfg(test)]
mod tests {
    use std::sync::LazyLock;

    use arrow_array::ArrayRef as ArrowArrayRef;
    use arrow_array::BinaryViewArray;
    use arrow_array::StringArray;
    use arrow_schema::DataType;
    use arrow_schema::Field;
    use parquet_variant::VariantBuilderExt;
    use parquet_variant::VariantPath as PqVariantPath;
    use parquet_variant_compute::GetOptions;
    use parquet_variant_compute::VariantArray as ArrowVariantArray;
    use parquet_variant_compute::VariantArrayBuilder;
    use parquet_variant_compute::json_to_variant;
    use parquet_variant_compute::variant_get;
    use rstest::rstest;
    use vortex_array::VortexSessionExecute;
    use vortex_array::assert_arrays_eq;
    use vortex_array::dtype::PType;
    use vortex_array::dtype::StructFields;
    use vortex_arrow::ArrowSessionExt;
    use vortex_error::VortexResult;
    use vortex_error::vortex_err;
    use vortex_session::VortexSession;

    use super::*;
    use crate::ParquetVariant;
    use crate::ParquetVariantArraySlotsExt;

    static SESSION: LazyLock<VortexSession> = LazyLock::new(|| {
        let session = VortexSession::empty();
        crate::initialize(&session);
        session
    });

    /// A string too long for the short string encoding, which holds at most 63 bytes.
    fn long_string() -> String {
        "x".repeat(100)
    }

    /// An object with more fields than the one-byte count of a small object holds.
    fn large_object() -> String {
        let fields = (0..300)
            .map(|idx| format!(r#""f{idx:03}":{idx}"#))
            .collect::<Vec<_>>();
        format!("{{{}}}", fields.join(","))
    }

    /// Extracts `path` from `rows` as `dtype` in place, and with the general kernel.
    ///
    /// Returns the in-place result, if the extraction is covered, and the kernel's.
    fn extract_both(
        rows: &[String],
        path: &str,
        dtype: &DType,
    ) -> VortexResult<(Option<ArrayRef>, ArrayRef)> {
        let json: ArrowArrayRef = Arc::new(StringArray::from_iter_values(rows));

        extract_both_variant(&json_to_variant(&json)?, path, dtype)
    }

    /// Extracts `path` from the rows of `arrow_variant` as `dtype` in place, and with the general
    /// kernel, as [`extract_both`] does.
    fn extract_both_variant(
        arrow_variant: &ArrowVariantArray,
        path: &str,
        dtype: &DType,
    ) -> VortexResult<(Option<ArrayRef>, ArrayRef)> {
        let arrow_storage: ArrowArrayRef = Arc::new(arrow_variant.clone().into_inner());
        let field = Arc::new(SESSION.arrow().to_arrow_field("", dtype)?);
        let pq_path = if path.is_empty() {
            PqVariantPath::default()
        } else {
            PqVariantPath::try_from(path)?
        };
        let expected = variant_get(
            &arrow_storage,
            GetOptions::new_with_path(pq_path).with_as_type(Some(Arc::clone(&field))),
        )?;
        let expected = SESSION.arrow().from_arrow_array(expected, &field)?;

        let storage = ParquetVariant::from_arrow_variant(arrow_variant, &SESSION.arrow())?;
        let storage = storage.as_::<ParquetVariant>();
        let mut ctx = SESSION.create_execution_ctx();
        let metadata = storage
            .metadata()
            .clone()
            .execute::<VarBinViewArray>(&mut ctx)?;
        let value = storage
            .value()
            .ok_or_else(|| vortex_err!("unshredded storage has a value"))?
            .clone()
            .execute::<VarBinViewArray>(&mut ctx)?;
        let path = if path.is_empty() {
            vec![]
        } else {
            path.split('.').collect::<Vec<_>>()
        };
        let valid = Mask::new_true(value.len());
        let actual = extract(&metadata, &value, &valid, &path, dtype);
        Ok((actual, expected))
    }

    fn utf8() -> DType {
        DType::Utf8(Nullability::Nullable)
    }

    fn int64() -> DType {
        DType::Primitive(PType::I64, Nullability::Nullable)
    }

    fn struct_of<const N: usize>(fields: [(&str, DType); N]) -> DType {
        DType::Struct(StructFields::from_iter(fields), Nullability::Nullable)
    }

    fn list_of(element: DType) -> DType {
        DType::List(Arc::new(element), Nullability::Nullable)
    }

    #[rstest]
    #[case::binary("a", DType::Binary(Nullability::Nullable))]
    #[case::boolean("a", DType::Bool(Nullability::Nullable))]
    #[case::nested("", struct_of([
        ("a", DType::Binary(Nullability::Nullable)),
        ("items", list_of(DType::Bool(Nullability::Nullable))),
    ]))]
    fn extracts_bytes_and_booleans_as_parquet_rs_does(
        #[case] path: &str,
        #[case] dtype: DType,
    ) -> VortexResult<()> {
        let values = [
            Variant::Null,
            Variant::Binary(&[]),
            Variant::Binary(&[0xff; 12]),
            Variant::Binary(&[0xfe; 13]),
            Variant::Binary(&[0xfd; 80]),
            Variant::BooleanTrue,
            Variant::BooleanFalse,
            Variant::Int8(-1),
            Variant::Int16(0),
            Variant::Int32(5),
            Variant::Int64(0),
            Variant::Float(-0.0),
            Variant::Double(f64::NAN),
            Variant::from("TRUE"),
            Variant::from("false"),
            Variant::from("not a boolean"),
        ];
        let mut input = VariantArrayBuilder::new(values.len() + 1);
        input.new_object().finish();
        for value in values {
            let mut object = input.new_object();
            object.insert("a", value.clone());
            object.new_list("items").with_value(value).finish();
            object.finish();
        }
        let (actual, expected) = extract_both_variant(&input.build(), path, &dtype)?;
        let actual = actual.ok_or_else(|| vortex_err!("{dtype} must be covered"))?;
        assert_arrays_eq!(actual, expected, &mut SESSION.create_execution_ctx());
        Ok(())
    }

    /// A struct or a list is extracted as the general kernel extracts it, from rows whose values
    /// at the path are objects, arrays, and neither, with fields and elements of every type.
    #[rstest]
    #[case::struct_at_the_root(
        "",
        struct_of([
            ("kind", utf8()),
            ("time_us", int64()),
            ("commit", struct_of([("collection", utf8()), ("rev", int64())])),
        ])
    )]
    #[case::struct_at_a_path("commit", struct_of([("collection", utf8()), ("rev", int64()), ("absent", utf8())]))]
    #[case::list_of_strings("tags", list_of(utf8()))]
    #[case::list_of_integers("nums", list_of(int64()))]
    #[case::list_of_structs("items", list_of(struct_of([("n", int64())])))]
    #[case::list_in_a_struct("", struct_of([("tags", list_of(utf8())), ("kind", utf8())]))]
    #[case::numeric_children("", struct_of([
        ("time_us", DType::Primitive(PType::U32, Nullability::Nullable)),
        ("nums", list_of(DType::Primitive(PType::F32, Nullability::Nullable))),
    ]))]
    fn extracts_structs_and_lists_as_the_kernel_does(
        #[case] path: &str,
        #[case] dtype: DType,
    ) -> VortexResult<()> {
        let rows = vec![
            r#"{"kind":"commit","time_us":5,"commit":{"collection":"post","rev":1},"tags":["a","b"],"nums":[1,2.5,"x",null],"items":[{"n":1},{"n":"two"},3]}"#.to_string(),
            r#"{"kind":"identity","commit":"not an object","tags":"not a list","nums":[],"items":[]}"#.to_string(),
            r#"{"kind":null,"commit":{"rev":2.0},"tags":[null,"c",{"x":1}],"nums":[300000000000]}"#.to_string(),
            r#"{"other":true}"#.to_string(),
            r#""a string""#.to_string(),
            "[1,2,3]".to_string(),
            large_object(),
        ];

        let (actual, expected) = extract_both(&rows, path, &dtype)?;

        let actual = actual.ok_or_else(|| vortex_err!("{path} as {dtype} must be covered"))?;
        assert_arrays_eq!(actual, expected, &mut SESSION.create_execution_ctx());
        Ok(())
    }

    /// A value that does not convert is a null, so non-nullable fields and elements are not
    /// covered, and neither are the dtypes the general kernel covers on its own.
    #[rstest]
    #[case::non_nullable_field(DType::Struct(
        StructFields::from_iter([("a", DType::Utf8(Nullability::NonNullable))]),
        Nullability::Nullable,
    ))]
    #[case::non_nullable_element(DType::List(
        Arc::new(DType::Utf8(Nullability::NonNullable)),
        Nullability::Nullable,
    ))]
    #[case::uncovered_field(struct_of([("a", DType::Variant(Nullability::Nullable))]))]
    #[case::struct_without_fields(struct_of([]))]
    fn does_not_cover_non_nullable_or_uncovered_children(#[case] dtype: DType) {
        assert!(!covers(&dtype));
    }

    /// Whatever is extracted in place is what the general kernel extracts.
    #[rstest]
    #[case::field("kind", utf8())]
    #[case::nested("commit.collection", utf8())]
    #[case::deeply_nested("commit.record.text", utf8())]
    #[case::integer("time_us", int64())]
    #[case::nested_integer("commit.rev", int64())]
    #[case::missing("absent", utf8())]
    #[case::missing_nested("commit.absent", int64())]
    #[case::field_of_a_large_object("f123", int64())]
    fn extracts_what_the_kernel_extracts(
        #[case] path: &str,
        #[case] dtype: DType,
    ) -> VortexResult<()> {
        let rows = vec![
            // Short and long strings, and integers of every width.
            format!(
                r#"{{"kind":"commit","time_us":1732206349000167,"commit":{{"collection":"post","rev":1,"record":{{"text":"{}"}}}}}}"#,
                long_string()
            ),
            r#"{"kind":"identity","time_us":-70000,"commit":{"collection":"","rev":-300}}"#
                .to_string(),
            r#"{"kind":"account","time_us":7,"commit":{"rev":3000000000}}"#.to_string(),
            // An object without the field, a field that is not an object, and values that
            // are not objects.
            r#"{"other":true}"#.to_string(),
            r#"{"kind":"commit","commit":"not an object"}"#.to_string(),
            r#""a string""#.to_string(),
            "[1,2,3]".to_string(),
            large_object(),
        ];

        let (actual, expected) = extract_both(&rows, path, &dtype)?;

        let actual = actual.ok_or_else(|| vortex_err!("{path} as {dtype} must be covered"))?;
        assert_arrays_eq!(actual, expected, &mut SESSION.create_execution_ctx());
        Ok(())
    }

    /// A value of another type than the one asked for converts as the general kernel converts
    /// it, so a row of another type does not turn the extraction down.
    #[rstest]
    #[case::integer_as_string(r#"{"a":1}"#, utf8())]
    #[case::double_as_string(r#"{"a":1.5}"#, utf8())]
    #[case::boolean_as_string(r#"{"a":true}"#, utf8())]
    #[case::null_as_string(r#"{"a":null}"#, utf8())]
    #[case::object_as_string(r#"{"a":{"b":"x"}}"#, utf8())]
    #[case::array_as_string(r#"{"a":["x"]}"#, utf8())]
    #[case::string_as_integer(r#"{"a":"1"}"#, int64())]
    #[case::null_as_integer(r#"{"a":null}"#, int64())]
    #[case::boolean_as_integer(r#"{"a":true}"#, int64())]
    #[case::fraction_as_integer(r#"{"a":1.5}"#, int64())]
    #[case::whole_fraction_as_integer(r#"{"a":12.00}"#, int64())]
    #[case::negative_fraction_as_integer(r#"{"a":-7.25}"#, int64())]
    #[case::out_of_range_as_integer(r#"{"a":1e300}"#, int64())]
    #[case::object_as_integer(r#"{"a":{"b":1}}"#, int64())]
    #[case::array_as_integer(r#"{"a":[1]}"#, int64())]
    fn converts_as_the_kernel_does(#[case] row: &str, #[case] dtype: DType) -> VortexResult<()> {
        // Rows that are read without a conversion around the one that needs it.
        let plain = if matches!(dtype, DType::Utf8(_)) {
            r#"{"a":"x"}"#
        } else {
            r#"{"a":5}"#
        };
        let rows = vec![plain.to_string(), row.to_string(), plain.to_string()];

        let (actual, expected) = extract_both(&rows, "a", &dtype)?;

        let actual = actual.ok_or_else(|| vortex_err!("{row} as {dtype} must be covered"))?;
        assert_arrays_eq!(actual, expected, &mut SESSION.create_execution_ctx());
        Ok(())
    }

    /// A dictionary may hold a name twice unless it is sorted. The name then has no single id,
    /// so the general kernel extracts it.
    #[test]
    fn leaves_a_name_in_the_dictionary_twice_to_the_general_kernel() {
        // Version 1 with one-byte offsets, then two names, both "a".
        let metadata = [0x01, 2, 0, 1, 2, b'a', b'a'];
        // An object of one field with id 0, whose value is the short string "x".
        let value = [0x02, 1, 0, 0, 2, 0x05, b'x'];

        let extracted = extract(
            &VarBinViewArray::from_iter_bin([metadata]),
            &VarBinViewArray::from_iter_bin([value]),
            &Mask::new_true(1),
            &["a"],
            &utf8(),
        );

        assert!(extracted.is_none());
    }

    /// An element ends where the next one starts, as Arrow reads it. Elements whose offsets
    /// overlap or decrease do not decode there, so the general kernel extracts them, and one long
    /// string is not copied once for each element that points at it.
    #[rstest]
    #[case::overlapping([0, 0, 8])]
    #[case::decreasing([4, 0, 8])]
    fn leaves_elements_whose_offsets_do_not_follow_one_another_to_the_general_kernel(
        #[case] offsets: [u8; 3],
    ) {
        // A list of two elements with one-byte offsets, over the short strings "abc" and "def".
        let mut value = vec![0x03, 2];
        value.extend(offsets);
        value.extend([0x0D, b'a', b'b', b'c', 0x0D, b'd', b'e', b'f']);

        let extracted = extract(
            &VarBinViewArray::from_iter_bin([EMPTY_METADATA]),
            &VarBinViewArray::from_iter_bin([value]),
            &Mask::new_true(1),
            &[],
            &DType::List(Arc::new(utf8()), Nullability::Nullable),
        );

        assert!(extracted.is_none());
    }

    /// Rows that hold no value are null, whatever their bytes are.
    #[test]
    fn rows_without_a_value_are_null() -> VortexResult<()> {
        let json: ArrowArrayRef = Arc::new(StringArray::from(vec![r#"{"a":"x"}"#, r#"{"a":"y"}"#]));
        let storage =
            ParquetVariant::from_arrow_variant(&json_to_variant(&json)?, &SESSION.arrow())?;
        let storage = storage.as_::<ParquetVariant>();
        let mut ctx = SESSION.create_execution_ctx();
        let metadata = storage
            .metadata()
            .clone()
            .execute::<VarBinViewArray>(&mut ctx)?;
        let value = storage
            .value()
            .ok_or_else(|| vortex_err!("unshredded storage has a value"))?
            .clone()
            .execute::<VarBinViewArray>(&mut ctx)?;

        let actual = extract(
            &metadata,
            &value,
            &Mask::from_iter([true, false]),
            &["a"],
            &utf8(),
        )
        .ok_or_else(|| vortex_err!("a string field must be covered"))?;

        assert_arrays_eq!(
            actual,
            VarBinViewArray::from_iter_nullable_str([Some("x"), None]),
            &mut ctx
        );
        Ok(())
    }

    /// Primitive Variant values whose types JSON does not have, as the type id in the six high
    /// bits of the header byte and the little-endian payload.
    fn non_json_values() -> Vec<Vec<u8>> {
        let primitive = |type_id: u8, payload: &[u8]| {
            let mut value = vec![type_id << 2];
            value.extend_from_slice(payload);
            value
        };
        let decimal = |type_id: u8, scale: u8, unscaled: &[u8]| {
            let mut payload = vec![scale];
            payload.extend_from_slice(unscaled);
            primitive(type_id, &payload)
        };
        let mut binary = 3u32.to_le_bytes().to_vec();
        binary.extend_from_slice(b"abc");

        vec![
            // Decimals with a fraction, whole decimals and a decimal without a scale.
            decimal(8, 2, &1234i32.to_le_bytes()),
            decimal(8, 2, &1200i32.to_le_bytes()),
            decimal(9, 3, &(-7000i64).to_le_bytes()),
            decimal(9, 0, &999_999_999_999_999_999i64.to_le_bytes()),
            decimal(10, 4, &123_456_789_000_000i128.to_le_bytes()),
            decimal(10, 0, &(10i128.pow(38) - 1).to_le_bytes()),
            // A date, a timestamp, a time of day.
            primitive(11, &19_000i32.to_le_bytes()),
            primitive(12, &1_732_206_349_000_167i64.to_le_bytes()),
            primitive(17, &3_600_000_000i64.to_le_bytes()),
            // Floats, a whole one and one with a fraction.
            primitive(14, &3.0f32.to_le_bytes()),
            primitive(14, &1.5f32.to_le_bytes()),
            // Binary and a UUID.
            primitive(15, &binary),
            primitive(20, &[7; 16]),
        ]
    }

    /// Values of types that JSON does not have convert as the general kernel converts them.
    #[rstest]
    #[case::as_string(utf8())]
    #[case::as_binary(DType::Binary(Nullability::Nullable))]
    #[case::as_boolean(DType::Bool(Nullability::Nullable))]
    #[case::as_integer(int64())]
    #[case::in_a_struct(struct_of([("a", int64()), ("b", utf8())]))]
    fn converts_non_json_values_as_the_kernel_does(#[case] dtype: DType) -> VortexResult<()> {
        let values = non_json_values();
        let mut builder = VariantArrayBuilder::new(values.len());
        for value in &values {
            let variant = Variant::try_new(EMPTY_METADATA, value)?;
            builder
                .new_object()
                .with_field("a", variant.clone())
                .with_field("b", variant)
                .finish();
        }
        let path = if dtype.is_struct() { "" } else { "a" };

        let (actual, expected) = extract_both_variant(&builder.build(), path, &dtype)?;

        let actual = actual.ok_or_else(|| vortex_err!("{dtype} must be covered"))?;
        assert_arrays_eq!(actual, expected, &mut SESSION.create_execution_ctx());
        Ok(())
    }

    #[test]
    fn numeric_targets_match_parquet_rs() -> VortexResult<()> {
        let mut builder = VariantArrayBuilder::new(64);
        for value in non_json_values() {
            builder.append_variant(Variant::try_new(EMPTY_METADATA, &value)?);
        }
        for value in [
            Variant::Null,
            Variant::BooleanFalse,
            Variant::BooleanTrue,
            Variant::from("123"),
            Variant::Int8(-1),
            Variant::Int16(256),
            Variant::Int32(65536),
            Variant::Int64(i64::MAX),
            Variant::Double(-0.75),
            Variant::Double(127.75),
            Variant::Double(2.0f64.powi(63)),
            Variant::Double(2.0f64.powi(64)),
            Variant::Double(f64::INFINITY),
            Variant::Double(f64::NAN),
            Variant::Decimal16(VariantDecimal16::try_new(i128::from(u64::MAX), 0)?),
        ] {
            builder.append_variant(value);
        }
        let input = builder.build();
        for ptype in [
            PType::I8,
            PType::I16,
            PType::I32,
            PType::I64,
            PType::U8,
            PType::U16,
            PType::U32,
            PType::U64,
            PType::F16,
            PType::F32,
            PType::F64,
        ] {
            let dtype = DType::Primitive(ptype, Nullability::Nullable);
            let (actual, expected) = extract_both_variant(&input, "", &dtype)?;
            let actual = actual.ok_or_else(|| vortex_err!("{dtype} must be covered"))?;
            assert_arrays_eq!(actual, expected, &mut SESSION.create_execution_ctx());
        }
        Ok(())
    }

    /// Metadata of version 1 with `offset_width`-byte offsets, and the names "a" and "b".
    fn metadata_of_width(offset_width: usize) -> Vec<u8> {
        let width = u8::try_from(offset_width - 1).unwrap_or_default();
        let mut metadata = vec![0x01 | (width << 6)];
        for uint in [2u32, 0, 1, 2] {
            metadata.extend_from_slice(&uint.to_le_bytes()[..offset_width]);
        }
        metadata.extend_from_slice(b"ab");
        metadata
    }

    /// The object `{"a": "x", "b": 7}`, with `id_width`-byte field ids and `offset_width`-byte
    /// field offsets.
    fn object_of_widths(id_width: usize, offset_width: usize) -> Vec<u8> {
        let id_bits = u8::try_from(id_width - 1).unwrap_or_default();
        let offset_bits = u8::try_from(offset_width - 1).unwrap_or_default();
        let mut object = vec![OBJECT | ((offset_bits | (id_bits << 2)) << 2), 2];
        for id in [0u32, 1] {
            object.extend_from_slice(&id.to_le_bytes()[..id_width]);
        }
        for offset in [0u32, 2, 4] {
            object.extend_from_slice(&offset.to_le_bytes()[..offset_width]);
        }
        // The short string "x" and the 8-bit integer 7.
        object.extend_from_slice(&[0x05, b'x', INT8 << 2, 7]);
        object
    }

    /// Field ids, field offsets and dictionary offsets of every width read as one-byte ones do.
    #[rstest]
    #[case::three_byte_ids(3, 1, 1)]
    #[case::four_byte_ids(4, 1, 1)]
    #[case::three_byte_offsets(1, 3, 1)]
    #[case::four_byte_offsets(1, 4, 1)]
    #[case::three_byte_dictionary(1, 1, 3)]
    #[case::four_byte_dictionary(1, 1, 4)]
    #[case::all_three_bytes(3, 3, 3)]
    #[case::all_four_bytes(4, 4, 4)]
    fn reads_fields_of_every_width(
        #[case] id_width: usize,
        #[case] offset_width: usize,
        #[case] dictionary_width: usize,
    ) -> VortexResult<()> {
        let metadata = metadata_of_width(dictionary_width);
        let value = object_of_widths(id_width, offset_width);
        // The bytes are valid encoding.
        Variant::try_new(&metadata, &value)?;
        let metadata = VarBinViewArray::from_iter_bin([&metadata]);
        let value = VarBinViewArray::from_iter_bin([&value]);
        let mut ctx = SESSION.create_execution_ctx();

        let a = extract(&metadata, &value, &Mask::new_true(1), &["a"], &utf8())
            .ok_or_else(|| vortex_err!("a must be extracted in place"))?;
        let b = extract(&metadata, &value, &Mask::new_true(1), &["b"], &int64())
            .ok_or_else(|| vortex_err!("b must be extracted in place"))?;

        assert_arrays_eq!(
            a,
            VarBinViewArray::from_iter_nullable_str([Some("x")]),
            &mut ctx
        );
        assert_arrays_eq!(b, PrimitiveArray::from_option_iter([Some(7i64)]), &mut ctx);
        Ok(())
    }

    /// An object whose fields are not sorted by name reads as it reads in Arrow, which searches the
    /// fields by name in halves. The fields of `{"c": 1, "a": 2, "b": 3}` are in that order, so
    /// the search does not find "c".
    #[rstest]
    #[case::first("a")]
    #[case::middle("b")]
    #[case::out_of_order("c")]
    fn reads_fields_not_sorted_by_name_as_arrow_does(#[case] path: &str) -> VortexResult<()> {
        let metadata: &[u8] = &[0x01, 3, 0, 1, 2, 3, b'a', b'b', b'c'];
        // The header, the field ids of "c", "a" and "b", the field offsets, and three integers.
        let value = [
            &[OBJECT, 3][..],
            &[2, 0, 1],
            &[0, 2, 4, 6],
            &[INT8 << 2, 1, INT8 << 2, 2, INT8 << 2, 3],
        ]
        .concat();
        let storage = arrow_array::StructArray::try_new(
            vec![
                Arc::new(Field::new("metadata", DataType::BinaryView, false)),
                Arc::new(Field::new("value", DataType::BinaryView, true)),
            ]
            .into(),
            vec![
                Arc::new(BinaryViewArray::from_iter_values([metadata])),
                Arc::new(BinaryViewArray::from_iter_values([value.as_slice()])),
            ],
            None,
        )?;

        let (actual, expected) =
            extract_both_variant(&ArrowVariantArray::try_new(&storage)?, path, &int64())?;

        let actual = actual.ok_or_else(|| vortex_err!("{path} must be extracted in place"))?;
        assert_arrays_eq!(actual, expected, &mut SESSION.create_execution_ctx());
        Ok(())
    }

    /// The metadata `["a"]` with one-byte offsets.
    const METADATA_A: &[u8] = &[0x01, 1, 0, 1, b'a'];

    /// Bytes that are cut short or do not decode are not extracted, and do not panic.
    #[rstest]
    #[case::empty_metadata(&[], &[0x02, 1, 0, 0, 2, 0x05, b'x'], utf8())]
    #[case::metadata_without_names(&[0x01, 1, 0], &[0x02, 1, 0, 0, 2, 0x05, b'x'], utf8())]
    #[case::empty_value(METADATA_A, &[], utf8())]
    #[case::object_without_a_length(METADATA_A, &[0x02], utf8())]
    #[case::object_without_its_fields(METADATA_A, &[0x02, 2, 0, 0, 2], utf8())]
    #[case::offset_past_the_end(METADATA_A, &[0x02, 1, 0, 9, 10, 0x05, b'x'], utf8())]
    #[case::short_string_past_the_end(METADATA_A, &[0x02, 1, 0, 0, 2, 0x0D, b'x'], utf8())]
    #[case::short_string_not_utf8(METADATA_A, &[0x02, 1, 0, 0, 2, 0x05, 0xFF], utf8())]
    #[case::long_string_past_the_end(
        METADATA_A,
        &[0x02, 1, 0, 0, 6, LONG_STRING << 2, 9, 0, 0, 0, b'x'],
        utf8()
    )]
    #[case::binary_length_is_truncated(
        METADATA_A,
        &[0x02, 1, 0, 0, 3, BINARY << 2, 1, 0],
        DType::Binary(Nullability::Nullable)
    )]
    #[case::binary_payload_is_truncated(
        METADATA_A,
        &[0x02, 1, 0, 0, 6, BINARY << 2, 2, 0, 0, 0, 0xff],
        DType::Binary(Nullability::Nullable)
    )]
    #[case::boolean_cast_from_invalid_utf8(
        METADATA_A,
        &[0x02, 1, 0, 0, 2, 0x05, 0xff],
        DType::Bool(Nullability::Nullable)
    )]
    #[case::integer_past_the_end(METADATA_A, &[0x02, 1, 0, 0, 2, INT64 << 2, 1], int64())]
    #[case::double_past_the_end(METADATA_A, &[0x02, 1, 0, 0, 2, 7 << 2, 1], int64())]
    #[case::unknown_primitive_type(METADATA_A, &[0x02, 1, 0, 0, 1, 63 << 2], int64())]
    #[case::list_past_the_end(METADATA_A, &[0x02, 1, 0, 0, 3, 0x03, 2, 0], list_of(int64()))]
    #[case::struct_field_past_the_end(
        METADATA_A,
        &[0x02, 1, 0, 0, 3, 0x02, 1, 0],
        struct_of([("a", int64())])
    )]
    fn does_not_extract_bytes_that_do_not_decode(
        #[case] metadata: &[u8],
        #[case] value: &[u8],
        #[case] dtype: DType,
    ) {
        let extracted = extract(
            &VarBinViewArray::from_iter_bin([metadata]),
            &VarBinViewArray::from_iter_bin([value]),
            &Mask::new_true(1),
            &["a"],
            &dtype,
        );

        assert!(extracted.is_none());
    }

    /// Bytes cut short at every length, and with any bit of their start flipped, do not panic.
    #[test]
    fn does_not_panic_on_damaged_bytes() -> VortexResult<()> {
        let rows = vec![
            format!(
                r#"{{"kind":"commit","commit":{{"collection":"post","rev":-300,"text":"{}"}},"tags":["a",1]}}"#,
                long_string()
            ),
            large_object(),
        ];
        let json: ArrowArrayRef = Arc::new(StringArray::from_iter_values(&rows));
        let storage =
            ParquetVariant::from_arrow_variant(&json_to_variant(&json)?, &SESSION.arrow())?;
        let storage = storage.as_::<ParquetVariant>();
        let mut ctx = SESSION.create_execution_ctx();
        let metadata = storage
            .metadata()
            .clone()
            .execute::<VarBinViewArray>(&mut ctx)?;
        let value = storage
            .value()
            .ok_or_else(|| vortex_err!("unshredded storage has a value"))?
            .clone()
            .execute::<VarBinViewArray>(&mut ctx)?;
        let extractions = [
            (vec!["kind"], utf8()),
            (vec!["commit", "rev"], int64()),
            (vec!["f123"], int64()),
            (vec!["tags"], list_of(utf8())),
            (
                vec!["commit"],
                struct_of([("text", utf8()), ("rev", int64())]),
            ),
        ];

        let extract_damaged = |metadata: &[u8], value: &[u8]| {
            for (path, dtype) in &extractions {
                drop(extract(
                    &VarBinViewArray::from_iter_bin([metadata]),
                    &VarBinViewArray::from_iter_bin([value]),
                    &Mask::new_true(1),
                    path,
                    dtype,
                ));
            }
        };
        let (metadata, value) = (metadata.resolved_views(), value.resolved_views());
        for idx in 0..rows.len() {
            let (metadata, value) = (metadata.bytes(idx), value.bytes(idx));
            for len in 0..value.len() {
                extract_damaged(metadata, &value[..len]);
            }
            for len in 0..metadata.len() {
                extract_damaged(&metadata[..len], value);
            }
            for bit in 0..value.len().min(64) * 8 {
                let mut damaged = value.to_vec();
                damaged[bit / 8] ^= 1 << (bit % 8);
                extract_damaged(metadata, &damaged);
            }
        }
        Ok(())
    }

    /// A generator of pseudo-random numbers with a fixed seed, so that each run sees the same
    /// rows.
    struct Rng(u64);

    impl Rng {
        fn next(&mut self) -> u64 {
            self.0 ^= self.0 << 13;
            self.0 ^= self.0 >> 7;
            self.0 ^= self.0 << 17;
            self.0
        }

        fn below(&mut self, bound: u64) -> usize {
            usize::try_from(self.next() % bound).unwrap_or_default()
        }

        /// A random integer of any width, from 8 to 64 bits.
        fn integer(&mut self) -> i64 {
            i64::from_le_bytes(self.next().to_le_bytes()) >> self.below(64)
        }

        /// A JSON value of any type, with objects and arrays nested at most `depth` deep.
        fn json(&mut self, depth: usize) -> String {
            const NAMES: [&str; 5] = ["a", "b", "c", "kind", "n"];
            const STRINGS: [&str; 5] = ["", "x", "post", "naïve 日本", "true"];
            let kinds = if depth == 0 { 7 } else { 9 };

            match self.below(kinds) {
                0 => "null".to_string(),
                1 => (self.below(2) == 0).to_string(),
                2 => i8::from_le_bytes([self.next().to_le_bytes()[0]]).to_string(),
                3 => self.integer().to_string(),
                4 => format!("{}.{}", self.integer() >> 48, self.below(1000)),
                5 => format!(r#""{}""#, STRINGS[self.below(5)]),
                6 => format!(r#""{}""#, "y".repeat(self.below(200))),
                7 => {
                    let fields = (0..self.below(5))
                        .map(|_| format!(r#""{}":{}"#, NAMES[self.below(5)], self.json(depth - 1)))
                        .collect::<Vec<_>>();
                    format!("{{{}}}", fields.join(","))
                }
                _ => {
                    let elements = (0..self.below(4))
                        .map(|_| self.json(depth - 1))
                        .collect::<Vec<_>>();
                    format!("[{}]", elements.join(","))
                }
            }
        }
    }

    /// Rows of random shapes extract in place as the general kernel extracts them.
    #[rstest]
    #[case::string("a", utf8())]
    #[case::integer("a", int64())]
    #[case::nested_string("a.b", utf8())]
    #[case::nested_integer("b.c.n", int64())]
    #[case::list("c", list_of(int64()))]
    #[case::struct_at_the_root(
        "",
        struct_of([("a", utf8()), ("b", int64()), ("c", list_of(utf8())), ("kind", struct_of([("n", int64())]))])
    )]
    fn extracts_random_rows_as_the_kernel_does(
        #[case] path: &str,
        #[case] dtype: DType,
    ) -> VortexResult<()> {
        let mut rng = Rng(0x5EED_CAFE_F00D_D00D);
        for _ in 0..40 {
            // Most rows are objects, so that most paths reach a value.
            let rows = (0..16)
                .map(|_| {
                    let row = rng.json(3);
                    if row.starts_with('{') || rng.below(4) == 0 {
                        row
                    } else {
                        format!(r#"{{"a":{row},"b":{{"c":{}}}}}"#, rng.json(2))
                    }
                })
                .collect::<Vec<_>>();

            let (actual, expected) = extract_both(&rows, path, &dtype)?;

            let actual = actual.ok_or_else(|| vortex_err!("{path} as {dtype} must be covered"))?;
            assert_arrays_eq!(actual, expected, &mut SESSION.create_execution_ctx());
        }
        Ok(())
    }
}
