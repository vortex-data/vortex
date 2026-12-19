// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! Encodings that enable zero-copy sharing of data with Arrow.

use std::any::TypeId;
use std::sync::Arc;

use vortex_buffer::BitBuffer;
use vortex_buffer::Buffer;
use vortex_buffer::ByteBuffer;
use vortex_error::VortexExpect;
use vortex_error::VortexResult;
use vortex_error::vortex_bail;
use vortex_error::vortex_ensure;
use vortex_error::vortex_panic;

use crate::ArrayRef;
use crate::ArraySlots;
use crate::Columnar;
use crate::Executable;
use crate::ExecutionCtx;
use crate::IntoArray;
use crate::array::ArrayView;
use crate::array::VTable;
use crate::array::child_to_validity;
use crate::arrays::Bool;
use crate::arrays::BoolArray;
use crate::arrays::Decimal;
use crate::arrays::DecimalArray;
use crate::arrays::Extension;
use crate::arrays::ExtensionArray;
use crate::arrays::FixedSizeBinary;
use crate::arrays::FixedSizeBinaryArray;
use crate::arrays::FixedSizeList;
use crate::arrays::FixedSizeListArray;
use crate::arrays::ListView;
use crate::arrays::ListViewArray;
use crate::arrays::Map;
use crate::arrays::MapArray;
use crate::arrays::Null;
use crate::arrays::NullArray;
use crate::arrays::Primitive;
use crate::arrays::PrimitiveArray;
use crate::arrays::Struct;
use crate::arrays::StructArray;
use crate::arrays::Union;
use crate::arrays::UnionArray;
use crate::arrays::VarBinView;
use crate::arrays::VarBinViewArray;
use crate::arrays::Variant;
use crate::arrays::VariantArray;
use crate::arrays::bool::BoolArraySlotsExt;
use crate::arrays::bool::BoolDataParts;
use crate::arrays::decimal::DecimalDataParts;
use crate::arrays::extension::ExtensionArrayExt;
use crate::arrays::fixed_size_binary::FixedSizeBinaryDataParts;
use crate::arrays::fixed_size_list::FixedSizeListArrayExt;
use crate::arrays::fixed_width;
use crate::arrays::listview::ListViewDataParts;
use crate::arrays::listview::ListViewRebuildMode;
use crate::arrays::map::MapArrayExt;
use crate::arrays::map::MapArraySlotsExt;
use crate::arrays::primitive::PrimitiveDataParts;
use crate::arrays::struct_::StructDataParts;
use crate::arrays::union::UnionDataParts;
use crate::arrays::varbinview::VarBinViewDataParts;
use crate::arrays::variant::VariantArraySlotsExt;
use crate::builders::VariantBuilder;
use crate::dtype::DType;
use crate::dtype::NativePType;
use crate::dtype::Nullability;
use crate::dtype::PType;
use crate::match_each_decimal_value_type;
use crate::match_each_native_ptype;
use crate::matcher::Matcher;
use crate::patches::Patches;
use crate::validity::Validity;

/// An enum capturing the default uncompressed encodings for each [Vortex type](DType).
///
/// Any array can be decoded into canonical form via the `to_canonical`
/// trait method. This is the simplest encoding for a type, and will not be compressed but may
/// contain compressed child arrays.
///
/// Canonical form is useful for doing type-specific compute where you need to know that all
/// elements are laid out decompressed and contiguous in memory.
///
/// Each `Canonical` variant has a corresponding [`DType`] variant, with the notable exception of
/// [`Canonical::VarBinView`], which is the canonical encoding for both [`DType::Utf8`] and
/// [`DType::Binary`].
///
/// # Laziness
///
/// Canonical form is not recursive, so while a `StructArray` is the canonical format for any
/// `Struct` type, individual column child arrays may still be compressed. This allows
/// compute over Vortex arrays to push decoding as late as possible, and ideally many child arrays
/// never need to be decoded into canonical form at all depending on the compute.
///
/// # Arrow interoperability
///
/// Most Vortex canonical encodings have an equivalent Arrow encoding that can be built zero-copy,
/// and the corresponding Arrow array types can also be built directly. Map array Arrow transport is
/// not implemented yet, and [`UnionArray`]'s independent top-level validity cannot be represented
/// directly by an Arrow union.
///
/// The full list of canonical types and their equivalent Arrow array types are:
///
/// * `NullArray`: `arrow_array::NullArray`
/// * `BoolArray`: `arrow_array::BooleanArray`
/// * `PrimitiveArray`: `arrow_array::PrimitiveArray`
/// * `DecimalArray`: `arrow_array::Decimal128Array` and `arrow_array::Decimal256Array`
/// * `VarBinViewArray`: `arrow_array::GenericByteViewArray`
/// * `FixedSizeBinaryArray`: `arrow_array::FixedSizeBinaryArray`
/// * `ListViewArray`: `arrow_array::ListViewArray`
/// * `MapArray`: Vortex `ListView<Struct<key, value>>` storage
/// * `FixedSizeListArray`: `arrow_array::FixedSizeListArray`
/// * `StructArray`: `arrow_array::StructArray`
///
/// Vortex uses a logical type system, unlike Arrow which uses physical encodings for its types.
/// As an example, there are at least six valid physical encodings for a `Utf8` array. This can
/// create ambiguity.
/// Thus, if you receive an Arrow array, compress it using Vortex, and then
/// decompress it later to pass to a compute kernel, there are multiple suitable Arrow array
/// variants to hold the data.
///
/// To disambiguate, we choose a canonical physical encoding for every Vortex [`DType`], which
/// will correspond to an arrow-rs `arrow_schema::DataType`.
///
/// # Views support
///
/// Binary and String views, also known as "German strings" are a better encoding format for
/// nearly all use-cases. Variable-length binary views are part of the Apache Arrow spec, and are
/// fully supported by the Datafusion query engine. We use them as our canonical string encoding
/// for all `Utf8` and `Binary` typed arrays in Vortex. They provide considerably faster filter
/// execution than the core `StringArray` and `BinaryArray` types, at the expense of potentially
/// needing garbage collection (`arrow_array::GenericByteViewArray::gc`) to clear unreferenced items
/// from memory.
///
/// # For Developers
///
/// If you add another variant to this enum, make sure to update `canonical_kinds!`,
/// and the fuzzer in `fuzz/fuzz_targets/array_ops.rs`.
#[derive(Debug, Clone)]
pub enum Canonical {
    Null(NullArray),
    Bool(BoolArray),
    Primitive(PrimitiveArray),
    Decimal(DecimalArray),
    VarBinView(VarBinViewArray),
    FixedSizeBinary(FixedSizeBinaryArray),
    List(ListViewArray),
    Map(MapArray),
    FixedSizeList(FixedSizeListArray),
    Struct(StructArray),
    Union(UnionArray),
    /// Canonical storage for extension dtypes, wrapping the canonical form of the storage dtype.
    Extension(ExtensionArray),
    /// Canonical storage for dynamic variant values, optionally with typed shredded paths.
    Variant(VariantArray),
}

/// Match on every canonical variant and evaluate a code block on all variants
macro_rules! match_each_canonical {
    ($self:expr, | $ident:ident | $eval:expr) => {{
        match $self {
            Canonical::Null($ident) => $eval,
            Canonical::Bool($ident) => $eval,
            Canonical::Primitive($ident) => $eval,
            Canonical::Decimal($ident) => $eval,
            Canonical::VarBinView($ident) => $eval,
            Canonical::FixedSizeBinary($ident) => $eval,
            Canonical::List($ident) => $eval,
            Canonical::Map($ident) => $eval,
            Canonical::FixedSizeList($ident) => $eval,
            Canonical::Struct($ident) => $eval,
            Canonical::Union($ident) => $eval,
            Canonical::Variant($ident) => $eval,
            Canonical::Extension($ident) => $eval,
        }
    }};
}

impl Canonical {
    /// Create an empty canonical array of the given dtype.
    ///
    /// # Panics
    ///
    /// Panics if the dtype has no canonical form yet. Use [`Canonical::try_empty`] to get an
    /// error instead.
    pub fn empty(dtype: &DType) -> Canonical {
        Self::try_empty(dtype).vortex_expect("dtype has an empty canonical form")
    }

    /// Create an empty canonical array of the given dtype.
    ///
    /// Returns an error if the dtype, or a dtype nested in it, has no canonical form yet.
    pub fn try_empty(dtype: &DType) -> VortexResult<Canonical> {
        Ok(match dtype {
            DType::Null => Canonical::Null(NullArray::new(0)),
            DType::Bool(n) => Canonical::Bool(unsafe {
                BoolArray::new_unchecked(BitBuffer::empty(), Validity::from(n))
            }),
            DType::Primitive(ptype, n) => {
                match_each_native_ptype!(ptype, |P| {
                    Canonical::Primitive(unsafe {
                        PrimitiveArray::new_unchecked(Buffer::<P>::empty(), Validity::from(n))
                    })
                })
            }
            DType::Decimal(decimal_type, n) => {
                match_each_decimal_value_type!(decimal_type.canonical_values_type(), |D| {
                    Canonical::Decimal(unsafe {
                        DecimalArray::new_unchecked::<D>(
                            Buffer::empty(),
                            *decimal_type,
                            Validity::from(n),
                        )
                    })
                })
            }
            DType::Utf8(n) => Canonical::VarBinView(unsafe {
                VarBinViewArray::new_unchecked(
                    Buffer::empty(),
                    Arc::new([]),
                    dtype.clone(),
                    Validity::from(n),
                )
            }),
            DType::Binary(n) => Canonical::VarBinView(unsafe {
                VarBinViewArray::new_unchecked(
                    Buffer::empty(),
                    Arc::new([]),
                    dtype.clone(),
                    Validity::from(n),
                )
            }),
            DType::FixedSizeBinary(byte_width, n) => {
                Canonical::FixedSizeBinary(FixedSizeBinaryArray::try_new(
                    ByteBuffer::empty(),
                    *byte_width,
                    Validity::from(n),
                    0,
                )?)
            }
            DType::List(dtype, n) => Canonical::List(unsafe {
                ListViewArray::new_unchecked(
                    Canonical::try_empty(dtype)?.into_array(),
                    Canonical::empty(&DType::Primitive(PType::U8, Nullability::NonNullable))
                        .into_array(),
                    Canonical::empty(&DType::Primitive(PType::U8, Nullability::NonNullable))
                        .into_array(),
                    Validity::from(n),
                )
                // An empty list view is trivially copyable to a list.
                .with_zero_copy_to_list(true)
            }),
            DType::Map(map_dtype, nullability) => Canonical::Map(MapArray::new(
                map_dtype.clone(),
                Canonical::try_empty(&DType::List(
                    Arc::new(map_dtype.entries_dtype()),
                    *nullability,
                ))?
                .into_listview(),
            )),
            DType::FixedSizeList(elem_dtype, list_size, null) => Canonical::FixedSizeList(unsafe {
                FixedSizeListArray::new_unchecked(
                    Canonical::try_empty(elem_dtype)?.into_array(),
                    *list_size,
                    Validity::from(null),
                    0,
                )
            }),
            DType::Struct(struct_dtype, n) => {
                let fields = struct_dtype
                    .fields()
                    .map(|f| Ok(Canonical::try_empty(&f)?.into_array()))
                    .collect::<VortexResult<Vec<_>>>()?;

                Canonical::Struct(unsafe {
                    StructArray::new_unchecked(fields, struct_dtype.clone(), 0, Validity::from(n))
                })
            }
            DType::Union(variants, nullability) => {
                Canonical::Union(UnionArray::try_empty(variants.clone(), *nullability)?)
            }
            DType::Variant(n) => Canonical::Variant(
                VariantBuilder::new(*n)
                    .finish_into_variant()
                    .vortex_expect("an empty VariantBuilder finishes into an empty Variant"),
            ),
            DType::Extension(ext_dtype) => Canonical::Extension(ExtensionArray::new(
                ext_dtype.clone(),
                Canonical::try_empty(ext_dtype.storage_dtype())?.into_array(),
            )),
        })
    }

    pub fn len(&self) -> usize {
        match_each_canonical!(self, |arr| arr.len())
    }

    pub fn dtype(&self) -> &DType {
        match_each_canonical!(self, |arr| arr.dtype())
    }

    pub fn is_empty(&self) -> bool {
        match_each_canonical!(self, |arr| arr.is_empty())
    }

    /// Replaces the values and validity at the patch indices in a primitive, decimal, or
    /// fixed-size binary array.
    ///
    /// # Errors
    ///
    /// Returns an error for other encodings, incompatible patch values, or out-of-bounds indices.
    pub fn patch_fixed_width(
        self,
        patches: &Patches,
        ctx: &mut ExecutionCtx,
    ) -> VortexResult<Self> {
        match self {
            Self::Primitive(array) => fixed_width::patch(array, patches, ctx).map(Self::Primitive),
            Self::Decimal(array) => fixed_width::patch(array, patches, ctx).map(Self::Decimal),
            Self::FixedSizeBinary(array) => {
                fixed_width::patch(array, patches, ctx).map(Self::FixedSizeBinary)
            }
            array => vortex_bail!("Fixed-width patching is unsupported for {}", array.dtype()),
        }
    }
}

impl Canonical {
    /// Performs a (potentially expensive) compaction operation on the array before it is complete.
    ///
    /// This is mostly relevant for the variable-length types such as Utf8, Binary or List where
    /// they can accumulate wasted space after slicing and taking operations.
    ///
    /// This operation can be very expensive and can result in things like allocations, full-scans
    /// and copy operations.
    pub fn compact(&self, ctx: &mut ExecutionCtx) -> VortexResult<Canonical> {
        match self {
            Canonical::Bool(array) => Ok(Canonical::Bool(array.trim_bits()?)),
            Canonical::VarBinView(array) => Ok(Canonical::VarBinView(array.compact_buffers(ctx)?)),
            Canonical::List(array) => Ok(Canonical::List(
                array.rebuild(ListViewRebuildMode::TrimElements, ctx)?,
            )),
            Canonical::Map(array) => Ok(Canonical::Map(MapArray::new(
                array.map_dtype().clone(),
                array
                    .entries()
                    .as_::<ListView>()
                    .into_owned()
                    .rebuild(ListViewRebuildMode::TrimElements, ctx)?,
            ))),
            _ => Ok(self.clone()),
        }
    }
}

// Unwrap canonical type back down to specialized type.
impl Canonical {
    pub fn as_null(&self) -> &NullArray {
        if let Canonical::Null(a) = self {
            a
        } else {
            vortex_panic!("Cannot get NullArray from {:?}", &self)
        }
    }

    pub fn into_null(self) -> NullArray {
        if let Canonical::Null(a) = self {
            a
        } else {
            vortex_panic!("Cannot unwrap NullArray from {:?}", &self)
        }
    }

    pub fn as_bool(&self) -> &BoolArray {
        if let Canonical::Bool(a) = self {
            a
        } else {
            vortex_panic!("Cannot get BoolArray from {:?}", &self)
        }
    }

    pub fn into_bool(self) -> BoolArray {
        if let Canonical::Bool(a) = self {
            a
        } else {
            vortex_panic!("Cannot unwrap BoolArray from {:?}", &self)
        }
    }

    pub fn as_primitive(&self) -> &PrimitiveArray {
        if let Canonical::Primitive(a) = self {
            a
        } else {
            vortex_panic!("Cannot get PrimitiveArray from {:?}", &self)
        }
    }

    pub fn into_primitive(self) -> PrimitiveArray {
        if let Canonical::Primitive(a) = self {
            a
        } else {
            vortex_panic!("Cannot unwrap PrimitiveArray from {:?}", &self)
        }
    }

    pub fn as_decimal(&self) -> &DecimalArray {
        if let Canonical::Decimal(a) = self {
            a
        } else {
            vortex_panic!("Cannot get DecimalArray from {:?}", &self)
        }
    }

    pub fn into_decimal(self) -> DecimalArray {
        if let Canonical::Decimal(a) = self {
            a
        } else {
            vortex_panic!("Cannot unwrap DecimalArray from {:?}", &self)
        }
    }

    pub fn as_fixed_size_binary(&self) -> &FixedSizeBinaryArray {
        if let Canonical::FixedSizeBinary(a) = self {
            a
        } else {
            vortex_panic!("Cannot get FixedSizeBinaryArray from {:?}", &self)
        }
    }

    pub fn into_fixed_size_binary(self) -> FixedSizeBinaryArray {
        if let Canonical::FixedSizeBinary(a) = self {
            a
        } else {
            vortex_panic!("Cannot unwrap FixedSizeBinaryArray from {:?}", &self)
        }
    }

    pub fn as_varbinview(&self) -> &VarBinViewArray {
        if let Canonical::VarBinView(a) = self {
            a
        } else {
            vortex_panic!("Cannot get VarBinViewArray from {:?}", &self)
        }
    }

    pub fn into_varbinview(self) -> VarBinViewArray {
        if let Canonical::VarBinView(a) = self {
            a
        } else {
            vortex_panic!("Cannot unwrap VarBinViewArray from {:?}", &self)
        }
    }

    pub fn as_listview(&self) -> &ListViewArray {
        if let Canonical::List(a) = self {
            a
        } else {
            vortex_panic!("Cannot get ListArray from {:?}", &self)
        }
    }

    pub fn into_listview(self) -> ListViewArray {
        if let Canonical::List(a) = self {
            a
        } else {
            vortex_panic!("Cannot unwrap ListArray from {:?}", &self)
        }
    }

    pub fn as_map(&self) -> &MapArray {
        if let Canonical::Map(a) = self {
            a
        } else {
            vortex_panic!("Cannot get MapArray from {:?}", &self)
        }
    }

    pub fn into_map(self) -> MapArray {
        if let Canonical::Map(a) = self {
            a
        } else {
            vortex_panic!("Cannot unwrap MapArray from {:?}", &self)
        }
    }

    pub fn as_fixed_size_list(&self) -> &FixedSizeListArray {
        if let Canonical::FixedSizeList(a) = self {
            a
        } else {
            vortex_panic!("Cannot get FixedSizeListArray from {:?}", &self)
        }
    }

    pub fn into_fixed_size_list(self) -> FixedSizeListArray {
        if let Canonical::FixedSizeList(a) = self {
            a
        } else {
            vortex_panic!("Cannot unwrap FixedSizeListArray from {:?}", &self)
        }
    }

    pub fn as_struct(&self) -> &StructArray {
        if let Canonical::Struct(a) = self {
            a
        } else {
            vortex_panic!("Cannot get StructArray from {:?}", &self)
        }
    }

    pub fn into_struct(self) -> StructArray {
        if let Canonical::Struct(a) = self {
            a
        } else {
            vortex_panic!("Cannot unwrap StructArray from {:?}", &self)
        }
    }

    /// Return this canonical array as a sparse [`UnionArray`].
    pub fn as_union(&self) -> &UnionArray {
        if let Canonical::Union(a) = self {
            a
        } else {
            vortex_panic!("Cannot get UnionArray from {:?}", &self)
        }
    }

    /// Unwrap this canonical array as a sparse [`UnionArray`].
    pub fn into_union(self) -> UnionArray {
        if let Canonical::Union(a) = self {
            a
        } else {
            vortex_panic!("Cannot unwrap UnionArray from {:?}", &self)
        }
    }

    pub fn as_extension(&self) -> &ExtensionArray {
        if let Canonical::Extension(a) = self {
            a
        } else {
            vortex_panic!("Cannot get ExtensionArray from {:?}", &self)
        }
    }

    pub fn into_extension(self) -> ExtensionArray {
        if let Canonical::Extension(a) = self {
            a
        } else {
            vortex_panic!("Cannot unwrap ExtensionArray from {:?}", &self)
        }
    }
}

impl IntoArray for Canonical {
    fn into_array(self) -> ArrayRef {
        match_each_canonical!(self, |arr| arr.into_array())
    }
}

impl From<Canonical> for ArrayRef {
    fn from(value: Canonical) -> Self {
        match_each_canonical!(value, |arr| arr.into_array())
    }
}

/// Execute into [`Canonical`] by running `execute_until` with the [`AnyCanonical`] matcher.
///
/// Unlike executing into [`crate::Columnar`], this will fully expand constant arrays into their
/// canonical form. Callers should prefer to execute into `Columnar` if they are able to optimize
/// their use for constant arrays.
impl Executable for Canonical {
    fn execute(array: ArrayRef, ctx: &mut ExecutionCtx) -> VortexResult<Self> {
        let result = array.execute_until::<AnyCanonical>(ctx)?;
        Ok(result
            .as_opt::<AnyCanonical>()
            .map(Canonical::from)
            .vortex_expect("execute_until::<AnyCanonical> must return a canonical array"))
    }
}

/// Recursively execute the array until it reaches canonical form along with its validity.
///
/// Callers should prefer to execute into `Columnar` instead of this specific target.
/// This target is useful when preparing arrays for writing.
pub struct CanonicalValidity(pub Canonical);

impl Executable for CanonicalValidity {
    fn execute(array: ArrayRef, ctx: &mut ExecutionCtx) -> VortexResult<Self> {
        match array.execute::<Canonical>(ctx)? {
            n @ Canonical::Null(_) => Ok(CanonicalValidity(n)),
            Canonical::Bool(b) => {
                let validity = child_to_validity(b.validity_child(), b.dtype().nullability());
                let len = b.len();
                let BoolDataParts { bits, meta } = b.into_data().into_parts(len);
                Ok(CanonicalValidity(Canonical::Bool(
                    BoolArray::try_new_from_handle(
                        bits,
                        meta.offset(),
                        meta.len(),
                        validity.execute(ctx)?,
                    )?,
                )))
            }
            Canonical::Primitive(p) => {
                let PrimitiveDataParts {
                    ptype,
                    buffer,
                    validity,
                } = p.into_data_parts();
                Ok(CanonicalValidity(Canonical::Primitive(unsafe {
                    PrimitiveArray::new_unchecked_from_handle(buffer, ptype, validity.execute(ctx)?)
                })))
            }
            Canonical::Decimal(d) => {
                let DecimalDataParts {
                    decimal_dtype,
                    values,
                    values_type,
                    validity,
                } = d.into_data_parts();
                Ok(CanonicalValidity(Canonical::Decimal(unsafe {
                    DecimalArray::new_unchecked_handle(
                        values,
                        values_type,
                        decimal_dtype,
                        validity.execute(ctx)?,
                    )
                })))
            }
            Canonical::FixedSizeBinary(fsb) => {
                let len = fsb.len();
                let FixedSizeBinaryDataParts {
                    byte_width,
                    values,
                    validity,
                } = fsb.into_data_parts();
                Ok(CanonicalValidity(Canonical::FixedSizeBinary(
                    FixedSizeBinaryArray::try_new_handle(
                        values,
                        byte_width,
                        validity.execute(ctx)?,
                        len,
                    )?,
                )))
            }
            Canonical::VarBinView(vbv) => {
                let VarBinViewDataParts {
                    dtype,
                    buffers,
                    views,
                    validity,
                } = vbv.into_data_parts();
                Ok(CanonicalValidity(Canonical::VarBinView(unsafe {
                    VarBinViewArray::new_handle_unchecked(
                        views,
                        buffers,
                        dtype,
                        validity.execute(ctx)?,
                    )
                })))
            }
            Canonical::List(l) => {
                let zctl = l.is_zero_copy_to_list();
                let ListViewDataParts {
                    elements,
                    offsets,
                    sizes,
                    validity,
                    ..
                } = l.into_data_parts();
                Ok(CanonicalValidity(Canonical::List(unsafe {
                    ListViewArray::new_unchecked(elements, offsets, sizes, validity.execute(ctx)?)
                        .with_zero_copy_to_list(zctl)
                })))
            }
            Canonical::Map(map) => {
                let map_dtype = map.map_dtype().clone();
                let entries = map.entries().clone();
                Ok(CanonicalValidity(Canonical::Map(MapArray::new(
                    map_dtype,
                    entries.execute::<CanonicalValidity>(ctx)?.0.into_listview(),
                ))))
            }
            Canonical::FixedSizeList(fsl) => {
                let list_size = fsl.list_size();
                let len = fsl.len();
                let parts = fsl.into_data_parts();
                let elements = parts.elements;
                let validity = parts.validity;
                Ok(CanonicalValidity(Canonical::FixedSizeList(
                    FixedSizeListArray::new(elements, list_size, validity.execute(ctx)?, len),
                )))
            }
            Canonical::Struct(st) => {
                let len = st.len();
                let StructDataParts {
                    struct_fields,
                    fields,
                    validity,
                } = st.into_data_parts();
                Ok(CanonicalValidity(Canonical::Struct(unsafe {
                    StructArray::new_unchecked(fields, struct_fields, len, validity.execute(ctx)?)
                })))
            }
            Canonical::Union(union) => {
                let UnionDataParts {
                    variants,
                    type_ids,
                    children,
                } = union.into_data_parts();
                let type_ids = type_ids.execute::<CanonicalValidity>(ctx)?.0.into_array();

                Ok(CanonicalValidity(Canonical::Union(unsafe {
                    UnionArray::new_unchecked(type_ids, variants, children.iter().cloned())
                })))
            }
            Canonical::Extension(ext) => Ok(CanonicalValidity(Canonical::Extension(
                ExtensionArray::new(
                    ext.ext_dtype().clone(),
                    ext.storage_array()
                        .clone()
                        .execute::<CanonicalValidity>(ctx)?
                        .0
                        .into_array(),
                ),
            ))),
            Canonical::Variant(variant) => {
                let core_storage = recursively_canonicalize_slots(variant.core_storage(), ctx)?;
                let shredded = variant
                    .shredded()
                    .map(|shredded| {
                        if shredded.is::<Variant>() {
                            recursively_canonicalize_slots(shredded, ctx)
                        } else {
                            shredded
                                .clone()
                                .execute::<CanonicalValidity>(ctx)
                                .map(|canonical| canonical.0.into_array())
                        }
                    })
                    .transpose()?;
                Ok(CanonicalValidity(Canonical::Variant(
                    VariantArray::try_new(core_storage, shredded)?,
                )))
            }
        }
    }
}

/// Recursively execute the array until all of its children are canonical.
/// For a list view, trim the element array to the range spanned by the views before executing it.
///
/// This method is useful to guarantee that all operators are fully executed,
/// callers should prefer an execution target that's suitable for their use case instead of this one.
pub struct RecursiveCanonical(pub Canonical);

// TODO: Currently only used for Variant, in the future
// can probably be used for more canonical types like Struct.
fn recursively_canonicalize_slots(
    array: &ArrayRef,
    ctx: &mut ExecutionCtx,
) -> VortexResult<ArrayRef> {
    let slots = array
        .slots()
        .iter()
        .map(|slot| {
            slot.as_ref()
                .map(|child| {
                    child
                        .clone()
                        .execute::<RecursiveCanonical>(ctx)
                        .map(|canonical| canonical.0.into_array())
                })
                .transpose()
        })
        .collect::<VortexResult<ArraySlots>>()?;
    // SAFETY: recursive canonicalization rewrites child slots to equivalent canonical
    // representations, preserving the parent array's logical values and statistics.
    unsafe { array.clone().with_slots(slots) }
}
impl Executable for RecursiveCanonical {
    fn execute(array: ArrayRef, ctx: &mut ExecutionCtx) -> VortexResult<Self> {
        match array.execute::<Canonical>(ctx)? {
            n @ Canonical::Null(_) => Ok(RecursiveCanonical(n)),
            Canonical::Bool(b) => {
                let validity = child_to_validity(b.validity_child(), b.dtype().nullability());
                let len = b.len();
                let BoolDataParts { bits, meta } = b.into_data().into_parts(len);
                Ok(RecursiveCanonical(Canonical::Bool(
                    BoolArray::try_new_from_handle(
                        bits,
                        meta.offset(),
                        meta.len(),
                        validity.execute(ctx)?,
                    )?,
                )))
            }
            Canonical::Primitive(p) => {
                let PrimitiveDataParts {
                    ptype,
                    buffer,
                    validity,
                } = p.into_data_parts();
                Ok(RecursiveCanonical(Canonical::Primitive(unsafe {
                    PrimitiveArray::new_unchecked_from_handle(buffer, ptype, validity.execute(ctx)?)
                })))
            }
            Canonical::Decimal(d) => {
                let DecimalDataParts {
                    decimal_dtype,
                    values,
                    values_type,
                    validity,
                } = d.into_data_parts();
                Ok(RecursiveCanonical(Canonical::Decimal(unsafe {
                    DecimalArray::new_unchecked_handle(
                        values,
                        values_type,
                        decimal_dtype,
                        validity.execute(ctx)?,
                    )
                })))
            }
            Canonical::FixedSizeBinary(fsb) => {
                let len = fsb.len();
                let FixedSizeBinaryDataParts {
                    byte_width,
                    values,
                    validity,
                } = fsb.into_data_parts();
                Ok(RecursiveCanonical(Canonical::FixedSizeBinary(
                    FixedSizeBinaryArray::try_new_handle(
                        values,
                        byte_width,
                        validity.execute(ctx)?,
                        len,
                    )?,
                )))
            }
            Canonical::VarBinView(vbv) => {
                let VarBinViewDataParts {
                    dtype,
                    buffers,
                    views,
                    validity,
                } = vbv.into_data_parts();
                Ok(RecursiveCanonical(Canonical::VarBinView(unsafe {
                    VarBinViewArray::new_handle_unchecked(
                        views,
                        buffers,
                        dtype,
                        validity.execute(ctx)?,
                    )
                })))
            }
            Canonical::List(list) => {
                if list.is_empty() {
                    return Ok(RecursiveCanonical(Canonical::try_empty(list.dtype())?));
                }
                let zctl = list.is_zero_copy_to_list();
                let ListViewDataParts {
                    elements,
                    offsets,
                    sizes,
                    validity,
                    ..
                } = list.into_data_parts();
                let offsets = offsets.execute::<Columnar>(ctx)?.into_array();
                let sizes = sizes.execute::<Columnar>(ctx)?.into_array();
                let validity = validity.execute(ctx)?;

                // SAFETY: executing `offsets`, `sizes`, and `validity` preserves all
                // `ListViewArray` invariants and `is_zero_copy_to_list`.
                let list = unsafe {
                    ListViewArray::new_unchecked(elements, offsets, sizes, validity)
                        .with_zero_copy_to_list(zctl)
                }
                .rebuild(ListViewRebuildMode::TrimElements, ctx)?;
                let zctl = list.is_zero_copy_to_list();
                let ListViewDataParts {
                    elements,
                    offsets,
                    sizes,
                    validity,
                    ..
                } = list.into_data_parts();
                Ok(RecursiveCanonical(Canonical::List(unsafe {
                    ListViewArray::new_unchecked(
                        elements.execute::<RecursiveCanonical>(ctx)?.0.into_array(),
                        offsets.execute::<PrimitiveArray>(ctx)?.into_array(),
                        sizes.execute::<PrimitiveArray>(ctx)?.into_array(),
                        validity,
                    )
                    .with_zero_copy_to_list(zctl)
                })))
            }
            Canonical::Map(map) => {
                let map_dtype = map.map_dtype().clone();
                let entries = map.entries().clone();
                Ok(RecursiveCanonical(Canonical::Map(MapArray::new(
                    map_dtype,
                    entries
                        .execute::<RecursiveCanonical>(ctx)?
                        .0
                        .into_listview(),
                ))))
            }
            Canonical::FixedSizeList(fsl) => {
                let list_size = fsl.list_size();
                let len = fsl.len();
                let parts = fsl.into_data_parts();
                let elements = parts.elements;
                let validity = parts.validity;
                Ok(RecursiveCanonical(Canonical::FixedSizeList(
                    FixedSizeListArray::new(
                        elements.execute::<RecursiveCanonical>(ctx)?.0.into_array(),
                        list_size,
                        validity.execute(ctx)?,
                        len,
                    ),
                )))
            }
            Canonical::Struct(st) => {
                let len = st.len();
                let StructDataParts {
                    struct_fields,
                    fields,
                    validity,
                } = st.into_data_parts();
                let executed_fields = fields
                    .into_iter()
                    .map(|f| Ok(f.execute::<RecursiveCanonical>(ctx)?.0.into_array()))
                    .collect::<VortexResult<Vec<_>>>()?;

                Ok(RecursiveCanonical(Canonical::Struct(unsafe {
                    StructArray::new_unchecked(
                        executed_fields,
                        struct_fields,
                        len,
                        validity.execute(ctx)?,
                    )
                })))
            }
            Canonical::Union(union) => {
                let UnionDataParts {
                    variants,
                    type_ids,
                    children,
                } = union.into_data_parts();
                let type_ids = type_ids.execute::<RecursiveCanonical>(ctx)?.0.into_array();
                let children = children
                    .iter()
                    .cloned()
                    .map(|child| {
                        child
                            .execute::<RecursiveCanonical>(ctx)
                            .map(|canonical| canonical.0.into_array())
                    })
                    .collect::<VortexResult<Vec<_>>>()?;

                Ok(RecursiveCanonical(Canonical::Union(unsafe {
                    UnionArray::new_unchecked(type_ids, variants, children)
                })))
            }
            Canonical::Extension(ext) => Ok(RecursiveCanonical(Canonical::Extension(
                ExtensionArray::new(
                    ext.ext_dtype().clone(),
                    ext.storage_array()
                        .clone()
                        .execute::<RecursiveCanonical>(ctx)?
                        .0
                        .into_array(),
                ),
            ))),
            Canonical::Variant(variant) => {
                let core_storage = recursively_canonicalize_slots(variant.core_storage(), ctx)?;
                let shredded = variant
                    .shredded()
                    .map(|shredded| {
                        if shredded.is::<Variant>() {
                            recursively_canonicalize_slots(shredded, ctx)
                        } else {
                            shredded
                                .clone()
                                .execute::<RecursiveCanonical>(ctx)
                                .map(|canonical| canonical.0.into_array())
                        }
                    })
                    .transpose()?;
                Ok(RecursiveCanonical(Canonical::Variant(
                    VariantArray::try_new(core_storage, shredded)?,
                )))
            }
        }
    }
}

/// Execute a primitive typed array into a buffer of native values, assuming all values are valid.
///
/// # Errors
///
/// Returns a `VortexError` if the array is not all-valid (has any nulls).
impl<T: NativePType> Executable for Buffer<T> {
    fn execute(array: ArrayRef, ctx: &mut ExecutionCtx) -> VortexResult<Self> {
        let array = PrimitiveArray::execute(array, ctx)?;
        vortex_ensure!(
            matches!(
                array.validity()?,
                Validity::NonNullable | Validity::AllValid
            ),
            "Cannot execute to native buffer: array is not all-valid."
        );
        Ok(array.into_buffer())
    }
}

/// Execute the array to canonical form and unwrap as a [`PrimitiveArray`].
///
/// This will panic if the array's dtype is not primitive.
impl Executable for PrimitiveArray {
    fn execute(array: ArrayRef, ctx: &mut ExecutionCtx) -> VortexResult<Self> {
        match array.try_downcast::<Primitive>() {
            Ok(primitive) => Ok(primitive),
            Err(array) => Ok(Canonical::execute(array, ctx)?.into_primitive()),
        }
    }
}

/// Execute the array to canonical form and unwrap as a [`BoolArray`].
///
/// This will panic if the array's dtype is not bool.
impl Executable for BoolArray {
    fn execute(array: ArrayRef, ctx: &mut ExecutionCtx) -> VortexResult<Self> {
        match array.try_downcast::<Bool>() {
            Ok(bool_array) => Ok(bool_array),
            Err(array) => Ok(Canonical::execute(array, ctx)?.into_bool()),
        }
    }
}

/// Execute the array to a [`BitBuffer`], aka a non-nullable  [`BoolArray`].
///
/// This will panic if the array's dtype is not non-nullable bool.
impl Executable for BitBuffer {
    fn execute(array: ArrayRef, ctx: &mut ExecutionCtx) -> VortexResult<Self> {
        let bool = BoolArray::execute(array, ctx)?;
        assert!(
            !bool.dtype().is_nullable(),
            "bit buffer execute only works with non-nullable bool arrays"
        );
        Ok(bool.into_bit_buffer())
    }
}

/// Execute the array to canonical form and unwrap as a [`NullArray`].
///
/// This will panic if the array's dtype is not null.
impl Executable for NullArray {
    fn execute(array: ArrayRef, ctx: &mut ExecutionCtx) -> VortexResult<Self> {
        match array.try_downcast::<Null>() {
            Ok(null_array) => Ok(null_array),
            Err(array) => Ok(Canonical::execute(array, ctx)?.into_null()),
        }
    }
}

/// Execute the array to canonical form and unwrap as a [`VarBinViewArray`].
///
/// This will panic if the array's dtype is not utf8 or binary.
impl Executable for VarBinViewArray {
    fn execute(array: ArrayRef, ctx: &mut ExecutionCtx) -> VortexResult<Self> {
        match array.try_downcast::<VarBinView>() {
            Ok(varbinview) => Ok(varbinview),
            Err(array) => Ok(Canonical::execute(array, ctx)?.into_varbinview()),
        }
    }
}

/// Execute the array to canonical form and unwrap as an [`ExtensionArray`].
///
/// This will panic if the array's dtype is not an extension type.
impl Executable for ExtensionArray {
    fn execute(array: ArrayRef, ctx: &mut ExecutionCtx) -> VortexResult<Self> {
        match array.try_downcast::<Extension>() {
            Ok(ext_array) => Ok(ext_array),
            Err(array) => Ok(Canonical::execute(array, ctx)?.into_extension()),
        }
    }
}

/// Execute the array to canonical form and unwrap as a [`FixedSizeBinaryArray`].
///
/// This will panic if the array's dtype is not fixed-size binary.
impl Executable for FixedSizeBinaryArray {
    fn execute(array: ArrayRef, ctx: &mut ExecutionCtx) -> VortexResult<Self> {
        match array.try_downcast::<FixedSizeBinary>() {
            Ok(fsb) => Ok(fsb),
            Err(array) => Ok(Canonical::execute(array, ctx)?.into_fixed_size_binary()),
        }
    }
}

/// Execute the array to canonical form and unwrap as a [`DecimalArray`].
///
/// This will panic if the array's dtype is not decimal.
impl Executable for DecimalArray {
    fn execute(array: ArrayRef, ctx: &mut ExecutionCtx) -> VortexResult<Self> {
        match array.try_downcast::<Decimal>() {
            Ok(decimal) => Ok(decimal),
            Err(array) => Ok(Canonical::execute(array, ctx)?.into_decimal()),
        }
    }
}

/// Execute the array to canonical form and unwrap as a [`ListViewArray`].
///
/// This will panic if the array's dtype is not list.
impl Executable for ListViewArray {
    fn execute(array: ArrayRef, ctx: &mut ExecutionCtx) -> VortexResult<Self> {
        match array.try_downcast::<ListView>() {
            Ok(list) => Ok(list),
            Err(array) => Ok(Canonical::execute(array, ctx)?.into_listview()),
        }
    }
}

/// Execute the array to canonical form and unwrap as a [`MapArray`].
///
/// This will panic if the array's dtype is not map.
impl Executable for MapArray {
    fn execute(array: ArrayRef, ctx: &mut ExecutionCtx) -> VortexResult<Self> {
        match array.try_downcast::<Map>() {
            Ok(map) => Ok(map),
            Err(array) => Ok(Canonical::execute(array, ctx)?.into_map()),
        }
    }
}

/// Execute the array to canonical form and unwrap as a [`FixedSizeListArray`].
///
/// This will panic if the array's dtype is not fixed size list.
impl Executable for FixedSizeListArray {
    fn execute(array: ArrayRef, ctx: &mut ExecutionCtx) -> VortexResult<Self> {
        match array.try_downcast::<FixedSizeList>() {
            Ok(fsl) => Ok(fsl),
            Err(array) => Ok(Canonical::execute(array, ctx)?.into_fixed_size_list()),
        }
    }
}

/// Execute the array to canonical form and unwrap as a [`StructArray`].
///
/// This will panic if the array's dtype is not struct.
impl Executable for StructArray {
    fn execute(array: ArrayRef, ctx: &mut ExecutionCtx) -> VortexResult<Self> {
        match array.try_downcast::<Struct>() {
            Ok(struct_array) => Ok(struct_array),
            Err(array) => Ok(Canonical::execute(array, ctx)?.into_struct()),
        }
    }
}

/// Execute the array to canonical form and unwrap as a [`UnionArray`].
///
/// This will panic if the array's dtype is not union.
impl Executable for UnionArray {
    fn execute(array: ArrayRef, ctx: &mut ExecutionCtx) -> VortexResult<Self> {
        match array.try_downcast::<Union>() {
            Ok(union_array) => Ok(union_array),
            Err(array) => Ok(Canonical::execute(array, ctx)?.into_union()),
        }
    }
}

/// Execute the array to canonical form and unwrap as a [`VariantArray`].
///
/// This will panic if the array's dtype is not variant.
impl Executable for VariantArray {
    fn execute(array: ArrayRef, ctx: &mut ExecutionCtx) -> VortexResult<Self> {
        match array.try_downcast::<Variant>() {
            Ok(variant_array) => Ok(variant_array),
            Err(array) => match Canonical::execute(array, ctx)? {
                Canonical::Variant(variant_array) => Ok(variant_array),
                canonical => {
                    vortex_panic!("Cannot unwrap VariantArray from {:?}", canonical)
                }
            },
        }
    }
}

/// A view into a canonical array type.
///
/// Uses `ArrayView<V>` because these are obtained by
/// downcasting through the `Matcher` trait which returns `ArrayView<V>`.
#[derive(Debug, Clone, Copy)]
pub enum CanonicalView<'a> {
    Null(ArrayView<'a, Null>),
    Bool(ArrayView<'a, Bool>),
    Primitive(ArrayView<'a, Primitive>),
    Decimal(ArrayView<'a, Decimal>),
    VarBinView(ArrayView<'a, VarBinView>),
    FixedSizeBinary(ArrayView<'a, FixedSizeBinary>),
    List(ArrayView<'a, ListView>),
    Map(ArrayView<'a, Map>),
    FixedSizeList(ArrayView<'a, FixedSizeList>),
    Struct(ArrayView<'a, Struct>),
    Union(ArrayView<'a, Union>),
    Extension(ArrayView<'a, Extension>),
    Variant(ArrayView<'a, Variant>),
}

impl From<CanonicalView<'_>> for Canonical {
    fn from(value: CanonicalView<'_>) -> Self {
        match value {
            CanonicalView::Null(a) => Canonical::Null(a.into_owned()),
            CanonicalView::Bool(a) => Canonical::Bool(a.into_owned()),
            CanonicalView::Primitive(a) => Canonical::Primitive(a.into_owned()),
            CanonicalView::Decimal(a) => Canonical::Decimal(a.into_owned()),
            CanonicalView::VarBinView(a) => Canonical::VarBinView(a.into_owned()),
            CanonicalView::FixedSizeBinary(a) => Canonical::FixedSizeBinary(a.into_owned()),
            CanonicalView::List(a) => Canonical::List(a.into_owned()),
            CanonicalView::Map(a) => Canonical::Map(a.into_owned()),
            CanonicalView::FixedSizeList(a) => Canonical::FixedSizeList(a.into_owned()),
            CanonicalView::Struct(a) => Canonical::Struct(a.into_owned()),
            CanonicalView::Union(a) => Canonical::Union(a.into_owned()),
            CanonicalView::Extension(a) => Canonical::Extension(a.into_owned()),
            CanonicalView::Variant(a) => Canonical::Variant(a.into_owned()),
        }
    }
}

impl CanonicalView<'_> {
    /// Convert to a type-erased [`ArrayRef`].
    pub fn to_array_ref(&self) -> ArrayRef {
        match self {
            CanonicalView::Null(a) => a.array().clone(),
            CanonicalView::Bool(a) => a.array().clone(),
            CanonicalView::Primitive(a) => a.array().clone(),
            CanonicalView::Decimal(a) => a.array().clone(),
            CanonicalView::VarBinView(a) => a.array().clone(),
            CanonicalView::FixedSizeBinary(a) => a.array().clone(),
            CanonicalView::List(a) => a.array().clone(),
            CanonicalView::Map(a) => a.array().clone(),
            CanonicalView::FixedSizeList(a) => a.array().clone(),
            CanonicalView::Struct(a) => a.array().clone(),
            CanonicalView::Union(a) => a.array().clone(),
            CanonicalView::Extension(a) => a.array().clone(),
            CanonicalView::Variant(a) => a.array().clone(),
        }
    }
}

// Keep classification and checked conversion together so they use the same concrete types.
macro_rules! canonical_kinds {
    ($($kind:ident => $vtable:ty),+ $(,)?) => {
        /// Canonical encoding classification derived from the concrete array vtable.
        #[derive(Clone, Copy)]
        pub(crate) enum CanonicalKind {
            $($kind),+
        }

        impl CanonicalKind {
            /// Classify a concrete vtable; monomorphization folds these type comparisons.
            #[inline]
            pub(crate) fn of<V: VTable>() -> Option<Self> {
                $(if TypeId::of::<V>() == TypeId::of::<$vtable>() {
                    return Some(Self::$kind);
                })+
                None
            }

            /// # Safety
            /// `self` must be the kind returned by `of::<V>()` for the concrete vtable of `array`.
            #[inline]
            unsafe fn view(self, array: &ArrayRef) -> CanonicalView<'_> {
                match self {
                    // SAFETY: the caller guarantees `of::<V>()` matched `$vtable` by `TypeId`.
                    $(Self::$kind => CanonicalView::$kind(unsafe {
                        array.as_typed_unchecked::<$vtable>()
                    })),+
                }
            }
        }
    };
}

canonical_kinds! {
    Null => Null,
    Bool => Bool,
    Primitive => Primitive,
    Decimal => Decimal,
    Struct => Struct,
    Union => Union,
    List => ListView,
    Map => Map,
    FixedSizeList => FixedSizeList,
    VarBinView => VarBinView,
    FixedSizeBinary => FixedSizeBinary,
    Variant => Variant,
    Extension => Extension,
}

/// A matcher for any canonical array type.
pub struct AnyCanonical;
impl Matcher for AnyCanonical {
    type Match<'a> = CanonicalView<'a>;

    #[inline]
    fn matches(array: &ArrayRef) -> bool {
        array.dyn_array().canonical_kind().is_some()
    }

    #[inline]
    fn try_match(array: &ArrayRef) -> Option<Self::Match<'_>> {
        let kind = array.dyn_array().canonical_kind()?;
        // SAFETY: `kind` was computed from the concrete vtable of `array`.
        Some(unsafe { kind.view(array) })
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;
    use std::sync::LazyLock;

    use rstest::rstest;
    use vortex_error::VortexExpect;
    use vortex_error::VortexResult;
    use vortex_error::vortex_err;
    use vortex_session::VortexSession;

    use crate::ArrayRef;
    use crate::Canonical;
    use crate::CanonicalValidity;
    use crate::IntoArray;
    use crate::VortexSessionExecute;
    use crate::array::new_foreign_array;
    use crate::arrays::Constant;
    use crate::arrays::ConstantArray;
    use crate::arrays::Primitive;
    use crate::arrays::PrimitiveArray;
    use crate::arrays::Struct;
    use crate::arrays::VarBinArray;
    use crate::arrays::Variant;
    use crate::arrays::VariantArray;
    use crate::arrays::struct_::StructArrayExt;
    use crate::arrays::variant::VariantArraySlotsExt;
    use crate::assert_arrays_eq;
    use crate::canonical::AnyCanonical;
    use crate::canonical::StructArray;
    use crate::dtype::DType;
    use crate::dtype::DecimalDType;
    use crate::dtype::MapDType;
    use crate::dtype::Nullability;
    use crate::dtype::PType;
    use crate::dtype::StructFields;
    use crate::dtype::UnionVariants;
    use crate::extension::tests::extension_dtype;
    use crate::scalar::Scalar;

    /// A shared session for these canonical tests, used to create execution contexts.
    static SESSION: LazyLock<VortexSession> = LazyLock::new(VortexSession::empty);

    fn variant_core_storage(len: usize) -> ArrayRef {
        ConstantArray::new(
            Scalar::variant(Scalar::primitive(1i32, Nullability::NonNullable)),
            len,
        )
        .into_array()
    }

    fn canonical_arrays(nullability: Nullability) -> VortexResult<Vec<ArrayRef>> {
        let i32_dtype = DType::Primitive(PType::I32, nullability);
        let dtypes = [
            DType::Null,
            DType::Bool(nullability),
            i32_dtype.clone(),
            DType::Decimal(DecimalDType::try_new(10, 2)?, nullability),
            DType::Utf8(nullability),
            DType::Binary(nullability),
            DType::List(Arc::new(i32_dtype.clone()), nullability),
            DType::FixedSizeList(Arc::new(i32_dtype.clone()), 2, nullability),
            DType::Map(
                MapDType::try_new(
                    DType::Utf8(Nullability::NonNullable),
                    i32_dtype.clone(),
                    false,
                )?,
                nullability,
            ),
            DType::Struct(
                StructFields::from_iter([("a", i32_dtype.clone())]),
                nullability,
            ),
            DType::Union(
                UnionVariants::new(["a"].into(), vec![i32_dtype])?,
                nullability,
            ),
            DType::Variant(nullability),
            DType::Extension(extension_dtype(
                vec![0],
                DType::Primitive(PType::I64, nullability),
            )?),
        ];
        let arrays: Vec<_> = dtypes
            .iter()
            .map(|dtype| Canonical::empty(dtype).into_array())
            .collect();
        Ok(arrays)
    }

    #[rstest]
    fn empty_variant_is_a_valid_canonical(
        #[values(Nullability::NonNullable, Nullability::Nullable)] nullability: Nullability,
    ) -> VortexResult<()> {
        let dtype = DType::Variant(nullability);
        let canonical = Canonical::empty(&dtype);
        assert!(matches!(canonical, Canonical::Variant(_)));
        assert_eq!(canonical.dtype(), &dtype);
        assert!(canonical.is_empty());

        let array = canonical.into_array();
        assert!(array.is_empty());
        assert_eq!(array.dtype(), &dtype);
        assert_eq!(array.len(), 0);
        Ok(())
    }

    #[rstest]
    #[case::flat(|fsb| fsb)]
    #[case::struct_field(|fsb| DType::struct_([("a", fsb)], Nullability::NonNullable))]
    #[case::list_element(|fsb| DType::List(Arc::new(fsb), Nullability::Nullable))]
    #[case::fixed_size_list_element(|fsb| {
        DType::FixedSizeList(Arc::new(fsb), 2, Nullability::NonNullable)
    })]
    #[case::union_variant(|fsb| {
        DType::Union(
            UnionVariants::new(["a"].into(), vec![fsb]).vortex_expect("valid union variants"),
            Nullability::Nullable,
        )
    })]
    fn try_empty_fixed_size_binary(#[case] wrap: fn(DType) -> DType) -> VortexResult<()> {
        let dtype = wrap(DType::FixedSizeBinary(16, Nullability::NonNullable));

        let canonical = Canonical::try_empty(&dtype)?;
        assert!(canonical.is_empty());
        assert_eq!(canonical.dtype(), &dtype);
        Ok(())
    }

    #[test]
    fn empty_variant_slice_executes() -> VortexResult<()> {
        let source =
            ConstantArray::new(Scalar::null(DType::Variant(Nullability::Nullable)), 1).into_array();

        let mut ctx = SESSION.create_execution_ctx();
        let result = source.slice(0..0)?.execute::<ArrayRef>(&mut ctx)?;
        assert!(result.is_empty());
        assert_eq!(result.dtype(), source.dtype());
        Ok(())
    }

    #[rstest]
    fn any_canonical_matches_all_encodings(
        #[values(Nullability::NonNullable, Nullability::Nullable)] nullability: Nullability,
    ) -> VortexResult<()> {
        for array in canonical_arrays(nullability)? {
            assert!(array.is::<AnyCanonical>(), "{array}");
            let canonical = Canonical::from(array.as_::<AnyCanonical>()).into_array();
            assert!(ArrayRef::ptr_eq(&array, &canonical));
        }
        Ok(())
    }

    #[test]
    fn any_canonical_rejects_noncanonical_encodings() {
        let arrays = [
            ConstantArray::new(1i32, 4).into_array(),
            ConstantArray::new(true, 4).into_array(),
            ConstantArray::new("value", 4).into_array(),
            VarBinArray::from_iter([Some("value")], DType::Utf8(Nullability::Nullable))
                .into_array(),
        ];
        for array in arrays {
            assert!(!array.is::<AnyCanonical>(), "{array}");
            assert!(array.as_opt::<AnyCanonical>().is_none(), "{array}");
        }
    }

    #[rstest]
    fn any_canonical_rejects_foreign_arrays_with_canonical_ids(
        #[values(Nullability::NonNullable, Nullability::Nullable)] nullability: Nullability,
    ) -> VortexResult<()> {
        let mut ctx = SESSION.create_execution_ctx();
        for canonical in canonical_arrays(nullability)? {
            let foreign = new_foreign_array(
                canonical.encoding_id(),
                canonical.dtype().clone(),
                canonical.len(),
                vec![],
                vec![],
                Default::default(),
            )?;
            assert!(!foreign.is::<AnyCanonical>(), "{foreign}");
            assert!(foreign.as_opt::<AnyCanonical>().is_none(), "{foreign}");
            assert!(foreign.execute::<Canonical>(&mut ctx).is_err());
        }
        Ok(())
    }

    #[test]
    fn canonical_validity_canonicalizes_variant_shredded_physical_slots() -> VortexResult<()> {
        let len = 2;
        let nested_shredded =
            StructArray::try_from_iter([("value", ConstantArray::new(10i32, len).into_array())])?;
        let inner_variant = VariantArray::try_new(
            variant_core_storage(len),
            Some(nested_shredded.into_array()),
        )?;
        let outer_variant =
            VariantArray::try_new(variant_core_storage(len), Some(inner_variant.into_array()))?;

        let mut ctx = SESSION.create_execution_ctx();
        let Canonical::Variant(canonical) = outer_variant
            .into_array()
            .execute::<CanonicalValidity>(&mut ctx)?
            .0
        else {
            return Err(vortex_err!("expected canonical variant"));
        };

        let nested_variant = canonical
            .shredded()
            .and_then(|shredded| shredded.as_opt::<Variant>())
            .ok_or_else(|| vortex_err!("expected nested variant shredded child"))?;
        let nested_struct = nested_variant
            .shredded()
            .and_then(|shredded| shredded.as_opt::<Struct>())
            .ok_or_else(|| vortex_err!("expected nested struct shredded child"))?;
        let value = nested_struct.unmasked_field_by_name("value")?;

        assert!(value.is::<Primitive>());
        assert!(!value.is::<Constant>());
        assert_arrays_eq!(value, PrimitiveArray::from_iter([10i32, 10]), &mut ctx);

        Ok(())
    }
}
