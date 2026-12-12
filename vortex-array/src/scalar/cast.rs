// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! Scalar casting between [`DType`]s.

use num_traits::One;
use num_traits::Zero;
use vortex_error::VortexExpect;
use vortex_error::VortexResult;
use vortex_error::vortex_bail;
use vortex_error::vortex_ensure;
use vortex_error::vortex_err;

use crate::dtype::DType;
use crate::dtype::Nullability;
use crate::dtype::PType;
use crate::match_each_native_ptype;
use crate::scalar::Scalar;
use crate::scalar::ScalarValue;
use crate::scalar::check_struct_cast_dtypes;
use crate::scalar_fn::builtin::cast::check_extension_cast_with_mode;

/// How struct fields are matched when casting a [`Scalar`] between struct types.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum StructCastMode {
    /// Match struct fields by position (default).
    ///
    /// Source and target structs must have the same number of fields; each source field is cast
    /// to the target field at the same index regardless of field name.
    #[default]
    ByPosition,
    /// Match struct fields by name (occurrence order for duplicate names).
    ///
    /// Matching fields are reordered to the target layout, unmatched source fields are dropped,
    /// and unmatched target fields are filled with null if nullable (or rejected if non-nullable).
    ByName,
}

impl Scalar {
    /// Cast this scalar to another data type.
    ///
    /// Struct fields are matched by position (see [`StructCastMode::ByPosition`]). Use
    /// [`Self::cast_with_mode`] with [`StructCastMode::ByName`] for name-based struct casting.
    ///
    /// A cast can change the top-level nullability of an extension dtype. A scalar of dtype
    /// [`DType::Null`] can also become a typed null of any nullable dtype.
    ///
    /// # Errors
    ///
    /// Returns an error if the cast is not supported or if a null value is cast to a non-nullable
    /// type.
    pub fn cast(&self, target_dtype: &DType) -> VortexResult<Scalar> {
        self.cast_with_mode(target_dtype, StructCastMode::ByPosition)
    }

    /// Cast this scalar to another data type using the given [`StructCastMode`] for struct types
    /// (including structs nested inside lists, fixed-size lists, maps, and other structs).
    ///
    /// # Errors
    ///
    /// Returns an error if the cast is not supported, if a null value is cast to a non-nullable
    /// type, or if struct fields cannot be matched under `mode`.
    pub fn cast_with_mode(
        &self,
        target_dtype: &DType,
        mode: StructCastMode,
    ) -> VortexResult<Scalar> {
        // If the types are the same, return a clone.
        if self.dtype() == target_dtype {
            return Ok(self.clone());
        }

        // Check for solely nullability casting.
        if self.dtype().eq_ignore_nullability(target_dtype) {
            // Cast from non-nullable to nullable or vice versa.
            // The `try_new` will handle nullability checks.
            return Scalar::try_new(target_dtype.clone(), self.value().cloned());
        }

        check_extension_cast_with_mode(self.dtype(), target_dtype, mode)?;

        if let (Some(source), Some(target)) = (self.dtype().as_map_opt(), target_dtype.as_map_opt())
            && target.keys_sorted()
            && !source.keys_sorted()
        {
            return Err(vortex_err!(
                "Cannot cast {} to {target_dtype}: source does not assert sorted map keys",
                self.dtype()
            ));
        }

        // Cast nulls after checking the extension dtype restrictions.
        if self.value().is_none() || matches!(self.dtype(), DType::Null) {
            check_struct_cast_dtypes(self.dtype(), target_dtype, mode)?;
            vortex_ensure!(
                target_dtype.is_nullable(),
                "Cannot cast null to {target_dtype}: target type is non-nullable"
            );

            return Scalar::try_new(target_dtype.clone(), self.value().cloned());
        }

        match &self.dtype() {
            DType::Null => unreachable!("Handled by the if case above"),
            DType::Bool(_) => {
                let DType::Primitive(ptype, nullability) = target_dtype else {
                    vortex_bail!(
                        "Cannot cast bool to {target_dtype}: boolean scalars can only be cast to boolean or primitive types"
                    );
                };
                let value = self
                    .as_bool()
                    .value()
                    .vortex_expect("null scalars are handled above");
                Ok(cast_bool_to_primitive(value, *ptype, *nullability))
            }
            DType::Primitive(..) => self.as_primitive().cast(target_dtype),
            DType::Decimal(..) => self.as_decimal().cast(target_dtype),
            DType::Utf8(_) => vortex_bail!(
                "Cannot cast utf8 to {target_dtype}: UTF-8 scalars can only be cast to UTF-8 types with different nullability"
            ),
            DType::Binary(_) | DType::FixedSizeBinary(..) => cast_binary(self, target_dtype),
            DType::List(..) | DType::FixedSizeList(..) => {
                self.as_list().cast_with_mode(target_dtype, mode)
            }
            DType::Map(..) => self.as_map().cast_with_mode(target_dtype, mode),
            DType::Struct(..) => self.as_struct().cast_with_mode(target_dtype, mode),
            DType::Union(..) => vortex_bail!(
                "union scalar cast from {} to {target_dtype} is not supported (yet)",
                self.dtype()
            ),
            DType::Variant(_) => {
                vortex_bail!("Variant scalars can't be cast to {target_dtype}")
            }
            DType::Extension(_) => {
                let DType::Extension(target_ext) = target_dtype else {
                    unreachable!("Extension casts were checked above");
                };
                let storage = self
                    .as_extension()
                    .to_storage_scalar()
                    .cast_with_mode(target_ext.storage_dtype(), mode)?;
                Scalar::try_new(target_dtype.clone(), storage.into_value())
            }
        }
    }

    /// Cast the scalar into a nullable version of its current type.
    pub fn into_nullable(self) -> Scalar {
        let (dtype, value) = self.into_parts();
        Self::try_new(dtype.as_nullable(), value)
            .vortex_expect("Casting to nullable should always succeed")
    }
}

/// Casts a non-null binary or fixed-size binary scalar to another binary dtype, or reinterprets a
/// fixed-size binary scalar as a same-width `FixedSizeList<u8; N>` (non-nullable byte elements).
///
/// Any fixed-size binary value is also a binary value. A binary value becomes a fixed-size binary
/// value only if its length equals the target byte width.
fn cast_binary(scalar: &Scalar, target_dtype: &DType) -> VortexResult<Scalar> {
    if let (DType::FixedSizeBinary(width, _), DType::FixedSizeList(elem, size, _)) =
        (scalar.dtype(), target_dtype)
        && width == size
        && matches!(
            elem.as_ref(),
            DType::Primitive(PType::U8, Nullability::NonNullable)
        )
    {
        let bytes = scalar
            .as_binary()
            .value()
            .vortex_expect("null scalars are handled in Scalar::cast");
        let elements = bytes
            .as_slice()
            .iter()
            .map(|&b| Some(ScalarValue::from(b)))
            .collect();
        return Scalar::try_new(target_dtype.clone(), Some(ScalarValue::Tuple(elements)));
    }

    vortex_ensure!(
        matches!(target_dtype, DType::Binary(_) | DType::FixedSizeBinary(..)),
        "Cannot cast {} to {target_dtype}: binary scalars can only be cast to binary or fixed-size binary types",
        scalar.dtype()
    );

    Scalar::try_new(target_dtype.clone(), scalar.value().cloned())
}

/// Casts `value` to `ptype` like the bool array cast: true is one, false is zero.
fn cast_bool_to_primitive(value: bool, ptype: PType, nullability: Nullability) -> Scalar {
    match_each_native_ptype!(ptype, |T| {
        Scalar::primitive(
            if value {
                <T as One>::one()
            } else {
                <T as Zero>::zero()
            },
            nullability,
        )
    })
}
