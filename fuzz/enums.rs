// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! Enum inputs shared by Arrow and file round trips.
//!
//! Generate only valid logical values so failures come from the round trip rather than
//! from out-of-bounds storage codes.

use arbitrary::Unstructured;
use vortex::encodings::enums::Enum;
use vortex::encodings::enums::EnumMetadata;
use vortex_array::ArrayRef;
use vortex_array::IntoArray;
use vortex_array::arrays::ExtensionArray;
use vortex_array::arrays::PrimitiveArray;
use vortex_array::dtype::Nullability;
use vortex_array::dtype::extension::ExtDType;
use vortex_error::VortexExpect;

/// Ordered variants and nullable row codes for one enum array.
#[derive(Debug)]
pub struct EnumInput {
    /// Unique variant names in code order.
    pub variants: Vec<String>,
    /// Row codes indexing `variants`, or `None` for a null row.
    pub codes: Vec<Option<u32>>,
    /// The declared nullability, which may be nullable even when every row has a code.
    pub nullability: Nullability,
}

impl EnumInput {
    /// Generate `len` rows. An empty variant list always produces nullable, all-null storage.
    pub fn arbitrary(
        u: &mut Unstructured<'_>,
        len: usize,
        nullable: bool,
    ) -> arbitrary::Result<Self> {
        let count = u.int_in_range(0u32..=16)?;
        let nullable = nullable || count == 0;
        let variants = (0..count)
            .map(|i| Ok(format!("{}-{i}", u.arbitrary::<u8>()?)))
            .collect::<arbitrary::Result<_>>()?;
        let codes = (0..len)
            .map(|_| {
                if count == 0 || (nullable && u.arbitrary::<bool>()?) {
                    Ok(None)
                } else {
                    u.int_in_range(0..=count - 1).map(Some)
                }
            })
            .collect::<arbitrary::Result<_>>()?;

        Ok(Self {
            variants,
            codes,
            nullability: nullable.into(),
        })
    }

    /// Wrap the original codes as primitive storage.
    pub fn array(&self) -> ArrayRef {
        self.wrap(self.primitive_codes())
    }

    fn primitive_codes(&self) -> ArrayRef {
        match self.nullability {
            Nullability::Nullable => PrimitiveArray::from_option_iter(self.codes.iter().copied()),
            Nullability::NonNullable => PrimitiveArray::from_iter(
                self.codes
                    .iter()
                    .copied()
                    .map(|code| code.vortex_expect("generated non-nullable enum rows have a code")),
            ),
        }
        .into_array()
    }

    fn wrap(&self, codes: ArrayRef) -> ArrayRef {
        let metadata = EnumMetadata::try_new(&self.variants)
            .vortex_expect("generated enum variants are unique");
        let dtype = ExtDType::<Enum>::try_new(metadata, self.nullability)
            .vortex_expect("an empty variant list is always nullable")
            .erased();

        ExtensionArray::new(dtype, codes).into_array()
    }
}
