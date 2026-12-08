// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! Enum inputs for round trips.
//!
//! Generate only valid logical values so failures come from the round trip rather than
//! from out-of-bounds storage codes.

use arbitrary::Unstructured;
use vortex::encodings::enums::Enum;
use vortex::encodings::enums::EnumMetadata;
use vortex::encodings::fastlanes::BitPacked;
use vortex_array::ArrayRef;
use vortex_array::IntoArray;
use vortex_array::VortexSessionExecute;
use vortex_array::arrays::ConstantArray;
use vortex_array::arrays::DictArray;
use vortex_array::arrays::ExtensionArray;
use vortex_array::arrays::PrimitiveArray;
use vortex_array::arrays::RunEnd;
use vortex_array::dtype::Nullability;
use vortex_array::dtype::extension::ExtDType;
use vortex_array::scalar::Scalar;
use vortex_error::VortexExpect;

use crate::SESSION;

enum CodeEncoding {
    RunEnd,
    BitPacked,
    Dict,
    Constant,
}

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
        let variant_count = u.int_in_range(0u32..=16)?;
        let nullable = nullable || variant_count == 0;

        let variants = (0..variant_count)
            .map(|index| Ok(format!("{}-{index}", u.arbitrary::<u8>()?)))
            .collect::<arbitrary::Result<_>>()?;
        let codes = (0..len)
            .map(|_| {
                if variant_count == 0 || (nullable && u.arbitrary::<bool>()?) {
                    return Ok(None);
                }

                u.int_in_range(0..=variant_count - 1).map(Some)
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

    /// Select a storage encoding. Constant storage repeats the first row's code.
    pub fn encoded(&self, u: &mut Unstructured<'_>) -> arbitrary::Result<ArrayRef> {
        let encoding = u.choose(&[
            CodeEncoding::RunEnd,
            CodeEncoding::BitPacked,
            CodeEncoding::Dict,
            CodeEncoding::Constant,
        ])?;
        let variant_count = u32::try_from(self.variants.len())
            .vortex_expect("EnumInput::arbitrary generates at most 16 variants");
        let mut ctx = SESSION.create_execution_ctx();

        let codes = match encoding {
            CodeEncoding::RunEnd => RunEnd::encode(self.primitive_codes(), &mut ctx)
                .vortex_expect("primitive_codes produces primitive u32 values")
                .into_array(),
            CodeEncoding::BitPacked => {
                let max_code = variant_count.saturating_sub(1);
                let bit_width = u8::try_from(max_code.max(1).ilog2() + 1)
                    .vortex_expect("the bit width of a u32 fits in u8");

                BitPacked::encode(&self.primitive_codes(), bit_width, &mut ctx)
                    .vortex_expect("EnumInput::arbitrary generates codes below the variant count")
                    .into_array()
            }
            CodeEncoding::Dict => DictArray::new(
                self.primitive_codes(),
                PrimitiveArray::from_iter(0..variant_count).into_array(),
            )
            .into_array(),
            CodeEncoding::Constant => self.constant_codes(),
        };

        Ok(self.wrap(codes))
    }

    fn constant_codes(&self) -> ArrayRef {
        let first_code = self.codes.first().copied().flatten();
        let scalar = match self.nullability {
            Nullability::Nullable => Scalar::from(first_code),
            Nullability::NonNullable => Scalar::from(first_code.unwrap_or(0)),
        };

        ConstantArray::new(scalar, self.codes.len()).into_array()
    }

    fn primitive_codes(&self) -> ArrayRef {
        match self.nullability {
            Nullability::Nullable => PrimitiveArray::from_option_iter(self.codes.iter().copied()),
            Nullability::NonNullable => {
                PrimitiveArray::from_iter(self.codes.iter().copied().map(|code| {
                    code.vortex_expect("EnumInput::arbitrary assigns each non-nullable row a code")
                }))
            }
        }
        .into_array()
    }

    fn wrap(&self, codes: ArrayRef) -> ArrayRef {
        let metadata = EnumMetadata::try_new(&self.variants)
            .vortex_expect("EnumInput::arbitrary gives each variant a unique index suffix");
        let dtype = ExtDType::<Enum>::try_new(metadata, self.nullability)
            .vortex_expect("EnumInput::arbitrary makes every empty variant list nullable")
            .erased();

        ExtensionArray::new(dtype, codes).into_array()
    }
}
