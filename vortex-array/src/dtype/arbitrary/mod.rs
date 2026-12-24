// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! Arbitrary Vortex dtypes for array and expression generators.
//!
//! [`DType::arbitrary_flat`] lets generators choose their own nesting while drawing leaves from
//! the same distribution as [`DType::arbitrary`].

use std::sync::Arc;

use arbitrary::Arbitrary;
use arbitrary::Result;
use arbitrary::Unstructured;
use itertools::Itertools;
use vortex_error::VortexExpect;

use crate::dtype::DType;
use crate::dtype::DecimalDType;
use crate::dtype::FieldName;
use crate::dtype::FieldNames;
use crate::dtype::NativeDecimalType;
use crate::dtype::Nullability;
use crate::dtype::PType;
use crate::dtype::RESERVED_VALIDITY_FIELD_NAME;
use crate::dtype::StructFields;
use crate::dtype::UnionVariants;
use crate::dtype::i256;

mod decimal;

impl DType {
    /// Generates a built-in dtype without children or extension metadata.
    pub fn arbitrary_flat(u: &mut Unstructured<'_>) -> Result<Self> {
        random_dtype(u, 0, false)
    }
}

impl<'a> Arbitrary<'a> for DType {
    fn arbitrary(u: &mut Unstructured<'a>) -> Result<Self> {
        // Union array support is incomplete across several operations and layouts, so do not
        // generate union dtypes in the fuzzer yet.
        random_dtype(u, 2, false)
    }
}

impl<'a> Arbitrary<'a> for FieldName {
    fn arbitrary(u: &mut Unstructured<'a>) -> Result<Self> {
        let i: Arc<str> = Arbitrary::arbitrary(u)?;
        Ok(Self::from(i))
    }
}

fn random_dtype(u: &mut Unstructured<'_>, depth: u8, union: bool) -> Result<DType> {
    const BASE_TYPE_COUNT: i32 = 7;
    const CONTAINER_TYPE_COUNT: i32 = 4;
    let max_dtype_kind = if depth == 0 {
        BASE_TYPE_COUNT
    } else {
        CONTAINER_TYPE_COUNT + BASE_TYPE_COUNT + i32::from(union)
    };
    Ok(match u.int_in_range(1..=max_dtype_kind)? {
        // base types
        1 => DType::Bool(u.arbitrary()?),
        2 => DType::Primitive(u.arbitrary()?, u.arbitrary()?),
        3 => DType::Decimal(u.arbitrary()?, u.arbitrary()?),
        4 => DType::Utf8(u.arbitrary()?),
        5 => DType::Binary(u.arbitrary()?),
        6 => DType::Null,
        7 => DType::FixedSizeBinary(u.int_in_range(0..=64)?, u.arbitrary()?),

        // container types
        8 => DType::Struct(random_struct_dtype(u, depth - 1, union)?, u.arbitrary()?),
        // list uses builder which doesn't support union, union=false
        9 => DType::List(Arc::new(random_dtype(u, depth - 1, false)?), u.arbitrary()?),
        // fixed size list uses builder which doesn't support union, union=false
        10 => DType::FixedSizeList(
            Arc::new(random_dtype(u, depth - 1, false)?),
            // We limit the list size to 3 rather (following random struct fields).
            u.choose_index(3)?.try_into().vortex_expect("impossible"),
            u.arbitrary()?,
        ),
        11 => random_map_dtype(u, depth - 1)?,
        12 => random_union_dtype(u, depth - 1)?,
        // Extension(ExtDType, Nullability),
        _ => unreachable!("Number out of range"),
    })
}

fn random_map_dtype(u: &mut Unstructured<'_>, depth: u8) -> Result<DType> {
    // map uses builder which doesn't support union, union=false
    let key = match random_dtype(u, depth, false)? {
        DType::Null => DType::Bool(Nullability::NonNullable),
        key => key.as_nonnullable(),
    };
    Ok(
        DType::map(key, random_dtype(u, depth, false)?, false, u.arbitrary()?)
            .vortex_expect("non-nullable generated map keys are always valid"),
    )
}

fn random_union_dtype(u: &mut Unstructured<'_>, depth: u8) -> Result<DType> {
    let variant_count = u.int_in_range(1..=3u8)?;
    let first_type_id = u.int_in_range(0..=u8::MAX - variant_count)?;
    let names: FieldNames = (0..variant_count)
        .map(|i| FieldName::from(format!("v{i}")))
        .collect();
    let dtypes = (0..variant_count)
        .map(|_| random_dtype(u, depth, true))
        .collect::<Result<Vec<_>>>()?;
    let type_ids = (0..variant_count).map(|i| first_type_id + i).collect();
    let variants = UnionVariants::try_new(names, dtypes, type_ids).vortex_expect("union creation");
    Ok(DType::Union(variants, u.arbitrary()?))
}

impl<'a> Arbitrary<'a> for Nullability {
    fn arbitrary(u: &mut Unstructured<'a>) -> Result<Self> {
        Ok(if u.arbitrary()? {
            Nullability::Nullable
        } else {
            Nullability::NonNullable
        })
    }
}

impl<'a> Arbitrary<'a> for PType {
    fn arbitrary(u: &mut Unstructured<'a>) -> Result<Self> {
        Ok(match u.int_in_range(0..=10)? {
            0 => PType::U8,
            1 => PType::U16,
            2 => PType::U32,
            3 => PType::U64,
            4 => PType::I8,
            5 => PType::I16,
            6 => PType::I32,
            7 => PType::I64,
            8 => PType::F16,
            9 => PType::F32,
            10 => PType::F64,
            _ => unreachable!("Number out of range"),
        })
    }
}

impl<'a> Arbitrary<'a> for DecimalDType {
    fn arbitrary(u: &mut Unstructured<'a>) -> Result<Self> {
        // Get a random integer for the scale
        let precision = u.int_in_range(1..=i256::MAX_PRECISION)?;
        let scale = u.int_in_range(-i256::MAX_SCALE..=(precision as i8))?;
        Ok(Self::new(precision, scale))
    }
}

impl<'a> Arbitrary<'a> for StructFields {
    fn arbitrary(u: &mut Unstructured<'a>) -> Result<Self> {
        random_struct_dtype(u, 1, false)
    }
}

// TODO(joe): enable duplicate field gen in the fuzzer.
// we dont for now to unblock this to find more interesting things
fn random_struct_dtype(u: &mut Unstructured<'_>, depth: u8, union: bool) -> Result<StructFields> {
    let field_count = u.choose_index(3)?;
    let names: Vec<FieldName> = (0..field_count)
        .map(|_| FieldName::arbitrary(u))
        .collect::<Result<Vec<_>>>()?;
    // Deduplicate field names, keeping only the first occurrence of each, and drop the name
    // reserved for struct validity.
    let names: FieldNames = names
        .into_iter()
        .filter(|name| name.as_ref() != RESERVED_VALIDITY_FIELD_NAME)
        .unique()
        .collect();
    let dtypes = (0..names.len())
        .map(|_| random_dtype(u, depth, union))
        .collect::<Result<Vec<_>>>()?;
    Ok(StructFields::new(names, dtypes))
}

#[cfg(test)]
mod tests {
    use arbitrary::Arbitrary;
    use arbitrary::Unstructured;

    use super::random_map_dtype;
    use crate::dtype::DType;
    use crate::dtype::StructFields;

    fn contains_union(dtype: &DType) -> bool {
        match dtype {
            DType::Union(..) => true,
            DType::Struct(fields, _) => fields.fields().any(|field| contains_union(&field)),
            DType::List(elem, _) | DType::FixedSizeList(elem, ..) => contains_union(elem),
            DType::Map(map, _) => {
                contains_union(&map.key_dtype()) || contains_union(&map.value_dtype())
            }
            DType::Extension(ext) => contains_union(ext.storage_dtype()),
            _ => false,
        }
    }

    #[test]
    fn random_map_dtype_never_asserts_sorted_keys() {
        let mut generated = 0;
        for byte in 0..=u8::MAX {
            let bytes = [byte; 128];
            let mut u = Unstructured::new(&bytes);
            let Ok(DType::Map(map_dtype, _)) = random_map_dtype(&mut u, 0) else {
                continue;
            };
            generated += 1;
            assert!(!map_dtype.keys_sorted());
        }
        assert!(
            generated > 0,
            "fixtures must produce at least one map dtype"
        );
    }

    #[test]
    fn test_arbitrary_dtype_excludes_union() {
        let mut generated_dtypes = 0;
        let mut generated_structs = 0;
        for seed in 0..=u8::MAX {
            let uniform = [seed; 128];
            let varied: Vec<u8> = (0..128u8)
                .map(|idx| seed.wrapping_add(idx.wrapping_mul(seed | 1)))
                .collect();
            for bytes in [uniform.as_slice(), varied.as_slice()] {
                if let Ok(dtype) = DType::arbitrary(&mut Unstructured::new(bytes)) {
                    generated_dtypes += 1;
                    assert!(!contains_union(&dtype));
                }
                if let Ok(fields) = StructFields::arbitrary(&mut Unstructured::new(bytes)) {
                    generated_structs += 1;
                    assert!(!fields.fields().any(|field| contains_union(&field)));
                }
            }
        }
        assert!(generated_dtypes > 0);
        assert!(generated_structs > 0);
    }
}
