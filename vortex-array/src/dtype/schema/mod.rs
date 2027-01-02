// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! Generic byte-valued schema metadata layered above [`DType`].
//!
//! [`Schema`] pairs a logical [`DType`] with an optional tree of [`FieldMeta`] nodes indexed
//! positionally alongside the `DType`. Keeping metadata outside [`DType`] preserves `DType`'s
//! compact layout and DAG interning while letting file readers and query engines store arbitrary
//! per-node byte metadata without coupling Vortex to any external table format.
//!
//! [`Schema`] does not reject duplicate struct field names on its own because older Vortex files
//! may contain them.

mod field_meta;

use std::sync::Arc;

pub use field_meta::FieldMeta;
use vortex_error::VortexResult;
use vortex_error::vortex_bail;
use vortex_error::vortex_ensure;

use crate::dtype::DType;

/// A logical [`DType`] paired with an optional validated [`FieldMeta`] tree.
///
/// When no metadata entries are present, `root_meta` is omitted so plain schemas incur zero
/// allocation beyond the [`DType`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Schema {
    dtype: DType,
    root_meta: Option<Arc<FieldMeta>>,
}

impl Schema {
    /// Wraps `dtype` in a [`Schema`] with no metadata in constant time without allocation.
    pub fn from_dtype(dtype: DType) -> Self {
        Self {
            dtype,
            root_meta: None,
        }
    }

    /// Creates a [`Schema`] from `dtype` and optional `root_meta`, validating child indices
    /// against `dtype` before normalizing empty subtrees away.
    ///
    /// Validation runs even on empty child placeholders so out-of-bounds indices are rejected.
    /// After validation succeeds, empty descendants are pruned and an all-empty root node becomes
    /// `None`.
    ///
    /// # Errors
    ///
    /// Returns an error if any child index in `root_meta` is out of bounds for the corresponding
    /// node in `dtype`, or if a leaf or variant node carries children.
    pub fn try_new(dtype: DType, root_meta: Option<FieldMeta>) -> VortexResult<Self> {
        let Some(root_meta) = root_meta else {
            return Ok(Self::from_dtype(dtype));
        };

        validate_field_meta(&dtype, &root_meta)?;
        let root_meta = root_meta.prune_empty().map(Arc::new);

        Ok(Self { dtype, root_meta })
    }

    /// Returns the underlying logical [`DType`].
    pub fn dtype(&self) -> &DType {
        &self.dtype
    }

    /// Returns the root [`FieldMeta`] node, or `None` for plain schemas.
    pub fn root_meta(&self) -> Option<&FieldMeta> {
        self.root_meta.as_deref()
    }
}

/// Validates every child index in `meta` against the logical children of `dtype`.
fn validate_field_meta(dtype: &DType, meta: &FieldMeta) -> VortexResult<()> {
    if !meta.has_children() {
        return Ok(());
    }

    match dtype {
        DType::Struct(fields, _) => {
            for (index, child_meta) in meta.children() {
                // Use `StructFields::field_by_index` so lazily parsed fields without metadata stay
                // unparsed.
                let Some(field_dtype) = usize::try_from(index)
                    .ok()
                    .and_then(|idx| fields.field_by_index(idx))
                else {
                    vortex_bail!(
                        "struct FieldMeta child index must be less than {}, got {index}",
                        fields.nfields()
                    );
                };
                validate_field_meta(&field_dtype, child_meta)?;
            }
        }
        DType::List(elem, _) | DType::FixedSizeList(elem, ..) => {
            for (index, child_meta) in meta.children() {
                vortex_ensure!(
                    index == 0,
                    "list or fixed-size list FieldMeta child index must be 0, got {index}"
                );
                validate_field_meta(elem, child_meta)?;
            }
        }
        DType::Map(map_dtype, _) => {
            for (index, child_meta) in meta.children() {
                match index {
                    0 => validate_field_meta(&map_dtype.key_dtype(), child_meta)?,
                    1 => validate_field_meta(&map_dtype.value_dtype(), child_meta)?,
                    other => {
                        vortex_bail!("map FieldMeta child index must be 0 or 1, got {other}");
                    }
                }
            }
        }
        DType::Union(union_dtype, _) => {
            for (index, child_meta) in meta.children() {
                let Some(variant_dtype) = usize::try_from(index)
                    .ok()
                    .and_then(|idx| union_dtype.variant_by_index(idx))
                else {
                    vortex_bail!(
                        "union FieldMeta child index must be less than {}, got {index}",
                        union_dtype.len()
                    );
                };
                validate_field_meta(&variant_dtype, child_meta)?;
            }
        }
        DType::Extension(ext_dtype) => {
            validate_field_meta(ext_dtype.storage_dtype(), meta)?;
        }
        DType::Null
        | DType::Bool(_)
        | DType::Primitive(..)
        | DType::Decimal(..)
        | DType::Utf8(_)
        | DType::Binary(_)
        | DType::FixedSizeBinary(..)
        | DType::Variant(_) => {
            vortex_bail!(
                "leaf or variant FieldMeta must have no children, got {}",
                meta.children().count()
            );
        }
    }

    Ok(())
}

#[cfg(test)]
mod tests {
    use vortex_buffer::ByteBuffer;
    use vortex_utils::aliases::hash_map::HashMap;

    use super::*;
    use crate::dtype::MapDType;
    use crate::dtype::Nullability;
    use crate::dtype::PType;
    use crate::dtype::UnionVariants;
    use crate::extension::tests::extension_dtype;

    fn i32_dt() -> DType {
        DType::Primitive(PType::I32, Nullability::NonNullable)
    }

    fn ext_dt(storage: DType) -> VortexResult<DType> {
        Ok(DType::Extension(extension_dtype(Vec::new(), storage)?))
    }

    fn kv_map(key: &str, value: &[u8]) -> HashMap<String, ByteBuffer> {
        let mut map = HashMap::new();
        map.insert(key.to_owned(), ByteBuffer::copy_from(value));
        map
    }

    fn kv(key: &str, value: &[u8]) -> FieldMeta {
        FieldMeta::new(kv_map(key, value))
    }

    fn child0(child: FieldMeta) -> VortexResult<FieldMeta> {
        FieldMeta::try_new_sparse(HashMap::new(), vec![(0, child)])
    }

    #[track_caller]
    fn assert_err<T>(result: VortexResult<T>, needle: &str) {
        let err = result.err().expect("expected error");
        assert!(err.to_string().contains(needle), "{err}");
    }

    #[test]
    fn empty_meta_prunes_and_preserves_binary_values() -> VortexResult<()> {
        let nn = Nullability::NonNullable;
        let deep_dt = DType::struct_([("a", DType::struct_([("b", i32_dt())], nn))], nn);
        let plain = Schema::from_dtype(deep_dt.clone());
        let deep_empty = Schema::try_new(deep_dt, Some(child0(child0(FieldMeta::default())?)?))?;
        assert!(plain.root_meta().is_none());
        assert_eq!(plain, deep_empty);

        let raw = [0x00u8, 0xff, 0xfe, 0x80];
        let mixed_dt = DType::struct_([("a", i32_dt()), ("b", i32_dt())], nn);
        let mixed_meta = FieldMeta::try_new_dense(
            kv_map("empty", &[]),
            vec![Some(kv("bin", &raw)), Some(FieldMeta::default())],
        )?;
        let mixed = Schema::try_new(mixed_dt, Some(mixed_meta))?;
        let root = mixed.root_meta().expect("root metadata");
        assert_eq!(root.metadata_value("empty"), Some(&ByteBuffer::empty()));
        assert_eq!(root.children().count(), 1);
        assert_eq!(
            root.struct_child(0)
                .and_then(|meta| meta.metadata_value("bin"))
                .map(ByteBuffer::as_slice),
            Some(raw.as_slice())
        );
        assert!(root.struct_child(1).is_none());

        Ok(())
    }

    #[test]
    fn child_index_validation_covers_all_dtype_kinds() -> VortexResult<()> {
        let nn = Nullability::NonNullable;
        let struct_dt = DType::struct_([("a", i32_dt())], nn);
        let fsl_dt = DType::FixedSizeList(Arc::new(i32_dt()), 2, nn);
        let map_dt = MapDType::try_new(i32_dt(), DType::Utf8(Nullability::Nullable), false)?;
        let union_dt = UnionVariants::new(["int", "flag"].into(), vec![i32_dt(), DType::Bool(nn)])?;
        let struct_ext = ext_dt(DType::struct_([("x", i32_dt())], nn))?;
        let invalid_cases: [(DType, u32, &str); 8] = [
            (struct_dt.clone(), 1, "less than 1, got 1"),
            (DType::List(Arc::new(i32_dt()), nn), 1, "must be 0, got 1"),
            (fsl_dt, 1, "must be 0, got 1"),
            (DType::Map(map_dt, nn), 2, "must be 0 or 1, got 2"),
            (DType::Union(union_dt, nn), 2, "less than 2, got 2"),
            (i32_dt(), 0, "must have no children, got 1"),
            (ext_dt(i32_dt())?, 0, "must have no children, got 1"),
            (struct_ext.clone(), 1, "less than 1, got 1"),
        ];

        // Empty child placeholders prove validation runs before empty-node pruning.
        for (dtype, bad_index, expected) in invalid_cases {
            let meta =
                FieldMeta::try_new_sparse(HashMap::new(), vec![(bad_index, FieldMeta::default())])?;
            assert_err(Schema::try_new(dtype, Some(meta)), expected);
        }

        let oob_dense =
            FieldMeta::try_new_dense(HashMap::new(), vec![None, Some(FieldMeta::default())])?;
        assert_err(
            Schema::try_new(struct_dt, Some(oob_dense)),
            "less than 1, got 1",
        );

        let valid_ext = Schema::try_new(struct_ext, Some(child0(kv("id", b"9"))?))?;
        assert_eq!(
            valid_ext
                .root_meta()
                .and_then(|meta| meta.struct_child(0))
                .and_then(|meta| meta.metadata_value("id"))
                .map(ByteBuffer::as_slice),
            Some(&b"9"[..])
        );

        Ok(())
    }
}
