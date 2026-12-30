// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

use std::collections::BTreeSet;

use vortex_array::dtype::DType;
use vortex_array::dtype::Field;
use vortex_array::dtype::FieldPath;
use vortex_error::VortexExpect;
use vortex_error::VortexResult;
use vortex_error::vortex_bail;
use vortex_layout::LayoutChildType;
use vortex_layout::LayoutRef;
use vortex_layout::layouts::flat::Flat;

use crate::encryption::Encrypted;

/// The `vortex.encrypted` layouts of a layout tree.
///
/// A key is the index of its spec in the footer's encryption specs, or `None` for plaintext data.
#[derive(Debug, PartialEq, Eq)]
pub(crate) struct EncryptedLayouts {
    /// The key of the data at the root.
    pub(crate) root: Option<u16>,
    /// The fields with a `vortex.encrypted` layout under the root, and its key.
    pub(crate) fields: Vec<(FieldPath, u16)>,
}

impl EncryptedLayouts {
    /// Collect the `vortex.encrypted` layouts of `layout`.
    ///
    /// `footer_key` is the key of the footer: `None` for a plaintext footer. A flat layout that
    /// inlines its array encoding tree must have this key, as the footer reveals the tree to
    /// every reader of the footer.
    ///
    /// When `segment_keys` holds the key of each segment, by segment id, this also checks that
    /// every segment has the key of its nearest enclosing `vortex.encrypted` layout.
    pub(crate) fn new(
        layout: &LayoutRef,
        footer_key: Option<u16>,
        segment_keys: Option<&[Option<u16>]>,
    ) -> VortexResult<Self> {
        let root = layout.as_opt::<Encrypted>().map(|root| root.spec);
        let mut fields = Vec::new();

        let mut stack = vec![(LayoutRef::clone(layout), FieldPath::root(), None)];
        while let Some((layout, path, mut key)) = stack.pop() {
            if let Some(encrypted) = layout.as_opt::<Encrypted>() {
                key = Some(encrypted.spec);
                if !path.is_root() {
                    fields.push((path.clone(), encrypted.spec));
                }
            }

            if let Some(segment_keys) = segment_keys {
                for segment in layout.segment_ids() {
                    if segment_keys.get(*segment as usize).copied().flatten() != key {
                        vortex_bail!(
                            "Segment {} of field {path} is not encrypted with the key of its \
                             vortex.encrypted layout",
                            *segment
                        );
                    }
                }
            }

            if key != footer_key
                && layout
                    .as_opt::<Flat>()
                    .is_some_and(|flat| flat.array_tree().is_some())
            {
                vortex_bail!(
                    "Flat layouts that inline their array encoding tree \
                     (FLAT_LAYOUT_INLINE_ARRAY_NODE) are not supported for data protected \
                     differently from the footer, as the footer would reveal values of the array"
                );
            }

            for (child, child_type) in layout.children()?.into_iter().zip(layout.child_types()) {
                let child_path = match child_type {
                    LayoutChildType::Field(name) => path.clone().push(name),
                    _ => path.clone(),
                };
                stack.push((child, child_path, key));
            }
        }

        Ok(Self { root, fields })
    }

    /// Route the file-level statistics of each top-level field of `dtype` by the keys of its data,
    /// so that no reader sees the statistics of a field it cannot decrypt.
    ///
    /// `shared_key` is the key of the shared statistics segment: `None` for a plaintext footer.
    /// A field whose data uses no key other than `shared_key`, or plaintext, keeps its statistics
    /// there. A field whose data uses one other key has its statistics encrypted with that key.
    pub(crate) fn statistics(
        &self,
        dtype: &DType,
        shared_key: Option<u16>,
    ) -> VortexResult<StatisticsEncryption> {
        let mut result = StatisticsEncryption::default();
        let Some(fields) = dtype.as_struct_fields_opt() else {
            // Statistics of a root that is not a struct have no field to be encrypted with.
            result.omit_all = self.root.is_some() && self.root != shared_key;
            return Ok(result);
        };

        // The keys of the data of each top-level field: the keys of the layouts in it, and the
        // key of the root unless a layout of the field itself replaces it.
        let mut field_keys: Vec<BTreeSet<u16>> = vec![BTreeSet::new(); fields.nfields()];
        let mut replaced = vec![false; fields.nfields()];
        for (path, key) in &self.fields {
            let Some(Field::Name(name)) = path.parts().first() else {
                continue;
            };
            if let Some(index) = fields.find(name) {
                field_keys[index].insert(*key);
                replaced[index] |= path.parts().len() == 1;
            }
        }

        for (index, mut keys) in field_keys.into_iter().enumerate() {
            if !replaced[index]
                && let Some(root) = self.root
            {
                keys.insert(root);
            }
            if let Some(shared_key) = shared_key {
                keys.remove(&shared_key);
            }

            let field = u32::try_from(index)?;
            match keys.len() {
                0 => {}
                1 => result
                    .keyed
                    .push((field, keys.pop_first().vortex_expect("one key"))),
                _ => {
                    tracing::warn!(
                        "Omitting the file statistics of field {} as its data is encrypted with \
                         several keys",
                        fields.names()[index]
                    );
                    result.omitted.push(field);
                }
            }
        }
        Ok(result)
    }
}

/// Where the file-level statistics of each top-level field are stored.
#[derive(Debug, Default)]
pub(crate) struct StatisticsEncryption {
    /// Fields whose statistics are encrypted with the key at the given encryption spec index,
    /// in a segment of their own.
    pub(crate) keyed: Vec<(u32, u16)>,
    /// Fields whose statistics are omitted, because their data uses several keys.
    pub(crate) omitted: Vec<u32>,
    /// Whether all file statistics are omitted, because the root is not a struct and its data is
    /// protected differently from the statistics.
    pub(crate) omit_all: bool,
}
