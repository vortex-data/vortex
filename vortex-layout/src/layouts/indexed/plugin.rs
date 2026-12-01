// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! [`LayoutPlugin`] implementation for [`Indexed`]: the wire format of the layout.

use std::any::Any;

use vortex_array::DeserializeMetadata;
use vortex_array::SerializeMetadata;
use vortex_array::dtype::DType;
use vortex_array::dtype::proto::dtype as pb;
use vortex_error::VortexExpect;
use vortex_error::VortexResult;
use vortex_error::vortex_bail;
use vortex_error::vortex_ensure;
use vortex_error::vortex_ensure_eq;
use vortex_error::vortex_err;
use vortex_session::VortexSession;

use super::IndexId;
use super::IndexPartitioning;
use super::IndexSpec;
use super::IndexSpecProto;
use super::Indexed;
use super::IndexedData;
use super::IndexedMetadata;
use super::session::IndexSessionExt;
use crate::DynLayout;
use crate::LayoutBuildContext;
use crate::LayoutDeserialization;
use crate::LayoutId;
use crate::LayoutPlugin;
use crate::LayoutRef;
use crate::LayoutSerialization;
use crate::VTable;

impl LayoutPlugin for Indexed {
    fn as_any(&self) -> &dyn Any {
        self
    }

    fn id(&self) -> LayoutId {
        VTable::id(self)
    }

    fn serialize(
        &self,
        layout: &dyn DynLayout,
        _session: &VortexSession,
    ) -> VortexResult<LayoutSerialization> {
        let Some(layout) = layout.as_opt::<Self>() else {
            vortex_bail!(
                "{} plugin cannot serialize a layout of another encoding",
                LayoutPlugin::id(self)
            );
        };
        let metadata: IndexedMetadata = IndexedMetadata {
            indexes: layout
                .indexes
                .iter()
                .map(|spec| IndexSpecProto {
                    id: spec.id.to_string(),
                    options: spec.options.to_vec(),
                    index_dtype: Some(
                        pb::DType::try_from(&spec.index_dtype)
                            .vortex_expect("index child dtype should be serializable"),
                    ),
                    partition_len: spec.partitioning.as_ref().map(|p| p.partition_len),
                    partition_index_ends: spec
                        .partitioning
                        .as_ref()
                        .map(|p| p.index_ends.to_vec())
                        .unwrap_or_default(),
                    declined_partitions: spec
                        .partitioning
                        .as_ref()
                        .map(|p| p.declined.iter().collect())
                        .unwrap_or_default(),
                })
                .collect::<Vec<_>>()
                .into(),
        };
        Ok(LayoutSerialization {
            serialized_id: LayoutPlugin::id(self),
            metadata: metadata.serialize(),
        })
    }

    fn deserialize(
        &self,
        parts: LayoutDeserialization<'_>,
        ctx: &LayoutBuildContext<'_>,
    ) -> VortexResult<LayoutRef> {
        vortex_ensure_eq!(
            parts.serialized_id,
            LayoutPlugin::id(self),
            "{} plugin does not recognize the serialized ID",
            LayoutPlugin::id(self)
        );
        let metadata = &<IndexedMetadata as DeserializeMetadata>::deserialize(parts.metadata)?;
        let layout = parts.build(self, ctx, |args| {
            vortex_ensure!(
                args.children.nchildren() == 1 + metadata.indexes.len(),
                "IndexedLayout expects {} children (data + {} indexes), got {}",
                1 + metadata.indexes.len(),
                metadata.indexes.len(),
                args.children.nchildren()
            );

            let registry = args.session.indexes();
            let indexes = metadata
                .indexes
                .iter()
                .enumerate()
                .map(|(idx, spec)| {
                    let index_dtype = spec
                        .index_dtype
                        .as_ref()
                        .map(|dtype| DType::from_proto(dtype, args.session))
                        .transpose()?
                        .ok_or_else(|| {
                            vortex_err!("Index spec {} is missing its dtype", spec.id)
                        })?;
                    let id = IndexId::from(spec.id.as_str());

                    let partitioning = spec
                        .partition_len
                        .map(|partition_len| {
                            let partitioning = IndexPartitioning::new(
                                partition_len,
                                spec.partition_index_ends.clone(),
                                spec.declined_partitions.iter().copied().collect(),
                            );
                            partitioning.validate(
                                id,
                                args.row_count,
                                args.children.child_row_count(idx + 1),
                            )?;
                            Ok::<_, vortex_error::VortexError>(partitioning)
                        })
                        .transpose()?;

                    // An unknown kind degrades to an inert spec rather than failing the read: the
                    // child stays addressable so child counts and dtypes still line up, but nothing
                    // ever probes it.
                    Ok(IndexSpec {
                        id,
                        options: spec.options.as_slice().into(),
                        index_dtype,
                        partitioning,
                        vtable: registry.find(&id),
                    })
                })
                .collect::<VortexResult<Vec<_>>>()?;

            args.children.child(0, args.dtype)?;
            for (idx, spec) in indexes.iter().enumerate() {
                args.children.child(idx + 1, &spec.index_dtype)?;
            }

            Ok(IndexedData {
                indexes: indexes.into(),
            })
        })?;
        Ok(layout.into_layout())
    }
}
