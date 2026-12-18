// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! A Variant layout stores two row-aligned children: core Variant storage and shredded values.
//!
//! The struct writer splits a shredded struct into a column per field. When a chunk's shredded
//! values are complete, a typed extraction can read the selected column directly. The writer
//! carries the Variant's SQL nulls on a complete shredded child so the extraction preserves them.
//!
//! The shredded child's [`DType`] is stored out-of-band in the layout's single segment as a
//! FlatBuffer, keeping layout footer metadata compact when shredded schemas are wide or deep.
//!
//! **Note**: this is an unstable and experimental format that is expected to change. Using it may
//! lead to unreadable files in the future.

mod reader;
mod sample;
#[cfg(test)]
mod tests;
pub mod writer;

use std::any::Any;
use std::fmt::Display;
use std::fmt::Formatter;
use std::sync::Arc;
use std::sync::OnceLock;

use futures::future::try_join_all;
use prost::Message;
use reader::VariantReader;
use vortex_array::dtype::DType;
use vortex_array::dtype::FieldMask;
use vortex_array::dtype::Nullability;
use vortex_array::expr::BoundExpression;
use vortex_array::flatbuffers::FlatBuffer;
use vortex_error::VortexExpect;
use vortex_error::VortexResult;
use vortex_error::vortex_bail;
use vortex_error::vortex_ensure;
use vortex_error::vortex_ensure_eq;
use vortex_error::vortex_err;
use vortex_error::vortex_panic;
use vortex_expr::ScalarFnExprExt;
use vortex_expr::get_item;
use vortex_expr::root;
use vortex_functions::variant_pack::VariantPack;
use vortex_functions::variant_pack::VariantPackOptions;
use vortex_session::VortexSession;
use vortex_session::registry::CachedId;
use vortex_utils::aliases::hash_map::HashMap;
pub use writer::VariantStrategy;

use crate::DynLayout;
use crate::Layout;
use crate::LayoutBuildContext;
use crate::LayoutChildType;
use crate::LayoutDeserialization;
use crate::LayoutId;
use crate::LayoutParts;
use crate::LayoutPlugin;
use crate::LayoutReaderContext;
use crate::LayoutReaderRef;
use crate::LayoutRef;
use crate::LayoutSerialization;
use crate::VTable;
use crate::layout_children;
use crate::layouts::chunked::ChunkedLayout;
use crate::layouts::columnar::ColumnarReader;
use crate::layouts::columnar::Columns;
use crate::layouts::columnar::validate_child_rows;
use crate::layouts::struct_::Struct;
use crate::layouts::struct_::StructLayout;
use crate::plan::physical::EvalPlan;
use crate::plan::physical::PlanRef;
use crate::segments::SegmentId;
use crate::segments::SegmentSource;

/// Name of the field of the stored struct that holds the core storage.
pub(crate) const CORE: &str = "core";

/// Name of the field of the stored struct that holds the shredded child.
pub(crate) const SHREDDED: &str = "shredded";

fn storage_dtype(dtype: &DType, shredded: DType) -> DType {
    DType::struct_(
        [(CORE, dtype.clone()), (SHREDDED, shredded)],
        Nullability::NonNullable,
    )
}

/// Column schema and completeness for a shredded Variant chunk.
#[derive(Clone, Debug)]
pub struct VariantData {
    /// Cached dtype of the stored struct (`{ core, shredded }`), populated eagerly on write
    /// and lazily once the shredded dtype segment is fetched on read.
    storage_dtype: Arc<OnceLock<DType>>,
    metadata: VariantLayoutMetadata,
}

impl Display for VariantData {
    fn fmt(&self, f: &mut Formatter<'_>) -> std::fmt::Result {
        match self.storage_dtype.get() {
            Some(storage) => write!(f, "complete={}, storage={storage}", self.metadata.complete),
            None => write!(f, "complete={}", self.metadata.complete),
        }
    }
}

impl VariantData {
    /// Stores a Variant of `dtype`, shredded as `shredded`.
    ///
    /// # Errors
    ///
    /// Returns an error if `dtype` is not a Variant.
    fn try_new(dtype: &DType, shredded: DType, complete: bool) -> VortexResult<Self> {
        vortex_ensure!(
            dtype.is_variant(),
            "Variant layout requires a Variant dtype, found {dtype}"
        );
        let metadata = VariantLayoutMetadata { complete };
        let storage = OnceLock::from(storage_dtype(dtype, shredded));
        Ok(Self {
            storage_dtype: Arc::new(storage),
            metadata,
        })
    }

    fn deserialize(metadata: &VariantLayoutMetadata) -> Self {
        Self {
            storage_dtype: Arc::new(OnceLock::new()),
            metadata: metadata.clone(),
        }
    }

    /// The Variant, as an expression over the stored struct.
    fn projection(&self) -> VortexResult<BoundExpression> {
        let storage = self
            .storage_dtype
            .get()
            .ok_or_else(|| vortex_err!("Variant layout shredded dtype has not been loaded"))?;
        let mut options = VariantPackOptions::new(self.metadata.complete);
        let fields = storage.as_struct_fields();
        let core_nullable = fields
            .field_by_index(0)
            .is_some_and(|dtype| dtype.is_nullable());
        let shredded_nullable = fields
            .field_by_index(1)
            .is_some_and(|dtype| dtype.is_nullable());
        if self.metadata.complete && core_nullable && shredded_nullable {
            options = options.with_masked_shredded();
        }
        VariantPack
            .new_expr(
                options,
                [get_item(CORE, root()), get_item(SHREDDED, root())],
            )
            .bind(storage)
    }
}

/// Serialized metadata of `vortex.variant`.
///
/// The layout has two required children, `core` (unshredded / residual Variant values) followed by
/// `shredded` (typed columns extracted from the Variant), and a single segment holding the
/// `shredded` child's [`DType`] as a FlatBuffer (`vortex.dtype.DType`).
///
/// When `complete` is `true`, `core` holds no residual values for any path in `shredded`, and when
/// both the Variant and `shredded` are nullable every SQL-null row in `core` is also null in
/// `shredded`, so typed extractions can read `shredded` directly without touching `core`.
#[derive(Clone, prost::Message)]
pub struct VariantLayoutMetadata {
    /// Whether `core` holds no residual values for any path in `shredded` (and, when both the
    /// Variant and `shredded` are nullable, `shredded` already carries `core`'s SQL nulls).
    #[prost(bool, tag = "1")]
    complete: bool,
}

/// Layout vtable for a shredded Variant.
#[derive(Clone, Debug)]
pub struct Variant;

/// A Variant reconstructed from its core and shredded columns.
pub type VariantLayout = Layout<Variant>;

impl VTable for Variant {
    type LayoutData = VariantData;

    fn id(&self) -> LayoutId {
        static ID: CachedId = CachedId::new("vortex.variant");
        *ID
    }

    fn nslots(_layout: &VariantLayout) -> usize {
        3
    }

    fn slot_to_child(_layout: &VariantLayout, slot: usize) -> Option<usize> {
        match slot {
            1 => Some(0),
            2 => Some(1),
            _ => None,
        }
    }

    fn child_dtype(layout: &VariantLayout, slot: usize) -> VortexResult<DType> {
        match slot {
            0 => Ok(DType::Bool(Nullability::NonNullable)),
            1 => Ok(layout.dtype().clone()),
            2 => layout.shredded_dtype().ok_or_else(|| {
                vortex_err!(
                    "Variant layout shredded dtype segment {} has not been loaded",
                    layout.shredded_dtype_segment()
                )
            }),
            _ => vortex_bail!("Missing field {}", slot - 1),
        }
    }

    fn child_type(_layout: &VariantLayout, slot: usize) -> LayoutChildType {
        match slot {
            0 => LayoutChildType::Auxiliary("validity".into()),
            1 => LayoutChildType::Field(CORE.into()),
            2 => LayoutChildType::Field(SHREDDED.into()),
            _ => vortex_panic!("Variant layout slot {slot} out of bounds"),
        }
    }

    fn new_reader(
        layout: &VariantLayout,
        name: Arc<str>,
        segment_source: Arc<dyn SegmentSource>,
        session: &VortexSession,
        ctx: &LayoutReaderContext,
    ) -> VortexResult<LayoutReaderRef> {
        if let Some(storage) = layout.data().storage_dtype.get() {
            return Ok(Arc::new(ColumnarReader::try_new(
                layout,
                storage,
                Some(layout.data().projection()?),
                name,
                segment_source,
                session,
                ctx,
            )?));
        }
        Ok(Arc::new(VariantReader::new(
            layout.clone(),
            name,
            segment_source,
            session.clone(),
            ctx.clone(),
        )))
    }

    fn new_plan(layout: &VariantLayout) -> VortexResult<PlanRef> {
        let storage = layout.data().storage_dtype.get().ok_or_else(|| {
            vortex_err!(
                "Variant layout shredded dtype segment {} has not been loaded",
                layout.shredded_dtype_segment()
            )
        })?;
        let columns = Columns::of(storage).pack_plan(&layout.to_layout());
        Ok(EvalPlan::try_new(layout.data().projection()?, columns)?.into_plan())
    }
}

impl VariantLayout {
    /// Combine the core and shredded columns of consecutive storage writers in row order.
    fn from_storage<'a>(
        dtype: DType,
        shredded: DType,
        shredded_dtype_segment: SegmentId,
        storage: impl ExactSizeIterator<Item = &'a LayoutRef>,
        complete: bool,
    ) -> VortexResult<Self> {
        let data = VariantData::try_new(&dtype, shredded.clone(), complete)?;
        let expected_storage = data
            .storage_dtype
            .get()
            .vortex_expect("VariantData::try_new initializes storage_dtype");
        let mut parts = storage.map(|layout| {
            let part = layout.as_opt::<Struct>().ok_or_else(|| {
                vortex_err!("Variant storage writer must produce a struct layout")
            })?;
            vortex_ensure_eq!(
                part.dtype(),
                expected_storage,
                "Variant storage columns have unexpected names or dtypes"
            );
            Ok(part)
        });
        let first = parts
            .next()
            .ok_or_else(|| vortex_err!("Variant layout needs at least one storage layout"))??;
        let mut rows = first.row_count();
        let children = if parts.len() == 0 {
            Arc::clone(first.children())
        } else {
            let mut cores = vec![first.children().child(0, &dtype)?];
            let mut typed = vec![first.children().child(1, &shredded)?];
            for part in parts {
                let part = part?;
                rows += part.row_count();
                cores.push(part.children().child(0, &dtype)?);
                typed.push(part.children().child(1, &shredded)?);
            }
            layout_children(vec![
                ChunkedLayout::from_chunks(dtype.clone(), cores),
                ChunkedLayout::from_chunks(shredded, typed),
            ])
        };
        Ok(LayoutParts::new(
            Variant,
            dtype,
            rows,
            vec![shredded_dtype_segment],
            children,
            data,
        )
        .into_typed())
    }

    /// Returns the segment ID storing the shredded child's FlatBuffer [`DType`].
    pub fn shredded_dtype_segment(&self) -> SegmentId {
        self.segment_ids()[0]
    }

    /// Returns the shredded child's [`DType`] if already loaded in memory.
    pub fn shredded_dtype(&self) -> Option<DType> {
        self.data()
            .storage_dtype
            .get()
            .and_then(|storage| storage.as_struct_fields().field_by_index(1))
    }

    /// Fetches and caches the shredded child's [`DType`] from its segment if not already loaded.
    pub async fn load_shredded_dtype(
        &self,
        segment_source: &dyn SegmentSource,
        session: &VortexSession,
    ) -> VortexResult<DType> {
        let storage = self.load_storage_dtype(segment_source, session).await?;
        Ok(storage
            .as_struct_fields()
            .field_by_index(1)
            .vortex_expect("Variant storage struct always has shredded field"))
    }

    pub(crate) async fn load_storage_dtype(
        &self,
        segment_source: &dyn SegmentSource,
        session: &VortexSession,
    ) -> VortexResult<&DType> {
        if let Some(storage) = self.data().storage_dtype.get() {
            return Ok(storage);
        }
        let buffer = segment_source
            .request(self.shredded_dtype_segment())
            .await?
            .into_host()
            .await;
        let shredded = DType::from_flatbuffer(FlatBuffer::align_from(buffer), session)
            .map_err(|e| vortex_err!("invalid shredded dtype in Variant layout: {e}"))?;
        let storage = storage_dtype(self.dtype(), shredded);
        Ok(self.data().storage_dtype.get_or_init(|| storage))
    }
}

impl LayoutPlugin for Variant {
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
        Ok(LayoutSerialization {
            serialized_id: LayoutPlugin::id(self),
            metadata: layout.data().metadata.encode_to_vec(),
        })
    }

    fn deserialize(
        &self,
        parts: LayoutDeserialization<'_>,
        _ctx: &LayoutBuildContext<'_>,
    ) -> VortexResult<LayoutRef> {
        vortex_ensure_eq!(
            parts.serialized_id,
            LayoutPlugin::id(self),
            "{} plugin does not recognize the serialized ID",
            LayoutPlugin::id(self)
        );
        vortex_ensure!(
            parts.dtype.is_variant(),
            "Variant layout requires a Variant dtype, found {}",
            parts.dtype
        );
        vortex_ensure!(
            parts.children.nchildren() >= 2,
            "Variant layout needs core and shredded children"
        );
        vortex_ensure!(
            parts.segment_ids.len() == 1,
            "Variant layout requires a single shredded dtype segment, found {}",
            parts.segment_ids.len()
        );
        validate_child_rows(&parts, 2)?;
        let metadata = VariantLayoutMetadata::decode(parts.metadata)
            .map_err(|e| vortex_err!("invalid Variant layout metadata: {e}"))?;
        let data = VariantData::deserialize(&metadata);
        Ok(parts.into_layout(self, data))
    }

    fn is_indivisible(&self) -> bool {
        false
    }
}

/// Returns whether `dtype` is or contains a [`DType::Variant`] at any depth.
pub(crate) fn contains_variant(dtype: &DType) -> bool {
    match dtype {
        DType::Variant(_) => true,
        DType::Struct(fields, _) => fields.fields().any(|field| contains_variant(&field)),
        DType::List(element, _) | DType::FixedSizeList(element, ..) => contains_variant(element),
        DType::Map(map, _) => contains_variant(&map.entries_dtype()),
        DType::Union(variants, _) => variants.variants().any(|child| contains_variant(&child)),
        DType::Extension(ext) => contains_variant(ext.storage_dtype()),
        _ => false,
    }
}

/// Loads every shredded dtype segment reachable under `layout` for `field_mask` in parallel
/// breadth-first waves, so subsequent synchronous planning (`Layout::new_plan`) needs no IO.
pub(crate) async fn load_variant_dtypes(
    layout: &LayoutRef,
    field_mask: &[FieldMask],
    segment_source: &dyn SegmentSource,
    session: &VortexSession,
) -> VortexResult<()> {
    if !contains_variant(layout.dtype()) || field_mask.is_empty() {
        return Ok(());
    }
    let mut frontier = vec![(Arc::clone(layout), field_mask.to_vec())];
    while !frontier.is_empty() {
        let mut to_load: Vec<VariantLayout> = Vec::new();
        let mut next: Vec<(LayoutRef, Vec<FieldMask>)> = Vec::new();
        let mut stack = frontier;
        while let Some((node, masks)) = stack.pop() {
            if !contains_variant(node.dtype()) || masks.is_empty() {
                continue;
            }
            if let Some(variant) = node.as_opt::<Variant>() {
                if variant.shredded_dtype().is_some() {
                    if let Some(shredded) = variant.slot(2)?
                        && contains_variant(shredded.dtype())
                    {
                        stack.push((shredded, vec![FieldMask::All]));
                    }
                } else {
                    to_load.push(variant.clone());
                }
                continue;
            }
            if let Some(struct_layout) = node.as_opt::<Struct>() {
                let mut by_field: HashMap<usize, Vec<FieldMask>> = HashMap::default();
                struct_layout.matching_fields(&masks, |child_mask, idx| {
                    by_field.entry(idx).or_default().push(child_mask);
                    Ok(())
                })?;
                for (idx, child_masks) in by_field {
                    let field_dtype = struct_layout
                        .struct_fields()
                        .field_by_index(idx)
                        .vortex_expect("struct field index in bounds");
                    if contains_variant(&field_dtype)
                        && let Some(child) = struct_layout.slot(StructLayout::field_slot(idx))?
                    {
                        stack.push((child, child_masks));
                    }
                }
                continue;
            }
            for slot in 0..node.nslots() {
                if node.slot_type(slot).is_none() {
                    continue;
                }
                if let Some(child) = node.slot(slot)?
                    && contains_variant(child.dtype())
                {
                    let child_masks = if node.dtype().is_list() || node.dtype().is_extension() {
                        vec![FieldMask::All]
                    } else {
                        masks.clone()
                    };
                    stack.push((child, child_masks));
                }
            }
        }
        if to_load.is_empty() {
            break;
        }
        try_join_all(
            to_load
                .iter()
                .map(|variant| variant.load_storage_dtype(segment_source, session)),
        )
        .await?;
        for variant in to_load {
            if let Some(shredded) = variant.slot(2)?
                && contains_variant(shredded.dtype())
            {
                next.push((shredded, vec![FieldMask::All]));
            }
        }
        frontier = next;
    }
    Ok(())
}
