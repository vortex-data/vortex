// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! [`LayoutPlugin`] implementation for [`List`]: the wire format of the layout.

use std::any::Any;

use prost::Message;
use vortex_array::dtype::DType;
use vortex_array::dtype::Nullability;
use vortex_array::dtype::PType;
use vortex_error::VortexResult;
use vortex_error::vortex_bail;
use vortex_error::vortex_ensure;
use vortex_error::vortex_ensure_eq;
use vortex_error::vortex_err;
use vortex_session::VortexSession;

use super::ELEMENTS_CHILD_INDEX;
use super::List;
use super::ListData;
use super::ListLayout;
use super::OFFSETS_CHILD_INDEX;
use super::VALIDITY_CHILD_INDEX;
use crate::DynLayout;
use crate::LayoutBuildContext;
use crate::LayoutDeserialization;
use crate::LayoutId;
use crate::LayoutPlugin;
use crate::LayoutRef;
use crate::LayoutSerialization;
use crate::VTable;
use crate::plan::physical::ElementIndex;

/// Serialized metadata for the `vortex.list` layout.
///
/// The children are `[elements, offsets]`, followed by a `validity` child exactly when the list
/// dtype is nullable, so every child's position depends only on the dtype:
///
/// - `elements` has the list's element dtype.
/// - `offsets` is a non-nullable integer column of `offsets_ptype` with one more row than the
///   list. Its values index into `elements`.
/// - `validity` is a non-nullable boolean column with one row per list, `true` for valid rows.
///
/// Readers require at least that many children and ignore any that follow. A later writer may
/// append a child under this ID only if reading without it still yields the same values, such as
/// a statistic or an index. A child or metadata field that changes the decoded values needs a new
/// layout ID. Nothing is located relative to the end of the children.
#[derive(prost::Message)]
pub struct ListLayoutMetadata {
    /// The integer [`PType`] of the `offsets` child.
    #[prost(int32, tag = "1")]
    offsets_ptype: i32,
    /// The lists an element index anchors, each as its distance from the one before, the first
    /// from list zero. Empty when the layout has no index.
    ///
    /// Anchor `i` says that the list `anchor_lists[..=i]` sum to starts at the element row
    /// `anchor_elements[..=i]` sum to, which is that list's stored offset. A reader uses the
    /// anchors to find the element rows a selection of lists can hold before it reads their
    /// offsets, and reads the same lists without them.
    #[prost(uint64, repeated, tag = "2")]
    anchor_lists: Vec<u64>,
    /// The element row each anchored list starts at, as its distance from the one before.
    #[prost(uint64, repeated, tag = "3")]
    anchor_elements: Vec<u64>,
}

impl ListLayoutMetadata {
    /// Metadata for a list layout whose `offsets` child has integer type `offsets_ptype`.
    pub fn new(offsets_ptype: PType) -> Self {
        Self {
            offsets_ptype: offsets_ptype as i32,
            anchor_lists: Vec::new(),
            anchor_elements: Vec::new(),
        }
    }

    /// Records `index` as the distances between its anchors.
    pub fn with_element_index(mut self, index: Option<&ElementIndex>) -> Self {
        if let Some(index) = index {
            self.anchor_lists = deltas(index.lists());
            self.anchor_elements = deltas(index.elements());
        }
        self
    }

    /// The recorded index of a list of `list_rows` lists and `element_rows` elements.
    fn get_element_index(
        &self,
        list_rows: u64,
        element_rows: u64,
    ) -> VortexResult<Option<ElementIndex>> {
        if self.anchor_lists.is_empty() && self.anchor_elements.is_empty() {
            return Ok(None);
        }
        Ok(Some(ElementIndex::try_new(
            running_sums(&self.anchor_lists)?,
            running_sums(&self.anchor_elements)?,
            list_rows,
            element_rows,
        )?))
    }

    fn get_offsets_ptype(&self) -> VortexResult<PType> {
        let ptype = PType::try_from(self.offsets_ptype).map_err(|_| {
            vortex_err!(
                "ListLayoutMetadata offsets_ptype must be a known PType, got {}",
                self.offsets_ptype
            )
        })?;
        vortex_ensure!(
            ptype.is_int(),
            "ListLayoutMetadata offsets_ptype must be an integer, got {ptype}"
        );
        Ok(ptype)
    }
}

fn deltas(values: &[u64]) -> Vec<u64> {
    let mut last = 0;
    values
        .iter()
        .map(|&value| {
            let delta = value - last;
            last = value;
            delta
        })
        .collect()
}

fn running_sums(deltas: &[u64]) -> VortexResult<Vec<u64>> {
    let mut sum = 0u64;
    deltas
        .iter()
        .map(|&delta| {
            sum = sum
                .checked_add(delta)
                .ok_or_else(|| vortex_err!("List element index overflows"))?;
            Ok(sum)
        })
        .collect()
}

impl LayoutPlugin for List {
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
        let metadata = ListLayoutMetadata::new(layout.offsets_ptype)
            .with_element_index(layout.element_index());
        Ok(LayoutSerialization {
            serialized_id: LayoutPlugin::id(self),
            metadata: metadata.encode_to_vec(),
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
        let metadata = ListLayoutMetadata::decode(parts.metadata)?;
        let offsets_ptype = metadata.get_offsets_ptype()?;
        let elements_dtype = parts
            .dtype
            .as_list_element_opt()
            .ok_or_else(|| vortex_err!("ListLayout requires a List dtype, got {}", parts.dtype))?;
        // Trailing children are reserved for ones that readers may ignore; see `ListLayoutMetadata`.
        let required_children = ListLayout::required_children(parts.dtype);
        vortex_ensure!(
            parts.children.nchildren() >= required_children,
            "ListLayout of dtype {} expects at least {required_children} children, got {}",
            parts.dtype,
            parts.children.nchildren()
        );
        let elements = parts.children.child(ELEMENTS_CHILD_INDEX, elements_dtype)?;
        let index = metadata.get_element_index(parts.row_count, elements.row_count())?;
        let offsets_dtype = DType::Primitive(offsets_ptype, Nullability::NonNullable);
        let offsets = parts.children.child(OFFSETS_CHILD_INDEX, &offsets_dtype)?;
        let offsets_row_count = parts.row_count.checked_add(1).ok_or_else(|| {
            vortex_err!(
                "ListLayout row count {} overflows its offsets row count",
                parts.row_count
            )
        })?;
        vortex_ensure_eq!(
            offsets.row_count(),
            offsets_row_count,
            "List offsets must have one more row than the list"
        );
        if parts.dtype.is_nullable() {
            let validity = parts
                .children
                .child(VALIDITY_CHILD_INDEX, &DType::Bool(Nullability::NonNullable))?;
            vortex_ensure_eq!(
                validity.row_count(),
                parts.row_count,
                "List validity row count does not match parent"
            );
        }
        Ok(parts.into_layout(
            self,
            ListData {
                offsets_ptype,
                index,
            },
        ))
    }

    fn is_indivisible(&self) -> bool {
        VTable::is_indivisible(self)
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use prost::Message;
    use rstest::rstest;
    use vortex_array::ArrayContext;
    use vortex_array::ArrayRef;
    use vortex_array::IntoArray;
    use vortex_array::MaskFuture;
    use vortex_array::VortexSessionExecute;
    use vortex_array::arrays::BoolArray;
    use vortex_array::arrays::ListArray;
    use vortex_array::assert_arrays_eq;
    use vortex_array::dtype::DType;
    use vortex_array::dtype::Nullability;
    use vortex_array::dtype::PType;
    use vortex_array::test_harness::check_metadata;
    use vortex_array::validity::Validity;
    use vortex_buffer::buffer;
    use vortex_error::VortexResult;
    use vortex_expr::root;
    use vortex_io::session::RuntimeSessionExt;
    use vortex_session::VortexSession;
    use vortex_session::registry::ReadContext;

    use super::ElementIndex;
    use super::List;
    use super::ListLayout;
    use super::ListLayoutMetadata;
    use crate::LayoutBuildContext;
    use crate::LayoutDeserialization;
    use crate::LayoutPlugin;
    use crate::LayoutReaderContext;
    use crate::LayoutRef;
    use crate::LayoutStrategy;
    use crate::layout_children;
    use crate::layouts::flat::FlatLayout;
    use crate::layouts::list::writer::ListLayoutStrategy;
    use crate::segments::SegmentId;
    use crate::segments::SegmentSource;
    use crate::segments::TestSegments;
    use crate::sequence::SequenceId;
    use crate::sequence::SequentialArrayStreamExt;
    use crate::test::SESSION;
    use crate::test::new_session;

    fn list_dtype(nullability: Nullability) -> DType {
        DType::List(
            Arc::new(DType::Primitive(PType::I32, Nullability::NonNullable)),
            nullability,
        )
    }

    fn u64_offsets_metadata() -> Vec<u8> {
        ListLayoutMetadata::new(PType::U64).encode_to_vec()
    }

    /// A flat layout that is only deserialized, never read.
    fn flat(row_count: u64, dtype: DType) -> LayoutRef {
        FlatLayout::new(row_count, dtype, SegmentId::from(0), ReadContext::new([])).into_layout()
    }

    /// Children for a three-row list of `i32` with five elements and `u64` offsets.
    fn three_row_children(nullability: Nullability) -> Vec<LayoutRef> {
        let mut children = vec![
            flat(5, DType::Primitive(PType::I32, Nullability::NonNullable)),
            flat(4, DType::Primitive(PType::U64, Nullability::NonNullable)),
        ];
        if nullability.is_nullable() {
            children.push(flat(3, DType::Bool(Nullability::NonNullable)));
        }
        children
    }

    fn deserialize(
        session: &VortexSession,
        dtype: &DType,
        row_count: u64,
        metadata: &[u8],
        children: Vec<LayoutRef>,
    ) -> VortexResult<LayoutRef> {
        let children = layout_children(children);
        let read_ctx = ReadContext::new([]);
        let build_ctx = LayoutBuildContext {
            session,
            array_read_ctx: &read_ctx,
        };
        LayoutPlugin::deserialize(
            &List,
            LayoutDeserialization {
                serialized_id: LayoutPlugin::id(&List),
                dtype,
                row_count,
                metadata,
                segment_ids: vec![],
                children: children.as_ref(),
            },
            &build_ctx,
        )
    }

    fn assert_deserialize_err(
        dtype: &DType,
        row_count: u64,
        metadata: &[u8],
        children: Vec<LayoutRef>,
        message: &str,
    ) {
        let result = deserialize(&SESSION, dtype, row_count, metadata, children);
        assert!(
            result
                .as_ref()
                .is_err_and(|err| err.to_string().contains(message)),
            "expected an error containing {message:?}, got {result:?}"
        );
    }

    fn list_array(nullability: Nullability) -> VortexResult<ArrayRef> {
        let validity = match nullability {
            Nullability::NonNullable => Validity::NonNullable,
            Nullability::Nullable => {
                Validity::Array(BoolArray::from_iter([true, false, true]).into_array())
            }
        };
        let mut ctx = SESSION.create_execution_ctx();
        Ok(ListArray::try_new(
            buffer![1i32, 2, 3, 4, 5].into_array(),
            buffer![0u32, 2, 4, 5].into_array(),
            validity,
            &mut ctx,
        )?
        .into_array())
    }

    async fn write(
        session: &VortexSession,
        array: ArrayRef,
    ) -> VortexResult<(Arc<dyn SegmentSource>, LayoutRef)> {
        let segments = Arc::new(TestSegments::default());
        let segment_source: Arc<dyn SegmentSource> = Arc::<TestSegments>::clone(&segments);
        let (ptr, eof) = SequenceId::root().split();
        let stream = array.to_array_stream().sequenced(ptr);
        let layout = ListLayoutStrategy::default()
            .write_stream(ArrayContext::empty().into(), segments, stream, eof, session)
            .await?;
        Ok((segment_source, layout))
    }

    async fn read_all(
        session: &VortexSession,
        layout: &LayoutRef,
        segments: Arc<dyn SegmentSource>,
    ) -> VortexResult<ArrayRef> {
        let reader =
            layout.new_reader("".into(), segments, session, &LayoutReaderContext::new())?;
        let row_count = layout.row_count();
        let expr = root().bind(reader.dtype())?;
        reader
            .projection_evaluation(
                &(0..row_count),
                &expr,
                MaskFuture::new_true(usize::try_from(row_count)?),
            )?
            .await
    }

    #[tokio::test]
    async fn test_verbose_tree_describes_the_layout_data() -> VortexResult<()> {
        let session = new_session().with_tokio();
        let (_segments, written) = write(&session, list_array(Nullability::NonNullable)?).await?;

        let tree = written.display_tree_verbose(true).to_string();
        assert!(
            tree.contains("metadata: offsets: "),
            "expected the list layout to describe its offsets, got:\n{tree}"
        );
        Ok(())
    }

    #[rstest]
    #[case::non_nullable(Nullability::NonNullable)]
    #[case::nullable(Nullability::Nullable)]
    #[tokio::test]
    async fn test_deserialize_round_trip(#[case] nullability: Nullability) -> VortexResult<()> {
        let session = new_session().with_tokio();
        let array = list_array(nullability)?;
        let (segments, written) = write(&session, array.clone()).await?;

        let layout = deserialize(
            &session,
            written.dtype(),
            written.row_count(),
            &LayoutPlugin::serialize(&List, written.as_ref(), &session)?.metadata,
            written.children()?,
        )?;
        assert_eq!(layout.nchildren(), written.nchildren());

        let read = read_all(&session, &layout, segments).await?;
        let mut ctx = session.create_execution_ctx();
        assert_arrays_eq!(read, array, &mut ctx);
        Ok(())
    }

    /// A later writer may append children that readers can ignore, such as an index.
    #[rstest]
    #[case::non_nullable(Nullability::NonNullable)]
    #[case::nullable(Nullability::Nullable)]
    #[tokio::test]
    async fn test_deserialize_ignores_trailing_children(
        #[case] nullability: Nullability,
    ) -> VortexResult<()> {
        let session = new_session().with_tokio();
        let array = list_array(nullability)?;
        let (segments, written) = write(&session, array.clone()).await?;

        let mut children = written.children()?;
        let required_children = children.len();
        children.push(flat(
            1,
            DType::Primitive(PType::U64, Nullability::NonNullable),
        ));
        let layout = deserialize(
            &session,
            written.dtype(),
            written.row_count(),
            &LayoutPlugin::serialize(&List, written.as_ref(), &session)?.metadata,
            children,
        )?;
        assert_eq!(layout.nchildren(), required_children + 1);
        assert_eq!(layout.children()?.len(), required_children);

        let read = read_all(&session, &layout, segments).await?;
        let mut ctx = session.create_execution_ctx();
        assert_arrays_eq!(read, array, &mut ctx);
        Ok(())
    }

    /// The metadata bytes of a list with an element index, every field set.
    #[test]
    fn test_metadata_is_stable() -> VortexResult<()> {
        let children = || three_row_children(Nullability::NonNullable);
        let index = ElementIndex::try_new(vec![0, 2, 3], vec![0, 4, 5], 3, 5)?;
        let layout = ListLayout::new_indexed(
            list_dtype(Nullability::NonNullable),
            children().remove(0),
            children().remove(1),
            None,
            Some(index),
        )
        .into_layout();
        check_metadata(
            "list.metadata",
            &LayoutPlugin::serialize(&List, layout.as_ref(), &SESSION)?.metadata,
        );
        Ok(())
    }

    /// An element index comes back as it was written, and a layout written without one has
    /// none. A reader that does not know the index fields reads the same metadata.
    #[test]
    fn test_element_index_round_trips() -> VortexResult<()> {
        let dtype = list_dtype(Nullability::NonNullable);
        let children = || three_row_children(Nullability::NonNullable);
        let index = ElementIndex::try_new(vec![0, 2, 3], vec![0, 4, 5], 3, 5)?;
        let layout = ListLayout::new_indexed(
            dtype.clone(),
            children().remove(0),
            children().remove(1),
            None,
            Some(index.clone()),
        )
        .into_layout();
        let metadata = LayoutPlugin::serialize(&List, layout.as_ref(), &SESSION)?.metadata;
        let read = deserialize(&SESSION, &dtype, 3, &metadata, children())?;
        assert_eq!(read.as_::<List>().element_index(), Some(&index));

        let plain = deserialize(&SESSION, &dtype, 3, &u64_offsets_metadata(), children())?;
        assert_eq!(plain.as_::<List>().element_index(), None);

        #[derive(prost::Message)]
        struct WithoutIndex {
            #[prost(int32, tag = "1")]
            offsets_ptype: i32,
        }
        assert_eq!(
            WithoutIndex::decode(metadata.as_slice())?.offsets_ptype,
            PType::U64 as i32
        );
        Ok(())
    }

    #[rstest]
    #[case::past_the_lists(vec![0, 4], vec![0, 5], "anchors list 4 of 3")]
    #[case::past_the_elements(vec![0, 2], vec![0, 6], "anchors element row 6 of 5")]
    #[case::unpaired(vec![0, 2], vec![0], "one element row per anchored list")]
    #[case::repeated_list(vec![0, 0], vec![0, 1], "strictly increase")]
    #[case::overflow(vec![0, 1], vec![u64::MAX, 1], "overflows")]
    fn test_deserialize_rejects_an_inconsistent_element_index(
        #[case] anchor_lists: Vec<u64>,
        #[case] anchor_elements: Vec<u64>,
        #[case] message: &str,
    ) {
        let metadata = ListLayoutMetadata {
            offsets_ptype: PType::U64 as i32,
            anchor_lists,
            anchor_elements,
        }
        .encode_to_vec();
        assert_deserialize_err(
            &list_dtype(Nullability::NonNullable),
            3,
            &metadata,
            three_row_children(Nullability::NonNullable),
            message,
        );
    }

    #[test]
    fn test_deserialize_rejects_unknown_offsets_ptype() -> VortexResult<()> {
        let metadata = ListLayoutMetadata {
            offsets_ptype: 11,
            anchor_lists: Vec::new(),
            anchor_elements: Vec::new(),
        }
        .encode_to_vec();
        assert_deserialize_err(
            &list_dtype(Nullability::NonNullable),
            3,
            &metadata,
            three_row_children(Nullability::NonNullable),
            "ListLayoutMetadata offsets_ptype must be a known PType, got 11",
        );

        assert_eq!(
            ListLayoutMetadata::new(PType::U32).get_offsets_ptype()?,
            PType::U32
        );
        Ok(())
    }

    #[test]
    fn test_deserialize_rejects_non_integer_offsets_ptype() {
        let metadata = ListLayoutMetadata::new(PType::F32).encode_to_vec();
        let mut children = three_row_children(Nullability::NonNullable);
        children[1] = flat(4, DType::Primitive(PType::F32, Nullability::NonNullable));
        assert_deserialize_err(
            &list_dtype(Nullability::NonNullable),
            3,
            &metadata,
            children,
            "ListLayoutMetadata offsets_ptype must be an integer, got f32",
        );
    }

    #[test]
    fn test_deserialize_rejects_non_list_dtype() {
        assert_deserialize_err(
            &DType::Primitive(PType::I32, Nullability::NonNullable),
            3,
            &u64_offsets_metadata(),
            three_row_children(Nullability::NonNullable),
            "ListLayout requires a List dtype",
        );
    }

    #[rstest]
    #[case::non_nullable_without_offsets(Nullability::NonNullable, 1)]
    #[case::nullable_without_validity(Nullability::Nullable, 2)]
    fn test_deserialize_rejects_missing_children(
        #[case] nullability: Nullability,
        #[case] nchildren: usize,
    ) {
        let mut children = three_row_children(nullability);
        children.truncate(nchildren);
        assert_deserialize_err(
            &list_dtype(nullability),
            3,
            &u64_offsets_metadata(),
            children,
            "expects at least",
        );
    }

    #[rstest]
    #[case::elements(0, DType::Primitive(PType::I64, Nullability::NonNullable))]
    #[case::offsets_other_than_metadata(1, DType::Primitive(PType::U32, Nullability::NonNullable))]
    #[case::nullable_validity(2, DType::Bool(Nullability::Nullable))]
    fn test_deserialize_rejects_wrong_child_dtype(#[case] idx: usize, #[case] dtype: DType) {
        let mut children = three_row_children(Nullability::Nullable);
        let row_count = children[idx].row_count();
        children[idx] = flat(row_count, dtype);
        assert_deserialize_err(
            &list_dtype(Nullability::Nullable),
            3,
            &u64_offsets_metadata(),
            children,
            "Child dtype mismatch",
        );
    }

    /// The children hold four offsets, which only fit a three-row list.
    #[rstest]
    #[case::too_few_offsets(4, "List offsets must have one more row than the list")]
    #[case::too_many_offsets(2, "List offsets must have one more row than the list")]
    #[case::overflow(u64::MAX, "overflows its offsets row count")]
    fn test_deserialize_rejects_offsets_row_count(#[case] row_count: u64, #[case] message: &str) {
        assert_deserialize_err(
            &list_dtype(Nullability::NonNullable),
            row_count,
            &u64_offsets_metadata(),
            three_row_children(Nullability::NonNullable),
            message,
        );
    }

    #[test]
    fn test_deserialize_rejects_validity_row_count() {
        let mut children = three_row_children(Nullability::Nullable);
        children[2] = flat(2, DType::Bool(Nullability::NonNullable));
        assert_deserialize_err(
            &list_dtype(Nullability::Nullable),
            3,
            &u64_offsets_metadata(),
            children,
            "List validity row count does not match parent",
        );
    }
}
