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
use super::ListElementIndex;
use super::ListElementIndexMetadata;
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
    /// The layout's [`ListElementIndex`]. A reader uses it to find the element rows a run of
    /// lists can hold before it reads their offsets. Every list layout has one.
    #[prost(message, required, tag = "2")]
    index: ListElementIndexMetadata,
}

impl ListLayoutMetadata {
    /// Metadata for a list layout whose `offsets` child has integer type `offsets_ptype` and
    /// whose lists `index` maps to their elements.
    pub fn new(offsets_ptype: PType, index: &ListElementIndex) -> Self {
        Self {
            offsets_ptype: offsets_ptype as i32,
            index: index.encode(),
        }
    }

    /// The recorded index.
    fn get_element_index(&self) -> VortexResult<ListElementIndex> {
        ListElementIndex::decode(&self.index)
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
        let metadata = ListLayoutMetadata::new(layout.offsets_ptype, layout.element_index());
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
        let index = metadata.get_element_index()?;
        ListLayout::validate_index(&index, parts.row_count, elements.row_count())?;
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
    use vortex_error::VortexExpect;
    use vortex_error::VortexResult;
    use vortex_expr::root;
    use vortex_io::session::RuntimeSessionExt;
    use vortex_session::VortexSession;
    use vortex_session::registry::ReadContext;

    use super::List;
    use super::ListElementIndex;
    use super::ListElementIndexMetadata;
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

    /// Metadata for [`three_row_children`] with `u64` offsets.
    fn u64_offsets_metadata() -> Vec<u8> {
        ListLayoutMetadata::new(PType::U64, &ListElementIndex::trivial(3, 5)).encode_to_vec()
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

    /// The metadata bytes of a list, every field set.
    #[test]
    fn test_metadata_is_stable() -> VortexResult<()> {
        let children = || three_row_children(Nullability::NonNullable);
        let index = ListElementIndex::try_new(vec![0, 2, 3], vec![0, 4, 5])?;
        let layout = ListLayout::try_new(
            list_dtype(Nullability::NonNullable),
            children().remove(0),
            children().remove(1),
            None,
            index,
        )?
        .into_layout();
        check_metadata(
            "list.metadata",
            &LayoutPlugin::serialize(&List, layout.as_ref(), &SESSION)?.metadata,
        );
        Ok(())
    }

    /// The constructor rejects the children that reading a layout rejects.
    #[test]
    fn test_try_new_rejects_inconsistent_children() {
        let i32s = || DType::Primitive(PType::I32, Nullability::NonNullable);
        let u64s = || DType::Primitive(PType::U64, Nullability::NonNullable);
        let bools = |nullability| DType::Bool(nullability);
        // The elements, offsets and validity of three lists of five `i32` elements, each with
        // one of them wrong, and the lists that the index spans.
        let cases = [
            (i32s(), (0, u64s()), None, 0, "one more row than the list"),
            (
                i32s(),
                (4, u64s()),
                Some((2, bools(Nullability::NonNullable))),
                3,
                "validity row count",
            ),
            (
                DType::Primitive(PType::I64, Nullability::NonNullable),
                (4, u64s()),
                None,
                3,
                "element type of the list",
            ),
            (
                i32s(),
                (4, DType::Primitive(PType::F32, Nullability::NonNullable)),
                None,
                3,
                "non-nullable integers",
            ),
            (
                i32s(),
                (4, u64s()),
                Some((3, bools(Nullability::Nullable))),
                3,
                "non-nullable booleans",
            ),
        ];
        for (elements, (offsets_rows, offsets), validity, indexed_lists, message) in cases {
            let nullability = if validity.is_some() {
                Nullability::Nullable
            } else {
                Nullability::NonNullable
            };
            let result = ListLayout::try_new(
                list_dtype(nullability),
                flat(5, elements),
                flat(offsets_rows, offsets),
                validity.map(|(rows, dtype)| flat(rows, dtype)),
                ListElementIndex::trivial(indexed_lists, 5),
            );
            let err = result.err().vortex_expect("the children are inconsistent");
            assert!(err.to_string().contains(message), "{message}: {err}");
        }
    }

    /// An element index comes back as it was written.
    #[test]
    fn test_element_index_round_trips() -> VortexResult<()> {
        let dtype = list_dtype(Nullability::NonNullable);
        let children = || three_row_children(Nullability::NonNullable);
        let index = ListElementIndex::try_new(vec![0, 2, 3], vec![1, 4, 5])?;
        let layout = ListLayout::try_new(
            dtype.clone(),
            children().remove(0),
            children().remove(1),
            None,
            index.clone(),
        )?
        .into_layout();
        let metadata = LayoutPlugin::serialize(&List, layout.as_ref(), &SESSION)?.metadata;
        let read = deserialize(&SESSION, &dtype, 3, &metadata, children())?;
        assert_eq!(read.as_::<List>().element_index(), &index);
        Ok(())
    }

    /// The children are three lists of five elements.
    #[rstest]
    #[case::missing(ListElementIndexMetadata::default(), "start at list row zero")]
    #[case::short_of_the_lists(ListElementIndex::trivial(2, 5).encode(), "spans 2 lists of 3")]
    #[case::past_the_elements(ListElementIndex::trivial(3, 6).encode(), "element row 6 of 5")]
    fn test_deserialize_rejects_an_inconsistent_element_index(
        #[case] index: ListElementIndexMetadata,
        #[case] message: &str,
    ) {
        let metadata = ListLayoutMetadata {
            offsets_ptype: PType::U64 as i32,
            index,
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
            ..ListLayoutMetadata::new(PType::U64, &ListElementIndex::trivial(3, 5))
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
            ListLayoutMetadata::new(PType::U32, &ListElementIndex::trivial(3, 5))
                .get_offsets_ptype()?,
            PType::U32
        );
        Ok(())
    }

    #[test]
    fn test_deserialize_rejects_non_integer_offsets_ptype() {
        let metadata =
            ListLayoutMetadata::new(PType::F32, &ListElementIndex::trivial(3, 5)).encode_to_vec();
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
