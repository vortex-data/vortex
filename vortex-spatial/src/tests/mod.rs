// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! Integration tests for writing, reading, and converting spatial arrays.

mod linestring;
mod multilinestring;
mod multipoint;
mod multipolygon;
mod point;
mod polygon;
mod rect;
mod wkb;

use std::sync::Arc;
use std::sync::LazyLock;

use vortex_array::IntoArray;
use vortex_array::aggregate_fn::AggregateFnVTableExt;
use vortex_array::aggregate_fn::EmptyOptions;
use vortex_array::aggregate_fn::fns::null_count::NullCount;
use vortex_array::arrays::StructArray;
use vortex_array::dtype::FieldPath;
use vortex_array::dtype::Nullability;
use vortex_array::iter::ArrayIteratorAdapter;
use vortex_array::iter::ArrayIteratorExt;
use vortex_array::scalar::Scalar;
use vortex_array::stats::Precision;
use vortex_buffer::ByteBuffer;
use vortex_buffer::ByteBufferMut;
use vortex_edition::EDITION_DECLARATIONS;
use vortex_edition::EDITION_FAMILIES;
use vortex_edition::EditionSessionExt;
use vortex_edition::declarations::core::CORE_2026_08_3;
use vortex_error::VortexResult;
use vortex_error::vortex_err;
use vortex_file::OpenOptionsSessionExt;
use vortex_file::WriteOptionsSessionExt;
use vortex_io::runtime::Handle;
use vortex_io::runtime::single::block_on;
use vortex_io::session::RuntimeSessionExt;
use vortex_layout::layouts::chunked::writer::ChunkedLayoutStrategy;
use vortex_layout::layouts::flat::writer::FlatLayoutStrategy;
use vortex_session::VortexSession;

use crate::aggregate_fn::GeometryAabb;
use crate::extension::Rect;
use crate::extension::SpatialMetadata;
use crate::extension::box_storage_dtype;
use crate::extension::coordinate::Dimension;
use crate::test_harness::nullable_point_column;

/// A session with the spatial types and functions registered.
static SESSION: LazyLock<VortexSession> = LazyLock::new(crate::test_harness::spatial_session);

/// Set up a file I/O session with the core and spatial editions enabled.
pub(crate) fn spatial_file_session(handle: Handle) -> VortexResult<VortexSession> {
    let session = VortexSession::empty().with_handle(handle);
    for family in EDITION_FAMILIES {
        session.editions().declare_family(family)?;
    }
    for declaration in EDITION_DECLARATIONS {
        session.register_edition(declaration)?;
    }
    session.enable_edition(CORE_2026_08_3)?;
    vortex_file::register_default_encodings(&session);
    crate::initialize(&session);

    Ok(session)
}

#[test]
fn nested_file_bounds_span_batches() -> VortexResult<()> {
    block_on(|handle| async move {
        let session = spatial_file_session(handle)?;
        let batches = [
            vec![Some((10.0, 20.0)), None],
            vec![None],
            vec![Some((-10.0, 80.0)), Some((30.0, 40.0))],
        ]
        .into_iter()
        .map(|points| {
            let geom = nullable_point_column(points)?;
            let location = StructArray::from_fields(&[("geom", geom)])?.into_array();
            Ok(StructArray::from_fields(&[("location", location)])?.into_array())
        })
        .collect::<VortexResult<Vec<_>>>()?;
        let dtype = batches[0].dtype().clone();
        let stream =
            ArrayIteratorAdapter::new(dtype, batches.into_iter().map(Ok)).into_array_stream();

        let bounds = GeometryAabb.bind(EmptyOptions);
        let null_count = NullCount.bind(EmptyOptions);
        let mut buffer = ByteBufferMut::empty();
        session
            .write_options()
            .with_strategy(Arc::new(ChunkedLayoutStrategy::new(
                FlatLayoutStrategy::default(),
            )))
            .include_nested_statistics()
            .with_file_statistics(vec![bounds.clone(), null_count.clone()])
            .write(&mut buffer, stream)
            .await?;
        let file = session
            .open_options()
            .open_buffer(ByteBuffer::from(buffer))?;

        let path = FieldPath::from_name("location").push("geom");
        let (stats, _) = file
            .file_stats()
            .and_then(|stats| stats.get_by_path(&path))
            .ok_or_else(|| vortex_err!("missing geometry file statistics"))?;
        let expected = Scalar::extension::<Rect>(
            SpatialMetadata::default().with_dimension(Dimension::Xy),
            Scalar::struct_(
                box_storage_dtype(Dimension::Xy, Nullability::Nullable),
                vec![(-10.0).into(), 20.0.into(), 30.0.into(), 80.0.into()],
            ),
        );
        assert_eq!(stats.get(&bounds), Precision::exact(expected));
        assert_eq!(stats.get(&null_count), Precision::exact(Scalar::from(2u64)));

        Ok(())
    })
}
