// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

use rand::RngExt as _;
use rand::SeedableRng;
use rand::rngs::StdRng;
use rstest::rstest;
use vortex_array::ArrayRef;
use vortex_array::IntoArray;
use vortex_array::VortexSessionExecute;
use vortex_array::arrays::ChunkedArray;
use vortex_array::arrays::FixedSizeListArray;
use vortex_array::arrays::ListViewArray;
use vortex_array::arrays::NullArray;
use vortex_array::arrays::PrimitiveArray;
use vortex_array::arrays::RunEnd;
use vortex_array::arrays::runend::RunEndArraySlotsExt;
use vortex_array::assert_arrays_eq;
use vortex_array::stream::ArrayStreamExt;
use vortex_array::validity::Validity;
use vortex_buffer::ByteBufferMut;
use vortex_buffer::buffer;
use vortex_error::VortexResult;
use vortex_sparse::Sparse;
#[cfg(feature = "tensor")]
use vortex_tensor::vector::Vector;

use super::SESSION;
use super::map_array_from_rows;
use crate::OpenOptionsSessionExt;
use crate::VortexWriteOptions;
use crate::WriteOptionsSessionExt;

async fn write_and_read(
    array: &ArrayRef,
    options: VortexWriteOptions,
) -> VortexResult<(usize, ArrayRef)> {
    let mut buffer = ByteBufferMut::empty();
    options.write(&mut buffer, array.to_array_stream()).await?;
    let size = buffer.len();
    let rows = SESSION
        .open_options()
        .open_buffer(buffer)?
        .scan()?
        .into_array_stream()?
        .read_all()
        .await?;
    Ok((size, rows))
}

#[rstest]
#[case::small(3, 2, 1)]
#[case::wide(388_800, 2, 1)]
#[case::many_rows(3, 8192, 1)]
#[case::many_chunks(3, 8192, 128)]
#[tokio::test]
async fn present_lists_of_null_elements(
    #[case] width: u32,
    #[case] rows: usize,
    #[case] chunks: usize,
) -> VortexResult<()> {
    let rows_per_chunk = rows / chunks;
    let input = ChunkedArray::from_iter((0..chunks).map(|_| {
        FixedSizeListArray::new(
            NullArray::new(rows_per_chunk * width as usize).into_array(),
            width,
            Validity::AllValid,
            rows_per_chunk,
        )
        .into_array()
    }))
    .into_array();
    let (size, result) = write_and_read(&input, SESSION.write_options()).await?;
    assert!(
        size < 8192,
        "The file contains {size} bytes for {rows} lists of {width} elements."
    );
    // Each list contains only null elements. The data type gives the list width.
    // The parent validity shows which rows contain lists.
    assert_eq!(result.len(), rows);
    assert_eq!(result.dtype(), input.dtype());
    assert!(result.all_valid(&mut SESSION.create_execution_ctx())?);
    Ok(())
}

#[rstest]
#[case::same_rows(false)]
#[case::different_last_row(true)]
#[tokio::test]
async fn repeated_integer_lists(#[case] change_last_element: bool) -> VortexResult<()> {
    const WIDTH: u32 = 16_384;
    let input = ChunkedArray::from_iter((0..3).map(|chunk| {
        let values = (0..2 * WIDTH).map(|i| {
            if change_last_element && chunk == 2 && i == 2 * WIDTH - 1 {
                0
            } else {
                i % WIDTH
            }
        });
        FixedSizeListArray::new(
            PrimitiveArray::from_iter(values).into_array(),
            WIDTH,
            Validity::NonNullable,
            2,
        )
        .into_array()
    }))
    .into_array();
    let (size, result) = write_and_read(&input, SESSION.write_options()).await?;
    if !change_last_element {
        assert_eq!(result.as_::<RunEnd>().values().len(), 1);
        assert!(size < 16 * 1024, "The file contains {size} bytes.");
    }
    assert_arrays_eq!(result, input, &mut SESSION.create_execution_ctx());
    Ok(())
}

#[tokio::test]
async fn repeated_list_view_with_unreferenced_elements() -> VortexResult<()> {
    const WIDTH: u32 = 8192;
    let mut rng = StdRng::seed_from_u64(74);
    let mut ctx = SESSION.create_execution_ctx();
    let mut chunks = Vec::new();
    for offset in [32u32, 5000] {
        let visible = offset..offset + WIDTH;
        let elements = PrimitiveArray::from_iter((0..32_768).map(|i| {
            if visible.contains(&i) {
                i - offset
            } else {
                rng.random()
            }
        }));
        let list = ListViewArray::try_new(
            elements.into_array(),
            buffer![offset].into_array(),
            buffer![WIDTH].into_array(),
            Validity::NonNullable,
            &mut ctx,
        )?;
        chunks.push(
            FixedSizeListArray::new(list.into_array(), 1, Validity::NonNullable, 1).into_array(),
        );
    }
    let input = ChunkedArray::from_iter(chunks).into_array();
    let (size, result) = write_and_read(&input, SESSION.write_options()).await?;
    assert!(
        size < 16 * 1024,
        "The file contains {size} bytes for two views of the same sequence."
    );
    assert_arrays_eq!(result, input, &mut ctx);
    Ok(())
}

#[cfg(feature = "tensor")]
#[tokio::test]
async fn present_list_with_null_vector() -> VortexResult<()> {
    const WIDTH: u32 = 16_384;
    let mut rng = StdRng::seed_from_u64(29);
    let values = PrimitiveArray::from_iter((0..WIDTH).map(|_| rng.random::<f32>()));
    let storage = FixedSizeListArray::new(values.into_array(), WIDTH, Validity::AllInvalid, 1);
    let vectors = Vector::try_new_vector_array(storage.into_array())?;
    let input = FixedSizeListArray::new(vectors, 1, Validity::NonNullable, 1).into_array();

    let (size, result) = write_and_read(&input, SESSION.write_options()).await?;
    assert_eq!(result.dtype(), input.dtype());
    assert_eq!(result.len(), 1);
    let row = result.execute_scalar(0, &mut SESSION.create_execution_ctx())?;
    assert_eq!(row.as_list().element_values(), Some([None].as_slice()));
    assert!(
        size < 8192,
        "The file contains {size} bytes for one null vector."
    );
    Ok(())
}

#[rstest]
#[case::singleton(false)]
#[case::after_canonical_chunk(true)]
#[tokio::test]
async fn constant_sparse_maps(#[case] has_canonical_prefix: bool) -> VortexResult<()> {
    let mut ctx = SESSION.create_execution_ctx();
    let map = map_array_from_rows(&[Some(vec![(1, Some("one")), (2, None)])], false)?;
    let value = map.execute_scalar(0, &mut ctx)?;
    let sparse = Sparse::try_new(
        buffer![0u32].into_array(),
        map.clone(),
        1,
        value.clone(),
        &mut ctx,
    )?
    .into_array();
    let input = if has_canonical_prefix {
        ChunkedArray::from_iter([map, sparse]).into_array()
    } else {
        sparse
    };

    // The file writer cannot calculate `UncompressedSizeInBytes` for sparse maps.
    let options = SESSION.write_options().with_file_statistics(Vec::new());
    let (_, result) = write_and_read(&input, options).await?;
    assert_eq!(result.dtype(), value.dtype());
    assert_eq!(result.len(), input.len());
    for i in 0..result.len() {
        assert_eq!(result.execute_scalar(i, &mut ctx)?, value);
    }
    Ok(())
}
