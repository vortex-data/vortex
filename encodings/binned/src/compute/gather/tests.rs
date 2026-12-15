// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

use vortex_array::IntoArray;
use vortex_array::VortexSessionExecute;
use vortex_array::arrays::PrimitiveArray;
use vortex_array::arrays::dict::TakeExecute;
use vortex_array::arrays::filter::FilterKernel;
use vortex_array::arrays::slice::SliceReduce;
use vortex_array::assert_arrays_eq;
use vortex_array::validity::Validity;
use vortex_buffer::Buffer;
use vortex_error::VortexResult;
use vortex_mask::Mask;

use crate::Binned;
use crate::test_session;

#[test]
fn sparse_gather_on_sliced_blocks() -> VortexResult<()> {
    let session = test_session();
    let mut ctx = session.create_execution_ctx();
    let input = PrimitiveArray::new(
        Buffer::from_iter((0..40_003u64).map(|i| i * 197)),
        Validity::from_iter((0..40_003).map(|i| i % 7 != 0)),
    );
    let range = 9_001..40_003;
    let expected = input.as_array().slice(range.clone())?;
    let last = expected.len() - 1;
    // Isolated rows in interior blocks and the final partial quad exercise
    // single-residual reads alongside a dense first block.
    let mask = Mask::from_indices(expected.len(), [0, 1, 2, 9_004, 18_002, last]);
    let indices = PrimitiveArray::new(
        Buffer::from(vec![last as i64, 1, -1, 9_004, 0, 1, 18_002, 2]),
        Validity::from_iter([true, true, false, true, true, true, true, true]),
    )
    .into_array();
    for encoded in [
        Binned::encode(input.as_view(), &mut ctx)?,
        Binned::encode_pow2(input.as_view(), &mut ctx)?,
    ] {
        let sliced = Binned::slice(encoded.as_view(), range.clone())?.unwrap();
        let view = sliced.as_opt::<Binned>().unwrap();
        let filtered = Binned::filter(view, &mask, &mut ctx)?.unwrap();
        assert_arrays_eq!(filtered, expected.filter(mask.clone())?, &mut ctx);
        let taken = Binned::take(view, &indices, &mut ctx)?.unwrap();
        assert_arrays_eq!(taken, expected.take(indices.clone())?, &mut ctx);
        let bad = PrimitiveArray::from_iter([-1i64]).into_array();
        assert!(Binned::take(view, &bad, &mut ctx).is_err());
    }
    Ok(())
}
