// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

use vortex_array::IntoArray;
use vortex_array::VortexSessionExecute;
use vortex_array::arrays::ConstantArray;
use vortex_array::arrays::PrimitiveArray;
use vortex_array::arrays::slice::SliceReduce;
use vortex_array::assert_arrays_eq;
use vortex_array::builtins::ArrayBuiltins;
use vortex_array::scalar::Scalar;
use vortex_array::scalar_fn::builtin::compare::CompareKernel;
use vortex_array::scalar_fn::builtin::operators::CompareMode;
use vortex_array::scalar_fn::builtin::operators::CompareOperator;
use vortex_array::validity::Validity;
use vortex_buffer::Buffer;
use vortex_error::VortexResult;
use vortex_pivco::ByteOptions;

use crate::Binned;
use crate::test_session;

#[test]
fn compare_sliced_boundary_bins_without_fallback() -> VortexResult<()> {
    use CompareOperator::Eq;
    use CompareOperator::Gt;
    use CompareOperator::Gte;
    use CompareOperator::Lt;
    use CompareOperator::Lte;
    use CompareOperator::NotEq;

    let session = test_session();
    let mut ctx = session.create_execution_ctx();
    let values = [0i32, 1, 2, 4, 5, 7, 127, 1023, 1024, 1025, 65_537];
    let input = PrimitiveArray::new(
        Buffer::from_iter(values.into_iter().cycle().take(19003).enumerate().map(
            |(i, v)| match i {
                8293 | 16383 | 16384 | 18996 => 524_289,
                _ => v,
            },
        )),
        Validity::from_iter((0..19003).map(|i| i % 9 != 0)),
    );
    let opts = ByteOptions::op_pha().with_block_size(8192);
    let expected = input.as_array().slice(8291..18997)?;
    for encoded in [
        Binned::encode_with_options(input.as_view(), opts, &mut ctx)?,
        Binned::encode_pow2_with_options(input.as_view(), opts, &mut ctx)?,
    ] {
        let sliced = Binned::slice(encoded.as_view(), 8291..18997)?.unwrap();
        for value in [
            -1i32, 0, 1, 4, 5, 6, 7, 1025, 65_537, 100_000, 524_289, 524_290,
        ] {
            let rhs = ConstantArray::new(Scalar::from(value), sliced.len()).into_array();
            for op in [Eq, NotEq, Lt, Lte, Gt, Gte] {
                let actual =
                    Binned::compare(sliced.as_opt::<Binned>().unwrap(), &rhs, op, &mut ctx)?
                        .unwrap();
                let want = expected.compare(rhs.clone(), op, CompareMode::TOTAL_ORDER)?;
                assert_arrays_eq!(actual, want, &mut ctx);
            }
        }
    }
    Ok(())
}
