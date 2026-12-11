// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

use std::ops::Range;

use rstest::rstest;
use vortex_buffer::buffer;
use vortex_error::VortexResult;
use vortex_session::VortexSession;

use crate::ArrayRef;
use crate::ExecutionCtx;
use crate::IntoArray;
use crate::VortexSessionExecute;
use crate::arrays::ConstantArray;
use crate::arrays::DictArray;
use crate::arrays::Patched;
use crate::arrays::PrimitiveArray;
use crate::arrays::VarBinViewArray;
use crate::assert_arrays_eq;
use crate::dtype::Nullability::Nullable;
use crate::optimizer::ArrayOptimizer;
use crate::optimizer::kernels::ArrayKernelsExt;
use crate::patches::Patches;
use crate::scalar::Scalar;

const LEN: usize = 2100;
/// Positions in three patch chunks, so slices start partway into a chunk.
const POSITIONS: [u32; 3] = [1, 1030, 2090];

fn patched_codes(
    inner: ArrayRef,
    patch_codes: &[Option<u8>],
    ctx: &mut ExecutionCtx,
) -> VortexResult<ArrayRef> {
    let patches = Patches::new(
        inner.len(),
        0,
        buffer![1u32, 1030, 2090].into_array(),
        PrimitiveArray::from_option_iter(patch_codes.iter().copied()).into_array(),
        None,
        ctx,
    )?;
    Ok(Patched::from_array_and_patches(inner, &patches, ctx)?.into_array())
}

#[rstest]
#[case([Some(0u8), Some(0), Some(1)])]
#[case([Some(1u8), None, Some(0)])]
#[case([None, None, None])]
fn constant_codes_with_patches(
    #[case] patch_codes: [Option<u8>; 3],
    #[values(None, Some(1u8))] fill: Option<u8>,
    #[values(false, true)] sliced: bool,
) -> VortexResult<()> {
    let session = VortexSession::empty();
    let mut ctx = session.create_execution_ctx();

    let fill_scalar = fill.map_or_else(Scalar::null_native::<u8>, |code| {
        Scalar::primitive(code, Nullable)
    });
    let inner = ConstantArray::new(fill_scalar, LEN).into_array();
    let codes = patched_codes(inner, &patch_codes, &mut ctx)?;

    let range = if sliced { 2..2095 } else { 0..LEN };
    let codes = codes.slice(range.clone())?;
    let values = PrimitiveArray::from_option_iter([Some(10i32), None]).into_array();
    let dict = DictArray::try_new(codes, values)?.into_array();

    let reduced = if sliced {
        dict.clone().execute_until::<Patched>(&mut ctx)?
    } else {
        dict.optimize_ctx(&session)?
    };
    assert!(reduced.is::<Patched>(), "{}", reduced.display_tree());

    let lookup = |code: Option<u8>| code.and_then(|code| [Some(10i32), None][usize::from(code)]);
    let mut expected = vec![lookup(fill); LEN];
    for (position, code) in POSITIONS.into_iter().zip(patch_codes) {
        expected[position as usize] = lookup(code);
    }
    let expected = PrimitiveArray::from_option_iter(expected[range].iter().copied());

    assert_arrays_eq!(reduced, expected, &mut ctx);
    assert_arrays_eq!(dict, expected, &mut ctx);
    Ok(())
}

#[test]
fn primitive_base_codes() -> VortexResult<()> {
    let session = VortexSession::empty();
    let mut ctx = session.create_execution_ctx();

    let inner = PrimitiveArray::from_option_iter((0..LEN).map(|i| u8::try_from(i % 3).ok()));
    let codes = patched_codes(inner.into_array(), &[Some(3), None, Some(0)], &mut ctx)?;
    let dict = DictArray::try_new(codes, buffer![10i64, 20, 30, 40].into_array())?.into_array();

    let reduced = dict.optimize_ctx(&session)?;
    assert!(reduced.is::<Patched>(), "{}", reduced.display_tree());

    let expected = PrimitiveArray::from_option_iter((0..LEN).map(|i| match i {
        1 => Some(40i64),
        1030 => None,
        2090 => Some(10),
        _ => Some([10, 20, 30][i % 3]),
    }));
    assert_arrays_eq!(reduced, expected, &mut ctx);
    assert_arrays_eq!(dict, expected, &mut ctx);
    Ok(())
}

#[test]
fn unsupported_value_type_is_not_rewritten() -> VortexResult<()> {
    let session = VortexSession::empty();
    let mut ctx = session.create_execution_ctx();

    let inner = ConstantArray::new(Scalar::null_native::<u8>(), LEN).into_array();
    let codes = patched_codes(inner, &[Some(0), Some(1), None], &mut ctx)?;
    let values = VarBinViewArray::from_iter_str(["a", "b"]).into_array();
    let dict = DictArray::try_new(codes.clone(), values)?.into_array();

    assert!(session.kernels().reduce_parent(&codes, &dict, 0)?.is_none());

    let expected = VarBinViewArray::from_iter_nullable_str((0..LEN).map(|i| match i {
        1 => Some("a"),
        1030 => Some("b"),
        _ => None,
    }));
    assert_arrays_eq!(dict, expected, &mut ctx);
    Ok(())
}

#[rstest]
#[case::no_patches(4..6, &[Some(7), Some(7)])]
#[case::only_patches(1030..1031, &[Some(20)])]
fn sliced_codes_that_collapse_take_values(
    #[case] range: Range<usize>,
    #[case] expected: &[Option<i32>],
) -> VortexResult<()> {
    let session = VortexSession::empty();
    let mut ctx = session.create_execution_ctx();

    let inner = ConstantArray::new(Scalar::primitive(2u8, Nullable), LEN).into_array();
    let codes = patched_codes(inner, &[Some(0), Some(1), Some(0)], &mut ctx)?.slice(range)?;
    let dict = DictArray::try_new(codes, buffer![10i32, 20, 7].into_array())?.into_array();

    assert_arrays_eq!(
        dict,
        PrimitiveArray::from_option_iter(expected.iter().copied()),
        &mut ctx
    );
    Ok(())
}

#[test]
fn patched_values_use_take() -> VortexResult<()> {
    let session = VortexSession::empty();
    let mut ctx = session.create_execution_ctx();

    let patches = Patches::new(
        3,
        0,
        buffer![1u32].into_array(),
        buffer![5i32].into_array(),
        None,
        &mut ctx,
    )?;
    let values = Patched::from_array_and_patches(
        ConstantArray::new(0i32, 3).into_array(),
        &patches,
        &mut ctx,
    )?
    .into_array();
    let dict = DictArray::try_new(buffer![1u8, 0, 2, 1].into_array(), values)?.into_array();

    assert_arrays_eq!(dict, PrimitiveArray::from_iter([5i32, 0, 0, 5]), &mut ctx);
    Ok(())
}
