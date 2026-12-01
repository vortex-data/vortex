// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

use std::sync::Arc;
use std::sync::atomic::Ordering;

use rstest::rstest;
use vortex_buffer::ByteBufferMut;
use vortex_buffer::buffer;
use vortex_error::VortexResult;
use vortex_error::vortex_err;
use vortex_session::VortexSession;
use vortex_session::registry::ReadContext;

use crate::Array;
use crate::ArrayContext;
use crate::ArrayDeserialization;
use crate::ArrayPlugin;
use crate::ArrayRef;
use crate::IntoArray;
use crate::VortexSessionExecute;
use crate::arrays::BoolArray;
use crate::arrays::ConstantArray;
use crate::arrays::PrimitiveArray;
use crate::arrays::patched::FloatPatchStrategy;
use crate::arrays::patched::PatchStrategy;
use crate::arrays::patched::Patched;
use crate::arrays::patched::PatchedArrayExt;
use crate::arrays::patched::PatchedArraySlotsExt;
use crate::arrays::patched::PatchedSlots;
use crate::arrays::slice::SliceKernel;
use crate::assert_arrays_eq;
use crate::builtins::ArrayBuiltins;
use crate::patches::Patches;
use crate::scalar_fn::builtin::operators::CompareMode;
use crate::scalar_fn::builtin::operators::CompareOperator;
use crate::serde::SerializeOptions;
use crate::serde::SerializedArray;
use crate::session::ArraySessionExt;

#[rstest]
#[case(false)]
#[case(true)]
fn sliced_replacements_roundtrip(#[case] indexed: bool) -> VortexResult<()> {
    let session = VortexSession::empty();
    session.arrays().register(Patched);
    let mut ctx = session.create_execution_ctx();
    let len = 2050;
    let offsets = indexed.then(|| buffer![0u16, 2, 3].into_array());
    let patches = Patches::new(
        len,
        0,
        buffer![1u16, 1023, 1024, 2048].into_array(),
        PrimitiveArray::from_option_iter([Some(1i32), Some(9), None, Some(8)]).into_array(),
        offsets,
        &mut ctx,
    )?;
    let base = PrimitiveArray::from_option_iter((0..len).map(|i| (i != 1023).then_some(5i32)));
    let array = Patched::from_array_and_patches(base.into_array(), &patches, &mut ctx)?;
    assert_eq!(array.patch_chunk_offsets().len(), 3);
    let slice = <Patched as SliceKernel>::slice(array.as_view(), 1000..2049, &mut ctx)?.unwrap();
    let expected = PrimitiveArray::from_option_iter((1000..2049).map(|i| match i {
        1023 => Some(9i32),
        1024 => None,
        2048 => Some(8),
        _ => Some(5),
    }));
    let patches = slice.as_::<Patched>().absolute_patches(&mut ctx)?;
    assert_eq!(patches.offset_within_chunk(), Some(0));

    let wire = ArrayContext::empty().with_allowed_ids(
        session
            .arrays()
            .registry()
            .read(|map| map.keys().copied().collect()),
    );
    let mut bytes = ByteBufferMut::empty();
    for buf in slice.serialize(&wire, &session, &SerializeOptions::default())? {
        bytes.extend_from_slice(&buf);
    }
    let decoded = SerializedArray::try_from(bytes.freeze())?.decode(
        slice.dtype(),
        slice.len(),
        &ReadContext::new(wire.to_ids()),
        &session,
    )?;
    assert!(decoded.is::<Patched>());
    assert_eq!(
        decoded.execute_scalar(23, &mut ctx)?,
        expected.execute_scalar(23, &mut ctx)?
    );
    assert!(decoded.execute_scalar(24, &mut ctx)?.is_null());
    assert_arrays_eq!(decoded, expected, &mut ctx);
    Ok(())
}

#[test]
fn allow_integer_patches_independently_of_float_patches() -> VortexResult<()> {
    let session = VortexSession::empty();
    session.arrays().register(Patched);
    let mut ctx = session.create_execution_ctx();
    let wire = ArrayContext::empty().with_allowed_ids(
        ["vortex.patched.integer".into(), "vortex.primitive".into()]
            .into_iter()
            .collect(),
    );
    for (base, values, allowed) in [
        (
            buffer![0u32; 2].into_array(),
            buffer![9u32].into_array(),
            true,
        ),
        (
            buffer![0f32; 2].into_array(),
            buffer![9f32].into_array(),
            false,
        ),
    ] {
        let patches = Patches::new(2, 0, buffer![1u16].into_array(), values, None, &mut ctx)?;
        let array = Patched::from_array_and_patches(base, &patches, &mut ctx)?.into_array();
        let result = array.serialize(&wire, &session, &SerializeOptions::default());
        if allowed {
            result?;
        } else {
            assert!(
                result
                    .unwrap_err()
                    .to_string()
                    .contains("not permitted by ctx")
            );
        }
    }
    Ok(())
}

#[test]
fn rejects_inconsistent_supplied_chunk_index() -> VortexResult<()> {
    let session = VortexSession::empty();
    let mut ctx = session.create_execution_ctx();
    let patches = Patches::new(
        1025,
        0,
        buffer![1u16, 1024].into_array(),
        buffer![5i32, 7].into_array(),
        Some(buffer![0u8, 2].into_array()),
        &mut ctx,
    )?;
    let base = ConstantArray::new(0i32, 1025).into_array();
    assert!(Patched::from_array_and_patches(base, &patches, &mut ctx).is_err());
    Ok(())
}

#[test]
fn strategy_matches_dtype_family() -> VortexResult<()> {
    let session = VortexSession::empty();
    let mut ctx = session.create_execution_ctx();
    let base = buffer![0f32; 3].into_array();
    let patches = Patches::new(
        3,
        0,
        buffer![2u8].into_array(),
        buffer![1f32].into_array(),
        None,
        &mut ctx,
    )?;
    let array = Patched::from_array_and_patches(base, &patches, &mut ctx)?;
    assert_eq!(
        array.strategy(),
        PatchStrategy::Float(FloatPatchStrategy::Replace)
    );
    let wire = Patched.serialize(array.as_ref(), &session)?.unwrap();
    assert_eq!(wire.serialized_id.as_str(), "vortex.patched.float");
    let decoded = Patched.deserialize(
        ArrayDeserialization::new(
            wire.serialized_id,
            array.dtype(),
            array.len(),
            &wire.metadata,
            &[],
            &wire.children,
        ),
        &session,
    )?;
    assert_eq!(decoded.encoding_id().as_str(), "vortex.patches");
    let integer_base = buffer![0i32; 3].into_array();
    assert!(Patched::with_strategy(integer_base, &patches, array.strategy(), &mut ctx).is_err());
    assert_arrays_eq!(array, buffer![0f32, 0.0, 1.0].into_array(), &mut ctx);
    Ok(())
}

#[test]
fn wire_requires_core_slots_and_accepts_trailing_slots() -> VortexResult<()> {
    let session = VortexSession::empty();
    let mut ctx = session.create_execution_ctx();
    let base = buffer![2u16; 4].into_array();
    let patches = Patches::new(
        4,
        0,
        buffer![1u8].into_array(),
        buffer![8u16].into_array(),
        None,
        &mut ctx,
    )?;
    let array = Patched::from_array_and_patches(base, &patches, &mut ctx)?.into_array();
    let wire = ArrayPlugin::serialize(&Patched, &array, &session)?.unwrap();
    assert_eq!(array.encoding_id().as_str(), "vortex.patches");
    assert_eq!(wire.serialized_id.as_str(), "vortex.patched.integer");
    for id in Patched
        .read_ids()
        .into_iter()
        .filter(|id| *id != wire.serialized_id)
        .chain([array.encoding_id()])
    {
        let parts = ArrayDeserialization::new(
            id,
            array.dtype(),
            array.len(),
            &wire.metadata,
            &[],
            &wire.children,
        );
        assert!(Patched.deserialize(parts, &session).is_err());
    }
    assert!(wire.buffers.is_empty());
    assert_eq!(wire.children.len(), 4);
    let truncated = &wire.children[..3];
    let parts = ArrayDeserialization::new(
        wire.serialized_id,
        array.dtype(),
        array.len(),
        &wire.metadata,
        &[],
        &truncated,
    );
    assert!(ArrayPlugin::deserialize(&Patched, parts, &session).is_err());
    let mut children = wire.children;
    children.push(buffer![42u8].into_array());
    let parts = ArrayDeserialization::new(
        wire.serialized_id,
        array.dtype(),
        array.len(),
        &wire.metadata,
        &[],
        &children,
    );
    let decoded = ArrayPlugin::deserialize(&Patched, parts, &session)?;
    assert_arrays_eq!(array, decoded, &mut ctx);

    // A future integer operation may depend on that fifth child. An older reader must
    // reject its discriminator even when it recognizes the dtype and all core slots.
    let mut metadata = wire.metadata;
    metadata.extend_from_slice(&[0x10, 0x7f]); // field 2, operation 127
    let parts = ArrayDeserialization::new(
        wire.serialized_id,
        array.dtype(),
        array.len(),
        &metadata,
        &[],
        &children,
    );
    let error = ArrayPlugin::deserialize(&Patched, parts, &session).unwrap_err();
    assert!(
        error
            .to_string()
            .contains("Unsupported patch operation 127 for vortex.patched.integer")
    );
    Ok(())
}

#[test]
fn compare_replaces_value_and_validity() -> VortexResult<()> {
    let session = VortexSession::empty();
    let mut ctx = session.create_execution_ctx();
    let base = PrimitiveArray::from_option_iter([None, Some(3i32), Some(1)]).into_array();
    let values = PrimitiveArray::from_option_iter([Some(3i32), None]).into_array();
    let patches = Patches::new(3, 0, buffer![0u8, 1].into_array(), values, None, &mut ctx)?;
    let array = Patched::from_array_and_patches(base, &patches, &mut ctx)?.into_array();
    let rhs = ConstantArray::new(3i32, 3).into_array();
    let compared = array.compare(rhs, CompareOperator::Eq, CompareMode::TOTAL_ORDER)?;
    assert_arrays_eq!(
        compared,
        BoolArray::from_iter([Some(true), None, Some(false)]),
        &mut ctx
    );
    Ok(())
}

#[test]
fn validity_projects_shared_positions_before_materializing() -> VortexResult<()> {
    let session = VortexSession::empty();
    let mut ctx = session.create_execution_ctx();
    let base =
        PrimitiveArray::from_option_iter((0..2050).map(|i| (i % 2 == 0).then_some(i))).into_array();
    let patches = Patches::new(
        2050,
        0,
        buffer![1u16, 1024, 2049].into_array(),
        PrimitiveArray::from_option_iter([Some(9i32), None, Some(7)]).into_array(),
        None,
        &mut ctx,
    )?;
    let a = Patched::from_array_and_patches(base, &patches, &mut ctx)?;
    let slice = <Patched as SliceKernel>::slice(a.as_view(), 1..2050, &mut ctx)?.unwrap();
    let original = slice.as_::<Patched>();
    let projected = slice.validity()?.into_array().unwrap();
    let view = projected.as_::<Patched>();
    assert!(ArrayRef::ptr_eq(
        view.patch_indices(),
        original.patch_indices()
    ));
    assert!(ArrayRef::ptr_eq(
        view.patch_chunk_offsets(),
        original.patch_chunk_offsets()
    ));
    let wire = Patched.serialize(&projected, &session)?.unwrap();
    assert_eq!(wire.serialized_id.as_str(), "vortex.patched.bool");
    let read = Patched.deserialize(
        ArrayDeserialization::new(
            wire.serialized_id,
            projected.dtype(),
            projected.len(),
            &wire.metadata,
            &[],
            &wire.children,
        ),
        &session,
    )?;
    let expected =
        BoolArray::from_iter((1..2050).map(|i| matches!(i, 1 | 2049) || (i != 1024 && i % 2 == 0)));
    assert_arrays_eq!(read.execute::<BoolArray>(&mut ctx)?, expected, &mut ctx);
    Ok(())
}

#[test]
fn validity_probes_share_validation_only_for_the_same_positions() -> VortexResult<()> {
    let session = VortexSession::empty();
    let mut ctx = session.create_execution_ctx();
    let base = PrimitiveArray::from_option_iter([Some(1i32), None, Some(3)]).into_array();
    let values = PrimitiveArray::from_option_iter([None, Some(2i32)]).into_array();
    let patches = Patches::new(3, 0, buffer![0u16, 1].into_array(), values, None, &mut ctx)?;
    let original = Patched::from_array_and_patches(base, &patches, &mut ctx)?.into_array();
    let wire = Patched.serialize(&original, &session)?.unwrap();
    let read = Patched
        .deserialize(
            ArrayDeserialization::new(
                wire.serialized_id,
                original.dtype(),
                original.len(),
                &wire.metadata,
                &[],
                &wire.children,
            ),
            &session,
        )?
        .downcast::<Patched>();
    let projection = read.validity()?.into_array().unwrap().downcast::<Patched>();
    let checked = read.share_position_check();
    assert!(Arc::ptr_eq(&checked, &projection.share_position_check()));
    assert!(!checked.load(Ordering::Relaxed));
    assert!(!read.is_valid(0, &mut ctx)?);
    assert!(checked.load(Ordering::Relaxed));
    assert!(read.is_valid(1, &mut ctx)?);

    // Reusing even the original owned metadata with different indices must detach the flag.
    let mut parts = projection
        .try_into_parts()
        .map_err(|_| vortex_err!("Expected uniquely owned projection"))?;
    parts.slots[PatchedSlots::PATCH_INDICES] = Some(buffer![1u16, 0].into_array());
    let rebuilt = Array::try_from_parts(parts)?;
    assert!(!rebuilt.checked_positions());
    assert!(checked.load(Ordering::Relaxed));
    assert!(rebuilt.execute_scalar(0, &mut ctx).is_err());
    Ok(())
}

#[test]
fn nullable_boolean_replacements_patch_values_and_validity() -> VortexResult<()> {
    let session = VortexSession::empty();
    let mut ctx = session.create_execution_ctx();
    let base = BoolArray::from_iter([Some(false), None, Some(true), Some(true)]).into_array();
    let patches = Patches::new(
        4,
        0,
        buffer![1u16, 2, 3].into_array(),
        BoolArray::from_iter([Some(true), None, Some(false)]).into_array(),
        None,
        &mut ctx,
    )?;
    let a = Patched::from_array_and_patches(base, &patches, &mut ctx)?;
    assert_arrays_eq!(
        a,
        BoolArray::from_iter([Some(false), Some(true), None, Some(false)]),
        &mut ctx
    );
    Ok(())
}
