// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

use std::sync::Arc;
use std::sync::atomic::AtomicBool;
use std::sync::atomic::Ordering;

use vortex_array::Array;
use vortex_array::ArrayId;
use vortex_array::ArrayParts;
use vortex_array::ArrayRef;
use vortex_array::ArraySlots;
use vortex_array::ArrayView;
use vortex_array::EmptyArrayData;
use vortex_array::ExecutionCtx;
use vortex_array::ExecutionResult;
use vortex_array::IntoArray;
use vortex_array::NotSupported;
use vortex_array::VTable;
use vortex_array::ValidityVTable;
use vortex_array::arrays::StructArray;
use vortex_array::arrays::VariantArray;
use vortex_array::buffer::BufferHandle;
use vortex_array::dtype::DType;
use vortex_array::dtype::Nullability;
use vortex_array::validity::Validity;
use vortex_array::vtable::with_empty_buffers;
use vortex_error::VortexResult;
use vortex_error::vortex_ensure;
use vortex_error::vortex_panic;
use vortex_session::registry::CachedId;

use super::shred_into;
use super::variants;

/// A non-Parquet storage encoding that canonicalizes to a Variant over itself.
#[derive(Clone, Debug, Default)]
struct OtherStorage {
    executed: Arc<AtomicBool>,
}

impl ValidityVTable<OtherStorage> for OtherStorage {
    fn validity(_: ArrayView<'_, Self>) -> VortexResult<Validity> {
        Ok(Validity::NonNullable)
    }
}

impl VTable for OtherStorage {
    type TypedArrayData = EmptyArrayData;
    type OperationsVTable = NotSupported;
    type ValidityVTable = Self;

    fn id(&self) -> ArrayId {
        static ID: CachedId = CachedId::new("vortex.test.other_variant");
        *ID
    }

    fn validate(
        &self,
        _: &EmptyArrayData,
        dtype: &DType,
        _: usize,
        slots: &[Option<ArrayRef>],
    ) -> VortexResult<()> {
        assert_eq!(dtype, &DType::Variant(Nullability::NonNullable));
        assert!(slots.is_empty());
        Ok(())
    }

    fn nbuffers(_: ArrayView<'_, Self>) -> usize {
        0
    }

    fn buffer(_: ArrayView<'_, Self>, _: usize) -> BufferHandle {
        vortex_panic!("OtherStorage has no buffers")
    }

    fn buffer_name(_: ArrayView<'_, Self>, _: usize) -> Option<String> {
        None
    }

    fn with_buffers(
        &self,
        array: ArrayView<'_, Self>,
        buffers: &[BufferHandle],
    ) -> VortexResult<ArrayParts<Self>> {
        with_empty_buffers(self, array, buffers)
    }

    fn slot_name(_: ArrayView<'_, Self>, _: usize) -> String {
        vortex_panic!("OtherStorage has no slots")
    }

    fn execute(array: Array<Self>, _: &mut ExecutionCtx) -> VortexResult<ExecutionResult> {
        // Fail a regression without overflowing the test runner's stack.
        let data = array.as_array().array_data();
        let storage = data.downcast_ref::<Self>().unwrap().vtable();
        vortex_ensure!(
            !storage.executed.swap(true, Ordering::Relaxed),
            "revisited unsupported Variant storage"
        );
        let variant = VariantArray::try_new(array.into_array(), None)?;
        Ok(ExecutionResult::done(variant.into_array()))
    }
}

#[test]
fn rejects_self_wrapping_storage_under_a_shredded_field() -> VortexResult<()> {
    let core = variants()?;
    let child = Array::try_from_parts(ArrayParts::new(
        OtherStorage::default(),
        DType::Variant(Nullability::NonNullable),
        core.len(),
        EmptyArrayData,
        ArraySlots::new(),
    ))?;
    let fields = StructArray::try_from_iter([("event", child)])?;
    let input = VariantArray::try_new(core, Some(fields.into_array()))?.into_array();
    let err = shred_into(input.clone(), input.dtype().clone()).unwrap_err();
    assert!(
        err.to_string()
            .contains("cannot export Variant with vortex.test.other_variant core storage to Arrow"),
        "{err}"
    );
    Ok(())
}
