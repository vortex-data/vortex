// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

use std::hash::Hash;
use std::hash::Hasher;

use vortex_error::VortexResult;
use vortex_error::vortex_bail;
use vortex_error::vortex_ensure;
use vortex_error::vortex_ensure_eq;
use vortex_error::vortex_panic;
use vortex_session::VortexSession;

use crate::ArrayRef;
use crate::ExecutionCtx;
use crate::ExecutionResult;
use crate::array::Array;
use crate::array::ArrayParts;
use crate::array::ArrayView;
use crate::array::VTable;
use crate::array::child_to_validity;
use crate::arrays::bool::BoolData;
use crate::arrays::bool::array::BoolSlots;
use crate::buffer::BufferHandle;
use crate::builders::ArrayBuilder;
use crate::builders::BoolBuilder;
use crate::dtype::DType;
mod kernel;
mod operations;
mod plugin;
mod validity;

use vortex_session::registry::CachedId;

use crate::EqMode;
use crate::array::ArrayId;
use crate::hash::ArrayEq;
use crate::hash::ArrayHash;

/// A [`Bool`]-encoded Vortex array.
pub type BoolArray = Array<Bool>;

pub(crate) fn initialize(session: &VortexSession) {
    kernel::initialize(session);
}

#[derive(prost::Message)]
pub struct BoolMetadata {
    // The offset in bits must be <8
    #[prost(uint32, tag = "1")]
    pub(crate) offset: u32,
}

impl ArrayHash for BoolData {
    fn array_hash<H: Hasher>(&self, state: &mut H, accuracy: EqMode) {
        self.bits.array_hash(state, accuracy);
        self.meta.offset().hash(state);
    }
}

impl ArrayEq for BoolData {
    fn array_eq(&self, other: &Self, accuracy: EqMode) -> bool {
        self.meta.offset() == other.meta.offset() && self.bits.array_eq(&other.bits, accuracy)
    }
}

impl VTable for Bool {
    type TypedArrayData = BoolData;

    type OperationsVTable = Self;
    type ValidityVTable = Self;

    fn id(&self) -> ArrayId {
        static ID: CachedId = CachedId::new("vortex.bool");
        *ID
    }

    fn nbuffers(_array: ArrayView<'_, Self>) -> usize {
        1
    }

    fn buffer(array: ArrayView<'_, Self>, idx: usize) -> BufferHandle {
        match idx {
            0 => array.bits.clone(),
            _ => vortex_panic!("BoolArray buffer index {idx} out of bounds"),
        }
    }

    fn buffer_name(_array: ArrayView<'_, Self>, idx: usize) -> Option<String> {
        match idx {
            0 => Some("bits".to_string()),
            _ => None,
        }
    }

    fn with_buffers(
        &self,
        array: ArrayView<'_, Self>,
        buffers: &[BufferHandle],
    ) -> VortexResult<ArrayParts<Self>> {
        vortex_ensure_eq!(buffers.len(), 1);
        let mut data = array.data().clone();
        data.bits = buffers[0].clone();
        Ok(ArrayParts::new(
            self.clone(),
            array.dtype().clone(),
            array.len(),
            data,
            array.slots().iter().cloned().collect(),
        ))
    }

    fn validate(
        &self,
        data: &BoolData,
        dtype: &DType,
        len: usize,
        slots: &[Option<ArrayRef>],
    ) -> VortexResult<()> {
        let DType::Bool(nullability) = dtype else {
            vortex_bail!("Expected bool dtype, got {dtype:?}");
        };
        vortex_ensure!(
            data.bits.len() * 8 >= data.meta.offset() + len,
            "BoolArray buffer with offset {} cannot back outer length {} (buffer bits = {})",
            data.meta.offset(),
            len,
            data.bits.len() * 8
        );

        let validity = child_to_validity(slots[BoolSlots::VALIDITY_CHILD].as_ref(), *nullability);
        if let Some(validity_len) = validity.maybe_len() {
            vortex_ensure_eq!(
                validity_len,
                len,
                "BoolArray validity len does not match outer length",
            );
        }

        Ok(())
    }

    fn slot_name(_array: ArrayView<'_, Self>, idx: usize) -> String {
        BoolSlots::NAMES[idx].to_string()
    }

    fn append_to_builder(
        array: ArrayView<'_, Self>,
        builder: &mut dyn ArrayBuilder,
        ctx: &mut ExecutionCtx,
    ) -> VortexResult<()> {
        let Some(builder) = builder.as_any_mut().downcast_mut::<BoolBuilder>() else {
            vortex_bail!("append_to_builder for Bool requires a BoolBuilder");
        };
        builder.append_bool_array(array, ctx)
    }

    fn execute(array: Array<Self>, _ctx: &mut ExecutionCtx) -> VortexResult<ExecutionResult> {
        Ok(ExecutionResult::done(array))
    }
}

#[derive(Clone, Debug)]
pub struct Bool;

#[cfg(test)]
mod tests {
    use std::sync::LazyLock;

    use vortex_buffer::ByteBufferMut;
    use vortex_error::VortexResult;
    use vortex_error::vortex_err;
    use vortex_session::VortexSession;
    use vortex_session::registry::ReadContext;

    use crate::ArrayContext;
    use crate::IntoArray;
    use crate::VortexSessionExecute;
    use crate::arrays::BoolArray;
    use crate::assert_arrays_eq;
    use crate::dtype::DType;
    use crate::dtype::Nullability;
    use crate::serde::SerializeOptions;
    use crate::serde::SerializedArray;

    static SESSION: LazyLock<VortexSession> = LazyLock::new(VortexSession::empty);

    #[test]
    fn test_nullable_bool_serde_roundtrip() {
        let mut ctx = SESSION.create_execution_ctx();
        let array = BoolArray::from_iter([Some(true), None, Some(false), None]);
        let dtype = array.dtype().clone();
        let len = array.len();

        let array_ctx = ArrayContext::empty();
        let serialized = array
            .clone()
            .into_array()
            .serialize(&array_ctx, &SESSION, &SerializeOptions::default())
            .unwrap();

        let mut concat = ByteBufferMut::empty();
        for buf in serialized {
            concat.extend_from_slice(buf.as_ref());
        }
        let parts = SerializedArray::try_from(concat.freeze()).unwrap();
        let decoded = parts
            .decode(&dtype, len, &ReadContext::new(array_ctx.to_ids()), &SESSION)
            .unwrap();

        assert_arrays_eq!(decoded, array, &mut ctx);
    }

    #[test]
    fn decode_rejects_validity_child_of_non_nullable_dtype() -> VortexResult<()> {
        let array = BoolArray::from_iter([Some(true), None, Some(false), None]).into_array();
        let len = array.len();

        let array_ctx = ArrayContext::empty();
        let serialized = array.serialize(&array_ctx, &SESSION, &SerializeOptions::default())?;
        let mut concat = ByteBufferMut::empty();
        for buf in serialized {
            concat.extend_from_slice(buf.as_ref());
        }
        let parts = SerializedArray::try_from(concat.freeze())?;

        let err = parts
            .decode(
                &DType::Bool(Nullability::NonNullable),
                len,
                &ReadContext::new(array_ctx.to_ids()),
                &SESSION,
            )
            .err()
            .ok_or_else(|| vortex_err!("decoded a validity child of a non-nullable bool"))?;
        assert!(
            err.to_string()
                .contains("A validity child requires a nullable dtype"),
            "unexpected error: {err}"
        );
        Ok(())
    }
}
