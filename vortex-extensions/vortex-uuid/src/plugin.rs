// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! Custom [`ExtPlugin`] for `vortex.uuid` providing legacy read and write compatibility.
//!
//! When `vortex.uuid` was first added, Vortex did not yet have a `FixedSizeBinary` dtype, so early
//! files stored UUIDs using `FixedSizeList(u8, 16)` (non-nullable `u8` elements). Once
//! `FixedSizeBinary` was introduced, UUID storage migrated to `FixedSizeBinary(16)` to match
//! Arrow's canonical `arrow.uuid` layout without per-element list overhead.
//!
//! To keep `Uuid` strictly `FixedSizeBinary(16)` in memory while preserving compatibility with
//! editions that do not permit `vortex.fixed_size_binary`, [`UuidPlugin`] intercepts all three
//! wire paths (footer dtype metadata, `vortex.ext` storage arrays, and protobuf scalars):
//!
//! - On read, it upgrades legacy `FixedSizeList(u8, 16)` payloads to `FixedSizeBinary(16)`.
//! - On write, it emits `FixedSizeBinary(16)` when the writer's [`ArrayContext`] permits
//!   `vortex.fixed_size_binary`, and falls back to `FixedSizeList(u8, 16)` otherwise.

use std::sync::Arc;

use vortex_array::ArrayContext;
use vortex_array::ArrayRef;
use vortex_array::ArrayVTable;
use vortex_array::IntoArray;
use vortex_array::VortexSessionExecute;
use vortex_array::arrays::Constant;
use vortex_array::arrays::ConstantArray;
use vortex_array::arrays::FixedSizeBinary;
use vortex_array::arrays::FixedSizeBinaryArray;
use vortex_array::arrays::FixedSizeListArray;
use vortex_array::arrays::PrimitiveArray;
use vortex_array::arrays::fixed_size_list::FixedSizeListArraySlotsExt;
use vortex_array::dtype::DType;
use vortex_array::dtype::Nullability;
use vortex_array::dtype::PType;
use vortex_array::dtype::extension::ExtDType;
use vortex_array::dtype::extension::ExtDTypeRef;
use vortex_array::dtype::extension::ExtId;
use vortex_array::dtype::extension::ExtPlugin;
use vortex_array::dtype::extension::ExtVTable;
use vortex_array::proto::scalar as pb;
use vortex_array::scalar::PValue;
use vortex_array::scalar::Scalar;
use vortex_array::scalar::ScalarValue;
use vortex_array::serde::ArrayChildren;
use vortex_array::validity::Validity;
use vortex_buffer::ByteBuffer;
use vortex_error::VortexResult;
use vortex_error::vortex_bail;
use vortex_error::vortex_ensure_eq;
use vortex_error::vortex_err;
use vortex_session::VortexSession;

use crate::Uuid;
use crate::vtable::UUID_BYTE_LEN;
use crate::vtable::UUID_WIDTH;

/// Legacy-compatible [`ExtPlugin`] for `vortex.uuid`.
///
/// Normalizes legacy `FixedSizeList(u8, 16)` schemas, storage arrays, and protobuf scalars from
/// pre-`FixedSizeBinary` files into `FixedSizeBinary(16)` on read, and writes
/// `FixedSizeList(u8, 16)` when the writer's [`ArrayContext`] does not permit
/// `vortex.fixed_size_binary`.
#[derive(Debug)]
pub(crate) struct UuidPlugin;

impl ExtPlugin for UuidPlugin {
    fn id(&self) -> ExtId {
        ExtVTable::id(&Uuid)
    }

    fn deserialize(&self, data: &[u8], storage_dtype: DType) -> VortexResult<ExtDTypeRef> {
        if storage_dtype == legacy_storage_dtype(storage_dtype.nullability()) {
            let metadata = Uuid.deserialize_metadata(data)?;
            let dtype = ExtDType::try_with_vtable(Uuid, metadata, storage_dtype.nullability())?;
            return Ok(dtype.erased());
        }

        ExtPlugin::deserialize(&Uuid, data, storage_dtype)
    }

    fn deserialize_storage(
        &self,
        ext_dtype: &ExtDTypeRef,
        children: &dyn ArrayChildren,
        len: usize,
        session: &VortexSession,
    ) -> VortexResult<ArrayRef> {
        let storage_dtype = ext_dtype.storage_dtype();
        match children.get(0, storage_dtype, len) {
            Ok(storage) => Ok(storage),
            Err(err) => {
                let legacy_dtype = legacy_storage_dtype(storage_dtype.nullability());
                match children.get(0, &legacy_dtype, len) {
                    Ok(legacy_array) => upgrade_legacy_storage(legacy_array, session),
                    Err(legacy_err) => Err(vortex_err!(
                        "Failed to deserialize {} storage as {storage_dtype} ({err}) or legacy {legacy_dtype} ({legacy_err})",
                        ext_dtype.id()
                    )),
                }
            }
        }
    }

    fn deserialize_scalar(
        &self,
        ext_dtype: &ExtDTypeRef,
        value: &pb::ScalarValue,
        session: &VortexSession,
    ) -> VortexResult<Option<ScalarValue>> {
        let storage_dtype = ext_dtype.storage_dtype();
        match ScalarValue::from_proto(value, storage_dtype, session) {
            Ok(scalar) => Ok(scalar),
            Err(err) => {
                let legacy_dtype = legacy_storage_dtype(storage_dtype.nullability());
                match ScalarValue::from_proto(value, &legacy_dtype, session) {
                    Ok(legacy_scalar) => legacy_scalar.map(upgrade_legacy_scalar).transpose(),
                    Err(legacy_err) => Err(vortex_err!(
                        "Failed to deserialize {} scalar as {storage_dtype} ({err}) or legacy {legacy_dtype} ({legacy_err})",
                        ext_dtype.id()
                    )),
                }
            }
        }
    }

    fn serialize_storage_dtype(&self, ext_dtype: &ExtDTypeRef, ctx: &ArrayContext) -> DType {
        if ctx.permits(&FixedSizeBinary.id()) {
            ext_dtype.storage_dtype().clone()
        } else {
            legacy_storage_dtype(ext_dtype.storage_dtype().nullability())
        }
    }

    fn serialize_storage(
        &self,
        _ext_dtype: &ExtDTypeRef,
        storage: &ArrayRef,
        ctx: &ArrayContext,
        session: &VortexSession,
    ) -> VortexResult<ArrayRef> {
        if ctx.permits(&FixedSizeBinary.id()) {
            return Ok(storage.clone());
        }

        downgrade_to_legacy_storage(storage, session)
    }

    fn serialize_scalar(
        &self,
        _ext_dtype: &ExtDTypeRef,
        value: Option<&ScalarValue>,
        ctx: &ArrayContext,
    ) -> VortexResult<Option<ScalarValue>> {
        if ctx.permits(&FixedSizeBinary.id()) {
            return Ok(value.cloned());
        }

        value.map(downgrade_to_legacy_scalar).transpose()
    }
}

/// Returns the legacy `FixedSizeList(u8, 16)` storage dtype with the given nullability.
fn legacy_storage_dtype(nullability: Nullability) -> DType {
    DType::FixedSizeList(
        Arc::new(DType::Primitive(PType::U8, Nullability::NonNullable)),
        UUID_WIDTH,
        nullability,
    )
}

/// Upgrades a legacy `FixedSizeList(u8, 16)` storage array to `FixedSizeBinary(16)`.
fn upgrade_legacy_storage(array: ArrayRef, session: &VortexSession) -> VortexResult<ArrayRef> {
    let mut ctx = session.create_execution_ctx();
    let list = array.execute::<FixedSizeListArray>(&mut ctx)?;
    let bytes = list
        .elements()
        .clone()
        .execute::<PrimitiveArray>(&mut ctx)?
        .buffer_handle()
        .try_to_host_sync()?;

    let validity = list.validity()?;
    let len = list.len();
    Ok(FixedSizeBinaryArray::try_new(bytes, UUID_WIDTH, validity, len)?.into_array())
}

/// Downgrades a `FixedSizeBinary(16)` storage array to legacy `FixedSizeList(u8, 16)` for
/// editions that do not permit `vortex.fixed_size_binary`.
fn downgrade_to_legacy_storage(array: &ArrayRef, session: &VortexSession) -> VortexResult<ArrayRef> {
    if let Some(constant) = array.as_opt::<Constant>() {
        let legacy_dtype = legacy_storage_dtype(constant.dtype().nullability());
        let legacy_value = constant
            .scalar()
            .value()
            .map(downgrade_to_legacy_scalar)
            .transpose()?;
        let legacy_scalar = Scalar::try_new(legacy_dtype, legacy_value)?;
        return Ok(ConstantArray::new(legacy_scalar, constant.len()).into_array());
    }

    let mut ctx = session.create_execution_ctx();
    let binary = array.clone().execute::<FixedSizeBinaryArray>(&mut ctx)?;
    let elements = PrimitiveArray::from_buffer_handle(
        binary.buffer_handle().clone(),
        PType::U8,
        Validity::NonNullable,
    );

    Ok(FixedSizeListArray::try_new(
        elements.into_array(),
        UUID_WIDTH,
        binary.validity()?,
        binary.len(),
    )?
    .into_array())
}

/// Upgrades a legacy 16-byte `Tuple` scalar value to a `Binary` scalar value.
fn upgrade_legacy_scalar(value: ScalarValue) -> VortexResult<ScalarValue> {
    let ScalarValue::Tuple(elements) = value else {
        vortex_bail!("Legacy UUID storage requires a list scalar, got {value:?}");
    };
    vortex_ensure_eq!(
        elements.len(),
        UUID_BYTE_LEN,
        "Legacy UUID scalar byte length mismatch"
    );

    let mut bytes = [0u8; UUID_BYTE_LEN];
    for (i, (byte, element)) in bytes.iter_mut().zip(elements).enumerate() {
        let Some(ScalarValue::Primitive(PValue::U8(v))) = element else {
            vortex_bail!("Legacy UUID byte {i} must be non-null u8, got {element:?}");
        };
        *byte = v;
    }

    Ok(ScalarValue::Binary(ByteBuffer::copy_from(bytes)))
}

/// Downgrades a 16-byte `Binary` scalar value to a legacy `Tuple` scalar value.
fn downgrade_to_legacy_scalar(value: &ScalarValue) -> VortexResult<ScalarValue> {
    let ScalarValue::Binary(bytes) = value else {
        vortex_bail!("UUID storage requires a binary scalar, got {value:?}");
    };
    vortex_ensure_eq!(
        bytes.len(),
        UUID_BYTE_LEN,
        "UUID scalar byte length mismatch"
    );

    let elements = bytes
        .iter()
        .map(|&byte| Some(ScalarValue::Primitive(PValue::U8(byte))))
        .collect();

    Ok(ScalarValue::Tuple(elements))
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use rstest::rstest;
    use uuid::Version;
    use vortex_array::ArrayContext;
    use vortex_array::ArrayVTable;
    use vortex_array::arrays::FixedSizeList;
    use vortex_array::arrays::Primitive;
    use vortex_array::dtype::DType;
    use vortex_array::dtype::Nullability;
    use vortex_array::dtype::PType;
    use vortex_array::dtype::extension::ExtDType;
    use vortex_array::dtype::extension::ExtPlugin;
    use vortex_array::dtype::extension::ExtVTable;
    use vortex_array::proto::scalar as pb;
    use vortex_array::scalar::ScalarValue;
    use vortex_buffer::ByteBuffer;
    use vortex_error::VortexResult;
    use vortex_session::VortexSession;

    use super::UuidPlugin;
    use super::legacy_storage_dtype;
    use crate::Uuid;
    use crate::UuidMetadata;
    use crate::vtable::UUID_WIDTH;

    /// Neither the current nor the legacy storage accepts a different element type or width.
    #[rstest]
    #[case::wrong_binary_size(DType::FixedSizeBinary(8, Nullability::NonNullable))]
    #[case::wrong_list_size(DType::FixedSizeList(
        Arc::new(DType::Primitive(PType::U8, Nullability::NonNullable)),
        8,
        Nullability::NonNullable,
    ))]
    #[case::wrong_element_type(DType::FixedSizeList(
        Arc::new(DType::Primitive(PType::U64, Nullability::NonNullable)),
        UUID_WIDTH,
        Nullability::NonNullable,
    ))]
    #[case::nullable_elements(DType::FixedSizeList(
        Arc::new(DType::Primitive(PType::U8, Nullability::Nullable)),
        UUID_WIDTH,
        Nullability::NonNullable,
    ))]
    #[case::primitive(DType::Primitive(PType::U8, Nullability::NonNullable))]
    fn read_rejects_other_storage_dtype(#[case] storage_dtype: DType) {
        let expected = format!(
            "vortex.uuid storage must be {}, got {storage_dtype}",
            Uuid::storage_dtype(&UuidMetadata::default())
        );
        let result = UuidPlugin.deserialize(&[], storage_dtype);
        assert!(result.is_err_and(|error| error.to_string().contains(&expected)));
    }

    #[test]
    fn legacy_storage_preserves_version_metadata() -> VortexResult<()> {
        let metadata = UuidMetadata::new(Some(Version::Random));
        let serialized = Uuid.serialize_metadata(&metadata)?;
        let deserialized =
            UuidPlugin.deserialize(&serialized, legacy_storage_dtype(Nullability::Nullable))?;

        let uuid_dtype = deserialized
            .downcast_opt::<Uuid>()
            .expect("deserialized dtype must be Uuid");
        assert_eq!(uuid_dtype.metadata(), &metadata);
        assert_eq!(
            deserialized.storage_dtype(),
            &DType::FixedSizeBinary(UUID_WIDTH, Nullability::Nullable)
        );
        Ok(())
    }

    #[test]
    fn legacy_list_scalar_decodes_as_binary() -> VortexResult<()> {
        let bytes = b"0123456789abcdef";
        let old_value = ScalarValue::Tuple(
            bytes
                .iter()
                .map(|&byte| Some(ScalarValue::Primitive(byte.into())))
                .collect(),
        );
        let dtype =
            ExtDType::try_with_vtable(Uuid, UuidMetadata::default(), Nullability::Nullable)?;

        let session = VortexSession::empty();
        crate::initialize(&session);
        let decoded = ScalarValue::from_proto(
            &pb::ScalarValue::from(&old_value),
            &DType::Extension(dtype.erased()),
            &session,
        )?;

        assert_eq!(
            decoded,
            Some(ScalarValue::Binary(ByteBuffer::copy_from(bytes)))
        );
        Ok(())
    }

    #[test]
    fn serialize_falls_back_to_legacy_without_fixed_size_binary() -> VortexResult<()> {
        let dtype =
            ExtDType::try_with_vtable(Uuid, UuidMetadata::default(), Nullability::Nullable)?
                .erased();
        let legacy_ctx = ArrayContext::empty()
            .with_allowed_ids([FixedSizeList.id(), Primitive.id()].into_iter().collect());
        let unrestricted_ctx = ArrayContext::empty();

        assert_eq!(
            UuidPlugin.serialize_storage_dtype(&dtype, &legacy_ctx),
            legacy_storage_dtype(Nullability::Nullable),
        );
        assert_eq!(
            UuidPlugin.serialize_storage_dtype(&dtype, &unrestricted_ctx),
            DType::FixedSizeBinary(UUID_WIDTH, Nullability::Nullable),
        );

        let bytes = b"0123456789abcdef";
        let binary_val = ScalarValue::Binary(ByteBuffer::copy_from(bytes));
        let wire_legacy = UuidPlugin.serialize_scalar(&dtype, Some(&binary_val), &legacy_ctx)?;
        assert_eq!(
            wire_legacy,
            Some(ScalarValue::Tuple(
                bytes
                    .iter()
                    .map(|&byte| Some(ScalarValue::Primitive(byte.into())))
                    .collect()
            ))
        );
        assert_eq!(
            UuidPlugin.serialize_scalar(&dtype, Some(&binary_val), &unrestricted_ctx)?,
            Some(binary_val),
        );
        Ok(())
    }
}
