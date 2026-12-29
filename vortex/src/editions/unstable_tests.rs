// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

use std::sync::Arc;

use rstest::rstest;
use vortex_array::ArrayDeserialization;
use vortex_array::ArrayId;
use vortex_array::ArrayPlugin;
use vortex_array::ArrayRef;
use vortex_array::ArraySerialization;
use vortex_array::ExecutionCtx;
use vortex_array::IntoArray;
use vortex_array::VortexSessionExecute;
use vortex_array::arrays::ExtensionArray;
use vortex_array::arrays::Primitive;
use vortex_array::assert_arrays_eq;
use vortex_array::dtype::extension::ExtDType;
use vortex_array::session::ArraySessionExt;
use vortex_array::stream::ArrayStreamExt;
use vortex_buffer::ByteBufferMut;
use vortex_buffer::buffer;
use vortex_edition::ComponentKind;
use vortex_edition::EditionInclusion;
use vortex_edition::EditionSessionExt;
use vortex_enum::Enum;
use vortex_enum::EnumMetadata;
use vortex_error::VortexResult;
use vortex_error::vortex_err;
use vortex_file::OpenOptionsSessionExt;
use vortex_file::WriteOptionsSessionExt;
use vortex_file::WriteStrategyBuilder;
use vortex_session::VortexSession;
use vortex_session::registry::Id;
use vortex_temporal::datetime::Duration;
use vortex_temporal::datetime::TimeUnit;

use super::UNSTABLE;
use crate::VortexSessionDefault;

/// An external wire ID backed by the primitive implementation, registered only by this test.
#[derive(Debug)]
struct ExternalPlugin(Id);

impl ArrayPlugin for ExternalPlugin {
    fn id(&self) -> ArrayId {
        ArrayPlugin::id(&Primitive)
    }

    fn read_ids(&self) -> Vec<ArrayId> {
        vec![self.0]
    }

    fn write_ids(&self) -> Vec<ArrayId> {
        vec![self.0]
    }

    fn serialized_id(
        &self,
        _array: &ArrayRef,
        _session: &VortexSession,
    ) -> VortexResult<Option<ArrayId>> {
        Ok(Some(self.0))
    }

    fn serialize(
        &self,
        array: &ArrayRef,
        session: &VortexSession,
    ) -> VortexResult<Option<ArraySerialization>> {
        Ok(
            ArrayPlugin::serialize(&Primitive, array, session)?.map(|mut serialized| {
                serialized.serialized_id = self.0;
                serialized
            }),
        )
    }

    fn deserialize(
        &self,
        parts: ArrayDeserialization<'_>,
        session: &VortexSession,
    ) -> VortexResult<ArrayRef> {
        ArrayPlugin::deserialize(
            &Primitive,
            ArrayDeserialization {
                serialized_id: ArrayPlugin::id(&Primitive),
                ..parts
            },
            session,
        )
    }
}

#[tokio::test]
async fn external_format_requires_opt_in_and_round_trips_with_its_original_id() -> VortexResult<()>
{
    let session = VortexSession::default();
    let id = Id::from("external.experimental_primitive");
    session.arrays().register(ExternalPlugin(id));
    session.editions().declare_inclusion(EditionInclusion::new(
        ComponentKind::Array,
        &id,
        UNSTABLE,
    ))?;
    let array = buffer![1i32, 2, 3].into_array();
    let strategy = WriteStrategyBuilder::from_session(&session)
        .with_compressor(|array: &ArrayRef, _: &mut ExecutionCtx| Ok(array.clone()))
        .build();
    let mut rejected = ByteBufferMut::empty();
    let error = session
        .write_options()
        .with_strategy(Arc::clone(&strategy))
        .write(&mut rejected, array.clone().to_array_stream())
        .await
        .err()
        .ok_or_else(|| vortex_err!("experimental output was accepted without an opt-in"))?;
    assert!(
        error
            .to_string()
            .contains("Serialized array ID external.experimental_primitive not permitted"),
        "{error}"
    );

    session.enable_edition(UNSTABLE)?;
    let mut bytes = ByteBufferMut::empty();
    session
        .write_options()
        .with_strategy(strategy)
        .write(&mut bytes, array.clone().to_array_stream())
        .await?;

    // Reader permissions are independent: only the matching plugin is needed to read this file.
    let reader = VortexSession::default();
    reader.arrays().register(ExternalPlugin(id));
    let actual = reader
        .open_options()
        .open_buffer(bytes)?
        .scan()?
        .into_array_stream()?
        .read_all()
        .await?;
    assert_arrays_eq!(array, actual, &mut reader.create_execution_ctx());
    Ok(())
}

fn duration_array() -> VortexResult<ArrayRef> {
    let values = buffer![i64::MIN, -9i64, 42i64, i64::MAX].into_array();
    let dtype = Duration::try_new(TimeUnit::Microseconds, values.dtype().nullability())?.erased();

    Ok(ExtensionArray::try_new(dtype, values)?.into_array())
}

fn enum_array() -> VortexResult<ArrayRef> {
    let codes = buffer![1u32, 0, 1].into_array();
    let metadata = EnumMetadata::try_new(["low", "high"])?;
    let dtype = ExtDType::<Enum>::try_from_storage(metadata, codes.dtype().clone())?.erased();

    Ok(ExtensionArray::try_new(dtype, codes)?.into_array())
}

#[rstest]
#[case::duration(duration_array(), "vortex.duration")]
#[case::enum_dtype(enum_array(), "vortex.enum")]
#[tokio::test]
async fn extension_dtype_requires_unstable_for_writes(
    #[case] array: VortexResult<ArrayRef>,
    #[case] dtype_id: &str,
) -> VortexResult<()> {
    let array = array?;
    let writer = VortexSession::default();
    let mut rejected = ByteBufferMut::empty();

    let error = writer
        .write_options()
        .write(&mut rejected, array.clone().to_array_stream())
        .await
        .err()
        .ok_or_else(|| {
            vortex_err!("extension dtype {dtype_id} was accepted without an edition opt-in")
        })?;
    assert!(
        error
            .to_string()
            .contains(&format!("Extension DType {dtype_id} not permitted")),
        "{error}"
    );

    writer.enable_edition(UNSTABLE)?;
    let mut bytes = ByteBufferMut::empty();
    writer
        .write_options()
        .write(&mut bytes, array.clone().to_array_stream())
        .await?;

    let reader = VortexSession::default();
    let file = reader.open_options().open_buffer(bytes)?;
    let actual = file.scan()?.into_array_stream()?.read_all().await?;

    assert_arrays_eq!(actual, array, &mut reader.create_execution_ctx());

    Ok(())
}

#[tokio::test]
async fn bit_split_requires_unstable_edition_for_writes() -> VortexResult<()> {
    let writer = VortexSession::default();
    assert!(
        !writer
            .enabled_component_ids(ComponentKind::Array)
            .contains(&Id::from("vortex.bit_split"))
    );

    let baseline = vortex_array::arrays::PrimitiveArray::from_option_iter([
        Some(1.5f32),
        None,
        Some(-0.0f32),
        Some(42.25f32),
        Some(f32::INFINITY),
    ]);
    let split = vortex_bit_split::BitSplit::split_float_exponent(
        &baseline,
        &mut writer.create_execution_ctx(),
    )?
    .into_array();
    let strategy = WriteStrategyBuilder::from_session(&writer)
        .with_compressor(|array: &ArrayRef, _: &mut ExecutionCtx| Ok(array.clone()))
        .build();

    // Without UNSTABLE enabled, flat layout fallback executes `vortex.bit_split` rather than
    // writing an unpermitted wire ID into the file.
    let mut core_bytes = ByteBufferMut::empty();
    writer
        .write_options()
        .with_strategy(Arc::clone(&strategy))
        .write(&mut core_bytes, split.clone().to_array_stream())
        .await?;
    assert!(
        !core_bytes
            .as_slice()
            .windows(b"vortex.bit_split".len())
            .any(|w| w == b"vortex.bit_split"),
        "core edition must not persist vortex.bit_split"
    );

    // With UNSTABLE enabled, the writer persists `vortex.bit_split` and a default reader decodes
    // it without opting into UNSTABLE writes.
    writer.enable_edition(UNSTABLE)?;
    assert!(
        writer
            .enabled_component_ids(ComponentKind::Array)
            .contains(&Id::from("vortex.bit_split"))
    );
    let mut unstable_bytes = ByteBufferMut::empty();
    writer
        .write_options()
        .with_strategy(strategy)
        .write(&mut unstable_bytes, split.to_array_stream())
        .await?;
    assert!(
        unstable_bytes
            .as_slice()
            .windows(b"vortex.bit_split".len())
            .any(|w| w == b"vortex.bit_split"),
        "UNSTABLE edition must persist vortex.bit_split"
    );

    let reader = VortexSession::default();
    let actual = reader
        .open_options()
        .open_buffer(unstable_bytes)?
        .scan()?
        .into_array_stream()?
        .read_all()
        .await?;
    assert_arrays_eq!(actual, baseline, &mut reader.create_execution_ctx());
    Ok(())
}
