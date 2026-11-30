// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

use std::sync::Arc;

use vortex_array::ArrayDeserialization;
use vortex_array::ArrayId;
use vortex_array::ArrayPlugin;
use vortex_array::ArrayRef;
use vortex_array::ArraySerialization;
use vortex_array::ExecutionCtx;
use vortex_array::IntoArray;
use vortex_array::VortexSessionExecute;
use vortex_array::arrays::BoolArray;
use vortex_array::arrays::ExtensionArray;
use vortex_array::arrays::Patched;
use vortex_array::arrays::Primitive;
use vortex_array::assert_arrays_eq;
use vortex_array::extension::datetime::Duration;
use vortex_array::extension::datetime::TimeUnit;
use vortex_array::patches::Patches;
use vortex_array::session::ArraySessionExt;
use vortex_array::stream::ArrayStreamExt;
use vortex_buffer::ByteBufferMut;
use vortex_buffer::buffer;
use vortex_edition::ComponentKind;
use vortex_edition::EditionInclusion;
use vortex_edition::EditionSessionExt;
use vortex_error::VortexResult;
use vortex_error::vortex_err;
use vortex_file::OpenOptionsSessionExt;
use vortex_file::WriteOptionsSessionExt;
use vortex_file::WriteStrategyBuilder;
use vortex_layout::layouts::flat::writer::FlatLayoutStrategy;
use vortex_session::VortexSession;
use vortex_session::registry::Id;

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

#[tokio::test]
async fn duration_file_round_trip() -> VortexResult<()> {
    let session = VortexSession::default();
    let values = buffer![i64::MIN, -9i64, 42i64, i64::MAX].into_array();
    let dtype = Duration::try_new(TimeUnit::Microseconds, values.dtype().nullability())?.erased();
    let duration = ExtensionArray::try_new(dtype, values)?.into_array();
    let mut bytes = ByteBufferMut::empty();

    let error = session
        .write_options()
        .write(&mut bytes, duration.clone().to_array_stream())
        .await
        .err()
        .ok_or_else(|| vortex_err!("Duration should require an edition opt-in"))?;
    assert!(
        error
            .to_string()
            .contains("Extension DType vortex.duration not permitted"),
        "{error}"
    );

    session.enable_edition(UNSTABLE)?;
    let mut bytes = ByteBufferMut::empty();
    session
        .write_options()
        .write(&mut bytes, duration.clone().to_array_stream())
        .await?;
    let file = session.open_options().open_buffer(bytes)?;
    assert_eq!(file.dtype(), duration.dtype());

    let actual = file.scan()?.into_array_stream()?.read_all().await?;
    assert_arrays_eq!(actual, duration, &mut session.create_execution_ctx());
    Ok(())
}

#[tokio::test]
async fn patches_require_unstable_to_write_and_round_trip_with_a_default_reader() -> VortexResult<()>
{
    let reader = VortexSession::default();
    for (wire_id, base, values) in [
        (
            "vortex.bool.patches",
            BoolArray::from_iter([false, false]).into_array(),
            BoolArray::from_iter([true]).into_array(),
        ),
        (
            "vortex.float.patches",
            buffer![0f32, 1.0].into_array(),
            buffer![2f32].into_array(),
        ),
        (
            "vortex.integer.patches",
            buffer![0i32, 1].into_array(),
            buffer![2i32].into_array(),
        ),
    ] {
        let writer = VortexSession::default();
        let mut ctx = writer.create_execution_ctx();
        let patches = Patches::new(
            base.len(),
            0,
            buffer![1u16].into_array(),
            values,
            None,
            &mut ctx,
        )?;
        let array = Patched::from_array_and_patches(base, &patches, &mut ctx)?.into_array();
        let mut rejected = ByteBufferMut::empty();
        let error = writer
            .write_options()
            .with_strategy(Arc::new(FlatLayoutStrategy::default()))
            .write(&mut rejected, array.clone().to_array_stream())
            .await
            .err()
            .ok_or_else(|| vortex_err!("core writer accepted {wire_id}"))?;
        assert!(
            error
                .to_string()
                .contains(&format!("Serialized array ID {wire_id} not permitted")),
            "{error}"
        );
        writer.enable_edition(UNSTABLE)?;
        let mut bytes = ByteBufferMut::empty();
        writer
            .write_options()
            .with_strategy(Arc::new(FlatLayoutStrategy::default()))
            .write(&mut bytes, array.clone().to_array_stream())
            .await?;
        let decoded = reader
            .open_options()
            .open_buffer(bytes)?
            .scan()?
            .into_array_stream()?
            .read_all()
            .await?;
        assert_arrays_eq!(array, decoded, &mut reader.create_execution_ctx());
    }
    Ok(())
}
