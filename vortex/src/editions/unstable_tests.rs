// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

use std::sync::Arc;

use rstest::rstest;
use vortex_alp::ALPRD;
use vortex_array::ArrayDeserialization;
use vortex_array::ArrayId;
use vortex_array::ArrayPlugin;
use vortex_array::ArrayRef;
use vortex_array::ArraySerialization;
use vortex_array::ExecutionCtx;
use vortex_array::IntoArray;
use vortex_array::VortexSessionExecute;
use vortex_array::arrays::DecimalArray;
use vortex_array::arrays::ExtensionArray;
use vortex_array::arrays::Primitive;
use vortex_array::arrays::PrimitiveArray;
use vortex_array::arrays::StructArray;
use vortex_array::assert_arrays_eq;
use vortex_array::dtype::DecimalDType;
use vortex_array::dtype::extension::ExtDType;
use vortex_array::session::ArraySessionExt;
use vortex_array::stream::ArrayStreamExt;
use vortex_array::validity::Validity;
use vortex_bit_split::BitSplit;
use vortex_btrblocks::BtrBlocksCompressorBuilder;
use vortex_btrblocks::SchemeExt;
use vortex_btrblocks::schemes::float::BinnedFloatScheme;
use vortex_buffer::Buffer;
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

use super::PREVIEW;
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

    let baseline = PrimitiveArray::from_option_iter([
        Some(1.5f32),
        None,
        Some(-0.0f32),
        Some(42.25f32),
        Some(f32::INFINITY),
    ]);
    let split =
        BitSplit::split_float_exponent(&baseline, &mut writer.create_execution_ctx())?.into_array();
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

#[tokio::test]
async fn alprd_and_wide_decimal_evolve_to_bit_split_across_editions() -> VortexResult<()> {
    let mut ctx = VortexSession::default().create_execution_ctx();
    // High-precision floats that ALP leaves to ALP-RD, plus wide i128 decimals needing 1 lower
    // part (unique values so dict layout declines them).
    let len = 4096usize;
    let floats = PrimitiveArray::from_option_iter((0..len).map(|i| {
        if i % 19 == 0 {
            None
        } else if i % 503 == 0 {
            Some(3.141_592_653_589_793_e100_f64)
        } else {
            let exp = (1023u64 + (i % 4) as u64) << 52;
            let mant = ((i as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15) >> 12) & ((1u64 << 52) - 1);
            Some(f64::from_bits(exp | mant))
        }
    }))
    .into_array();
    let wide_decimals = DecimalArray::new(
        (0..len as i128)
            .map(|i| (1i128 << 70) + i * 7919)
            .collect::<Buffer<i128>>(),
        DecimalDType::new(38, 2),
        Validity::NonNullable,
        &mut ctx,
    )
    .into_array();
    let table = StructArray::from_fields(&[("floats", floats), ("wide_decimals", wide_decimals)])?
        .into_array();

    let contains_id = |bytes: &ByteBufferMut, id: &str| {
        bytes
            .as_slice()
            .windows(id.len())
            .any(|window| window == id.as_bytes())
    };

    // Exclude `BinnedFloatScheme` so the float column exercises `ALPRDScheme`'s edition
    // refinement directly across CORE / PREVIEW / UNSTABLE.
    let write_with = |session: &VortexSession| {
        let compressor = BtrBlocksCompressorBuilder::from_session(session)
            .exclude_schemes([BinnedFloatScheme.id()]);
        WriteStrategyBuilder::from_session(session)
            .with_btrblocks_builder(compressor)
            .build()
    };

    // 1. CORE: writes `vortex.alprd` for floats and leaves wide decimals canonical.
    let core_writer = VortexSession::default();
    let mut core_bytes = ByteBufferMut::empty();
    core_writer
        .write_options()
        .with_strategy(write_with(&core_writer))
        .write(&mut core_bytes, table.clone().to_array_stream())
        .await?;
    assert!(!contains_id(&core_bytes, "vortex.bit_split"));
    assert!(!contains_id(&core_bytes, "vortex.decimal_byte_parts.v2"));

    // 2. CORE + PREVIEW: wide decimals write `vortex.decimal_byte_parts.v2`, floats stay `vortex.alprd`.
    let preview_writer = VortexSession::default();
    preview_writer.enable_edition(PREVIEW)?;
    let mut preview_bytes = ByteBufferMut::empty();
    preview_writer
        .write_options()
        .with_strategy(write_with(&preview_writer))
        .write(&mut preview_bytes, table.clone().to_array_stream())
        .await?;
    assert!(contains_id(&preview_bytes, "vortex.decimal_byte_parts.v2"));
    assert!(!contains_id(&preview_bytes, "vortex.bit_split"));

    // 3. CORE + UNSTABLE: both ALP-RD floats and wide decimals refine to `vortex.bit_split`.
    let unstable_writer = VortexSession::default();
    unstable_writer.enable_edition(UNSTABLE)?;
    let mut unstable_bytes = ByteBufferMut::empty();
    unstable_writer
        .write_options()
        .with_strategy(write_with(&unstable_writer))
        .write(&mut unstable_bytes, table.clone().to_array_stream())
        .await?;
    assert!(contains_id(&unstable_bytes, "vortex.bit_split"));
    assert!(!contains_id(
        &unstable_bytes,
        "vortex.decimal_byte_parts.v2"
    ));

    // Opt-out reader (registering `ALPRD`) distinguishes wire `vortex.alprd` from wire `vortex.bit_split`.
    let opt_out_reader = VortexSession::default();
    opt_out_reader.arrays().register(ALPRD);

    async fn read_all(session: &VortexSession, bytes: ByteBufferMut) -> VortexResult<ArrayRef> {
        session
            .open_options()
            .open_buffer(bytes)?
            .scan()?
            .into_array_stream()?
            .read_all()
            .await
    }

    let core_opt_out = read_all(&opt_out_reader, core_bytes.clone()).await?;
    assert!(
        core_opt_out
            .depth_first_traversal()
            .any(|n| n.is::<ALPRD>())
    );
    assert!(
        !core_opt_out
            .depth_first_traversal()
            .any(|n| n.is::<BitSplit>())
    );

    let preview_opt_out = read_all(&opt_out_reader, preview_bytes.clone()).await?;
    assert!(
        preview_opt_out
            .depth_first_traversal()
            .any(|n| n.is::<ALPRD>())
    );
    assert!(
        preview_opt_out
            .depth_first_traversal()
            .any(|n| n.is::<BitSplit>() && n.dtype().is_decimal())
    );

    let unstable_opt_out = read_all(&opt_out_reader, unstable_bytes.clone()).await?;
    assert!(
        !unstable_opt_out
            .depth_first_traversal()
            .any(|n| n.is::<ALPRD>()),
        "UNSTABLE file must write vortex.bit_split instead of vortex.alprd"
    );
    assert!(
        unstable_opt_out
            .depth_first_traversal()
            .any(|n| n.is::<BitSplit>() && n.dtype().is_float())
    );
    assert!(
        unstable_opt_out
            .depth_first_traversal()
            .any(|n| n.is::<BitSplit>() && n.dtype().is_decimal())
    );

    // Default reader decodes all three files into `BitSplit` (read-side conversion for legacy
    // `vortex.alprd` and `vortex.decimal_byte_parts.v2`, direct read for `vortex.bit_split`).
    let reader = VortexSession::default();
    for (label, bytes) in [
        ("core", core_bytes),
        ("preview", preview_bytes),
        ("unstable", unstable_bytes),
    ] {
        let actual = read_all(&reader, bytes).await?;
        assert!(
            !actual.depth_first_traversal().any(|n| n.is::<ALPRD>()),
            "{label} file should convert vortex.alprd to BitSplit on default read"
        );
        assert!(
            actual
                .depth_first_traversal()
                .any(|node| node.is::<BitSplit>() && node.dtype().is_float()),
            "{label} file should deserialize float splits into BitSplit"
        );
        assert_arrays_eq!(actual, table, &mut reader.create_execution_ctx());
    }
    Ok(())
}
