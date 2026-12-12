// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! End-to-end file tests for edition-gated UUID writing (`FixedSizeList(u8)[16]` under default
//! editions, `FixedSizeBinary[16]` under `UNSTABLE`) and read-side legacy upgrade.

#![cfg(feature = "files")]
#![allow(clippy::tests_outside_test_module)]

use std::sync::Arc;

use vortex::VortexSessionDefault;
use vortex::array::IntoArray;
use vortex::array::VortexSessionExecute;
use vortex::array::arrays::ConstantArray;
use vortex::array::arrays::ExtensionArray;
use vortex::array::arrays::FixedSizeBinaryArray;
use vortex::array::arrays::ListViewArray;
use vortex::array::arrays::PrimitiveArray;
use vortex::array::arrays::StructArray;
use vortex::array::assert_arrays_eq;
use vortex::array::stats::Stat;
use vortex::array::stream::ArrayStreamExt;
use vortex::array::validity::Validity;
use vortex::buffer::ByteBuffer;
use vortex::buffer::ByteBufferMut;
use vortex::buffer::buffer;
use vortex::dtype::DType;
use vortex::dtype::FieldName;
use vortex::dtype::FieldPath;
use vortex::dtype::Nullability;
use vortex::dtype::PType;
use vortex::dtype::extension::ExtDType;
use vortex::editions::UNSTABLE;
use vortex::encodings::uuid::Uuid;
use vortex::encodings::uuid::UuidMetadata;
use vortex::error::VortexExpect;
use vortex::error::VortexResult;
use vortex::error::vortex_bail;
use vortex::expr::col;
use vortex::expr::eq;
use vortex::expr::gt;
use vortex::expr::lit;
use vortex::file::OpenOptionsSessionExt;
use vortex::file::WriteOptionsSessionExt;
use vortex::io::session::RuntimeSession;
use vortex::layout::session::LayoutSession;
use vortex::scalar::Scalar;
use vortex_edition::EditionSessionExt;
use vortex_session::VortexSession;

const UUID_BYTE_LEN: usize = 16;
const UUID_BYTE_LEN_U32: u32 = 16;

fn uuid_bytes(value: u32) -> [u8; UUID_BYTE_LEN] {
    let mut bytes = [0u8; UUID_BYTE_LEN];
    bytes[12..16].copy_from_slice(&value.to_be_bytes());
    bytes
}

fn uuid_scalar(value: u32, nullability: Nullability) -> VortexResult<Scalar> {
    let ext_dtype = ExtDType::<Uuid>::try_new(UuidMetadata::default(), nullability)?.erased();
    Ok(Scalar::extension_ref(
        ext_dtype,
        Scalar::fixed_size_binary(ByteBuffer::copy_from(uuid_bytes(value)), nullability),
    ))
}

/// Session without `vortex.uuid` registered (`allow_unknown()`) to inspect the raw wire dtype.
fn raw_wire_inspector_session() -> VortexSession {
    let session = VortexSession::empty()
        .with::<LayoutSession>()
        .with::<RuntimeSession>();
    vortex::file::register_default_encodings(&session);
    session.allow_unknown();
    session
}

#[tokio::test]
async fn default_edition_writes_fsl_and_upgrades_on_read() -> VortexResult<()> {
    let session = VortexSession::default();
    let uuid_dtype =
        ExtDType::<Uuid>::try_new(UuidMetadata::default(), Nullability::Nullable)?.erased();

    let row_count = 10_000u32;
    let ids = ExtensionArray::try_new(
        uuid_dtype.clone(),
        FixedSizeBinaryArray::from_option_iter(
            (0..row_count).map(|i| (i % 7 != 0).then(|| uuid_bytes(i))),
            UUID_BYTE_LEN_U32,
        )
        .into_array(),
    )?
    .into_array();
    let const_id = ConstantArray::new(uuid_scalar(99, Nullability::Nullable)?, row_count as usize)
        .into_array();
    let table = StructArray::from_fields(&[
        ("id", ids),
        ("const_id", const_id),
        (
            "row_idx",
            PrimitiveArray::from_iter(0..row_count).into_array(),
        ),
    ])?
    .into_array();

    // Default edition (core2026.08.3) downgrades UUID columns to FixedSizeList(u8)[16] on disk.
    let mut bytes = ByteBufferMut::empty();
    let summary = session
        .write_options()
        .write(&mut bytes, table.clone().to_array_stream())
        .await?;
    let bytes = bytes.freeze();

    let expected_wire_fsl = DType::FixedSizeList(
        Arc::new(DType::Primitive(PType::U8, Nullability::NonNullable)),
        UUID_BYTE_LEN_U32,
        Nullability::Nullable,
    );
    let raw_file = raw_wire_inspector_session()
        .open_options()
        .open_buffer(bytes.clone())?;
    for col_name in ["id", "const_id"] {
        assert_eq!(
            raw_file
                .dtype()
                .as_struct_fields()
                .field(col_name)
                .vortex_expect("column")
                .as_extension()
                .storage_dtype(),
            &expected_wire_fsl
        );
    }

    // WriteSummary::footer() and reopened file expose canonical FixedSizeBinary(16).
    let file = session.open_options().open_buffer(bytes.clone())?;
    for footer in [summary.footer(), file.footer()] {
        assert_eq!(
            footer
                .dtype()
                .as_struct_fields()
                .field("id")
                .vortex_expect("id")
                .as_extension()
                .storage_dtype(),
            &DType::FixedSizeBinary(UUID_BYTE_LEN_U32, Nullability::Nullable)
        );
    }

    // FileStatistics min/max upgrade to FixedSizeBinary(16)-backed UUID scalars.
    let (id_stats, stats_dtype) = file
        .footer()
        .statistics()
        .vortex_expect("statistics")
        .get_by_path(&FieldPath::from_name(FieldName::from("id")))
        .vortex_expect("id stats");
    let stats_set = id_stats.to_stats_set();
    assert_eq!(
        Scalar::try_new(stats_dtype.clone(), stats_set.get(Stat::Min).as_exact())?,
        uuid_scalar(1, Nullability::Nullable)?
    );
    assert_eq!(
        Scalar::try_new(stats_dtype.clone(), stats_set.get(Stat::Max).as_exact())?,
        uuid_scalar(row_count - 1, Nullability::Nullable)?
    );

    // Full scan (normal open and with_footer) matches original table.
    for opened in [
        file.clone(),
        session
            .open_options()
            .with_footer(summary.footer().clone())
            .open_buffer(bytes)?,
    ] {
        let scanned = opened.scan()?.into_array_stream()?.read_all().await?;
        assert_arrays_eq!(scanned, table, &mut session.create_execution_ctx());
    }

    // Filter pushdown exercises zone-map pruning and comparison on upgraded UUIDs.
    let eq_filter =
        eq(col("id"), lit(uuid_scalar(8_000, Nullability::Nullable)?)).bind(file.dtype())?;
    let eq_rows = file
        .scan()?
        .with_filter(eq_filter)
        .into_array_stream()?
        .read_all()
        .await?;
    assert_eq!(eq_rows.len(), 1);

    let gt_filter =
        gt(col("id"), lit(uuid_scalar(9_990, Nullability::Nullable)?)).bind(file.dtype())?;
    let gt_rows = file
        .scan()?
        .with_filter(gt_filter)
        .into_array_stream()?
        .read_all()
        .await?;
    assert_eq!(
        gt_rows.len(),
        (9_991..row_count).filter(|i| i % 7 != 0).count()
    );
    Ok(())
}

#[tokio::test]
async fn nested_uuid_and_unstable_edition_gate() -> VortexResult<()> {
    let default_session = VortexSession::default();
    let mut ctx = default_session.create_execution_ctx();
    let uuid_dtype =
        ExtDType::<Uuid>::try_new(UuidMetadata::default(), Nullability::Nullable)?.erased();

    let list_elements = ExtensionArray::try_new(
        uuid_dtype,
        FixedSizeBinaryArray::from_option_iter(
            [Some(uuid_bytes(10)), Some(uuid_bytes(11))],
            UUID_BYTE_LEN_U32,
        )
        .into_array(),
    )?
    .into_array();
    let list_ids = ListViewArray::try_new(
        list_elements,
        buffer![0u32, 1, 2].into_array(),
        buffer![1u32, 1, 0].into_array(),
        Validity::NonNullable,
        &mut ctx,
    )?
    .into_array();
    let table = StructArray::from_fields(&[("list_ids", list_ids)])?.into_array();

    let inspector = raw_wire_inspector_session();

    // Default edition downgrades nested List<Uuid> to List<LegacyUuid(FSL)>.
    let mut legacy_bytes = ByteBufferMut::empty();
    default_session
        .write_options()
        .write(&mut legacy_bytes, table.clone().to_array_stream())
        .await?;
    let legacy_bytes = legacy_bytes.freeze();
    let DType::List(raw_elem, _) = inspector
        .open_options()
        .open_buffer(legacy_bytes.clone())?
        .dtype()
        .as_struct_fields()
        .field("list_ids")
        .vortex_expect("list_ids")
    else {
        vortex_bail!("expected list_ids to be a List");
    };
    assert_eq!(
        raw_elem.as_extension().storage_dtype(),
        &DType::FixedSizeList(
            Arc::new(DType::Primitive(PType::U8, Nullability::NonNullable)),
            UUID_BYTE_LEN_U32,
            Nullability::Nullable,
        )
    );
    let read_legacy = default_session
        .open_options()
        .open_buffer(legacy_bytes)?
        .scan()?
        .into_array_stream()?
        .read_all()
        .await?;
    assert_arrays_eq!(
        read_legacy,
        table,
        &mut default_session.create_execution_ctx()
    );

    // UNSTABLE edition writes FixedSizeBinary[16] directly on disk.
    let unstable_session = VortexSession::default();
    unstable_session.enable_edition(UNSTABLE)?;
    let mut fsb_bytes = ByteBufferMut::empty();
    unstable_session
        .write_options()
        .write(&mut fsb_bytes, table.clone().to_array_stream())
        .await?;
    let fsb_bytes = fsb_bytes.freeze();
    let DType::List(raw_fsb_elem, _) = inspector
        .open_options()
        .open_buffer(fsb_bytes.clone())?
        .dtype()
        .as_struct_fields()
        .field("list_ids")
        .vortex_expect("list_ids")
    else {
        vortex_bail!("expected list_ids to be a List");
    };
    assert_eq!(
        raw_fsb_elem.as_extension().storage_dtype(),
        &DType::FixedSizeBinary(UUID_BYTE_LEN_U32, Nullability::Nullable)
    );
    let read_fsb = default_session
        .open_options()
        .open_buffer(fsb_bytes)?
        .scan()?
        .into_array_stream()?
        .read_all()
        .await?;
    assert_arrays_eq!(read_fsb, table, &mut default_session.create_execution_ctx());

    // Plain FixedSizeBinary (not wrapped in Uuid) is still rejected under default editions.
    let plain_fsb =
        FixedSizeBinaryArray::from_iter([uuid_bytes(1)], UUID_BYTE_LEN_U32).into_array();
    let mut rejected = ByteBufferMut::empty();
    let Err(err) = default_session
        .write_options()
        .write(&mut rejected, plain_fsb.to_array_stream())
        .await
    else {
        panic!("plain FixedSizeBinary must still be rejected by default editions");
    };
    assert!(
        err.to_string()
            .contains("FixedSizeBinary DType not permitted"),
        "unexpected error: {err}"
    );
    Ok(())
}
