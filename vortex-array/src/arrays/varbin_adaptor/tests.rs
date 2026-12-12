// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

use std::sync::LazyLock;

use prost::Message;
use vortex_error::VortexResult;
use vortex_session::VortexSession;

use super::VarBinAdaptor;
use super::VarBinAdaptorMetadata;
use super::varbin_adaptor_id;
use crate::ArrayDeserialization;
use crate::ArrayPlugin;
use crate::ArrayRef;
use crate::IntoArray;
use crate::VortexSessionExecute;
use crate::arrays::BoolArray;
use crate::arrays::PrimitiveArray;
use crate::arrays::VarBinViewArray;
use crate::arrays::slice::SliceReduce;
use crate::assert_arrays_eq;
use crate::buffer::BufferHandle;
use crate::dtype::DType;
use crate::dtype::Nullability;
use crate::dtype::PType;
use crate::session::ArraySession;
use crate::test_harness::check_metadata;
use crate::validity::Validity;

static SESSION: LazyLock<VortexSession> = LazyLock::new(|| {
    let session = VortexSession::empty().with::<ArraySession>();
    crate::initialize(&session);
    session
});

fn make_adaptor(
    rows: impl IntoIterator<Item = Option<&'static str>>,
    nullable: bool,
) -> VortexResult<(ArrayRef, VarBinViewArray)> {
    let mut ctx = SESSION.create_execution_ctx();
    let expected = if nullable {
        VarBinViewArray::from_iter_nullable_str(rows)
    } else {
        VarBinViewArray::from_iter_str(rows.into_iter().map(|r| r.unwrap_or("")))
    };
    let (bytes, offsets, validity) = VarBinAdaptor::flatten_varbin_view(&expected, &mut ctx)?;
    let adaptor = VarBinAdaptor::try_new(
        expected.dtype().clone(),
        bytes.into_array(),
        offsets.into_array(),
        validity,
    )?;
    Ok((adaptor.into_array(), expected))
}

fn roundtrip_plugin(array: &ArrayRef) -> VortexResult<ArrayRef> {
    let serialized = VarBinAdaptor
        .serialize(array, &SESSION)?
        .expect("VarBinAdaptor plugin serializes VarBinAdaptorArray");
    let children: Vec<ArrayRef> = serialized.children.to_vec();
    let buffers: Vec<BufferHandle> = serialized
        .buffers
        .iter()
        .cloned()
        .map(BufferHandle::new_host)
        .collect();
    VarBinAdaptor.deserialize(
        ArrayDeserialization::new(
            serialized.serialized_id,
            array.dtype(),
            array.len(),
            &serialized.metadata,
            &buffers,
            &children,
        ),
        &SESSION,
    )
}

#[test]
fn metadata_golden() {
    let metadata = VarBinAdaptorMetadata {
        bytes_len: 128,
        offsets_ptype: PType::U32.into(),
        has_validity: true,
    };
    check_metadata("varbin_adaptor.metadata", &metadata.encode_to_vec());
}

#[test]
fn plugin_roundtrip_non_nullable_nullable_and_sliced() -> VortexResult<()> {
    let mut ctx = SESSION.create_execution_ctx();
    let rows = [
        Some("alpha"),
        Some("beta"),
        Some("gamma-delta"),
        Some(""),
        Some("epsilon"),
        Some("zeta"),
    ];
    let (non_null, expected) = make_adaptor(rows, false)?;
    assert_arrays_eq!(roundtrip_plugin(&non_null)?, expected, &mut ctx);

    let sliced = SliceReduce::slice(non_null.as_::<VarBinAdaptor>(), 1..5)?
        .expect("VarBinAdaptor reduces slice");
    let serialized_slice = VarBinAdaptor
        .serialize(&sliced, &SESSION)?
        .expect("VarBinAdaptor serializes slice");
    // Trimmed bytes child holds only rows 1..5 ("beta" + "gamma-delta" + "" + "epsilon").
    assert_eq!(serialized_slice.children[0].len(), 4 + 11 + 7);
    assert_arrays_eq!(
        roundtrip_plugin(&sliced)?,
        expected.as_array().slice(1..5)?,
        &mut ctx
    );

    let null_rows = [
        Some("one"),
        None,
        Some("three"),
        None,
        Some("five"),
        Some("six"),
    ];
    let (nullable, expected_null) = make_adaptor(null_rows, true)?;
    assert_arrays_eq!(roundtrip_plugin(&nullable)?, expected_null, &mut ctx);
    let sliced_null = SliceReduce::slice(nullable.as_::<VarBinAdaptor>(), 1..5)?
        .expect("VarBinAdaptor reduces nullable slice");
    assert_arrays_eq!(
        roundtrip_plugin(&sliced_null)?,
        expected_null.as_array().slice(1..5)?,
        &mut ctx
    );
    Ok(())
}

#[test]
fn deserialize_ignores_trailing_children() -> VortexResult<()> {
    let mut ctx = SESSION.create_execution_ctx();
    let extra = PrimitiveArray::from_iter([0u8; 4]).into_array();

    let (non_null, expected) = make_adaptor([Some("a"), Some("bc"), Some("def")], false)?;
    let ser = VarBinAdaptor.serialize(&non_null, &SESSION)?.unwrap();
    let mut children: Vec<ArrayRef> = ser.children.to_vec();
    children.push(extra.clone());
    let buffers: Vec<BufferHandle> = ser
        .buffers
        .iter()
        .cloned()
        .map(BufferHandle::new_host)
        .collect();
    let rebuilt = VarBinAdaptor.deserialize(
        ArrayDeserialization::new(
            varbin_adaptor_id(),
            non_null.dtype(),
            non_null.len(),
            &ser.metadata,
            &buffers,
            &children,
        ),
        &SESSION,
    )?;
    assert_arrays_eq!(rebuilt, expected, &mut ctx);

    let (nullable, expected_null) = make_adaptor([Some("a"), None, Some("def")], true)?;
    let ser_null = VarBinAdaptor.serialize(&nullable, &SESSION)?.unwrap();
    let mut children_null: Vec<ArrayRef> = ser_null.children.to_vec();
    children_null.push(extra);
    let buffers_null: Vec<BufferHandle> = ser_null
        .buffers
        .iter()
        .cloned()
        .map(BufferHandle::new_host)
        .collect();
    let rebuilt_null = VarBinAdaptor.deserialize(
        ArrayDeserialization::new(
            varbin_adaptor_id(),
            nullable.dtype(),
            nullable.len(),
            &ser_null.metadata,
            &buffers_null,
            &children_null,
        ),
        &SESSION,
    )?;
    assert_arrays_eq!(rebuilt_null, expected_null, &mut ctx);
    Ok(())
}

#[test]
fn rejects_invalid_construction_and_deserialization() -> VortexResult<()> {
    let bytes = PrimitiveArray::from_iter(*b"abcd").into_array();
    let offsets = PrimitiveArray::from_iter([0u32, 2, 4]).into_array();

    // Non-nullable dtype with AllInvalid or Array validity must be rejected.
    assert!(
        VarBinAdaptor::try_new(
            DType::Binary(Nullability::NonNullable),
            bytes.clone(),
            offsets.clone(),
            Validity::AllInvalid,
        )
        .is_err()
    );
    assert!(
        VarBinAdaptor::try_new(
            DType::Utf8(Nullability::NonNullable),
            bytes.clone(),
            offsets.clone(),
            Validity::Array(BoolArray::from_iter([true, false]).into_array()),
        )
        .is_err()
    );

    // Deserialization rejects non-nullable dtype with has_validity = true and missing children.
    let bad_meta = VarBinAdaptorMetadata {
        bytes_len: 4,
        offsets_ptype: PType::U32.into(),
        has_validity: true,
    }
    .encode_to_vec();
    let valid_child = BoolArray::from_iter([true, false]).into_array();
    assert!(
        VarBinAdaptor
            .deserialize(
                ArrayDeserialization::new(
                    varbin_adaptor_id(),
                    &DType::Utf8(Nullability::NonNullable),
                    2,
                    &bad_meta,
                    &[],
                    &vec![bytes.clone(), offsets.clone(), valid_child],
                ),
                &SESSION,
            )
            .is_err()
    );
    assert!(
        VarBinAdaptor
            .deserialize(
                ArrayDeserialization::new(
                    varbin_adaptor_id(),
                    &DType::Utf8(Nullability::Nullable),
                    2,
                    &bad_meta,
                    &[],
                    &vec![bytes, offsets],
                ),
                &SESSION,
            )
            .is_err()
    );
    Ok(())
}
