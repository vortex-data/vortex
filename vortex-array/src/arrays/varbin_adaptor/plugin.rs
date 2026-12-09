// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! [`ArrayPlugin`] implementation for [`VarBinAdaptor`].

use std::ops::Range;

use num_traits::AsPrimitive;
use prost::Message;
use vortex_buffer::Buffer;
use vortex_error::VortexResult;
use vortex_error::vortex_ensure;
use vortex_error::vortex_ensure_eq;
use vortex_error::vortex_err;
use vortex_session::VortexSession;

use super::VarBinAdaptor;
use super::VarBinAdaptorArrayExt;
use super::VarBinAdaptorArraySlotsExt;
use super::VarBinAdaptorMetadata;
use super::offset_at;
use super::varbin_adaptor_id;
use crate::ArrayDeserialization;
use crate::ArrayId;
use crate::ArrayPlugin;
use crate::ArrayRef;
use crate::ArraySerialization;
use crate::ArrayView;
use crate::IntoArray;
use crate::VTable;
use crate::VortexSessionExecute;
use crate::arrays::PrimitiveArray;
use crate::dtype::DType;
use crate::dtype::Nullability;
use crate::dtype::PType;
use crate::match_each_integer_ptype;
use crate::optimizer::ArrayOptimizer;
use crate::validity::Validity;

impl ArrayPlugin for VarBinAdaptor {
    fn id(&self) -> ArrayId {
        VTable::id(self)
    }

    fn serialize(
        &self,
        array: &ArrayRef,
        session: &VortexSession,
    ) -> VortexResult<Option<ArraySerialization>> {
        let view = array.as_opt::<VarBinAdaptor>().ok_or_else(|| {
            vortex_err!(
                "VarBinAdaptor plugin cannot serialize {}",
                array.encoding_id()
            )
        })?;
        // A sliced array keeps the whole bytes child; write only the bytes its rows span.
        let trimmed = trim_bytes(view, session)?;
        let view = trimmed
            .as_ref()
            .and_then(|array| array.as_opt::<VarBinAdaptor>())
            .unwrap_or(view);
        let metadata = VarBinAdaptorMetadata {
            bytes_len: view.bytes().len() as u64,
            offsets_ptype: view.offsets().dtype().as_ptype().into(),
            has_validity: view.validity_child().is_some(),
        };
        Ok(Some(ArraySerialization::from_array(
            varbin_adaptor_id(),
            view.array(),
            metadata.encode_to_vec(),
        )))
    }

    fn deserialize(
        &self,
        parts: ArrayDeserialization<'_>,
        _session: &VortexSession,
    ) -> VortexResult<ArrayRef> {
        vortex_ensure_eq!(
            parts.serialized_id,
            varbin_adaptor_id(),
            "VarBinAdaptor plugin does not recognize serialized ID {}",
            parts.serialized_id
        );
        let ArrayDeserialization {
            dtype,
            len,
            metadata,
            buffers,
            children,
            ..
        } = parts;
        vortex_ensure!(
            matches!(dtype, DType::Utf8(_) | DType::Binary(_)),
            "VarBinAdaptorArray requires a Utf8 or Binary dtype, got {dtype}"
        );
        vortex_ensure!(buffers.is_empty(), "VarBinAdaptorArray has no buffers");
        let metadata = VarBinAdaptorMetadata::decode(metadata)?;
        let offsets_ptype = PType::try_from(metadata.offsets_ptype).map_err(|_| {
            vortex_err!(
                "VarBinAdaptor invalid offsets_ptype {}",
                metadata.offsets_ptype
            )
        })?;
        vortex_ensure!(
            offsets_ptype.is_int(),
            "VarBinAdaptor offsets must be integers, got {offsets_ptype}"
        );
        vortex_ensure!(
            !metadata.has_validity || dtype.is_nullable(),
            "Non-nullable VarBinAdaptorArray cannot have a validity child"
        );
        let required = 2 + usize::from(metadata.has_validity);
        vortex_ensure!(
            children.len() >= required,
            "VarBinAdaptorArray expects {required} children, got {}",
            children.len()
        );
        let bytes_len = usize::try_from(metadata.bytes_len)
            .map_err(|_| vortex_err!("VarBinAdaptor bytes_len {} overflows", metadata.bytes_len))?;
        let offsets_len = len
            .checked_add(1)
            .ok_or_else(|| vortex_err!("VarBinAdaptor len overflows"))?;

        let bytes = children.get(
            0,
            &DType::Primitive(PType::U8, Nullability::NonNullable),
            bytes_len,
        )?;
        let offsets = children.get(
            1,
            &DType::Primitive(offsets_ptype, Nullability::NonNullable),
            offsets_len,
        )?;
        let validity = if metadata.has_validity {
            Validity::Array(children.get(2, &Validity::DTYPE, len)?)
        } else {
            Validity::from(dtype.nullability())
        };
        Ok(VarBinAdaptor::try_new(dtype.clone(), bytes, offsets, validity)?.into_array())
    }
}

/// Returns the array with its bytes child sliced to the span of its rows and its offsets rebased
/// to start at `0`, or `None` when the rows already span the whole child.
///
/// Note: when sliced, the rebased offsets are written as a fresh uncompressed `PrimitiveArray`.
fn trim_bytes(
    view: ArrayView<'_, VarBinAdaptor>,
    session: &VortexSession,
) -> VortexResult<Option<ArrayRef>> {
    let mut ctx = session.create_execution_ctx();
    let bytes_len = view.bytes().len();
    let last_idx = view.len();
    // Fast path for the common unsliced case: avoid decoding the entire offsets child when the
    // endpoints already span `0..bytes_len`.
    if offset_at(view.offsets(), 0, &mut ctx)? == 0
        && offset_at(view.offsets(), last_idx, &mut ctx)? == bytes_len
    {
        return Ok(None);
    }
    let offsets = view.offsets().clone().execute::<PrimitiveArray>(&mut ctx)?;
    let Some((span, rebased)) = rebase_offsets(&offsets, bytes_len)? else {
        return Ok(None);
    };
    Ok(Some(
        VarBinAdaptor::try_new(
            view.dtype().clone(),
            view.bytes().slice(span)?.optimize_ctx(session)?,
            rebased,
            view.varbin_adaptor_validity(),
        )?
        .into_array(),
    ))
}

/// Returns the byte span of `offsets` and the offsets rebased to start at `0`, or `None` when
/// they already span all `bytes_len` bytes.
fn rebase_offsets(
    offsets: &PrimitiveArray,
    bytes_len: usize,
) -> VortexResult<Option<(Range<usize>, ArrayRef)>> {
    match_each_integer_ptype!(offsets.ptype(), |P| {
        let values = offsets.as_slice::<P>();
        let Some(span) = offsets_span(values, bytes_len)? else {
            return Ok(None);
        };
        let first = values[0];
        if span == (0..bytes_len) {
            return Ok(None);
        }
        let rebased: Buffer<P> = values.iter().map(|&offset| offset - first).collect();
        Ok(Some((
            span,
            PrimitiveArray::new(rebased, Validity::NonNullable).into_array(),
        )))
    })
}

/// Returns the byte range that `offsets` span, or `None` when there are none.
///
/// Fails when the offsets are negative, decrease, or run past `bytes_len`.
fn offsets_span<P>(offsets: &[P], bytes_len: usize) -> VortexResult<Option<Range<usize>>>
where
    P: Copy + Default + PartialOrd + AsPrimitive<usize>,
{
    let (Some(&first), Some(&last)) = (offsets.first(), offsets.last()) else {
        return Ok(None);
    };
    vortex_ensure!(
        first >= P::default() && offsets.is_sorted(),
        "VarBinAdaptor offsets must be non-negative and non-decreasing"
    );
    let span: Range<usize> = first.as_()..last.as_();
    vortex_ensure!(
        span.end <= bytes_len,
        "VarBinAdaptor offsets end at {} past {bytes_len} bytes",
        span.end
    );
    Ok(Some(span))
}
