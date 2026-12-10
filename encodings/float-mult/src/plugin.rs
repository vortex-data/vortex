// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! [`ArrayPlugin`] implementation and wire metadata for [`FloatMult`].
//!
//! A `vortex.float_mult` node has no buffers. Its parent supplies the floating-point dtype (`f32`
//! or `f64`) and logical length. Children appear in fixed order: `[primary]` when `has_secondary`
//! is false, or `[primary, secondary]` when `has_secondary` is true. Any trailing extra children
//! after the declared ones are ignored.

use prost::Message as _;
use vortex_array::Array;
use vortex_array::ArrayDeserialization;
use vortex_array::ArrayId;
use vortex_array::ArrayParts;
use vortex_array::ArrayPlugin;
use vortex_array::ArrayRef;
use vortex_array::ArraySerialization;
use vortex_array::IntoArray;
use vortex_array::VTable;
use vortex_array::dtype::DType;
use vortex_array::dtype::Nullability::NonNullable;
use vortex_array::dtype::PType;
use vortex_error::VortexResult;
use vortex_error::vortex_ensure;
use vortex_error::vortex_ensure_eq;
use vortex_error::vortex_err;
use vortex_session::VortexSession;

use crate::FloatMult;
use crate::FloatMultArraySlotsExt;
use crate::FloatMultData;
use crate::FloatMultSlots;
use crate::array::latent_ptype;
use crate::array::validate_base_bits;

/// Wire metadata for [`FloatMult`].
#[derive(Clone, prost::Message)]
pub struct FloatMultMetadata {
    /// IEEE-754 bits of the finite, nonzero multiplier base (`f32::to_bits() as u64` for `f32`,
    /// `f64::to_bits()` for `f64`).
    #[prost(fixed64, tag = "1")]
    pub base_bits: u64,
    /// Whether the optional `secondary` (signed ULP adjustments) child is present after `primary`.
    #[prost(bool, tag = "2")]
    pub has_secondary: bool,
}

impl ArrayPlugin for FloatMult {
    fn id(&self) -> ArrayId {
        VTable::id(self)
    }

    fn serialize(
        &self,
        array: &ArrayRef,
        _session: &VortexSession,
    ) -> VortexResult<Option<ArraySerialization>> {
        let view = array.as_opt::<FloatMult>().ok_or_else(|| {
            vortex_err!(
                "FloatMult plugin cannot serialize an array of encoding {}",
                array.encoding_id()
            )
        })?;
        let has_secondary = view.secondary().is_some();
        let metadata = FloatMultMetadata {
            base_bits: view.data().base_bits,
            has_secondary,
        }
        .encode_to_vec();

        let mut children = Vec::with_capacity(if has_secondary { 2 } else { 1 });
        children.push(view.primary().clone());
        if let Some(secondary) = view.secondary() {
            children.push(secondary.clone());
        }

        Ok(Some(ArraySerialization::new(
            ArrayPlugin::id(self),
            metadata,
            vec![],
            children,
        )))
    }

    fn deserialize(
        &self,
        parts: ArrayDeserialization<'_>,
        _session: &VortexSession,
    ) -> VortexResult<ArrayRef> {
        vortex_ensure_eq!(
            parts.serialized_id,
            ArrayPlugin::id(self),
            "FloatMult plugin does not recognize serialized ID {}",
            parts.serialized_id
        );
        vortex_ensure!(
            parts.buffers.is_empty(),
            "FloatMult expects no buffers, got {}",
            parts.buffers.len()
        );

        let ptype = PType::try_from(parts.dtype)?;
        let latent_ptype = latent_ptype(ptype)?;

        let metadata = FloatMultMetadata::decode(parts.metadata)?;
        validate_base_bits(metadata.base_bits, ptype)?;

        let required_children = if metadata.has_secondary { 2 } else { 1 };
        vortex_ensure!(
            parts.children.len() >= required_children,
            "FloatMult requires at least {required_children} children, got {}",
            parts.children.len()
        );

        let primary_dtype = DType::Primitive(latent_ptype, parts.dtype.nullability());
        let primary = parts.children.get(0, &primary_dtype, parts.len)?;
        let secondary = if metadata.has_secondary {
            let secondary_dtype = DType::Primitive(latent_ptype, NonNullable);
            Some(parts.children.get(1, &secondary_dtype, parts.len)?)
        } else {
            None
        };

        let slots = FloatMultSlots { primary, secondary }.into_slots();
        Ok(Array::try_from_parts(ArrayParts::new(
            self.clone(),
            parts.dtype.clone(),
            parts.len,
            FloatMultData {
                base_bits: metadata.base_bits,
            },
            slots,
        ))?
        .into_array())
    }
}
