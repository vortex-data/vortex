// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

use std::fmt::Display;
use std::fmt::Formatter;
use std::hash::Hash;
use std::hash::Hasher;

use vortex_array::Array;
use vortex_array::ArrayEq;
use vortex_array::ArrayHash;
use vortex_array::ArrayId;
use vortex_array::ArrayParts;
use vortex_array::ArrayRef;
use vortex_array::ArrayView;
use vortex_array::EqMode;
use vortex_array::ExecutionCtx;
use vortex_array::ExecutionResult;
use vortex_array::IntoArray;
use vortex_array::ProbeState;
use vortex_array::TypedArrayRef;
use vortex_array::array_slots;
use vortex_array::arrays::Primitive;
use vortex_array::arrays::PrimitiveArray;
use vortex_array::buffer::BufferHandle;
use vortex_array::dtype::DType;
use vortex_array::dtype::Nullability::NonNullable;
use vortex_array::dtype::PType;
use vortex_array::scalar::Scalar;
use vortex_array::vtable::OperationsVTable;
use vortex_array::vtable::VTable;
use vortex_array::vtable::ValidityChild;
use vortex_array::vtable::ValidityVTableFromChild;
use vortex_buffer::Buffer;
use vortex_error::VortexExpect;
use vortex_error::VortexResult;
use vortex_error::vortex_bail;
use vortex_error::vortex_ensure;
use vortex_error::vortex_panic;
use vortex_session::registry::CachedId;

/// A lossless float split into approximate multiples and optional ULP adjustments.
pub type FloatMultArray = Array<FloatMult>;

#[array_slots(FloatMult)]
pub struct FloatMultSlots {
    /// Signed integer multiples encoded in float order.
    #[slot(0)]
    pub primary: ArrayRef,
    /// Signed ULP adjustments with zero moved to the unsigned midpoint.
    #[slot(1)]
    pub secondary: Option<ArrayRef>,
}

/// Metadata held in memory for a [`FloatMultArray`].
#[derive(Clone, Debug)]
pub struct FloatMultData {
    pub(crate) base_bits: u64,
}

impl Display for FloatMultData {
    fn fmt(&self, f: &mut Formatter<'_>) -> std::fmt::Result {
        write!(f, "base_bits: {}", self.base_bits)
    }
}

impl ArrayHash for FloatMultData {
    fn array_hash<H: Hasher>(&self, state: &mut H, _accuracy: EqMode) {
        self.base_bits.hash(state);
    }
}

impl ArrayEq for FloatMultData {
    fn array_eq(&self, other: &Self, _accuracy: EqMode) -> bool {
        self.base_bits == other.base_bits
    }
}

/// The encoding vtable for [`FloatMultArray`].
#[derive(Clone, Debug)]
pub struct FloatMult;

impl VTable for FloatMult {
    type TypedArrayData = FloatMultData;
    type OperationsVTable = Self;
    type ValidityVTable = ValidityVTableFromChild;

    fn id(&self) -> ArrayId {
        static ID: CachedId = CachedId::new("vortex.float_mult");
        *ID
    }

    fn validate(
        &self,
        data: &Self::TypedArrayData,
        dtype: &DType,
        len: usize,
        slots: &[Option<ArrayRef>],
    ) -> VortexResult<()> {
        let ptype = PType::try_from(dtype)?;
        let latent_ptype = latent_ptype(ptype)?;
        validate_base_bits(data.base_bits, ptype)?;

        let slots = FloatMultSlotsView::from_slots(slots);
        let expected_primary = DType::Primitive(latent_ptype, dtype.nullability());
        vortex_ensure!(
            slots.primary.dtype() == &expected_primary,
            "expected primary dtype {expected_primary}, got {}",
            slots.primary.dtype()
        );
        vortex_ensure!(
            slots.primary.len() == len,
            "FloatMult child length differs from {len}"
        );
        if let Some(secondary) = slots.secondary {
            let expected_secondary = DType::Primitive(latent_ptype, NonNullable);
            vortex_ensure!(
                secondary.dtype() == &expected_secondary,
                "expected secondary dtype {expected_secondary}, got {}",
                secondary.dtype()
            );
            vortex_ensure!(
                secondary.len() == len,
                "FloatMult child length differs from {len}"
            );
        }
        Ok(())
    }

    fn nbuffers(_array: ArrayView<'_, Self>) -> usize {
        0
    }

    fn buffer(_array: ArrayView<'_, Self>, idx: usize) -> BufferHandle {
        vortex_panic!("FloatMultArray buffer index {idx} out of bounds")
    }

    fn buffer_name(_array: ArrayView<'_, Self>, idx: usize) -> Option<String> {
        vortex_panic!("FloatMultArray buffer_name index {idx} out of bounds")
    }

    fn with_buffers(
        &self,
        array: ArrayView<'_, Self>,
        buffers: &[BufferHandle],
    ) -> VortexResult<ArrayParts<Self>> {
        vortex_array::vtable::with_empty_buffers(self, array, buffers)
    }

    fn slot_name(_array: ArrayView<'_, Self>, idx: usize) -> String {
        FloatMultSlots::NAMES[idx].to_string()
    }

    fn execute(array: Array<Self>, ctx: &mut ExecutionCtx) -> VortexResult<ExecutionResult> {
        Ok(ExecutionResult::done(
            decode(array.as_view(), ctx)?.into_array(),
        ))
    }
}

impl OperationsVTable<FloatMult> for FloatMult {
    type ProbeState = ();

    fn probe_scalar(
        state: &mut ProbeState<'_, FloatMult>,
        index: usize,
        ctx: &mut ExecutionCtx,
    ) -> VortexResult<Scalar> {
        let array = state.array();
        let primary = state
            .slot(FloatMultSlots::PRIMARY)?
            .vortex_expect("validated FloatMult primary slot")
            .execute_scalar(index, ctx)?;
        if primary.is_null() {
            return Ok(Scalar::null(array.dtype().clone()));
        }
        let ptype = PType::try_from(array.dtype())?;
        let secondary = if array.secondary().is_some() {
            Some(
                state
                    .slot(FloatMultSlots::SECONDARY)?
                    .vortex_expect("validated FloatMult secondary slot")
                    .execute_scalar(index, ctx)?,
            )
        } else {
            None
        };
        Ok(match ptype {
            PType::F32 => {
                let primary = primary
                    .as_primitive()
                    .typed_value::<u32>()
                    .vortex_expect("validated primary scalar");
                let base = array.data().base_f32()?;
                let value = if let Some(secondary) = secondary {
                    join_f32(
                        primary,
                        secondary
                            .as_primitive()
                            .typed_value::<u32>()
                            .vortex_expect("validated secondary scalar"),
                        base,
                    )
                } else {
                    int_float_from_u32(primary) * base
                };
                Scalar::primitive(value, array.dtype().nullability())
            }
            PType::F64 => {
                let primary = primary
                    .as_primitive()
                    .typed_value::<u64>()
                    .vortex_expect("validated primary scalar");
                let base = array.data().base_f64()?;
                let value = if let Some(secondary) = secondary {
                    join_f64(
                        primary,
                        secondary
                            .as_primitive()
                            .typed_value::<u64>()
                            .vortex_expect("validated secondary scalar"),
                        base,
                    )
                } else {
                    int_float_from_u64(primary) * base
                };
                Scalar::primitive(value, array.dtype().nullability())
            }
            ptype => vortex_panic!("unsupported FloatMult ptype {ptype}"),
        })
    }

    fn scalar_at(
        array: ArrayView<'_, FloatMult>,
        index: usize,
        ctx: &mut ExecutionCtx,
    ) -> VortexResult<Scalar> {
        Self::probe_scalar(&mut ProbeState::once(array), index, ctx)
    }
}

impl ValidityChild<FloatMult> for FloatMult {
    fn validity_child(array: ArrayView<'_, FloatMult>) -> ArrayRef {
        array.primary().clone()
    }
}

impl FloatMultData {
    pub(crate) fn base(&self, ptype: PType) -> VortexResult<f64> {
        match ptype {
            PType::F32 => Ok(f64::from(self.base_f32()?)),
            PType::F64 => self.base_f64(),
            _ => vortex_bail!("FloatMult requires f32 or f64, got {ptype}"),
        }
    }

    pub(crate) fn base_f32(&self) -> VortexResult<f32> {
        let bits = u32::try_from(self.base_bits).map_err(|_| {
            vortex_error::vortex_err!(
                "FloatMult f32 base_bits must fit in u32, got {}",
                self.base_bits
            )
        })?;
        Ok(f32::from_bits(bits))
    }

    pub(crate) fn base_f64(&self) -> VortexResult<f64> {
        Ok(f64::from_bits(self.base_bits))
    }
}

/// Extension methods on [`FloatMultArray`] and its views.
pub trait FloatMultArrayExt: TypedArrayRef<FloatMult> {
    /// Return the multiplier base as an `f64` value.
    fn base(&self) -> f64 {
        self.deref()
            .base(
                match PType::try_from(self.primary().dtype())
                    .vortex_expect("validated FloatMult primary dtype")
                {
                    PType::U32 => PType::F32,
                    PType::U64 => PType::F64,
                    _ => vortex_panic!("validated FloatMult primary dtype must be unsigned"),
                },
            )
            .vortex_expect("validated FloatMult base")
    }
}

impl<T: TypedArrayRef<FloatMult>> FloatMultArrayExt for T {}

impl FloatMult {
    /// Construct a [`FloatMultArray`] from one or two latent children.
    pub fn try_new(
        primary: ArrayRef,
        secondary: Option<ArrayRef>,
        float_ptype: PType,
        base: f64,
    ) -> VortexResult<FloatMultArray> {
        let base_bits = match float_ptype {
            PType::F32 => u64::from(narrow_f32(base).to_bits()),
            PType::F64 => base.to_bits(),
            _ => vortex_bail!("FloatMult requires f32 or f64, got {float_ptype}"),
        };
        let dtype = DType::Primitive(float_ptype, primary.dtype().nullability());
        let len = primary.len();
        let slots = FloatMultSlots { primary, secondary }.into_slots();
        Array::try_from_parts(ArrayParts::new(
            FloatMult,
            dtype,
            len,
            FloatMultData { base_bits },
            slots,
        ))
    }

    /// Split a canonical float array into two unsigned latent children.
    pub fn from_primitive(
        array: ArrayView<'_, Primitive>,
        base: f64,
    ) -> VortexResult<FloatMultArray> {
        let validity = array.validity()?;
        match array.ptype() {
            PType::F32 => {
                let base = narrow_f32(base);
                vortex_ensure!(
                    base.is_finite() && base.abs() > 0.0,
                    "FloatMult base must be finite and nonzero"
                );
                let (primary, secondary): (Vec<_>, Vec<_>) = array
                    .as_slice::<f32>()
                    .iter()
                    .copied()
                    .map(|value| split_f32(value, base))
                    .unzip();
                Self::try_new(
                    PrimitiveArray::new(Buffer::from(primary), validity).into_array(),
                    Some(
                        PrimitiveArray::new(Buffer::from(secondary), NonNullable.into())
                            .into_array(),
                    ),
                    PType::F32,
                    f64::from(base),
                )
            }
            PType::F64 => {
                vortex_ensure!(
                    base.is_finite() && base.abs() > 0.0,
                    "FloatMult base must be finite and nonzero"
                );
                let (primary, secondary): (Vec<_>, Vec<_>) = array
                    .as_slice::<f64>()
                    .iter()
                    .copied()
                    .map(|value| split_f64(value, base))
                    .unzip();
                Self::try_new(
                    PrimitiveArray::new(Buffer::from(primary), validity).into_array(),
                    Some(
                        PrimitiveArray::new(Buffer::from(secondary), NonNullable.into())
                            .into_array(),
                    ),
                    PType::F64,
                    base,
                )
            }
            ptype => vortex_bail!("FloatMult requires f32 or f64, got {ptype}"),
        }
    }

    /// Split floats when every ULP adjustment is zero, omitting the `secondary` child.
    pub fn from_primitive_constant_secondary(
        array: ArrayView<'_, Primitive>,
        base: f64,
    ) -> VortexResult<Option<FloatMultArray>> {
        let validity = array.validity()?;
        let len = array.len();
        match array.ptype() {
            PType::F32 => {
                let base = narrow_f32(base);
                vortex_ensure!(
                    base.is_finite() && base.abs() > 0.0,
                    "FloatMult base must be finite and nonzero"
                );
                let mut primary = Vec::with_capacity(len);
                for value in array.as_slice::<f32>() {
                    let (multiple, adjustment) = split_f32(*value, base);
                    if adjustment != 1_u32 << 31 {
                        return Ok(None);
                    }
                    primary.push(multiple);
                }
                Ok(Some(Self::try_new(
                    PrimitiveArray::new(Buffer::from(primary), validity).into_array(),
                    None,
                    PType::F32,
                    f64::from(base),
                )?))
            }
            PType::F64 => {
                vortex_ensure!(
                    base.is_finite() && base.abs() > 0.0,
                    "FloatMult base must be finite and nonzero"
                );
                let mut primary = Vec::with_capacity(len);
                for value in array.as_slice::<f64>() {
                    let (multiple, adjustment) = split_f64(*value, base);
                    if adjustment != 1_u64 << 63 {
                        return Ok(None);
                    }
                    primary.push(multiple);
                }
                Ok(Some(Self::try_new(
                    PrimitiveArray::new(Buffer::from(primary), validity).into_array(),
                    None,
                    PType::F64,
                    base,
                )?))
            }
            ptype => vortex_bail!("FloatMult requires f32 or f64, got {ptype}"),
        }
    }
}

pub(crate) fn latent_ptype(ptype: PType) -> VortexResult<PType> {
    match ptype {
        PType::F32 => Ok(PType::U32),
        PType::F64 => Ok(PType::U64),
        _ => vortex_bail!("FloatMult requires f32 or f64, got {ptype}"),
    }
}

pub(crate) fn validate_base_bits(base_bits: u64, ptype: PType) -> VortexResult<()> {
    let data = FloatMultData { base_bits };
    let base = data.base(ptype)?;
    vortex_ensure!(
        base.is_finite() && base.abs() > 0.0,
        "FloatMult base must be finite and nonzero"
    );
    Ok(())
}

#[allow(clippy::cast_possible_truncation)]
pub(crate) fn narrow_f32(value: f64) -> f32 {
    value as f32
}

#[allow(clippy::cast_possible_truncation)]
fn int_float_to_u32(value: f32) -> u32 {
    let absolute = value.abs();
    let greatest_precise_integer = 1_u32 << f32::MANTISSA_DIGITS;
    let greatest_precise_float = greatest_precise_integer as f32;
    let absolute_integer = if absolute < greatest_precise_float {
        absolute as u32
    } else {
        greatest_precise_integer + (absolute.to_bits() - greatest_precise_float.to_bits())
    };
    if value.is_sign_positive() {
        (1_u32 << 31) + absolute_integer
    } else {
        (1_u32 << 31) - 1 - absolute_integer
    }
}

fn int_float_from_u32(value: u32) -> f32 {
    let middle = 1_u32 << 31;
    let (absolute, positive) = if value >= middle {
        (value - middle, true)
    } else {
        (middle - 1 - value, false)
    };
    let greatest_precise_integer = 1_u32 << f32::MANTISSA_DIGITS;
    let greatest_precise_float = greatest_precise_integer as f32;
    let absolute_float = if absolute < greatest_precise_integer {
        absolute as f32
    } else {
        f32::from_bits(greatest_precise_float.to_bits() + absolute - greatest_precise_integer)
    };
    if positive {
        absolute_float
    } else {
        -absolute_float
    }
}

#[allow(clippy::cast_possible_truncation)]
fn int_float_to_u64(value: f64) -> u64 {
    let absolute = value.abs();
    let greatest_precise_integer = 1_u64 << f64::MANTISSA_DIGITS;
    let greatest_precise_float = greatest_precise_integer as f64;
    let absolute_integer = if absolute < greatest_precise_float {
        absolute as u64
    } else {
        greatest_precise_integer + (absolute.to_bits() - greatest_precise_float.to_bits())
    };
    if value.is_sign_positive() {
        (1_u64 << 63) + absolute_integer
    } else {
        (1_u64 << 63) - 1 - absolute_integer
    }
}

fn int_float_from_u64(value: u64) -> f64 {
    let middle = 1_u64 << 63;
    let (absolute, positive) = if value >= middle {
        (value - middle, true)
    } else {
        (middle - 1 - value, false)
    };
    let greatest_precise_integer = 1_u64 << f64::MANTISSA_DIGITS;
    let greatest_precise_float = greatest_precise_integer as f64;
    let absolute_float = if absolute < greatest_precise_integer {
        absolute as f64
    } else {
        f64::from_bits(greatest_precise_float.to_bits() + absolute - greatest_precise_integer)
    };
    if positive {
        absolute_float
    } else {
        -absolute_float
    }
}

fn ordered_u32(value: f32) -> u32 {
    let bits = value.to_bits();
    if bits & (1_u32 << 31) == 0 {
        bits ^ (1_u32 << 31)
    } else {
        !bits
    }
}

fn ordered_u64(value: f64) -> u64 {
    let bits = value.to_bits();
    if bits & (1_u64 << 63) == 0 {
        bits ^ (1_u64 << 63)
    } else {
        !bits
    }
}

fn from_ordered_u32(ordered: u32) -> f32 {
    let bits = if ordered & (1_u32 << 31) == 0 {
        !ordered
    } else {
        ordered ^ (1_u32 << 31)
    };
    f32::from_bits(bits)
}

fn from_ordered_u64(ordered: u64) -> f64 {
    let bits = if ordered & (1_u64 << 63) == 0 {
        !ordered
    } else {
        ordered ^ (1_u64 << 63)
    };
    f64::from_bits(bits)
}

pub(crate) fn split_f32(value: f32, base: f32) -> (u32, u32) {
    let multiple = (value / base).round();
    let primary = int_float_to_u32(multiple);
    let secondary = ordered_u32(value)
        .wrapping_sub(ordered_u32(multiple * base))
        .wrapping_add(1_u32 << 31);
    (primary, secondary)
}

pub(crate) fn split_f64(value: f64, base: f64) -> (u64, u64) {
    let multiple = (value / base).round();
    let primary = int_float_to_u64(multiple);
    let secondary = ordered_u64(value)
        .wrapping_sub(ordered_u64(multiple * base))
        .wrapping_add(1_u64 << 63);
    (primary, secondary)
}

fn join_f32(primary: u32, secondary: u32, base: f32) -> f32 {
    let approximate = int_float_from_u32(primary) * base;
    from_ordered_u32(ordered_u32(approximate).wrapping_add(secondary.wrapping_add(1_u32 << 31)))
}

fn join_f64(primary: u64, secondary: u64, base: f64) -> f64 {
    let approximate = int_float_from_u64(primary) * base;
    from_ordered_u64(ordered_u64(approximate).wrapping_add(secondary.wrapping_add(1_u64 << 63)))
}

fn decode(array: ArrayView<'_, FloatMult>, ctx: &mut ExecutionCtx) -> VortexResult<PrimitiveArray> {
    let primary = array.primary().clone().execute::<PrimitiveArray>(ctx)?;
    let validity = primary.validity()?;
    let Some(secondary) = array.secondary() else {
        return Ok(match PType::try_from(array.dtype())? {
            PType::F32 => {
                let base = array.data().base_f32()?;
                let values = Buffer::from_trusted_len_iter(
                    primary
                        .as_slice::<u32>()
                        .iter()
                        .map(|&primary| int_float_from_u32(primary) * base),
                );
                PrimitiveArray::new(values, validity)
            }
            PType::F64 => {
                let base = array.data().base_f64()?;
                let values = Buffer::from_trusted_len_iter(
                    primary
                        .as_slice::<u64>()
                        .iter()
                        .map(|&primary| int_float_from_u64(primary) * base),
                );
                PrimitiveArray::new(values, validity)
            }
            ptype => vortex_panic!("unsupported FloatMult ptype {ptype}"),
        });
    };

    let secondary = secondary.clone().execute::<PrimitiveArray>(ctx)?;
    Ok(match PType::try_from(array.dtype())? {
        PType::F32 => {
            let base = array.data().base_f32()?;
            let values = Buffer::from_trusted_len_iter(
                primary
                    .as_slice::<u32>()
                    .iter()
                    .zip(secondary.as_slice::<u32>())
                    .map(|(&primary, &secondary)| join_f32(primary, secondary, base)),
            );
            PrimitiveArray::new(values, validity)
        }
        PType::F64 => {
            let base = array.data().base_f64()?;
            let values = Buffer::from_trusted_len_iter(
                primary
                    .as_slice::<u64>()
                    .iter()
                    .zip(secondary.as_slice::<u64>())
                    .map(|(&primary, &secondary)| join_f64(primary, secondary, base)),
            );
            PrimitiveArray::new(values, validity)
        }
        ptype => vortex_panic!("unsupported FloatMult ptype {ptype}"),
    })
}
