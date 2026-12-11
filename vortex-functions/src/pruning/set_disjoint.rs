// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! A compact membership falsifier over the minimum and maximum of each zone.

use std::cmp::Ordering;
use std::fmt::Display;
use std::fmt::Formatter;
use std::sync::Arc;

use vortex_array::ArrayRef;
use vortex_array::ExecutionCtx;
use vortex_array::IntoArray;
use vortex_array::arrays::BoolArray;
use vortex_array::arrays::PrimitiveArray;
use vortex_array::arrays::VarBinViewArray;
use vortex_array::dtype::DType;
use vortex_array::dtype::NativePType;
use vortex_array::dtype::Nullability;
use vortex_array::dtype::PType;
use vortex_array::kernel::SupportsFn;
use vortex_array::match_each_native_ptype;
use vortex_array::scalar::Scalar;
use vortex_array::scalar_fn::Arity;
use vortex_array::scalar_fn::ChildName;
use vortex_array::scalar_fn::ExecutionArgs;
use vortex_array::scalar_fn::ScalarFnId;
use vortex_array::scalar_fn::ScalarFnVTable;
use vortex_array::validity::Validity;
use vortex_buffer::BitBuffer;
use vortex_buffer::Buffer;
use vortex_buffer::ByteBuffer;
use vortex_error::VortexExpect;
use vortex_error::VortexResult;
use vortex_error::vortex_ensure;
use vortex_mask::Mask;
use vortex_session::registry::CachedId;

/// Sorted, distinct, non-null members, shared by clones of the pruning expression.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub(super) struct SortedValues {
    dtype: DType,
    members: Members,
    /// The least and greatest members, if there are any.
    range: Option<(Scalar, Scalar)>,
}

/// The members in the form that execution compares them.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
enum Members {
    /// Native values in the total order of their type.
    Primitive(PType, ByteBuffer),
    /// UTF-8 or binary values in byte order.
    Bytes(Arc<[ByteBuffer]>),
}

impl SortedValues {
    /// Whether members of `dtype` compare natively in the order of their min/max aggregates. In
    /// particular, floating-point order distinguishes signed zero and NaN bit patterns.
    pub(super) fn supports(dtype: &DType) -> bool {
        matches!(
            dtype,
            DType::Primitive(..) | DType::Utf8(_) | DType::Binary(_)
        )
    }

    /// The members of a list of `dtype` elements, which must be [supported](Self::supports).
    pub(super) fn new(dtype: DType, elements: Vec<Scalar>) -> Self {
        debug_assert!(Self::supports(&dtype));
        let values = elements
            .into_iter()
            .filter(|value| !value.is_null())
            .collect::<Vec<_>>();
        let order = |a: &&Scalar, b: &&Scalar| a.partial_cmp(b).unwrap_or(Ordering::Equal);
        let range = values
            .iter()
            .min_by(order)
            .cloned()
            .zip(values.iter().max_by(order).cloned());
        let members = match &dtype {
            DType::Primitive(ptype, _) => {
                match_each_native_ptype!(*ptype, |T| { primitive_members::<T>(&values) })
            }
            _ => {
                let mut bytes = values.iter().map(member_bytes).collect::<Vec<_>>();
                bytes.sort_unstable();
                bytes.dedup();
                Members::Bytes(bytes.into())
            }
        };
        Self {
            dtype,
            members,
            range,
        }
    }

    fn len(&self) -> usize {
        match &self.members {
            Members::Primitive(ptype, natives) => natives.len() / ptype.byte_width(),
            Members::Bytes(members) => members.len(),
        }
    }
}

fn primitive_members<T: NativePType>(values: &[Scalar]) -> Members {
    let mut natives = values
        .iter()
        .map(|value| {
            value
                .as_primitive()
                .typed_value::<T>()
                .vortex_expect("set members are non-null")
        })
        .collect::<Vec<T>>();
    natives.sort_unstable_by(|a, b| a.total_compare(*b));
    natives.dedup_by(|a, b| a.total_compare(*b).is_eq());
    Members::Primitive(T::PTYPE, Buffer::from_iter(natives).into_byte_buffer())
}

fn member_bytes(value: &Scalar) -> ByteBuffer {
    match value.dtype() {
        DType::Utf8(_) => value.as_utf8().value().map(|s| s.inner().clone()),
        _ => value.as_binary().value().cloned(),
    }
    .vortex_expect("set members are non-null")
}

/// One bit per zone of primitive bounds, compared in the total order of `T`.
fn primitive_disjoint<T: NativePType>(
    natives: &ByteBuffer,
    min: &PrimitiveArray,
    max: &PrimitiveArray,
    valid: &Mask,
) -> BitBuffer {
    let members = Buffer::<T>::from_byte_buffer(natives.clone());
    let (mins, maxs) = (min.as_slice::<T>(), max.as_slice::<T>());
    BitBuffer::collect_bool(valid.len(), |zone| {
        let (min, max) = (mins[zone], maxs[zone]);
        valid.value(zone)
            && min.total_compare(max).is_le()
            && disjoint_by(&members, &min, &max, |member, bound| {
                member.total_compare(*bound)
            })
    })
}

/// One bit per zone of UTF-8 or binary bounds, compared by their bytes.
fn bytes_disjoint(
    members: &[ByteBuffer],
    min: &VarBinViewArray,
    max: &VarBinViewArray,
    valid: &Mask,
) -> BitBuffer {
    let (mins, maxs) = (min.resolved_views(), max.resolved_views());
    BitBuffer::collect_bool(valid.len(), |zone| {
        valid.value(zone) && {
            let (min, max) = (mins.bytes(zone), maxs.bytes(zone));
            min <= max
                && disjoint_by(members, min, max, |member, bound| {
                    member.as_slice().cmp(bound)
                })
        }
    })
}

/// Whether no member of the sorted `members` falls in `[min, max]`, for `min <= max`.
fn disjoint_by<M, B: ?Sized>(
    members: &[M],
    min: &B,
    max: &B,
    cmp: impl Fn(&M, &B) -> Ordering,
) -> bool {
    let first = members.partition_point(|member| cmp(member, min).is_lt());
    members
        .get(first)
        .is_none_or(|member| cmp(member, max).is_gt())
}

impl Display for SortedValues {
    fn fmt(&self, f: &mut Formatter<'_>) -> std::fmt::Result {
        match &self.range {
            Some((first, last)) => write!(f, "{} members in [{first}, {last}]", self.len()),
            None => write!(f, "no members"),
        }
    }
}

/// An internal stats expression: true only if no set member falls in `[min, max]`.
#[derive(Clone, Debug)]
pub(super) struct SetDisjoint;

impl ScalarFnVTable for SetDisjoint {
    type Options = SortedValues;

    fn id(&self) -> ScalarFnId {
        static ID: CachedId = CachedId::new("vortex.stats.set_disjoint");
        *ID
    }

    fn arity(&self, _options: &Self::Options) -> Arity {
        Arity::Exact(2)
    }

    fn child_name(&self, _options: &Self::Options, child_idx: usize) -> ChildName {
        match child_idx {
            0 => "min".into(),
            1 => "max".into(),
            _ => unreachable!(),
        }
    }

    fn return_dtype(&self, values: &Self::Options, args: &[DType]) -> VortexResult<DType> {
        vortex_ensure!(
            args[0].eq_ignore_nullability(&args[1]),
            "Zone bounds must share a dtype, got {} and {}",
            args[0],
            args[1]
        );
        vortex_ensure!(
            values.dtype.eq_ignore_nullability(&args[0]),
            "Set members must have the dtype of the zone bounds"
        );
        Ok(DType::Bool(Nullability::NonNullable))
    }

    fn is_infallible(&self, _options: &Self::Options) -> bool {
        true
    }

    fn supports(&self, _supports: SupportsFn<'_>, values: &Self::Options, args: &[DType]) -> bool {
        matches!(args, [min, max] if values.dtype.eq_ignore_nullability(min)
            && values.dtype.eq_ignore_nullability(max))
    }

    fn execute(
        &self,
        values: &Self::Options,
        args: &dyn ExecutionArgs,
        ctx: &mut ExecutionCtx,
    ) -> VortexResult<ArrayRef> {
        let len = args.row_count();
        let bits = match &values.members {
            Members::Primitive(ptype, natives) => {
                let min = args.get(0)?.execute::<PrimitiveArray>(ctx)?;
                let max = args.get(1)?.execute::<PrimitiveArray>(ctx)?;
                let valid = min
                    .validity()?
                    .and(max.validity()?)?
                    .execute_mask(len, ctx)?;
                match_each_native_ptype!(*ptype, |T| {
                    primitive_disjoint::<T>(natives, &min, &max, &valid)
                })
            }
            Members::Bytes(members) => {
                let min = args.get(0)?.execute::<VarBinViewArray>(ctx)?;
                let max = args.get(1)?.execute::<VarBinViewArray>(ctx)?;
                let valid = min
                    .validity()?
                    .and(max.validity()?)?
                    .execute_mask(len, ctx)?;
                bytes_disjoint(members, &min, &max, &valid)
            }
        };
        Ok(BoolArray::new(bits, Validity::NonNullable).into_array())
    }
}
