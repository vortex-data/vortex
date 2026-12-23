// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! Array validity and nullability behavior, used by arrays and compute functions.
//!
//! [`Validity`] describes which rows are logically present without forcing every array to carry a
//! materialized boolean bitmap. Constant states (`NonNullable`, `AllValid`, `AllInvalid`) are cheap
//! to clone and inspect. [`Validity::Array`] may itself be encoded or lazy, so APIs that need exact
//! per-row answers take an [`ExecutionCtx`] and execute the validity array as needed.

use std::fmt::Debug;
use std::ops::Range;

use itertools::Itertools as _;
use vortex_buffer::BitBuffer;
use vortex_error::VortexResult;
use vortex_error::vortex_bail;
use vortex_error::vortex_ensure_eq;
use vortex_error::vortex_err;
use vortex_error::vortex_panic;
use vortex_mask::Mask;
use vortex_mask::MaskValues;

use crate::ArrayRef;
use crate::Canonical;
use crate::ExecutionCtx;
use crate::IntoArray;
use crate::arrays::Bool;
use crate::arrays::BoolArray;
use crate::arrays::ChunkedArray;
use crate::arrays::ConstantArray;
use crate::arrays::ScalarFn;
use crate::arrays::bool::BoolArrayExt;
use crate::arrays::bool::bool_bounds;
use crate::arrays::dict::contains_fallible_scalar_fn;
use crate::builtins::ArrayBuiltins;
use crate::dtype::DType;
use crate::dtype::Nullability;
use crate::patches::Patches;
use crate::scalar::Scalar;
use crate::scalar_fn::builtin::boolean::Boolean;
use crate::scalar_fn::builtin::operators::BooleanOperator;

/// Returns whether `array` is known from metadata alone to be null in every row, without
/// checking whether evaluating `array` itself can fail.
///
/// Use this only when the caller preserves `array` in the result (for example, dropping a
/// redundant `Mask` wrapper around `array`). When discarding `array` and substituting a null
/// constant, use [`is_definitely_all_null`] instead so errors in `array` are not suppressed.
pub(crate) fn has_definitely_all_null_validity(array: &ArrayRef) -> VortexResult<bool> {
    if array.as_constant().is_some_and(Scalar::is_null) || matches!(array.dtype(), DType::Null) {
        return Ok(true);
    }
    if !array.dtype().is_nullable() || array.is::<ScalarFn>() {
        return Ok(false);
    }
    Ok(array.validity()?.definitely_all_null())
}

/// Returns whether `array` is statically known to evaluate to null in every row without failing.
///
/// Unlike calling [`ArrayRef::validity`] directly, this skips [`ScalarFn`] arrays (whose
/// `validity()` allocates a wrapper array and never returns [`Validity::AllInvalid`]) and rejects
/// arrays whose subtree contains a fallible scalar function (such as a `Dict` with fallible codes
/// over all-null values). Callers can therefore safely discard `array` or short-circuit a strict
/// operation to a null constant without suppressing errors.
pub fn is_definitely_all_null(array: &ArrayRef) -> VortexResult<bool> {
    Ok(has_definitely_all_null_validity(array)? && !contains_fallible_scalar_fn(array))
}

/// Validity information for an array.
#[derive(Clone)]
pub enum Validity {
    /// Items cannot be null because the dtype is non-nullable.
    NonNullable,
    /// The dtype is nullable, but every item is valid.
    AllValid,
    /// The dtype is nullable, and every item is null.
    AllInvalid,
    /// The validity of each position in the array is determined by a boolean array.
    ///
    /// True values are valid, false values are invalid ("null").
    Array(ArrayRef),
}

impl Debug for Validity {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::NonNullable => write!(f, "NonNullable"),
            Self::AllValid => write!(f, "AllValid"),
            Self::AllInvalid => write!(f, "AllInvalid"),
            Self::Array(arr) => write!(f, "SomeValid({arr})"),
        }
    }
}

impl Validity {
    /// Make a step towards canonicalising validity if necessary
    pub fn execute(self, ctx: &mut ExecutionCtx) -> VortexResult<Validity> {
        match self {
            v @ Validity::NonNullable | v @ Validity::AllValid | v @ Validity::AllInvalid => Ok(v),
            Validity::Array(a) => Ok(Validity::Array(a.execute::<Canonical>(ctx)?.into_array())),
        }
    }
}

impl Validity {
    /// The [`DType`] of the underlying validity array (if it exists).
    pub const DTYPE: DType = DType::Bool(Nullability::NonNullable);

    /// Convert the validity to an array representation.
    pub fn to_array(&self, len: usize) -> ArrayRef {
        match self {
            Self::NonNullable | Self::AllValid => ConstantArray::new(true, len).into_array(),
            Self::AllInvalid => ConstantArray::new(false, len).into_array(),
            Self::Array(a) => a.clone(),
        }
    }

    /// If Validity is [`Validity::Array`], returns the array, otherwise returns `None`.
    #[inline]
    pub fn into_array(self) -> Option<ArrayRef> {
        if let Self::Array(a) = self {
            Some(a)
        } else {
            None
        }
    }

    /// If Validity is [`Validity::Array`], returns a reference to the array array, otherwise returns `None`.
    #[inline]
    pub fn as_array(&self) -> Option<&ArrayRef> {
        if let Self::Array(a) = self {
            Some(a)
        } else {
            None
        }
    }

    #[inline]
    pub fn nullability(&self) -> Nullability {
        if matches!(self, Self::NonNullable) {
            Nullability::NonNullable
        } else {
            Nullability::Nullable
        }
    }

    /// Returns `true` if this validity *definitely* contains no null values, i.e. it is either
    /// [`Validity::NonNullable`] or [`Validity::AllValid`].
    ///
    /// Returning `false` does not prove the presence of nulls: a [`Validity::Array`] may still
    /// resolve to all-valid once executed. Callers must treat `false` as "unknown without
    /// compute" and either fall back to a null-handling path or execute the validity.
    #[inline]
    pub fn definitely_no_nulls(&self) -> bool {
        matches!(self, Self::NonNullable | Self::AllValid)
    }

    /// Returns `true` if this validity is *definitely* all-null (every value is null), i.e. it
    /// is [`Validity::AllInvalid`].
    ///
    /// Returning `false` does not prove that any value is valid: a [`Validity::Array`] may still
    /// resolve to all-null once executed. Callers must treat `false` as "unknown without
    /// compute". For a definitive answer, execute the validity with [`Self::execute_mask`] and
    /// check whether the resulting [`Mask`] is all-false (`Mask::all_false`). This is the
    /// all-null counterpart to [`Self::definitely_no_nulls`].
    #[inline]
    pub fn definitely_all_null(&self) -> bool {
        matches!(self, Self::AllInvalid)
    }

    /// Returns whether this validity contains no null values, executing the validity array if
    /// necessary.
    ///
    /// This is the exact counterpart to [`Self::definitely_no_nulls`]: use it when the caller
    /// needs a definitive answer rather than a cheap, conservative one.
    pub fn execute_no_nulls(&self, length: usize, ctx: &mut ExecutionCtx) -> VortexResult<bool> {
        match self {
            Self::NonNullable | Self::AllValid => Ok(true),
            Self::AllInvalid => Ok(length == 0),
            Self::Array(_) => Ok(self.execute_mask(length, ctx)?.all_true()),
        }
    }

    /// The union nullability and validity.
    #[inline]
    pub fn union_nullability(self, nullability: Nullability) -> Self {
        match nullability {
            Nullability::NonNullable => self,
            Nullability::Nullable => self.into_nullable(),
        }
    }

    /// Returns whether the `index` item is valid, using `ctx` to execute the validity array.
    // Todo(joe): deprecate this
    #[inline]
    pub fn execute_is_valid(&self, index: usize, ctx: &mut ExecutionCtx) -> VortexResult<bool> {
        Ok(match self {
            Self::NonNullable | Self::AllValid => true,
            Self::AllInvalid => false,
            Self::Array(a) => a
                .execute_scalar(index, ctx)?
                .as_bool()
                .value()
                .ok_or_else(|| vortex_err!("validity value at index {index} is null"))?,
        })
    }

    /// Returns whether the `index` item is null, using `ctx` to execute the validity array.
    // Todo(joe): deprecate this
    #[inline]
    pub fn execute_is_null(&self, index: usize, ctx: &mut ExecutionCtx) -> VortexResult<bool> {
        Ok(!self.execute_is_valid(index, ctx)?)
    }

    #[inline]
    pub fn slice(&self, range: Range<usize>) -> VortexResult<Self> {
        match self {
            Self::Array(a) => Ok(Self::Array(a.slice(range)?)),
            Self::NonNullable | Self::AllValid | Self::AllInvalid => Ok(self.clone()),
        }
    }

    pub fn take(&self, indices: &ArrayRef) -> VortexResult<Self> {
        match self {
            Self::NonNullable => indices.validity(),
            Self::AllValid => Ok(match indices.validity()? {
                Self::NonNullable => Self::AllValid,
                v => v,
            }),
            Self::AllInvalid => Ok(Self::AllInvalid),
            Self::Array(is_valid) => {
                let maybe_is_valid = is_valid.take(indices.clone())?;
                // Null indices invalidate that position.
                let is_valid = maybe_is_valid.fill_null(Scalar::from(false))?;
                Ok(Self::Array(is_valid))
            }
        }
    }

    // Invert the validity
    pub fn not(&self) -> VortexResult<Self> {
        match self {
            Validity::NonNullable => Ok(Validity::NonNullable),
            Validity::AllValid => Ok(Validity::AllInvalid),
            Validity::AllInvalid => Ok(Validity::AllValid),
            Validity::Array(arr) => Ok(Validity::Array(arr.not()?)),
        }
    }

    /// Lazily filters a [`Validity`] with a selection mask, which keeps only the entries for which
    /// the mask is true.
    ///
    /// The result has length equal to the number of true values in mask.
    ///
    /// If the validity is a [`Validity::Array`], then this lazily wraps it in a `FilterArray`
    /// instead of eagerly filtering the values immediately.
    pub fn filter(&self, mask: &Mask) -> VortexResult<Self> {
        // NOTE(ngates): we take the mask as a reference to avoid the caller cloning unnecessarily
        //  if we happen to be NonNullable, AllValid, or AllInvalid.
        match self {
            v @ (Validity::NonNullable | Validity::AllValid | Validity::AllInvalid) => {
                Ok(v.clone())
            }
            Validity::Array(arr) => Ok(Validity::Array(arr.filter(mask.clone())?)),
        }
    }

    /// Converts this validity into a [`Mask`] of the given length.
    ///
    /// Valid elements are `true` and invalid elements are `false`.
    #[deprecated(note = "Use execute_mask")]
    pub fn to_mask(&self, length: usize, ctx: &mut ExecutionCtx) -> VortexResult<Mask> {
        match self {
            Self::NonNullable | Self::AllValid => Ok(Mask::new_true(length)),
            Self::AllInvalid => Ok(Mask::new_false(length)),
            Self::Array(arr) => arr.clone().execute::<Mask>(ctx),
        }
    }

    /// Execute this validity into a [`Mask`] of the given length.
    ///
    /// Resolving [`Validity::Array`] can execute and scan up to `length` values. Optimistic fast
    /// paths that do not need the exact mask should use [`Self::definitely_no_nulls`] or
    /// [`Self::definitely_all_null`] and delay this work until necessary.
    #[inline]
    pub fn execute_mask(&self, length: usize, ctx: &mut ExecutionCtx) -> VortexResult<Mask> {
        match self {
            Self::NonNullable | Self::AllValid => Ok(Mask::AllTrue(length)),
            Self::AllInvalid => Ok(Mask::AllFalse(length)),
            Self::Array(arr) => {
                assert_eq!(
                    arr.len(),
                    length,
                    "Validity::Array length must equal to_logical's argument: {}, {}.",
                    arr.len(),
                    length,
                );
                // TODO(ngates): I'm not sure execution should take arrays by ownership.
                //  If so we should fix call sites to clone and this function takes self.
                arr.clone().execute::<Mask>(ctx)
            }
        }
    }

    /// Compare the logical masks of two Validity values of the given length, executing them
    /// into [`Mask`]s if necessary.
    pub fn mask_eq(
        &self,
        other: &Validity,
        length: usize,
        ctx: &mut ExecutionCtx,
    ) -> VortexResult<bool> {
        match (self, other) {
            // Fast paths that avoid executing: constant variants with known-equal masks.
            (
                Validity::NonNullable | Validity::AllValid,
                Validity::NonNullable | Validity::AllValid,
            )
            | (Validity::AllInvalid, Validity::AllInvalid) => Ok(true),
            _ => Ok(self.execute_mask(length, ctx)? == other.execute_mask(length, ctx)?),
        }
    }

    /// Intersect two validities of the same length. Host boolean bitmaps are combined once
    /// so repeated reads can reuse the result.
    #[inline]
    pub fn and(self, rhs: Validity) -> VortexResult<Validity> {
        if let (Validity::Array(lhs), Validity::Array(rhs)) = (&self, &rhs)
            && let (Some(lhs_bits), Some(rhs_bits)) = (lhs.as_opt::<Bool>(), rhs.as_opt::<Bool>())
            && !lhs_bits.dtype().is_nullable()
            && !rhs_bits.dtype().is_nullable()
            && lhs.is_host()
            && rhs.is_host()
        {
            vortex_ensure_eq!(
                lhs.len(),
                rhs.len(),
                "Cannot AND validities of different lengths"
            );
            return Ok(Validity::Array(
                BoolArray::new(
                    &lhs_bits.to_bit_buffer() & &rhs_bits.to_bit_buffer(),
                    Validity::NonNullable,
                )
                .into_array(),
            ));
        }
        self.and_lazy(rhs)
    }

    /// Conjoin validities for an output whose kernel does not need to read the validity bits.
    #[inline]
    pub(crate) fn and_lazy(self, rhs: Validity) -> VortexResult<Validity> {
        Ok(match (self, rhs) {
            // Should be pretty clear
            (Validity::NonNullable, Validity::NonNullable) => Validity::NonNullable,
            // Any `AllInvalid` makes the output all invalid values
            (Validity::AllInvalid, _) | (_, Validity::AllInvalid) => Validity::AllInvalid,
            // All truthy values on one side, which makes no effect on an `Array` variant
            (Validity::Array(a), Validity::AllValid)
            | (Validity::Array(a), Validity::NonNullable)
            | (Validity::NonNullable, Validity::Array(a))
            | (Validity::AllValid, Validity::Array(a)) => Validity::Array(a),
            // Both sides are all valid
            (Validity::NonNullable, Validity::AllValid)
            | (Validity::AllValid, Validity::NonNullable)
            | (Validity::AllValid, Validity::AllValid) => Validity::AllValid,
            // Here we actually have to do some work
            (Validity::Array(lhs), Validity::Array(rhs)) => {
                Validity::Array(Boolean::try_new(lhs, rhs, BooleanOperator::And)?.into_array())
            }
        })
    }

    pub fn patch(
        self,
        len: usize,
        indices_offset: usize,
        indices: &ArrayRef,
        patches: &Validity,
        ctx: &mut ExecutionCtx,
    ) -> VortexResult<Self> {
        match (&self, patches) {
            (Validity::NonNullable, Validity::NonNullable) => return Ok(Validity::NonNullable),
            (Validity::NonNullable, _) => {
                vortex_bail!("Can't patch a non-nullable validity with nullable validity")
            }
            (_, Validity::NonNullable) => {
                vortex_bail!("Can't patch a nullable validity with non-nullable validity")
            }
            (Validity::AllValid, Validity::AllValid) => return Ok(Validity::AllValid),
            (Validity::AllInvalid, Validity::AllInvalid) => return Ok(Validity::AllInvalid),
            _ => {}
        };

        if matches!(self, Validity::NonNullable) {
            return Ok(Self::NonNullable);
        }

        // From here on we know that the validity is nullable
        let source = match self {
            Validity::NonNullable => BoolArray::from(BitBuffer::new_set(len)),
            Validity::AllValid => BoolArray::from(BitBuffer::new_set(len)),
            Validity::AllInvalid => BoolArray::from(BitBuffer::new_unset(len)),
            Validity::Array(a) => a.execute::<BoolArray>(ctx)?,
        };

        let patch_values = match patches {
            Validity::NonNullable => BoolArray::from(BitBuffer::new_set(indices.len())),
            Validity::AllValid => BoolArray::from(BitBuffer::new_set(indices.len())),
            Validity::AllInvalid => BoolArray::from(BitBuffer::new_unset(indices.len())),
            Validity::Array(a) => a.clone().execute::<BoolArray>(ctx)?,
        };

        let patches = Patches::new(
            len,
            indices_offset,
            indices.clone(),
            patch_values.into_array(),
            // TODO(0ax1): chunk offsets
            None,
            ctx,
        )?;

        Ok(Self::Array(source.patch(&patches, ctx)?.into_array()))
    }

    /// Convert into a nullable variant.
    #[inline]
    pub fn into_nullable(self) -> Validity {
        match self {
            Self::NonNullable => Self::AllValid,
            Self::AllValid | Self::AllInvalid | Self::Array(_) => self,
        }
    }

    /// Convert into a non-nullable variant, computing statistics if necessary.
    ///
    /// Returns `None` when the array contains invalid values (so the cast cannot be performed),
    /// either because it is [`Validity::AllInvalid`] or because the validity array's minimum is
    /// `false`.
    ///
    /// The result depends on the statistics of the validity array, which can come from untrusted
    /// input. An encoding must not depend on this result for memory safety. An encoding that does
    /// not validate the values at null rows, such as `VarBin`, must read the validity values
    /// itself before it makes those rows valid.
    #[inline]
    pub fn into_non_nullable(
        self,
        len: usize,
        ctx: &mut ExecutionCtx,
    ) -> VortexResult<Option<Validity>> {
        Ok(match self {
            _ if len == 0 => Some(Validity::NonNullable),
            Self::NonNullable => Some(Self::NonNullable),
            Self::AllValid => Some(Self::NonNullable),
            Self::AllInvalid => None,
            Self::Array(is_valid) => bool_bounds(&is_valid, ctx)?
                .is_some_and(|bounds| bounds.all_true)
                .then_some(Self::NonNullable),
        })
    }

    /// Convert into a non-nullable variant without running execution.
    ///
    /// This is the cheap counterpart to [`Self::into_non_nullable`]: it inspects already-computed
    /// statistics rather than triggering execution.
    ///
    /// Return values:
    /// - `Ok(Some(NonNullable))` — the cast is provably safe.
    /// - `Ok(None)` — We need to perform compute to determine whether cast is valid. Callers should fall back to [`Self::into_non_nullable`], typically by
    ///   returning `Ok(None)` from a `CastReduce` rule so the corresponding `CastKernel` runs.
    /// - `Err(_)` — we know the cast must fail (e.g. [`Validity::AllInvalid`]).
    #[inline]
    pub fn trivial_into_non_nullable(self, len: usize) -> VortexResult<Option<Validity>> {
        match self {
            _ if len == 0 => Ok(Some(Validity::NonNullable)),
            Self::NonNullable => Ok(Some(Self::NonNullable)),
            Self::AllValid => Ok(Some(Self::NonNullable)),
            Self::AllInvalid => Err(vortex_err!("Cannot cast AllInvalid to NonNullable")),
            Self::Array(_) => Ok(None),
        }
    }

    /// Convert into a variant compatible with the given nullability.
    ///
    /// Unlike [`Self::trivially_cast_nullability`], this can execute the validity array, so a
    /// [`CastKernel`] calls it. [`CastReduce`] documents when a cast rule needs the pair.
    ///
    /// Returns `Err` when nullability cannot be cast (for example, casting to non-nullable while
    /// invalid values are present).
    ///
    /// [`CastKernel`]: crate::scalar_fn::builtin::cast::CastKernel
    /// [`CastReduce`]: crate::scalar_fn::builtin::cast::CastReduce
    #[inline]
    pub fn cast_nullability(
        self,
        nullability: Nullability,
        len: usize,
        ctx: &mut ExecutionCtx,
    ) -> VortexResult<Validity> {
        match nullability {
            Nullability::NonNullable => self.into_non_nullable(len, ctx)?.ok_or_else(|| {
                vortex_err!("Cannot cast array with invalid values to non-nullable type.")
            }),
            Nullability::Nullable => Ok(self.into_nullable()),
        }
    }

    /// Best-effort, non-executing variant of [`Self::cast_nullability`].
    ///
    /// A [`CastReduce`] rule that builds a new [`Validity`] calls this, because a rule cannot
    /// execute.
    ///
    /// Return values:
    /// - `Ok(Some(_))` — the cast is provably safe and the new [`Validity`] is returned.
    /// - `Ok(None)` — the cast cannot be reduced cheaply (the `CastKernel` should be tried via
    ///   [`Self::cast_nullability`]).
    /// - `Err(_)` — the cast is provably impossible.
    ///
    /// Typical usage inside a `CastReduce`:
    ///
    /// ```ignore
    /// let Some(new_validity) = array
    ///     .validity()?
    ///     .trivially_cast_nullability(dtype.nullability(), array.len())?
    /// else {
    ///     return Ok(None);
    /// };
    /// ```
    ///
    /// [`CastReduce`]: crate::scalar_fn::builtin::cast::CastReduce
    #[inline]
    pub fn trivially_cast_nullability(
        self,
        nullability: Nullability,
        len: usize,
    ) -> VortexResult<Option<Validity>> {
        match nullability {
            Nullability::NonNullable => self.trivial_into_non_nullable(len),
            Nullability::Nullable => Ok(Some(self.into_nullable())),
        }
    }

    /// Returns the length of the validity array, if it exists.
    #[inline]
    pub fn maybe_len(&self) -> Option<usize> {
        match self {
            Self::NonNullable | Self::AllValid | Self::AllInvalid => None,
            Self::Array(a) => Some(a.len()),
        }
    }
}

impl From<BitBuffer> for Validity {
    #[inline]
    fn from(value: BitBuffer) -> Self {
        let true_count = value.true_count();
        if true_count == value.len() {
            Self::AllValid
        } else if true_count == 0 {
            Self::AllInvalid
        } else {
            Self::Array(BoolArray::from(value).into_array())
        }
    }
}

impl FromIterator<Mask> for Validity {
    #[inline]
    fn from_iter<T: IntoIterator<Item = Mask>>(iter: T) -> Self {
        Validity::from_mask(iter.into_iter().collect(), Nullability::Nullable)
    }
}

impl FromIterator<bool> for Validity {
    #[inline]
    fn from_iter<T: IntoIterator<Item = bool>>(iter: T) -> Self {
        Validity::from(BitBuffer::from_iter(iter))
    }
}

impl From<Nullability> for Validity {
    #[inline]
    fn from(value: Nullability) -> Self {
        Validity::from(&value)
    }
}

impl From<&Nullability> for Validity {
    #[inline]
    fn from(value: &Nullability) -> Self {
        match *value {
            Nullability::NonNullable => Validity::NonNullable,
            Nullability::Nullable => Validity::AllValid,
        }
    }
}

impl Validity {
    /// Concatenate one or more validities together.
    ///
    /// Returns `Ok(None)` if the vector is empty.
    ///
    /// # Errors
    ///
    /// Returns an error if any [`Validity::Array`] does not have dtype
    /// [`DType::Bool(Nullability::NonNullable)`](DType::Bool) or has a length different from its
    /// paired chunk length.
    pub fn concat(validities: Vec<(Validity, usize)>) -> VortexResult<Option<Self>> {
        let mut validity_kinds = validities
            .iter()
            .map(|(v, _)| std::mem::discriminant(v))
            .unique();
        let Some(validity_kind) = validity_kinds.next() else {
            return Ok(None);
        };
        if validity_kinds.next().is_none() {
            // If there is only one kind of validity and its not Validity::Array, avoid constructing
            // a Validity::Array.
            if validity_kind == std::mem::discriminant(&Validity::AllValid) {
                return Ok(Some(Validity::AllValid));
            }
            if validity_kind == std::mem::discriminant(&Validity::AllInvalid) {
                return Ok(Some(Validity::AllInvalid));
            }
            if validity_kind == std::mem::discriminant(&Validity::NonNullable) {
                return Ok(Some(Validity::NonNullable));
            }
        }

        let chunks = validities
            .into_iter()
            .map(|(v, len)| {
                if let Validity::Array(a) = &v {
                    vortex_ensure_eq!(
                        a.len(),
                        len,
                        "Validity::Array length must equal chunk length",
                    );
                }
                Ok(v.to_array(len))
            })
            .collect::<VortexResult<Vec<_>>>()?;

        Ok(Some(Validity::Array(
            ChunkedArray::try_new(chunks, Self::DTYPE)?.into_array(),
        )))
    }
}

impl Validity {
    pub fn from_bit_buffer(buffer: BitBuffer, nullability: Nullability) -> Self {
        if buffer.true_count() == buffer.len() {
            nullability.into()
        } else if buffer.true_count() == 0 {
            Validity::AllInvalid
        } else {
            Validity::Array(BoolArray::new(buffer, Validity::NonNullable).into_array())
        }
    }

    /// Creates a [`Validity`] from a [`Mask`] and target [`Nullability`].
    ///
    /// # Panics
    ///
    /// Panics if `nullability` is [`Nullability::NonNullable`] and `mask` contains any `false`
    /// entries.
    pub fn from_mask(mask: Mask, nullability: Nullability) -> Self {
        if mask.all_true() {
            return nullability.into();
        }
        assert!(
            nullability == Nullability::Nullable,
            "NonNullable validity must be AllValid",
        );
        match mask {
            Mask::AllTrue(_) => vortex_panic!("all_true mask handled above"),
            Mask::AllFalse(_) => Validity::AllInvalid,
            Mask::Values(values) => Validity::Array(values.into_array()),
        }
    }
}

impl IntoArray for Mask {
    #[inline]
    fn into_array(self) -> ArrayRef {
        match self {
            Self::AllTrue(len) => ConstantArray::new(true, len).into_array(),
            Self::AllFalse(len) => ConstantArray::new(false, len).into_array(),
            Self::Values(a) => a.into_array(),
        }
    }
}

impl IntoArray for &MaskValues {
    #[inline]
    fn into_array(self) -> ArrayRef {
        BoolArray::new(self.bit_buffer().clone(), Validity::NonNullable).into_array()
    }
}

#[cfg(test)]
mod tests {
    use std::sync::LazyLock;

    use rstest::rstest;
    use vortex_buffer::BitBuffer;
    use vortex_buffer::Buffer;
    use vortex_buffer::buffer;
    use vortex_error::VortexResult;
    use vortex_mask::Mask;
    use vortex_session::VortexSession;

    use crate::ArrayRef;
    use crate::Canonical;
    use crate::IntoArray;
    use crate::VortexSessionExecute;
    use crate::arrays::Bool;
    use crate::arrays::ConstantArray;
    use crate::arrays::DictArray;
    use crate::arrays::FixedSizeListArray;
    use crate::arrays::NullArray;
    use crate::arrays::PrimitiveArray;
    use crate::builtins::ArrayBuiltins;
    use crate::dtype::DType;
    use crate::dtype::Nullability;
    use crate::dtype::PType;
    use crate::scalar::NumericOperator;
    use crate::scalar::Scalar;
    use crate::validity::BoolArray;
    use crate::validity::Validity;
    use crate::validity::has_definitely_all_null_validity;
    use crate::validity::is_definitely_all_null;

    static SESSION: LazyLock<VortexSession> = LazyLock::new(VortexSession::empty);

    /// Two validities that already hold their bits are conjoined at once, into bits.
    #[test]
    fn and_of_two_bool_validities_is_their_word_wise_and() -> VortexResult<()> {
        let lhs = Validity::Array(BoolArray::from_iter([true, true, false, true]).into_array());
        let rhs = Validity::Array(BoolArray::from_iter([true, false, false, true]).into_array());

        let and = lhs.and(rhs)?;

        assert!(matches!(&and, Validity::Array(array) if array.is::<Bool>()));
        assert_eq!(
            and.execute_mask(4, &mut SESSION.create_execution_ctx())?,
            Mask::from_iter([true, false, false, true])
        );
        Ok(())
    }

    #[rstest]
    #[case(Validity::AllValid, 5, &[2, 4], Validity::AllValid, Validity::AllValid)]
    #[case(
        Validity::AllValid,
        5,
        &[2, 4],
        Validity::AllInvalid,
        Validity::Array(BoolArray::from_iter([true, true, false, true, false]).into_array())
    )]
    #[case(
        Validity::AllValid,
        5,
        &[2, 4],
        Validity::Array(BoolArray::from_iter([true, false]).into_array()),
        Validity::Array(BoolArray::from_iter([true, true, true, true, false]).into_array())
    )]
    #[case(
        Validity::AllInvalid,
        5,
        &[2, 4],
        Validity::AllValid,
        Validity::Array(BoolArray::from_iter([false, false, true, false, true]).into_array())
    )]
    #[case(Validity::AllInvalid, 5, &[2, 4], Validity::AllInvalid, Validity::AllInvalid)]
    #[case(
        Validity::AllInvalid,
        5,
        &[2, 4],
        Validity::Array(BoolArray::from_iter([true, false]).into_array()),
        Validity::Array(BoolArray::from_iter([false, false, true, false, false]).into_array())
    )]
    #[case(
        Validity::Array(BoolArray::from_iter([false, true, false, true, false]).into_array()),
        5,
        &[2, 4],
        Validity::AllValid,
        Validity::Array(BoolArray::from_iter([false, true, true, true, true]).into_array())
    )]
    #[case(
        Validity::Array(BoolArray::from_iter([false, true, false, true, false]).into_array()),
        5,
        &[2, 4],
        Validity::AllInvalid,
        Validity::Array(BoolArray::from_iter([false, true, false, true, false]).into_array())
    )]
    #[case(
        Validity::Array(BoolArray::from_iter([false, true, false, true, false]).into_array()),
        5,
        &[2, 4],
        Validity::Array(BoolArray::from_iter([true, false]).into_array()),
        Validity::Array(BoolArray::from_iter([false, true, true, true, false]).into_array())
    )]

    fn patch_validity(
        #[case] validity: Validity,
        #[case] len: usize,
        #[case] positions: &[u64],
        #[case] patches: Validity,
        #[case] expected: Validity,
    ) {
        let indices =
            PrimitiveArray::new(Buffer::copy_from(positions), Validity::NonNullable).into_array();

        let mut ctx = SESSION.create_execution_ctx();

        assert!(
            validity
                .patch(len, 0, &indices, &patches, &mut ctx,)
                .unwrap()
                .mask_eq(&expected, len, &mut ctx)
                .unwrap()
        );
    }

    #[rstest]
    #[case(
        Validity::NonNullable,
        1,
        "Can't patch a non-nullable validity with nullable validity"
    )]
    #[case(
        Validity::AllValid,
        4,
        "Patch indices 4, offset 0 are longer than the array length 2"
    )]
    fn rejects_invalid_patch(
        #[case] validity: Validity,
        #[case] index: u64,
        #[case] message: &str,
    ) {
        let mut ctx = SESSION.create_execution_ctx();
        let error = validity
            .patch(
                2,
                0,
                &buffer![index].into_array(),
                &Validity::AllInvalid,
                &mut ctx,
            )
            .unwrap_err();
        assert!(error.to_string().contains(message), "{error}");
    }

    #[test]
    #[should_panic(expected = "NonNullable validity must be AllValid")]
    fn into_validity_nullable() {
        Validity::from_mask(Mask::AllFalse(10), Nullability::NonNullable);
    }

    #[test]
    #[should_panic(expected = "NonNullable validity must be AllValid")]
    fn into_validity_nullable_array() {
        Validity::from_mask(Mask::from_iter(vec![true, false]), Nullability::NonNullable);
    }

    #[rstest]
    #[case(Nullability::NonNullable)]
    #[case(Nullability::Nullable)]
    fn test_from_mask_empty_all_false(#[case] nullability: Nullability) {
        let validity = Validity::from_mask(Mask::AllFalse(0), nullability);
        match nullability {
            Nullability::NonNullable => assert!(matches!(validity, Validity::NonNullable)),
            Nullability::Nullable => assert!(matches!(validity, Validity::AllValid)),
        }
    }

    #[test]
    fn test_from_mask_empty_bool_array() -> VortexResult<()> {
        let mut ctx = SESSION.create_execution_ctx();
        let empty_bool = BoolArray::new(BitBuffer::empty(), Validity::NonNullable).into_array();
        let mask = empty_bool.execute::<Mask>(&mut ctx)?;
        assert!(matches!(mask, Mask::AllFalse(0)));

        assert!(matches!(
            Validity::from_mask(mask.clone(), Nullability::NonNullable),
            Validity::NonNullable
        ));
        assert!(matches!(
            Validity::from_mask(mask, Nullability::Nullable),
            Validity::AllValid
        ));
        Ok(())
    }

    #[rstest]
    #[case(
        Validity::AllValid,
        PrimitiveArray::new(buffer![0, 1], Validity::from_iter(vec![true, false])).into_array(),
        Validity::from_iter(vec![true, false])
    )]
    #[case(Validity::AllValid, buffer![0, 1].into_array(), Validity::AllValid)]
    #[case(
        Validity::AllValid,
        PrimitiveArray::new(buffer![0, 1], Validity::AllInvalid).into_array(),
        Validity::AllInvalid
    )]
    #[case(
        Validity::NonNullable,
        PrimitiveArray::new(buffer![0, 1], Validity::from_iter(vec![true, false])).into_array(),
        Validity::from_iter(vec![true, false])
    )]
    #[case(Validity::NonNullable, buffer![0, 1].into_array(), Validity::NonNullable)]
    #[case(
        Validity::NonNullable,
        PrimitiveArray::new(buffer![0, 1], Validity::AllInvalid).into_array(),
        Validity::AllInvalid
    )]
    fn validity_take(
        #[case] validity: Validity,
        #[case] indices: ArrayRef,
        #[case] expected: Validity,
    ) {
        let mut ctx = SESSION.create_execution_ctx();
        let taken = validity.take(&indices).unwrap();
        assert_eq!(taken.nullability(), expected.nullability());
        assert!(taken.mask_eq(&expected, indices.len(), &mut ctx).unwrap());
    }

    #[rstest]
    // Mixed constant variants with equal masks.
    #[case(Validity::NonNullable, Validity::AllValid, true)]
    #[case(Validity::AllValid, Validity::NonNullable, true)]
    #[case(Validity::AllValid, Validity::AllInvalid, false)]
    #[case(Validity::NonNullable, Validity::AllInvalid, false)]
    // An array that resolves to a constant mask must equal the constant variant.
    #[case(
        Validity::Array(BoolArray::from_iter([true, true, true]).into_array()),
        Validity::AllValid,
        true
    )]
    #[case(
        Validity::NonNullable,
        Validity::Array(BoolArray::from_iter([true, true, true]).into_array()),
        true
    )]
    #[case(
        Validity::Array(BoolArray::from_iter([false, false, false]).into_array()),
        Validity::AllInvalid,
        true
    )]
    #[case(
        Validity::Array(BoolArray::from_iter([true, false, true]).into_array()),
        Validity::AllValid,
        false
    )]
    #[case(
        Validity::Array(BoolArray::from_iter([true, false, true]).into_array()),
        Validity::AllInvalid,
        false
    )]
    fn mask_eq_mixed_variants(
        #[case] lhs: Validity,
        #[case] rhs: Validity,
        #[case] expected: bool,
    ) -> VortexResult<()> {
        let mut ctx = SESSION.create_execution_ctx();
        assert_eq!(lhs.mask_eq(&rhs, 3, &mut ctx)?, expected);
        Ok(())
    }

    #[test]
    fn concat_rejects_non_bool_validity_array() {
        let bad = Validity::Array(PrimitiveArray::from_iter([1i32, 2]).into_array());
        assert!(Validity::concat(vec![(bad, 2)]).is_err());
    }

    #[test]
    fn concat_rejects_nullable_bool_validity_array() {
        let bad = Validity::Array(BoolArray::from_iter([Some(true), None]).into_array());
        assert!(Validity::concat(vec![(bad, 2)]).is_err());
    }

    #[test]
    fn concat_rejects_mismatched_validity_array_length() {
        let bad = Validity::Array(BoolArray::from_iter([true, false]).into_array());
        let err = Validity::concat(vec![(bad, 5)]).unwrap_err();
        assert!(
            err.to_string()
                .contains("Validity::Array length must equal chunk length"),
            "{err}"
        );
    }

    #[test]
    fn validity_and_mismatched_lengths_returns_err() {
        let lhs = Validity::Array(BoolArray::from_iter([true, false]).into_array());
        let rhs = Validity::Array(BoolArray::from_iter([true, false, true]).into_array());
        assert!(lhs.and(rhs).is_err());
    }

    #[test]
    fn cast_to_non_nullable_reports_failing_lazy_validity() -> VortexResult<()> {
        let fsl = FixedSizeListArray::new(buffer![1i32].into_array(), 1, Validity::AllValid, 1)
            .into_array();
        let mask = ConstantArray::new(Scalar::null(DType::Bool(Nullability::Nullable)), 1)
            .into_array()
            .cast(DType::Bool(Nullability::NonNullable))?;
        let non_nullable = fsl.dtype().as_nonnullable();
        let cast = fsl.mask(mask)?.cast(non_nullable)?;

        assert!(
            cast.execute::<Canonical>(&mut SESSION.create_execution_ctx())
                .is_err()
        );
        Ok(())
    }

    #[test]
    fn is_definitely_all_null_respects_fallibility_and_encoding() -> VortexResult<()> {
        let null_const = ConstantArray::new(Scalar::null_native::<i32>(), 2).into_array();
        assert!(is_definitely_all_null(&null_const)?);
        assert!(is_definitely_all_null(&NullArray::new(2).into_array())?);

        let all_invalid = PrimitiveArray::new(buffer![1i32, 2], Validity::AllInvalid).into_array();
        assert!(is_definitely_all_null(&all_invalid)?);
        assert!(!is_definitely_all_null(
            &PrimitiveArray::new(buffer![1i32, 2], Validity::AllValid).into_array()
        )?);
        assert!(!is_definitely_all_null(&buffer![1i32, 2].into_array())?);

        let ok_dict =
            DictArray::try_new(buffer![0u8, 1].into_array(), all_invalid.clone())?.into_array();
        assert!(is_definitely_all_null(&ok_dict)?);

        let fallible_codes = buffer![256u32, 0]
            .into_array()
            .cast(DType::Primitive(PType::U8, Nullability::NonNullable))?;
        let fallible_dict = DictArray::try_new(fallible_codes, all_invalid.clone())?.into_array();
        assert!(has_definitely_all_null_validity(&fallible_dict)?);
        assert!(!is_definitely_all_null(&fallible_dict)?);

        let nullable_scalar_fn =
            all_invalid.numeric(buffer![1i32, 2].into_array(), NumericOperator::Add)?;
        assert!(!has_definitely_all_null_validity(&nullable_scalar_fn)?);
        assert!(!is_definitely_all_null(&nullable_scalar_fn)?);

        Ok(())
    }
}
