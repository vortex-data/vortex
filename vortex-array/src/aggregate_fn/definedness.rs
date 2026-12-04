// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! Definedness masks tell an aggregate which stored values in a batch belong to the logical
//! column that it should describe.
//!
//! Vortex stores the children of nested arrays without applying their parents' nulls. When a
//! writer computes statistics, such as zone maps, for a child column, it cannot simply aggregate
//! the stored values, because some of them are not part of the column that a reader sees. This
//! happens in two ways.
//!
//! **Fields of a nullable struct.** A struct stores its validity separately from its fields. When
//! a struct row is null, each field still stores some value in that row, but a reader sees null.
//! Here the struct is null in row 1, where the field `s.a` stores `999`:
//!
//! ```text
//! row:              0      1      2      3
//! struct validity:  valid  null   valid  valid
//! stored `s.a`:     10     999    null   20
//! logical `s.a`:    10     null   null   20
//! ```
//!
//! The statistics of `s.a` must be min 10, max 20 and null count 2. Aggregating the stored values
//! instead gives max 999 and null count 1.
//!
//! **Elements of a null list.** A list column stores the elements of all its lists in one flat
//! child array, and a null list can still own elements there. Those elements are not part of the
//! elements column at all: a reader never sees them, not even as nulls. Here the list in row 1 is
//! null but owns the element `999`:
//!
//! ```text
//! list validity:     valid     null   valid
//! stored lists:      [10, 11]  [999]  [30]
//! stored elements:   10  11  999  30
//! logical elements:  10  11       30
//! ```
//!
//! The statistics of the elements must be min 10, max 30 and null count 0. Aggregating the stored
//! elements gives max 999, and reading `999` as null instead gives null count 1.
//!
//! A [`Definedness`] describes both cases for one stored batch, with one mask for each (see its
//! fields). Writers pass it to the aggregates along with each stored chunk. It is never written to
//! the file.
//!
//! [`DynAccumulator::accumulate_defined`] passes it to each aggregate in a [`DefinedBatch`]. An
//! aggregate can use it in three ways:
//!
//! - By default, the aggregate runs on the logical column that [`Definedness::apply`] builds: it
//!   removes the stored rows that are not part of the column and replaces the rows hidden by a
//!   null ancestor with nulls. Aggregates over the same batch share this column and its cached
//!   statistics. Because the logical column can be nullable when the stored batch is not, an
//!   aggregate that relies on the default must have the same partial and result dtypes for
//!   nullable and non-nullable input.
//! - An aggregate can override [`AggregateFnVTable::try_accumulate_defined`] to read the stored
//!   batch and the masks directly, which avoids building the logical column. For example, a sum
//!   can skip the rows that either mask excludes.
//! - An aggregate that measures the stored data rather than the logical values, such as
//!   [`UncompressedSizeInBytes`], overrides it to ignore the definedness.
//!
//! [`DynAccumulator::accumulate_defined`]: crate::aggregate_fn::DynAccumulator::accumulate_defined
//! [`AggregateFnVTable::try_accumulate_defined`]: crate::aggregate_fn::AggregateFnVTable::try_accumulate_defined
//! [`UncompressedSizeInBytes`]: crate::aggregate_fn::fns::uncompressed_size_in_bytes::UncompressedSizeInBytes

use std::ops::Range;

use vortex_error::VortexResult;
use vortex_error::vortex_ensure_eq;
use vortex_mask::Mask;

use crate::ArrayRef;
use crate::ExecutionCtx;
use crate::IntoArray;
use crate::arrays::ListArray;
use crate::arrays::PrimitiveArray;
use crate::arrays::list::ListArraySlotsExt;
use crate::arrays::list::element_mask_from_offsets;
use crate::builtins::ArrayBuiltins;
use crate::match_each_integer_ptype;

/// The rows of a stored batch that its logical column holds, and the rows of those that an
/// ancestor nulls out. See the [module documentation](self).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Definedness {
    /// Whether each stored row is part of the logical column at all.
    ///
    /// False for the elements of a list that is null, either itself or because an ancestor is
    /// null. Aggregates skip these rows entirely: they count neither as values nor as nulls. In the
    /// list example in the [module documentation](self), `present` is `[T, T, F, T]`.
    present: Mask,
    /// Whether each present row keeps its stored value in the logical column.
    ///
    /// False in the rows of a struct field where the struct or another ancestor is null.
    /// Aggregates treat these rows as null, whatever value is stored in them. In the struct example
    /// in the [module documentation](self), `defined` is `[T, F, T, T]`.
    ///
    /// Always true in the rows that are not present, so that a batch where no ancestor hides a row
    /// has an all-true mask.
    defined: Mask,
}

impl Definedness {
    /// Every row is present and defined.
    pub fn new_true(len: usize) -> Self {
        Self {
            present: Mask::new_true(len),
            defined: Mask::new_true(len),
        }
    }

    /// Combine the two masks, which must have the same length.
    pub fn try_new(present: Mask, defined: Mask) -> VortexResult<Self> {
        vortex_ensure_eq!(
            present.len(),
            defined.len(),
            "Present and defined masks must have the same length"
        );

        // Only the present rows can be undefined.
        let defined = if present.all_true() || defined.all_true() {
            defined
        } else {
            defined | &!&present
        };

        Ok(Self { present, defined })
    }

    /// Every row is present, and the rows `defined` leaves out are null.
    pub fn from_defined(defined: Mask) -> Self {
        Self {
            present: Mask::new_true(defined.len()),
            defined,
        }
    }

    /// Every row that `present` selects is defined, and the other rows are absent.
    pub fn from_present(present: Mask) -> Self {
        Self {
            defined: Mask::new_true(present.len()),
            present,
        }
    }

    /// The number of rows.
    pub fn len(&self) -> usize {
        self.present.len()
    }

    /// Whether there are no rows.
    pub fn is_empty(&self) -> bool {
        self.present.is_empty()
    }

    /// False in the rows that are absent from the logical column.
    pub fn present(&self) -> &Mask {
        &self.present
    }

    /// False in the present rows that are null in the logical column.
    pub fn defined(&self) -> &Mask {
        &self.defined
    }

    /// Whether the logical column is the stored batch: every row is present and defined.
    pub fn all_true(&self) -> bool {
        self.present.all_true() && self.defined.all_true()
    }

    /// The definedness on `range` of the rows.
    pub fn slice(&self, range: Range<usize>) -> Self {
        Self {
            present: self.present.slice(range.clone()),
            defined: self.defined.slice(range),
        }
    }

    /// The definedness on the rows of consecutive batches.
    pub fn concat<'a>(definedness: impl Iterator<Item = &'a Self> + Clone) -> VortexResult<Self> {
        Ok(Self {
            present: Mask::concat(definedness.clone().map(|d| &d.present))?,
            defined: Mask::concat(definedness.map(|d| &d.defined))?,
        })
    }

    /// The definedness on the fields of the struct `array`: a field is null where the struct is
    /// undefined or null.
    pub fn struct_fields(&self, array: &ArrayRef, ctx: &mut ExecutionCtx) -> VortexResult<Self> {
        vortex_ensure_eq!(self.len(), array.len());
        let validity = array.validity()?;
        if self.defined.all_false() || validity.definitely_no_nulls() {
            return Ok(self.clone());
        }

        let defined = &validity.execute_mask(array.len(), ctx)? & &self.defined;
        Self::try_new(self.present.clone(), defined)
    }

    /// The definedness on the elements of the list `array`. An element is present if a present,
    /// defined and valid list holds it. Every present element is defined.
    ///
    /// The elements of null lists, and any elements before the first or after the last offset,
    /// are absent.
    pub fn list_elements(&self, array: &ListArray, ctx: &mut ExecutionCtx) -> VortexResult<Self> {
        vortex_ensure_eq!(self.len(), array.len());
        let elements_len = array.elements().len();
        let mut lists = &self.present & &self.defined;
        let validity = array.as_ref().validity()?;
        if !lists.all_false() && !validity.definitely_no_nulls() {
            lists = &validity.execute_mask(array.len(), ctx)? & &lists;
        }

        if lists.all_false() || elements_len == 0 {
            return Ok(Self::from_present(Mask::new_false(elements_len)));
        }

        let offsets = array.offsets().clone().execute::<PrimitiveArray>(ctx)?;
        let present = match_each_integer_ptype!(offsets.ptype(), |O| {
            element_mask_from_offsets(offsets.as_slice::<O>(), &lists, 0..elements_len)
        });
        Ok(Self::from_present(present))
    }

    /// The logical column of `stored`: its present rows, null where they are undefined.
    ///
    /// The result is lazy. Its dtype is nullable if some present row is undefined.
    pub fn apply(&self, stored: &ArrayRef) -> VortexResult<ArrayRef> {
        vortex_ensure_eq!(
            self.len(),
            stored.len(),
            "Definedness length must match the batch length"
        );

        let mut logical = stored.clone();
        if !self.defined.all_true() {
            logical = logical.mask(self.defined.clone().into_array())?;
        }

        if !self.present.all_true() {
            logical = logical.filter(self.present.clone())?;
        }

        Ok(logical)
    }
}

/// A stored batch and its [`Definedness`], shared by aggregates over the same rows.
pub struct DefinedBatch<'a> {
    stored: &'a ArrayRef,
    definedness: &'a Definedness,
    logical: Option<ArrayRef>,
}

impl<'a> DefinedBatch<'a> {
    /// Bind a definedness with one row for each stored row.
    pub fn try_new(stored: &'a ArrayRef, definedness: &'a Definedness) -> VortexResult<Self> {
        vortex_ensure_eq!(
            definedness.len(),
            stored.len(),
            "Definedness length must match the batch length"
        );
        Ok(Self {
            stored,
            definedness,
            logical: None,
        })
    }

    /// The stored batch, including the rows that are absent or undefined.
    pub fn stored(&self) -> &ArrayRef {
        self.stored
    }

    /// Which rows of the stored batch the logical column holds.
    pub fn definedness(&self) -> &Definedness {
        self.definedness
    }

    /// The logical column, see [`Definedness::apply`]. Aggregates share its cached statistics.
    pub fn logical(&mut self) -> VortexResult<&ArrayRef> {
        if self.definedness.all_true() {
            return Ok(self.stored);
        }

        Ok(match &mut self.logical {
            Some(logical) => logical,
            slot @ None => slot.insert(self.definedness.apply(self.stored)?),
        })
    }
}

