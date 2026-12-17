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
//! - By default, the aggregate runs on the logical column that [`DefinedBatch::logical`] builds: it
//!   removes the stored rows that are not part of the column and replaces the rows hidden by a
//!   null ancestor with nulls. Aggregates over the same batch share this column and its cached
//!   statistics. Because the logical column can be nullable when the stored batch is not, callers
//!   that may pass undefined rows construct a nullable accumulator (nullable accumulators accept
//!   non-nullable batches as well).
//! - An aggregate can override [`AggregateFnVTable::try_accumulate_defined`] to read the stored
//!   batch and the masks directly, which avoids building the logical column. For example, a sum
//!   can skip the rows that either mask excludes.
//! - An aggregate that measures the stored data rather than the logical values, such as
//!   `UncompressedSizeInBytes`, overrides it to ignore the definedness.
//!
//! [`DynAccumulator::accumulate_defined`]: crate::aggregate_fn::DynAccumulator::accumulate_defined
//! [`AggregateFnVTable::try_accumulate_defined`]: crate::aggregate_fn::AggregateFnVTable::try_accumulate_defined

use std::cell::OnceCell;
use std::ops::Range;

use vortex_error::VortexResult;
use vortex_error::vortex_ensure_eq;
use vortex_mask::Mask;

use crate::ArrayRef;
use crate::ExecutionCtx;
use crate::IntoArray;
use crate::arrays::FixedSizeListArray;
use crate::arrays::ListArray;
use crate::arrays::ListViewArray;
use crate::arrays::PrimitiveArray;
use crate::arrays::StructArray;
use crate::arrays::filter::compute_mask_for_fsl_elements;
use crate::arrays::filter::filter_listview;
use crate::arrays::fixed_size_list::FixedSizeListArrayExt;
use crate::arrays::fixed_size_list::FixedSizeListArraySlotsExt;
use crate::arrays::list::ListArraySlotsExt;
use crate::arrays::list::element_mask_from_offsets;
use crate::arrays::listview::ListViewArrayExt;
use crate::arrays::listview::ListViewArraySlotsExt;
use crate::arrays::struct_::StructArrayExt;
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
    pub fn struct_fields(&self, array: &StructArray, ctx: &mut ExecutionCtx) -> VortexResult<Self> {
        vortex_ensure_eq!(self.len(), array.len());
        let validity = array.struct_validity();
        if self.defined.all_false() || validity.definitely_no_nulls() {
            return Ok(self.clone());
        }

        let defined = &validity.execute_mask(array.len(), ctx)? & &self.defined;
        Self::try_new(self.present.clone(), defined)
    }

    /// Marks the elements of each visible, valid fixed-size list as present.
    ///
    /// A null list occupies the same number of slots as a valid list, but its elements are
    /// absent from the logical column. The masks must have one bit per list.
    pub fn fixed_size_list_elements(
        &self,
        array: &FixedSizeListArray,
        ctx: &mut ExecutionCtx,
    ) -> VortexResult<Self> {
        let lists = self.valid_lists(array.as_ref(), ctx)?;
        let len = array.elements().len();
        if len == 0 {
            return Ok(Self::new_true(0));
        }

        let present = match lists {
            Mask::AllTrue(_) => Mask::new_true(len),
            Mask::AllFalse(_) => Mask::new_false(len),
            Mask::Values(values) => {
                compute_mask_for_fsl_elements(&values, array.list_size() as usize)
            }
        };

        Self::try_new(present, Mask::new_true(len))
    }

    /// Marks each stored element referenced by at least one visible, valid list view.
    ///
    /// Overlapping views share a single bit per element. This mask describes visibility, not
    /// how often a reader sees each element. The input masks must have one bit per view.
    pub fn list_view_elements(
        &self,
        array: &ListViewArray,
        ctx: &mut ExecutionCtx,
    ) -> VortexResult<Self> {
        let lists = self.valid_lists(array.as_ref(), ctx)?;
        let len = array.elements().len();
        if len == 0 {
            return Ok(Self::new_true(0));
        }

        // Filtering the views preserves the indices into the original elements array.
        let present = match lists {
            Mask::AllFalse(_) => Mask::new_false(len),
            Mask::AllTrue(_) => array.compute_referenced_elements_mask(ctx)?,
            Mask::Values(values) => {
                filter_listview(array, &values).compute_referenced_elements_mask(ctx)?
            }
        };

        Self::try_new(present, Mask::new_true(len))
    }

    /// Selects the lists whose elements belong to the logical column.
    fn valid_lists(&self, array: &ArrayRef, ctx: &mut ExecutionCtx) -> VortexResult<Mask> {
        vortex_ensure_eq!(self.len(), array.len());
        let lists = &self.present & &self.defined;
        let validity = array.validity()?;
        if lists.all_false() || validity.definitely_no_nulls() {
            return Ok(lists);
        }

        Ok(&validity.execute_mask(array.len(), ctx)? & &lists)
    }

    /// The definedness on the elements of the list `array`. An element is present if a present,
    /// defined and valid list holds it. Every present element is defined.
    ///
    /// The elements of null lists, and any elements before the first or after the last offset,
    /// are absent.
    pub fn list_elements(&self, array: &ListArray, ctx: &mut ExecutionCtx) -> VortexResult<Self> {
        let lists = self.valid_lists(array.as_ref(), ctx)?;
        let elements_len = array.elements().len();

        if lists.all_false() || elements_len == 0 {
            return Self::try_new(Mask::new_false(elements_len), Mask::new_true(elements_len));
        }

        let offsets = array.offsets().clone().execute::<PrimitiveArray>(ctx)?;
        let present = match_each_integer_ptype!(offsets.ptype(), |O| {
            element_mask_from_offsets(offsets.as_slice::<O>(), &lists, 0..elements_len)
        });
        Self::try_new(present, Mask::new_true(elements_len))
    }

    /// The logical column of `stored`: its present rows, null where they are undefined.
    ///
    /// The result is lazy. Its dtype is nullable if some present row is undefined.
    fn apply(&self, stored: &ArrayRef) -> VortexResult<ArrayRef> {
        debug_assert_eq!(self.len(), stored.len());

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
    logical: OnceCell<ArrayRef>,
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
            logical: OnceCell::new(),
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

    /// The logical column: present rows of the stored batch, null where undefined.
    ///
    /// Aggregates over the same `DefinedBatch` share the cached logical array and its statistics.
    pub fn logical(&self) -> VortexResult<&ArrayRef> {
        if self.definedness.all_true() {
            return Ok(self.stored);
        }

        if let Some(logical) = self.logical.get() {
            return Ok(logical);
        }

        let logical = self.definedness.apply(self.stored)?;
        Ok(self.logical.get_or_init(|| logical))
    }
}

#[cfg(test)]
mod tests {
    use vortex_buffer::buffer;
    use vortex_error::VortexResult;
    use vortex_mask::Mask;
    use vortex_session::VortexSession;

    use super::*;
    use crate::IntoArray;
    use crate::VortexSessionExecute;
    use crate::aggregate_fn::AggregateFnVTableExt;
    use crate::aggregate_fn::EmptyOptions;
    use crate::aggregate_fn::fns::all_non_distinct::AllNonDistinct;

    #[test]
    fn rejected_accumulate_defined_leaves_empty_partial_none() -> VortexResult<()> {
        let mut ctx = VortexSession::empty().create_execution_ctx();
        let col = buffer![1i32, 2, 3].into_array();
        let batch = StructArray::try_from_iter([("lhs", col.clone()), ("rhs", col)])?.into_array();
        let mut acc = AllNonDistinct
            .bind(EmptyOptions)
            .accumulator(batch.dtype())?;
        let definedness =
            Definedness::try_new(Mask::new_true(3), Mask::from_iter([true, false, true]))?;
        let err = acc
            .accumulate_defined(&DefinedBatch::try_new(&batch, &definedness)?, &mut ctx)
            .unwrap_err();
        assert!(
            err.to_string().contains("Input DType mismatch"),
            "unexpected error: {err}",
        );
        assert!(
            acc.downcast_mut::<AllNonDistinct>()
                .expect("all_non_distinct accumulator")
                .take_partial()
                .is_none()
        );
        Ok(())
    }
}
