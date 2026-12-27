// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! `RowSize` variadic scalar function: aggregate per-row byte sizes for N input columns.

use std::sync::Arc;

use smallvec::SmallVec;
use vortex_array::ArrayRef;
use vortex_array::ExecutionCtx;
use vortex_array::IntoArray;
use vortex_array::arrays::ConstantArray;
use vortex_array::arrays::PrimitiveArray;
use vortex_array::arrays::StructArray;
use vortex_array::dtype::Claim;
use vortex_array::dtype::DType;
use vortex_array::dtype::FieldName;
use vortex_array::dtype::FieldNames;
use vortex_array::dtype::Nullability;
use vortex_array::dtype::PType;
use vortex_array::dtype::StructFields;
use vortex_array::kernel::SupportsFn;
use vortex_array::scalar::Scalar;
use vortex_array::scalar_fn::Arity;
use vortex_array::scalar_fn::ChildName;
use vortex_array::scalar_fn::ExecutionArgs;
use vortex_array::scalar_fn::ScalarFnId;
use vortex_array::scalar_fn::ScalarFnVTable;
use vortex_array::validity::Validity;
use vortex_buffer::Buffer;
use vortex_error::VortexResult;
use vortex_error::vortex_bail;
use vortex_session::VortexSession;

use crate::codec;
use crate::codec::PreparedField;
use crate::codec::RowWidth;
use crate::options::RowEncodingOptions;
use crate::options::deserialize_row_encoding_options;
use crate::options::serialize_row_encoding_options;

/// Classification of a single input column for the size pass.
///
/// Tracks each column's within-row byte offset (the constant prefix from all preceding
/// fixed-width columns) and, for fixed columns, whether any variable-length column has
/// appeared yet — the encode pass uses this to choose between the arithmetic-write fast
/// path (no varlen before this column, so the within-row position is constant per row) and
/// the cursor-write path.
#[derive(Clone, Copy, Debug)]
pub(crate) enum ColKind {
    /// Fixed-width column. `prefix` is the within-row byte offset of this column's first
    /// byte. When `before_varlen` is true no variable-length column precedes this one, so the
    /// within-row offset is constant for every row.
    Fixed { prefix: u32, before_varlen: bool },
    /// Column has variable per-row width. `fixed_prefix` is the sum of widths of all
    /// preceding fixed columns; the contribution of earlier varlen columns is added per row.
    Variable { fixed_prefix: u32 },
}

/// Result of the size pass: enough information for both [`RowSize::execute`] and the
/// downstream [`RowEncode`](super::encode::RowEncode) pipeline.
///
/// `columns` holds canonicalized inputs plus any nested list preparation retained for the
/// encode pass.
pub(crate) struct SizePassResult {
    pub fixed_per_row: u32,
    pub var_lengths: Option<Vec<u32>>,
    pub col_kinds: Vec<ColKind>,
    pub first_varlen_idx: Option<usize>,
    pub columns: Vec<PreparedField>,
}

/// Returns whether [`RowSize`] and [`RowEncode`](super::encode::RowEncode) execute these column
/// dtypes: at least one column, one sort field per column, and a dtype the row codec encodes.
pub(crate) fn supports_row_encoding(options: &RowEncodingOptions, args: &[DType]) -> bool {
    !args.is_empty()
        && options.len() == args.len()
        && args
            .iter()
            .all(|dtype| dtype.holds(Claim::Ord) && codec::row_width_for_dtype(dtype).is_ok())
}

/// Validate the column dtypes before computing their per-row size contributions.
///
/// Fixed-width columns contribute a single scalar increment to `fixed_per_row`; they do
/// not touch `var_lengths`. Variable-length columns add per-row contributions into the
/// lazily-allocated `var_lengths` vec via `dispatch_size`.
///
/// This is shared by [`RowSize::execute`] (which wraps the result into a
/// `Struct { fixed, var }`) and the [`RowEncode`](super::encode::RowEncode) pipeline
/// (which reuses the canonicalized columns for the encode pass).
pub(crate) fn compute_sizes(
    function: ScalarFnId,
    options: &RowEncodingOptions,
    args: &dyn ExecutionArgs,
    ctx: &mut ExecutionCtx,
) -> VortexResult<SizePassResult> {
    let n_inputs = args.num_inputs();
    if n_inputs == 0 {
        vortex_bail!("at least one input column is required");
    }
    if options.len() != n_inputs {
        vortex_bail!(
            "options len ({}) does not match num_inputs ({})",
            options.len(),
            n_inputs
        );
    }
    let nrows = args.row_count();

    // Direct RowEncoder calls bypass return_dtype. Reject unsupported columns before
    // canonicalizing any of the inputs.
    let mut inputs: SmallVec<[(ArrayRef, RowWidth); 4]> = SmallVec::with_capacity(n_inputs);
    for i in 0..n_inputs {
        let col = args.get(i)?;
        if col.len() != nrows {
            vortex_bail!(
                "column {} has length {} but expected {}",
                i,
                col.len(),
                nrows
            );
        }
        col.dtype().require_claim(Claim::Ord, function)?;
        let width = codec::row_width_for_dtype(col.dtype())?;
        inputs.push((col, width));
    }

    let mut columns: Vec<PreparedField> = Vec::with_capacity(n_inputs);
    let mut col_kinds: Vec<ColKind> = Vec::with_capacity(n_inputs);
    let mut fixed_per_row: u32 = 0;
    let mut var_lengths: Option<Vec<u32>> = None;
    let mut first_varlen_idx: Option<usize> = None;
    let mut running_fixed_prefix: u32 = 0;

    for (i, (col, width)) in inputs.into_iter().enumerate() {
        // Canonicalize once and reuse for both sizing (variable columns) and encoding.
        let canonical = codec::canonicalize_storage(col, ctx)?;
        match width {
            RowWidth::Fixed(w) => {
                col_kinds.push(ColKind::Fixed {
                    prefix: running_fixed_prefix,
                    before_varlen: first_varlen_idx.is_none(),
                });
                let overflow =
                    || vortex_error::vortex_err!("per-row fixed width overflows u32 at column {i}");
                fixed_per_row = fixed_per_row.checked_add(w).ok_or_else(overflow)?;
                running_fixed_prefix = running_fixed_prefix.checked_add(w).ok_or_else(overflow)?;
                columns.push(PreparedField::Canonical(canonical));
            }
            RowWidth::Variable => {
                if first_varlen_idx.is_none() {
                    first_varlen_idx = Some(i);
                }
                let v = var_lengths.get_or_insert_with(|| vec![0u32; nrows]);
                columns.push(codec::prepare_field(canonical, options.fields[i], v, ctx)?);
                col_kinds.push(ColKind::Variable {
                    fixed_prefix: running_fixed_prefix,
                });
            }
        }
    }

    Ok(SizePassResult {
        fixed_per_row,
        var_lengths,
        col_kinds,
        first_varlen_idx,
        columns,
    })
}

/// Variadic scalar function that, given N input columns and per-column
/// [`RowSortField`](crate::RowSortField)s,
/// returns a `Struct { fixed: U32, var: U32 }` array of per-row byte sizes for the
/// row-oriented encoding produced by [`RowEncode`](super::encode::RowEncode).
///
/// The `fixed` field is always a [`ConstantArray`] holding the sum of the per-column
/// constant widths of fixed-width inputs (sentinel + value bytes). The `var` field is a
/// `ConstantArray(0)` when there are no variable-length input columns, and a
/// [`PrimitiveArray<u32>`] of per-row varlen-byte sums otherwise.
///
/// The total per-row byte size is `fixed + var`.
///
/// This scalar function is public for session registration and row-encoding work.
/// Most callers should use [`RowEncoder::row_sizes`](crate::RowEncoder::row_sizes) rather
/// than invoking the scalar function directly.
#[derive(Clone, Debug)]
pub struct RowSize;

/// Returns the [`FieldNames`] used by the [`RowSize`] output struct.
pub(crate) fn row_size_field_names() -> FieldNames {
    FieldNames::from([FieldName::from("fixed"), FieldName::from("var")])
}

/// Returns the output [`DType`] of [`RowSize`].
pub(crate) fn row_size_struct_dtype() -> DType {
    DType::Struct(
        StructFields::new(
            row_size_field_names(),
            vec![
                DType::Primitive(PType::U32, Nullability::NonNullable),
                DType::Primitive(PType::U32, Nullability::NonNullable),
            ],
        ),
        Nullability::NonNullable,
    )
}

impl ScalarFnVTable for RowSize {
    type Options = RowEncodingOptions;

    fn id(&self) -> ScalarFnId {
        ScalarFnId::from("vortex.row_size")
    }

    fn serialize(&self, options: &Self::Options) -> VortexResult<Option<Vec<u8>>> {
        Ok(Some(serialize_row_encoding_options(options)))
    }

    fn deserialize(
        &self,
        metadata: &[u8],
        _session: &VortexSession,
    ) -> VortexResult<Self::Options> {
        deserialize_row_encoding_options(metadata)
    }

    fn arity(&self, _options: &Self::Options) -> Arity {
        Arity::Variadic { min: 1, max: None }
    }

    fn child_name(&self, _options: &Self::Options, child_idx: usize) -> ChildName {
        ChildName::from(Arc::from(format!("col_{}", child_idx)))
    }

    fn return_dtype(&self, _options: &Self::Options, args: &[DType]) -> VortexResult<DType> {
        let function = self.id();
        for dtype in args {
            dtype.require_claim(Claim::Ord, function)?;
        }

        Ok(row_size_struct_dtype())
    }

    fn supports(&self, _supports: SupportsFn<'_>, options: &Self::Options, args: &[DType]) -> bool {
        supports_row_encoding(options, args)
    }

    fn execute(
        &self,
        options: &Self::Options,
        args: &dyn ExecutionArgs,
        ctx: &mut ExecutionCtx,
    ) -> VortexResult<ArrayRef> {
        let nrows = args.row_count();
        let result = compute_sizes(self.id(), options, args, ctx)?;
        let fixed_array =
            ConstantArray::new(Scalar::from(result.fixed_per_row), nrows).into_array();
        let var_array = match result.var_lengths {
            Some(v) => PrimitiveArray::new(Buffer::<u32>::copy_from(&v), Validity::NonNullable)
                .into_array(),
            None => ConstantArray::new(Scalar::from(0u32), nrows).into_array(),
        };
        Ok(StructArray::try_new(
            row_size_field_names(),
            vec![fixed_array, var_array],
            nrows,
            Validity::NonNullable,
        )?
        .into_array())
    }

    fn is_strict(&self, _options: &Self::Options) -> bool {
        false
    }

    fn is_infallible(&self, _options: &Self::Options) -> bool {
        true
    }
}
