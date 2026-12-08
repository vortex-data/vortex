// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! Evaluation of DataFusion predicates that have no Vortex equivalent inside a scan.
//!
//! A hash join's dynamic filter tests probe keys against the build side's hash table. Evaluated
//! as part of the scan's filter, it removes probe rows before the scan decodes their other
//! columns. The join enforces the filter exactly, so the scan's evaluation only saves work: a
//! predicate that keeps most of the rows it sees stops being evaluated, since its lookups would
//! repeat the join's work for little reduction, and a predicate that fails keeps every row and
//! stops being evaluated, rather than fail the scan.

use std::fmt;
use std::hash::Hash;
use std::hash::Hasher;
use std::sync::Arc;
use std::sync::LazyLock;
use std::sync::atomic::AtomicBool;
use std::sync::atomic::Ordering;

use arrow_array::Array;
use arrow_array::ArrayRef as ArrowArrayRef;
use arrow_array::NullArray;
use arrow_array::RecordBatch;
use arrow_array::RecordBatchOptions;
use arrow_array::cast::AsArray;
use arrow_schema::DataType;
use arrow_schema::Field;
use arrow_schema::Schema;
use arrow_schema::SchemaRef;
use datafusion_common::arrow::compute::prep_null_mask_filter;
use datafusion_physical_expr::PhysicalExpr;
use datafusion_physical_expr::utils::collect_columns;
use parking_lot::Mutex;
use vortex::array::ArrayRef;
use vortex::array::ExecutionCtx;
use vortex::array::IntoArray;
use vortex::array::arrays::ConstantArray;
use vortex::array::kernel::SupportsFn;
use vortex::array::optimizer::kernels::ArrayKernelsExt;
use vortex::arrow::ArrowExportOptions;
use vortex::arrow::CompactBuffers;
use vortex::arrow::ExecuteArrowExt;
use vortex::arrow::convert::from_arrow_boolean;
use vortex::dtype::DType;
use vortex::dtype::Nullability;
use vortex::error::VortexError;
use vortex::error::VortexResult;
use vortex::error::vortex_err;
use vortex::expr::Expression;
use vortex::expr::ScalarFnExprExt;
use vortex::expr::get_item;
use vortex::expr::root;
use vortex::scalar_fn::Arity;
use vortex::scalar_fn::ChildName;
use vortex::scalar_fn::ExecutionArgs;
use vortex::scalar_fn::ScalarFnId;
use vortex::scalar_fn::ScalarFnVTable;
use vortex::scalar_fn::display::ExprDisplay;
use vortex::session::VortexSession;
use vortex::session::registry::CachedId;

/// Rows that a filter's residual predicates are measured on before they can stop.
pub(crate) const SAMPLE_ROWS: usize = 1 << 20;

/// The predicate drops its Arrow batch once evaluated, so compacting string buffers would only
/// copy them.
static EXPORT_OPTIONS: LazyLock<ArrowExportOptions> =
    LazyLock::new(|| ArrowExportOptions::default().with(CompactBuffers(false)));

/// Registers [`ResidualPredicate`] to execute in `session`. Dynamic filters build residual
/// predicates while a query runs, so they are never deserialized.
pub(crate) fn register_residual_predicate(session: &VortexSession) {
    let kernels = session.kernels();
    // Each registration adds a declaration of what the function supports.
    if !kernels.has_execute(ResidualPredicate.id()) {
        kernels.register_scalar_fn(ResidualPredicate);
    }
}

/// The residual predicates of one dynamic filter, and how many rows they remove across the scans
/// that evaluate them.
#[derive(Default)]
pub(crate) struct ResidualPredicates {
    /// The rows that the predicates saw and kept, under one lock: separate counters would let a
    /// scan pair its own count of seen rows with kept rows that other scans added since, and stop
    /// a selective predicate.
    rows: Mutex<RowCounts>,
    is_disabled: AtomicBool,
}

#[derive(Default)]
struct RowCounts {
    seen: usize,
    kept: usize,
}

impl ResidualPredicates {
    /// Whether the predicates stopped being evaluated. Once stopped, they stay stopped.
    pub(crate) fn is_disabled(&self) -> bool {
        self.is_disabled.load(Ordering::Relaxed)
    }

    /// A Vortex expression that evaluates `predicate` on the columns it reads from `schema`, the
    /// schema that the dynamic filter was pushed against. `None` when the predicates stopped or
    /// `predicate` reads a column that is not in `schema`.
    pub(crate) fn expression(
        self: &Arc<Self>,
        predicate: Arc<dyn PhysicalExpr>,
        schema: &Schema,
    ) -> Option<Expression> {
        if self.is_disabled() {
            return None;
        }
        let mut columns = collect_columns(&predicate).into_iter().collect::<Vec<_>>();
        columns.sort_unstable_by_key(|column| column.index());
        let reads_schema = columns.iter().all(|column| {
            schema
                .fields()
                .get(column.index())
                .is_some_and(|field| field.name() == column.name())
        });
        if !reads_schema {
            return None;
        }

        // The predicate gets a batch of the pushed schema. The columns that it does not read are
        // Arrow nulls, which hold no buffers.
        let fields = schema
            .fields()
            .iter()
            .enumerate()
            .map(|(index, field)| {
                if columns.iter().any(|column| column.index() == index) {
                    field.as_ref().clone().with_nullable(true)
                } else {
                    Field::new(field.name(), DataType::Null, true)
                }
            })
            .collect::<Vec<_>>();
        let options = ResidualOptions(Arc::new(Residual {
            predicate,
            schema: Arc::new(Schema::new(fields)),
            input_indices: columns.iter().map(|column| column.index()).collect(),
            predicates: Arc::clone(self),
        }));
        let inputs = columns
            .iter()
            .map(|column| get_item(column.name(), root()))
            .collect::<Vec<_>>();
        Some(ResidualPredicate.new_expr(options, inputs))
    }

    /// Counts the rows of one evaluation, and stops the predicates once they have seen enough
    /// rows and kept more than half of them.
    ///
    /// An evaluation pushed down to the values of a dictionary or run-end array counts its
    /// values, not the rows they encode. Its lookups then cost one per value too.
    fn record(&self, rows: usize, kept: usize) {
        let mut counts = self.rows.lock();
        counts.seen += rows;
        counts.kept += kept;
        if counts.seen >= SAMPLE_ROWS && counts.kept > counts.seen / 2 {
            self.is_disabled.store(true, Ordering::Relaxed);
        }
    }

    /// Stops the predicates after `predicate` failed with `error`.
    fn fail(&self, predicate: &dyn PhysicalExpr, error: &VortexError) {
        if !self.is_disabled.swap(true, Ordering::Relaxed) {
            tracing::warn!(
                "Stopped evaluating DataFusion predicate {predicate} in a Vortex scan: {error}"
            );
        }
    }
}

/// A DataFusion predicate evaluated on the Arrow export of its input columns. A row is kept where
/// the predicate is true, and removed where it is false or null.
#[derive(Clone)]
pub(crate) struct ResidualPredicate;

struct Residual {
    predicate: Arc<dyn PhysicalExpr>,
    /// The pushed schema, with the columns that the predicate does not read typed as nulls.
    schema: SchemaRef,
    /// The schema index of each input.
    input_indices: Vec<usize>,
    predicates: Arc<ResidualPredicates>,
}

impl Residual {
    /// Evaluates the predicate on `inputs`. Returns which of the `rows` rows it keeps, and how
    /// many.
    fn evaluate(
        &self,
        inputs: Vec<ArrayRef>,
        rows: usize,
        ctx: &mut ExecutionCtx,
    ) -> VortexResult<(ArrayRef, usize)> {
        let nulls: ArrowArrayRef = Arc::new(NullArray::new(rows));
        let mut columns = vec![nulls; self.schema.fields().len()];
        for (input, &index) in inputs.into_iter().zip(&self.input_indices) {
            columns[index] = input.execute_arrow_with_options(
                Some(self.schema.field(index)),
                &EXPORT_OPTIONS,
                ctx,
            )?;
        }
        let batch = RecordBatch::try_new_with_options(
            Arc::clone(&self.schema),
            columns,
            &RecordBatchOptions::new().with_row_count(Some(rows)),
        )?;
        let values = self
            .predicate
            .evaluate(&batch)
            .and_then(|values| values.into_array(rows))
            .map_err(VortexError::external)?;
        let values = values
            .as_boolean_opt()
            .ok_or_else(|| vortex_err!("the result is not boolean"))?;
        // DataFusion's own filters remove the rows where a predicate is null.
        let keep = if values.null_count() > 0 {
            prep_null_mask_filter(values)
        } else {
            values.clone()
        };
        Ok((from_arrow_boolean(&keep, false)?, keep.true_count()))
    }
}

/// Equality and hashing use the identity of the residual.
#[derive(Clone)]
pub(crate) struct ResidualOptions(Arc<Residual>);

impl PartialEq for ResidualOptions {
    fn eq(&self, other: &Self) -> bool {
        Arc::ptr_eq(&self.0, &other.0)
    }
}

impl Eq for ResidualOptions {}

impl Hash for ResidualOptions {
    fn hash<H: Hasher>(&self, state: &mut H) {
        Arc::as_ptr(&self.0).cast::<()>().hash(state);
    }
}

impl fmt::Debug for ResidualOptions {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        fmt::Display::fmt(&self.0.predicate, f)
    }
}

impl fmt::Display for ResidualOptions {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        fmt::Display::fmt(&self.0.predicate, f)
    }
}

impl ScalarFnVTable for ResidualPredicate {
    type Options = ResidualOptions;

    fn id(&self) -> ScalarFnId {
        static ID: CachedId = CachedId::new("vortex.datafusion.residual_predicate");
        *ID
    }

    fn arity(&self, _options: &Self::Options) -> Arity {
        Arity::Variadic { min: 0, max: None }
    }

    fn child_name(&self, options: &Self::Options, child_idx: usize) -> ChildName {
        let index = options.0.input_indices[child_idx];
        ChildName::from(Arc::from(options.0.schema.field(index).name().as_str()))
    }

    fn fmt_sql(
        &self,
        options: &Self::Options,
        expr: &dyn ExprDisplay,
        f: &mut fmt::Formatter<'_>,
    ) -> fmt::Result {
        write!(f, "datafusion({}", options.0.predicate)?;
        for idx in 0..expr.display_children_count() {
            write!(f, ", ")?;
            fmt::Display::fmt(expr.display_child(idx), f)?;
        }
        write!(f, ")")
    }

    fn return_dtype(&self, _options: &Self::Options, _arg_dtypes: &[DType]) -> VortexResult<DType> {
        Ok(DType::Bool(Nullability::NonNullable))
    }

    fn supports(
        &self,
        _supports: SupportsFn<'_>,
        _options: &Self::Options,
        _args: &[DType],
    ) -> bool {
        // The predicate reads its inputs as Arrow, and an input that does not export keeps its
        // rows.
        true
    }

    fn execute(
        &self,
        options: &Self::Options,
        args: &dyn ExecutionArgs,
        ctx: &mut ExecutionCtx,
    ) -> VortexResult<ArrayRef> {
        let residual = &options.0;
        let rows = args.row_count();
        // A scan holds the predicates that it bound before the residual stopped until the filter
        // changes, so they skip the residual here.
        if residual.predicates.is_disabled() {
            return Ok(ConstantArray::new(true, rows).into_array());
        }
        let inputs = (0..args.num_inputs())
            .map(|idx| args.get(idx))
            .collect::<VortexResult<Vec<_>>>()?;
        match residual.evaluate(inputs, rows, ctx) {
            Ok((keep, kept)) => {
                residual.predicates.record(rows, kept);
                Ok(keep)
            }
            Err(error) => {
                residual
                    .predicates
                    .fail(residual.predicate.as_ref(), &error);
                Ok(ConstantArray::new(true, rows).into_array())
            }
        }
    }

    fn is_infallible(&self, _options: &Self::Options) -> bool {
        // An evaluation that fails keeps every row.
        true
    }
}
