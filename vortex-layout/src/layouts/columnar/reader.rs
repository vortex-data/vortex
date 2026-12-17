// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

use std::cell::Cell;
use std::ops::BitAnd;
use std::ops::Deref;
use std::ops::Range;
use std::sync::Arc;
use std::sync::OnceLock;

use futures::try_join;
use itertools::Itertools;
use vortex_array::MaskFuture;
use vortex_array::dtype::DType;
use vortex_array::dtype::FieldMask;
use vortex_array::dtype::FieldName;
use vortex_array::dtype::Nullability;
use vortex_array::dtype::RESERVED_VALIDITY_FIELD_NAME;
use vortex_array::dtype::StructFields;
use vortex_array::expr::BoundExpression;
use vortex_array::scalar_fn::builtin::boolean::Boolean;
use vortex_array::scalar_fn::builtin::cast::Cast;
use vortex_array::scalar_fn::builtin::get_item::GetItem;
use vortex_array::scalar_fn::builtin::is_not_null::IsNotNull;
use vortex_array::scalar_fn::builtin::mask::Mask as MaskFn;
use vortex_array::scalar_fn::builtin::operators::BooleanOperator;
use vortex_error::VortexExpect;
use vortex_error::VortexResult;
use vortex_error::vortex_err;
use vortex_expr::analysis::AnnotationFn;
use vortex_expr::bound::cast;
use vortex_expr::bound::get_item;
use vortex_expr::bound::is_not_null;
use vortex_expr::bound::mask;
use vortex_expr::bound::not;
use vortex_expr::bound::pack;
use vortex_expr::transform::partition_bound;
use vortex_expr::traversal::NodeExt;
use vortex_expr::traversal::Transformed;
use vortex_expr::traversal::TraversalOrder;
use vortex_functions::is_null::IsNull;
use vortex_functions::select::Select;
use vortex_mask::Mask;
use vortex_session::SessionExt;
use vortex_session::VortexSession;
use vortex_utils::aliases::hash_map::HashMap;

use super::Columns;
use crate::ArrayFuture;
use crate::BoundaryMode;
use crate::Layout;
use crate::LayoutReader;
use crate::LayoutReaderContext;
use crate::LayoutReaderRef;
use crate::LazyReaderChildren;
use crate::RowSplits;
use crate::SplitRange;
use crate::VTable;
use crate::analysis::make_bound_free_field_annotator;
use crate::expr_cache::WeakExprCache;
use crate::layouts::partitioned::PartitionedEval;
use crate::layouts::struct_::pruning::unmask_pruning_filter;
use crate::segment_hints::SegmentHintCollector;
use crate::segment_hints::SegmentHintRefusal;
use crate::segments::SegmentSource;

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
enum Item {
    Field(FieldName),
    Validity,
}

impl std::fmt::Display for Item {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Item::Field(field_name) => write!(f, "{field_name}"),
            Item::Validity => f.write_str(RESERVED_VALIDITY_FIELD_NAME),
        }
    }
}

impl From<Item> for FieldName {
    fn from(item: Item) -> Self {
        match item {
            Item::Field(field_name) => field_name,
            Item::Validity => FieldName::from(RESERVED_VALIDITY_FIELD_NAME),
        }
    }
}

#[derive(Clone, Copy, Hash, PartialEq, Eq)]
enum PartitionMode {
    /// Preserves the nulls introduced by the parent struct.
    Exact,
    /// May strip the parent struct's validity mask where doing so can only add false positives
    /// (never drop a row that matched the original filter), so any zone ruled out by the
    /// unmasked filter is also ruled out by the original filter.
    Pruning,
}

/// The logical root expressed over the reader's stored columns.
enum ColumnRoot {
    /// The named fields packed into a struct, including its validity.
    Struct(BoundExpression),
    /// A logical value computed from the stored fields.
    Projected(BoundExpression),
}

type PartitionCell = Arc<OnceLock<Partitioned>>;
type PreparedPartitions = HashMap<(PartitionMode, BoundExpression), PartitionCell>;

pub(in crate::layouts) struct ColumnarReader {
    storage_dtype: DType,
    row_count: u64,
    name: Arc<str>,
    lazy_children: LazyReaderChildren,
    session: VortexSession,
    prepared_scans: bool,
    // Independent bindings can share the same partition trees. Detached keys leave the
    // identity cache free to evict expired bindings.
    prepared_partitions: parking_lot::Mutex<PreparedPartitions>,

    root: ColumnRoot,

    field_lookup: Option<HashMap<FieldName, usize>>,
    partitioned_expr_cache: WeakExprCache<PartitionCell>,
    /// Pruning may remove the parent mask. Cache its partition separately so exact reads
    /// still apply the mask.
    pruning_partitioned_expr_cache: Option<WeakExprCache<PartitionCell>>,
}

impl ColumnarReader {
    pub(in crate::layouts) fn try_new<V: VTable>(
        layout: &Layout<V>,
        storage_dtype: &DType,
        projection: Option<BoundExpression>,
        name: Arc<str>,
        segment_source: Arc<dyn SegmentSource>,
        session: &VortexSession,
        ctx: &LayoutReaderContext,
    ) -> VortexResult<Self> {
        let struct_dt = storage_dtype.as_struct_fields();

        // NOTE: This number is arbitrary and likely depends on the longest common prefix of field names
        let field_lookup = (struct_dt.nfields() > 80).then(|| {
            struct_dt
                .names()
                .iter()
                .enumerate()
                .map(|(i, n)| (n.clone(), i))
                .collect()
        });

        let nullable = storage_dtype.is_nullable();
        let extra = nullable as usize;

        let mut dtypes: Vec<DType> = Vec::with_capacity(struct_dt.nfields() + extra);
        let mut names: Vec<Arc<str>> = Vec::with_capacity(struct_dt.nfields() + extra);
        if nullable {
            dtypes.push(DType::Bool(Nullability::NonNullable));
            names.push(Arc::from("validity"));
        }
        dtypes.extend(struct_dt.fields());
        names.extend(struct_dt.names().iter().map(|x| Arc::clone(x.inner())));

        let lazy_children = LazyReaderChildren::new(
            Arc::clone(layout.children()),
            dtypes,
            names,
            segment_source,
            session.clone(),
            ctx.clone(),
        );

        let packed = expanded_struct_root(storage_dtype, struct_dt)?;
        let root = match projection {
            Some(expr) => ColumnRoot::Projected(expand_struct_root(expr, &packed, struct_dt)?),
            None => ColumnRoot::Struct(packed),
        };
        let prepared_scans = session.get::<crate::ScanPreparationOptions>().enabled;
        Ok(Self {
            storage_dtype: storage_dtype.clone(),
            row_count: layout.row_count(),
            name,
            prepared_scans,
            prepared_partitions: Default::default(),
            session: session.clone(),
            root,
            lazy_children,
            field_lookup,
            partitioned_expr_cache: WeakExprCache::with_shard_amount(8),
            pruning_partitioned_expr_cache: nullable.then(|| WeakExprCache::with_shard_amount(8)),
        })
    }

    /// Return the [`StructFields`] of this layout.
    fn struct_fields(&self) -> &StructFields {
        self.storage_dtype.as_struct_fields()
    }

    fn columns(&self) -> Columns<'_> {
        Columns::of(&self.storage_dtype)
    }

    /// Return the child reader for the struct coordinate.
    fn field_reader(&self, item: &Item) -> VortexResult<&LayoutReaderRef> {
        let name = match item {
            Item::Validity => {
                return self
                    .validity()?
                    .ok_or_else(|| vortex_err!("Non-nullable struct layout has no validity"));
            }
            Item::Field(name) => name,
        };
        let idx = self
            .field_lookup
            .as_ref()
            .and_then(|lookup| lookup.get(name).copied())
            .or_else(|| self.struct_fields().find(name))
            .ok_or_else(|| vortex_err!("Field {} not found in struct layout", name))?;
        self.field_reader_by_index(idx)
    }

    /// Return the child reader for the field, by index.
    fn field_reader_by_index(&self, idx: usize) -> VortexResult<&LayoutReaderRef> {
        // Field `idx` always occupies slot `idx + 1`; the layout maps that to a dense child index,
        // accounting for the validity slot when the struct is nullable.
        let child_index = self
            .columns()
            .slot_to_child(idx + 1)
            .vortex_expect("struct field slot is always present");
        self.lazy_children.get(child_index)
    }

    /// Return the reader for the struct validity, if present
    fn validity(&self) -> VortexResult<Option<&LayoutReaderRef>> {
        self.columns()
            .slot_to_child(0)
            .map(|child_index| self.lazy_children.get(child_index))
            .transpose()
    }

    /// Utility for partitioning an expression over the fields of a struct.
    fn partition_expr(
        &self,
        expr: &BoundExpression,
        mode: PartitionMode,
    ) -> VortexResult<CachedPartitioned> {
        let mode = if matches!(self.root, ColumnRoot::Struct(_)) && self.storage_dtype.is_nullable()
        {
            mode
        } else {
            PartitionMode::Exact
        };
        if !self.prepared_scans {
            return Ok(CachedPartitioned(Arc::new(OnceLock::from(
                self.compute_partitioned_expr(expr, mode)?,
            ))));
        }
        let cache = match mode {
            PartitionMode::Exact => &self.partitioned_expr_cache,
            PartitionMode::Pruning => self
                .pruning_partitioned_expr_cache
                .as_ref()
                .vortex_expect("nullable struct always initializes pruning_partitioned_expr_cache"),
        };

        // Look up the cell under a shared shard lock; only a miss takes a write lock to insert an
        // empty cell (and periodically sweeps dead keys).
        let cell = cache.get_or_insert_with(expr, || {
            let key = (mode, expr.detach_identity());
            let mut partitions = self.prepared_partitions.lock();
            if let Some(cell) = partitions.get(&key) {
                return Arc::clone(cell);
            }
            if partitions.len() >= 64 {
                partitions.clear();
            }
            Arc::clone(partitions.entry(key).or_default())
        });

        // All map guards are dropped here, so partitioning runs outside any shard lock.
        // Concurrent misses may compute redundantly; `get_or_init` keeps a single winner.
        if cell.get().is_none() {
            // Cache the bound trees themselves: rebinding would create fresh child identity and
            // defeat downstream identity-keyed caches on every split.
            let result = self.compute_partitioned_expr(expr, mode)?;
            cell.get_or_init(|| result);
        }

        Ok(CachedPartitioned(cell))
    }

    fn compute_partitioned_expr(
        &self,
        expr: &BoundExpression,
        mode: PartitionMode,
    ) -> VortexResult<Partitioned> {
        let expanded = match &self.root {
            ColumnRoot::Struct(packed) => {
                expand_struct_root(expr.clone(), packed, self.struct_fields())?
            }
            ColumnRoot::Projected(projection) => expr
                .clone()
                .transform_down(|node| {
                    if node.is_root() {
                        Ok(Transformed {
                            value: projection.clone(),
                            order: TraversalOrder::Skip,
                            changed: true,
                        })
                    } else {
                        Ok(Transformed::no(node))
                    }
                })?
                .into_inner(),
        };

        // Fold field extractions through the projection and field reads through nullable struct
        // masks. The scan has already declared the result dtype, including its nullability.
        let mut expr = if (matches!(self.root, ColumnRoot::Projected(_))
            || self.storage_dtype.is_nullable())
            && let Some(optimized) = expanded.try_optimize_recursive()?
            && optimized.dtype() == expr.dtype()
        {
            optimized
        } else {
            expanded
        };

        if mode == PartitionMode::Pruning
            && let ColumnRoot::Struct(packed) = &self.root
        {
            // The nullable root expands to `mask(fields, validity)`. Pass just this struct's
            // validity so each child reader remains responsible for its own mask.
            expr = unmask_pruning_filter(expr, packed.child(1))?;
        }

        // Partition the expression into expressions that can be evaluated
        // over individual coordinates.
        let fields = self.struct_fields();
        let mut partitioned = partition_bound(expr.clone(), make_struct_item_annotator(fields))?;

        if partitioned.partitions.len() == 1 {
            // If there's only one partition, we step into the field scope of the original
            // expression by replacing any `$.a` with `$`.
            let item = partitioned.partition_annotations[0].clone();
            let partition =
                step_into_struct_field(expr, &item, self.field_reader(&item)?.dtype().clone())?;
            return Ok(Partitioned::Single(item, partition));
        }

        // We now need to process the partitioned expressions to rewrite the root scope
        // to be that of the field, rather than the struct. In other words, "stepping in"
        // to the field scope.
        let partitions = partitioned
            .partitions
            .iter()
            .zip_eq(partitioned.partition_annotations.iter())
            .map(|(expr, item)| {
                step_into_struct_field(expr.clone(), item, self.field_reader(item)?.dtype().clone())
            })
            .try_collect::<_, Vec<_>, _>()?
            .into_boxed_slice();
        partitioned.replace_partitions(partitions)?;
        if partitioned.partitions.is_empty() {
            partitioned.root = partitioned.root.detach_identity();
        }

        Ok(Partitioned::Multi(Arc::new(PartitionedEval::new(
            partitioned,
        )?)))
    }
}

fn expanded_struct_root(
    root_dtype: &DType,
    fields: &StructFields,
) -> VortexResult<BoundExpression> {
    let root = BoundExpression::new_root(root_dtype.clone());
    let children = fields
        .names()
        .iter()
        .map(|name| get_item(name.clone(), root.clone()))
        .collect::<Vec<_>>();
    let packed = pack(
        fields.names().iter().cloned().zip(children),
        Nullability::NonNullable,
    );
    if root_dtype.is_nullable() {
        Ok(mask(packed, is_not_null(root)))
    } else {
        Ok(packed)
    }
}

fn expand_struct_root(
    expr: BoundExpression,
    expanded_root: &BoundExpression,
    fields: &StructFields,
) -> VortexResult<BoundExpression> {
    let (packed, validity) = if expanded_root
        .as_scalar()
        .is_some_and(|scalar_fn| scalar_fn.is::<MaskFn>())
    {
        let children = expanded_root.children();
        (&children[0], Some(&children[1]))
    } else {
        (expanded_root, None)
    };
    let with_validity = |expr: BoundExpression| match validity {
        Some(validity) => mask(expr, validity.clone()),
        None => expr,
    };
    let parent_is_cast = Cell::new(false);
    let with_dtype = |expanded: BoundExpression, node: &BoundExpression, under_cast: bool| {
        if under_cast && expanded.dtype() != node.dtype() {
            cast(expanded, node.dtype().clone())
        } else {
            expanded
        }
    };

    Ok(expr
        .transform_down(|node| {
            let is_cast = node.as_scalar().is_some_and(|f| f.is::<Cast>());
            let under_cast = parent_is_cast.replace(is_cast);
            if node.is_root() {
                return Ok(Transformed {
                    value: with_dtype(expanded_root.clone(), &node, under_cast),
                    changed: true,
                    order: TraversalOrder::Skip,
                });
            }

            let Some(scalar_fn) = node.as_scalar() else {
                return Ok(Transformed::no(node));
            };
            if !node
                .children()
                .first()
                .is_some_and(BoundExpression::is_root)
            {
                return Ok(Transformed::no(node));
            }

            if let Some(field_name) = scalar_fn.as_opt::<GetItem>() {
                let idx = fields.find(field_name).ok_or_else(|| {
                    vortex_err!("Field {field_name} not found while expanding struct root")
                })?;
                let child = packed.children()[idx].clone();
                return Ok(Transformed {
                    value: with_validity(child),
                    changed: true,
                    order: TraversalOrder::Skip,
                });
            }

            if let Some(selection) = scalar_fn.as_opt::<Select>() {
                let names = selection.normalize_to_included_fields(fields.names())?;
                let children: Vec<_> = names
                    .iter()
                    .map(|name| {
                        let idx = fields.find(name).vortex_expect(
                            "normalized selection fields must exist in the struct root",
                        );
                        packed.children()[idx].clone()
                    })
                    .collect();
                let selected = pack(names.into_iter().zip(children), Nullability::NonNullable);
                return Ok(Transformed {
                    value: with_dtype(with_validity(selected), &node, under_cast),
                    changed: true,
                    order: TraversalOrder::Skip,
                });
            }

            let Some(validity) = validity else {
                return Ok(Transformed::no(node));
            };

            // You can alternatively call optimize_recursive but this is cheaper
            if scalar_fn.is::<IsNotNull>() {
                return Ok(Transformed {
                    value: validity.clone(),
                    changed: true,
                    order: TraversalOrder::Skip,
                });
            }
            if scalar_fn.is::<IsNull>() {
                return Ok(Transformed {
                    value: not(validity.clone()),
                    changed: true,
                    order: TraversalOrder::Skip,
                });
            }
            Ok(Transformed::no(node))
        })?
        .into_inner())
}

// Same as make_bound_free_field_annotator, but handles is_not_null($) as the
// struct's own validity coordinate
fn make_struct_item_annotator(
    scope: &StructFields,
) -> impl AnnotationFn<BoundExpression, Annotation = Item> {
    let free_fields = make_bound_free_field_annotator(scope);
    move |expr: &BoundExpression| {
        if expr
            .as_scalar()
            .is_some_and(|scalar_fn| scalar_fn.is::<IsNotNull>())
            && expr.children()[0].is_root()
        {
            return vec![Item::Validity];
        }
        free_fields(expr).into_iter().map(Item::Field).collect()
    }
}

fn step_into_struct_field(
    expr: BoundExpression,
    item: &Item,
    field_dtype: DType,
) -> VortexResult<BoundExpression> {
    Ok(expr
        .transform_down(|node| {
            let is_field_access = node.as_scalar().is_some_and(|scalar_fn| match item {
                Item::Field(field_name) => scalar_fn
                    .as_opt::<GetItem>()
                    .is_some_and(|name| name == field_name),
                Item::Validity => scalar_fn.is::<IsNotNull>(),
            }) && node.children()[0].is_root();

            if is_field_access {
                Ok(Transformed {
                    value: BoundExpression::new_root(field_dtype.clone()),
                    changed: true,
                    order: TraversalOrder::Skip,
                })
            } else {
                Ok(Transformed::no(node))
            }
        })?
        .into_inner())
}

/// When partitioning an expression, in the case it only has a single partition we can avoid
/// some cost and just delegate to the child reader directly.
// TODO(joe): this is a duplicate of the Partitioned enum in arrays/expr/vtable/rules
#[derive(Clone)]
enum Partitioned {
    /// An expression which only operates over a single coordinate
    Single(Item, BoundExpression),
    /// An expression which operates over multiple coordinates
    Multi(Arc<PartitionedEval<Item>>),
}

/// A cached partitioning, borrowed from the cache rather than cloned for every split.
struct CachedPartitioned(PartitionCell);

impl Deref for CachedPartitioned {
    type Target = Partitioned;

    fn deref(&self) -> &Partitioned {
        self.0
            .get()
            .vortex_expect("partition_expr initializes the cell")
    }
}

impl LayoutReader for ColumnarReader {
    fn name(&self) -> &Arc<str> {
        &self.name
    }

    fn dtype(&self) -> &DType {
        match &self.root {
            ColumnRoot::Struct(_) => &self.storage_dtype,
            ColumnRoot::Projected(expr) => expr.dtype(),
        }
    }

    fn row_count(&self) -> u64 {
        self.row_count
    }

    fn register_segment_hints(
        &self,
        field_mask: &[FieldMask],
        split_range: &SplitRange,
        hints: &mut SegmentHintCollector<'_>,
    ) -> VortexResult<()> {
        SegmentHintCollector::check_range(split_range, self.row_count())?;
        if split_range.is_empty() {
            return Ok(());
        }
        // A projected logical field can depend on several differently named stored columns.
        if matches!(self.root, ColumnRoot::Projected(_)) {
            return hints.refuse(SegmentHintRefusal::UnsupportedLayout);
        }
        if let Some(idx) = self.columns().slot_to_child(0) {
            hints.visit(|hints| {
                self.lazy_children
                    .get_for_segment_hints(idx, hints)?
                    .register_segment_hints(&[FieldMask::All], split_range, hints)
            })?;
        }
        self.columns().matching_fields(field_mask, |mask, idx| {
            let child_index = self
                .columns()
                .slot_to_child(idx + 1)
                .vortex_expect("struct field slot is always present");
            hints.visit(|hints| {
                self.lazy_children
                    .get_for_segment_hints(child_index, hints)?
                    .register_segment_hints(&[mask], split_range, hints)
            })
        })
    }

    fn register_splits(
        &self,
        field_mask: &[FieldMask],
        split_range: &SplitRange,
        splits: &mut RowSplits,
    ) -> VortexResult<()> {
        // A field of a projected value can depend on any stored field.
        let all = [FieldMask::All];
        let field_mask: &[FieldMask] =
            if matches!(self.root, ColumnRoot::Projected(_)) && !field_mask.is_empty() {
                &all
            } else {
                field_mask
            };

        if splits.mode() == BoundaryMode::PositionsOnly {
            if let Some(validity_ref) = self.validity()? {
                validity_ref.register_splits(field_mask, split_range, splits)?;
            }
            self.columns().matching_fields(field_mask, |mask, idx| {
                if splits.budget_exceeded() {
                    return Ok(());
                }
                self.field_reader_by_index(idx)?
                    .register_splits(&[mask], split_range, splits)
            })?;
            // Pushed last so it extends the final field's ascending run.
            splits.push(split_range.root_row_range().end);
            return Ok(());
        }

        let end = split_range.root_row_range().end;
        let validity = self.validity()?;
        let mut fields = Vec::new();
        self.columns().matching_fields(field_mask, |mask, idx| {
            fields.push((mask, idx));
            Ok(())
        })?;

        if usize::from(validity.is_some()) + fields.len() <= 1 {
            if let Some(validity_ref) = validity {
                validity_ref.register_splits(field_mask, split_range, splits)?;
            }
            for (mask, idx) in fields {
                self.field_reader_by_index(idx)?
                    .register_splits(&[mask], split_range, splits)?;
            }

            splits.push(end);
            return Ok(());
        }

        // Repeated boundary sets cannot change which positions every child shares. Keep their
        // inherited soft and pinned marks even when their positions match the previous child.
        let mut children = 0;
        let mut previous_len = 0;
        let mut all = Vec::new();
        let mut soft = Vec::new();
        let mut pinned = Vec::new();
        let mut add = |child: RowSplits| {
            let (boundaries, child_soft, child_pinned) = child.into_sorted_deduped_with_marks();
            if boundaries.is_empty() {
                return;
            }
            soft.extend(child_soft);
            pinned.extend(child_pinned);
            if children > 0 && all[all.len() - previous_len..] == boundaries[..] {
                return;
            }
            children += 1;
            previous_len = boundaries.len();
            all.extend(boundaries);
        };
        if let Some(validity_ref) = validity {
            let mut child = splits.new_like(16);
            validity_ref.register_splits(field_mask, split_range, &mut child)?;
            add(child);
        }
        for (mask, idx) in fields {
            let mut child = splits.new_like(16);
            self.field_reader_by_index(idx)?
                .register_splits(&[mask], split_range, &mut child)?;
            add(child);
        }

        // Each child contributes a position at most once, so its run length counts the children
        // that share it. With one surviving child, `all` is already sorted.
        if children > 1 {
            all.sort_unstable();
            for run in all.chunk_by(|a, b| a == b) {
                if run.len() < children && run[0] != end {
                    soft.push(run[0]);
                }
            }
            all.dedup();
        }
        soft.sort_unstable();
        soft.dedup();

        splits.extend_ascending(all);
        splits.mark_soft(soft);
        splits.mark_pinned(pinned);

        // Append the struct's end even when its children contributed no boundaries, keeping the
        // collected positions in one ascending run.
        splits.push(end);

        Ok(())
    }

    fn pruning_evaluation(
        &self,
        row_range: &Range<u64>,
        expr: &BoundExpression,
        mask: Mask,
    ) -> VortexResult<MaskFuture> {
        // Partition the expression into expressions that can be evaluated over individual fields
        match &*self.partition_expr(expr, PartitionMode::Pruning)? {
            Partitioned::Single(name, partition) => {
                let reader = self.field_reader(name)?;
                reader
                    .pruning_evaluation(row_range, partition, mask)
                    .map_err(|err| {
                        err.with_context(format!(
                            "While evaluating pruning filter partition {name}"
                        ))
                    })
            }
            Partitioned::Multi(_) => {
                // Only split after single-field delegation so field readers see whole predicates.
                // AND/OR compose conservative "may match" masks, even for nullable predicates;
                // other multi-field operators cannot generally combine these masks (e.g. NOT).
                let Some(operator @ (BooleanOperator::And | BooleanOperator::Or)) =
                    expr.as_opt::<Boolean>().copied()
                else {
                    return Ok(MaskFuture::ready(mask));
                };
                let lhs = self.pruning_evaluation(row_range, &expr.children()[0], mask.clone())?;
                let rhs = self.pruning_evaluation(row_range, &expr.children()[1], mask.clone())?;
                Ok(MaskFuture::new(mask.len(), async move {
                    let (lhs, rhs) = try_join!(lhs, rhs)?;
                    let combined = if operator == BooleanOperator::And {
                        &lhs & &rhs
                    } else {
                        &lhs | &rhs
                    };
                    Ok(mask.bitand(&combined))
                }))
            }
        }
    }

    fn filter_evaluation(
        &self,
        row_range: &Range<u64>,
        expr: &BoundExpression,
        mask: MaskFuture,
    ) -> VortexResult<MaskFuture> {
        // Partition the expression into expressions that can be evaluated over individual fields
        match &*self.partition_expr(expr, PartitionMode::Exact)? {
            Partitioned::Single(name, partition) => {
                let reader = self.field_reader(name)?;
                reader
                    .filter_evaluation(row_range, partition, mask)
                    .map_err(|err| {
                        err.with_context(format!("While evaluating filter partition {name}"))
                    })
            }
            Partitioned::Multi(partitioned) => Arc::clone(partitioned).into_mask_future(
                mask,
                |name, expr, mask| {
                    let reader = self.field_reader(name)?;
                    reader
                        .filter_evaluation(row_range, expr, mask)
                        .map_err(|err| {
                            err.with_context(format!("While evaluating filter partition {name}"))
                        })
                },
                |name, expr, mask| {
                    let reader = self.field_reader(name)?;
                    reader
                        .projection_evaluation(row_range, expr, mask)
                        .map_err(|err| {
                            err.with_context(format!(
                                "While evaluating projection partition {name}"
                            ))
                        })
                },
                self.session.clone(),
            ),
        }
    }

    fn projection_evaluation(
        &self,
        row_range: &Range<u64>,
        expr: &BoundExpression,
        mask_fut: MaskFuture,
    ) -> VortexResult<ArrayFuture> {
        // Partition the expression into expressions that can be evaluated over individual fields
        match &*self.partition_expr(expr, PartitionMode::Exact)? {
            Partitioned::Single(name, partition) => {
                let reader = self.field_reader(name)?;
                reader
                    .projection_evaluation(row_range, partition, mask_fut)
                    .map_err(|err| {
                        err.with_context(format!("While evaluating projection partition {name}"))
                    })
            }
            Partitioned::Multi(partitioned) => {
                Arc::clone(partitioned).into_array_future(mask_fut, |name, expr, mask| {
                    let reader = self.field_reader(name)?;
                    reader
                        .projection_evaluation(row_range, expr, mask)
                        .map_err(|err| {
                            err.with_context(format!(
                                "While evaluating projection partition {name}"
                            ))
                        })
                })
            }
        }
    }

    fn as_any(&self) -> &dyn std::any::Any {
        self
    }
}

#[cfg(test)]
mod tests {
    use std::num::NonZeroUsize;
    use std::sync::Arc;
    use std::sync::OnceLock;

    use rstest::fixture;
    use rstest::rstest;
    use vortex_array::ArrayContext;
    use vortex_array::ArrayRef;
    use vortex_array::IntoArray;
    use vortex_array::MaskFuture;
    use vortex_array::VortexSessionExecute;
    use vortex_array::arrays::BoolArray;
    use vortex_array::arrays::ChunkedArray;
    use vortex_array::arrays::ListArray;
    use vortex_array::arrays::PrimitiveArray;
    use vortex_array::arrays::StructArray;
    use vortex_array::arrays::VarBinViewArray;
    use vortex_array::arrays::struct_::StructArrayExt;
    use vortex_array::assert_arrays_eq;
    use vortex_array::assert_nth_scalar;
    use vortex_array::dtype::DType;
    use vortex_array::dtype::FieldMask;
    use vortex_array::dtype::FieldName;
    use vortex_array::dtype::FieldNames;
    use vortex_array::dtype::FieldPath;
    use vortex_array::dtype::Nullability;
    use vortex_array::dtype::PType;
    use vortex_array::dtype::RESERVED_VALIDITY_FIELD_NAME;
    use vortex_array::dtype::StructFields;
    use vortex_array::scalar::Scalar;
    use vortex_array::validity::Validity;
    use vortex_buffer::buffer;
    use vortex_error::VortexExpect;
    use vortex_error::VortexResult;
    use vortex_expr::Expression;
    use vortex_expr::and;
    use vortex_expr::cast;
    use vortex_expr::col;
    use vortex_expr::eq;
    use vortex_expr::get_item;
    use vortex_expr::gt;
    use vortex_expr::is_not_null;
    use vortex_expr::lit;
    use vortex_expr::lt;
    use vortex_expr::mask;
    use vortex_expr::not;
    use vortex_expr::or;
    use vortex_expr::pack;
    use vortex_expr::root;
    use vortex_functions::expr::is_null;
    use vortex_functions::expr::select;
    use vortex_functions::expr::select_exclude;
    use vortex_io::runtime::single::block_on;
    use vortex_io::session::RuntimeSessionExt;
    use vortex_mask::Mask;
    use vortex_session::registry::ReadContext;

    use super::ColumnarReader;
    use super::Partitioned;
    use crate::BoundaryMode;
    use crate::LayoutReaderRef;
    use crate::LayoutRef;
    use crate::LayoutStrategy;
    use crate::children::OwnedLayoutChildren;
    use crate::expr_cache::WeakExprCache;
    use crate::layouts::chunked::ChunkedLayout;
    use crate::layouts::chunked::writer::ChunkedLayoutStrategy;
    use crate::layouts::flat::FlatLayout;
    use crate::layouts::flat::writer::FlatLayoutStrategy;
    use crate::layouts::list::writer::ListLayoutStrategy;
    use crate::layouts::repartition::RepartitionStrategy;
    use crate::layouts::repartition::RepartitionWriterOptions;
    use crate::layouts::struct_::StructLayout;
    use crate::layouts::table::TableStrategy;
    use crate::layouts::zoned::writer::ZonedLayoutOptions;
    use crate::layouts::zoned::writer::ZonedStrategy;
    use crate::scan::split_by::SplitBy;
    use crate::scan::split_by::register_boundaries;
    use crate::segments::CountingSegmentSource;
    use crate::segments::SegmentId;
    use crate::segments::SegmentSource;
    use crate::segments::TestSegments;
    use crate::sequence::SequenceId;
    use crate::sequence::SequentialArrayStreamExt;
    use crate::test::SESSION;
    use crate::test::new_session;

    #[fixture]
    fn empty_struct() -> (Arc<dyn SegmentSource>, LayoutRef) {
        let ctx = ArrayContext::empty();

        let segments = Arc::new(TestSegments::default());
        let (ptr, eof) = SequenceId::root().split();
        let strategy = TableStrategy::new(
            Arc::new(FlatLayoutStrategy::default()),
            Arc::new(FlatLayoutStrategy::default()),
        );
        let segments2 = Arc::<TestSegments>::clone(&segments);
        let layout = block_on(|handle| async move {
            let session = new_session().with_handle(handle);
            strategy
                .write_stream(
                    ctx.into(),
                    segments2,
                    StructArray::try_new(
                        Vec::<FieldName>::new().into(),
                        vec![],
                        5,
                        Validity::NonNullable,
                    )
                    .unwrap()
                    .into_array()
                    .to_array_stream()
                    .sequenced(ptr),
                    eof,
                    &session,
                )
                .await
        })
        .unwrap();

        (segments, layout)
    }

    #[fixture]
    /// Create a chunked layout with three chunks of primitive arrays.
    fn struct_layout() -> (Arc<dyn SegmentSource>, LayoutRef) {
        let ctx = ArrayContext::empty();
        let segments = Arc::new(TestSegments::default());
        let (ptr, eof) = SequenceId::root().split();
        let strategy = TableStrategy::new(
            Arc::new(FlatLayoutStrategy::default()),
            Arc::new(FlatLayoutStrategy::default()),
        );
        let segments2 = Arc::<TestSegments>::clone(&segments);
        let layout = block_on(|handle| async move {
            let session = new_session().with_handle(handle);
            strategy
                .write_stream(
                    ctx.into(),
                    segments2,
                    StructArray::from_fields(
                        [
                            ("a", buffer![7, 2, 3].into_array()),
                            ("b", buffer![4, 5, 6].into_array()),
                            ("c", buffer![4, 5, 6].into_array()),
                        ]
                        .as_slice(),
                    )
                    .unwrap()
                    .into_array()
                    .to_array_stream()
                    .sequenced(ptr),
                    eof,
                    &session,
                )
                .await
        })
        .unwrap();

        (segments, layout)
    }

    /// A leaf writer that chunks every `rows` rows.
    fn chunked_every(rows: usize) -> Arc<dyn LayoutStrategy> {
        Arc::new(RepartitionStrategy::new(
            ChunkedLayoutStrategy::new(FlatLayoutStrategy::default()),
            RepartitionWriterOptions {
                block_size_minimum: 0,
                block_len_multiple: rows,
                block_size_target: None,
                canonicalize: false,
            },
        ))
    }

    /// A struct of 12,000 rows whose field `a` chunks every 1,000 rows and `b` every 3,000,
    /// written in `pieces` pushes. With `chunked`, the struct is itself a chunk of a chunked layout
    /// per push.
    fn misaligned_struct_layout(
        pieces: usize,
        chunked: bool,
        nullable: bool,
    ) -> VortexResult<(Arc<dyn SegmentSource>, LayoutRef)> {
        let ctx = ArrayContext::empty();
        let segments = Arc::new(TestSegments::default());
        let (ptr, eof) = SequenceId::root().split();
        let table = TableStrategy::new(chunked_every(2000), chunked_every(1000))
            .with_field_writer(FieldPath::from_name("b"), chunked_every(3000));
        let strategy: Arc<dyn LayoutStrategy> = if chunked {
            Arc::new(ChunkedLayoutStrategy::new(table))
        } else {
            Arc::new(table)
        };
        let rows = 12_000 / pieces;
        let chunks = (0..pieces)
            .map(|piece| {
                let start = i32::try_from(piece * rows)?;
                let end = start + i32::try_from(rows)?;
                Ok(StructArray::try_from_iter_with_validity(
                    [
                        ("a", PrimitiveArray::from_iter(start..end).into_array()),
                        ("b", PrimitiveArray::from_iter(start..end).into_array()),
                    ],
                    if nullable {
                        Validity::Array(
                            BoolArray::from_iter((start..end).map(|row| row % 2 == 0)).into_array(),
                        )
                    } else {
                        Validity::NonNullable
                    },
                )?
                .into_array())
            })
            .collect::<VortexResult<Vec<ArrayRef>>>()?;
        let dtype = chunks[0].dtype().clone();
        let segments2 = Arc::<TestSegments>::clone(&segments);
        let layout = block_on(|handle| async move {
            let session = new_session().with_handle(handle);
            strategy
                .write_stream(
                    ctx.into(),
                    segments2,
                    ChunkedArray::try_new(chunks, dtype)?
                        .into_array()
                        .to_array_stream()
                        .sequenced(ptr),
                    eof,
                    &session,
                )
                .await
        })?;
        Ok((segments, layout))
    }

    /// A struct of 6,400 rows: field `a` is chunked every 150 rows, and field `l` is a list layout
    /// with four elements per row, chunked every four elements. The list reader maps them to its
    /// grid of 64 cells, one every 100 rows.
    fn struct_with_list_layout() -> VortexResult<(Arc<dyn SegmentSource>, LayoutRef)> {
        let rows = 6_400u32;
        let mut ctx = SESSION.create_execution_ctx();
        let list = ListArray::try_new(
            PrimitiveArray::from_iter(0..rows * 4).into_array(),
            PrimitiveArray::from_iter((0..=rows).map(|row| row * 4)).into_array(),
            Validity::NonNullable,
            &mut ctx,
        )?
        .into_array();
        let array = StructArray::try_from_iter([
            ("a", PrimitiveArray::from_iter(0..rows).into_array()),
            ("l", list),
        ])?
        .into_array();

        let segments = Arc::new(TestSegments::default());
        let (ptr, eof) = SequenceId::root().split();
        let strategy = TableStrategy::new(
            Arc::new(FlatLayoutStrategy::default()),
            Arc::new(FlatLayoutStrategy::default()),
        )
        .with_field_writer(FieldPath::from_name("a"), chunked_every(150))
        .with_field_writer(
            FieldPath::from_name("l"),
            Arc::new(ListLayoutStrategy::default().with_elements(chunked_every(4))),
        );

        let segments2 = Arc::<TestSegments>::clone(&segments);
        let layout = block_on(|handle| async move {
            let session = new_session().with_handle(handle);
            strategy
                .write_stream(
                    ArrayContext::empty().into(),
                    segments2,
                    array.to_array_stream().sequenced(ptr),
                    eof,
                    &session,
                )
                .await
        })?;
        Ok((segments, layout))
    }

    #[test]
    fn list_grid_boundaries_survive_sub_splitting() -> VortexResult<()> {
        let (segments, layout) = struct_with_list_layout()?;
        let grid = (0..=64).map(|cell| cell * 100).collect::<Vec<u64>>();

        let a_chunk_ends = (1..43).map(|chunk| chunk * 150).collect::<Vec<u64>>();
        let mut expected = grid.clone();
        expected.extend(&a_chunk_ends);
        expected.sort_unstable();
        expected.dedup();

        // Only the list has the grid boundaries, but they are pinned, not soft. The chunk ends of
        // `a` that are not on the grid are soft.
        let (boundaries, soft) = boundaries_and_soft(Arc::clone(&segments), &layout)?;
        assert_eq!(boundaries, expected);

        let off_grid = a_chunk_ends
            .into_iter()
            .filter(|row| row % 100 != 0)
            .collect::<Vec<u64>>();
        assert_eq!(soft, off_grid);

        // The scan merges the soft slivers away and keeps the grid.
        let reader = layout.new_reader("".into(), segments, &SESSION, &Default::default())?;
        let splits = SplitBy::default().splits(reader.as_ref(), &(0..6_400), &[FieldMask::All])?;
        assert_eq!(splits, grid);
        Ok(())
    }

    /// Registers `layout`'s boundaries over its rows, as a scan does.
    fn boundaries_and_soft(
        segments: Arc<dyn SegmentSource>,
        layout: &LayoutRef,
    ) -> VortexResult<(Vec<u64>, Vec<u64>)> {
        let reader = layout.new_reader("".into(), segments, &SESSION, &Default::default())?;
        Ok(register_boundaries(
            reader.as_ref(),
            &(0..reader.row_count()),
            &[FieldMask::All],
            BoundaryMode::WithSoftMarks,
        )?
        .into_sorted_deduped_with_soft())
    }

    #[test]
    fn boundaries_only_some_fields_have_are_soft() -> VortexResult<()> {
        let (segments, layout) = misaligned_struct_layout(1, false, false)?;
        let (boundaries, soft) = boundaries_and_soft(segments, &layout)?;
        // `a` chunks every 1,000 rows and `b` every 3,000, so only `b`'s are shared.
        assert_eq!(boundaries, (0..=12).map(|k| k * 1000).collect::<Vec<u64>>());
        assert_eq!(
            soft,
            (1..12)
                .filter(|k| k % 3 != 0)
                .map(|k| k * 1000)
                .collect::<Vec<u64>>()
        );
        Ok(())
    }

    #[test]
    fn chunk_ends_above_the_struct_stay_hard() -> VortexResult<()> {
        // Two top-level chunks of 6,000 rows, each a struct whose `a` chunks every 1,000 rows and
        // `b` every 3,000: the top-level chunk end at 6,000 is every column's, so it stays hard.
        let (segments, layout) = misaligned_struct_layout(2, true, false)?;
        let (boundaries, soft) = boundaries_and_soft(segments, &layout)?;
        assert_eq!(boundaries, (0..=12).map(|k| k * 1000).collect::<Vec<u64>>());
        assert!(!soft.contains(&6000), "the chunk end is soft: {soft:?}");
        assert!(!soft.contains(&3000) && !soft.contains(&9000), "{soft:?}");
        assert!(soft.contains(&1000) && soft.contains(&7000), "{soft:?}");
        Ok(())
    }

    #[rstest]
    #[case::non_nullable(false, vec![0, 3000, 6000, 9000, 12000])]
    // Validity chunks every 2,000 rows, so only 6,000 is every child's boundary.
    #[case::nullable(true, vec![0, 6000, 12000])]
    fn scan_merges_soft_boundaries_including_validity_boundaries(
        #[case] nullable: bool,
        #[case] expected: Vec<u64>,
    ) -> VortexResult<()> {
        let (segments, layout) = misaligned_struct_layout(1, false, nullable)?;
        let reader = layout.new_reader("".into(), segments, &SESSION, &Default::default())?;
        assert_eq!(
            SplitBy::default().splits(
                reader.as_ref(),
                &(0..reader.row_count()),
                &[FieldMask::All],
            )?,
            expected,
        );
        Ok(())
    }

    fn split_test_chunks(lengths: &[u64]) -> LayoutRef {
        let dtype = DType::Primitive(PType::I32, Nullability::NonNullable);
        let children = lengths
            .iter()
            .map(|&len| {
                FlatLayout::new(len, dtype.clone(), SegmentId::from(0), ReadContext::new([]))
                    .into_layout()
            })
            .collect();
        ChunkedLayout::new(
            lengths.iter().sum(),
            dtype,
            OwnedLayoutChildren::layout_children(children),
        )
        .into_layout()
    }

    fn split_test_struct(fields: Vec<(&str, LayoutRef)>) -> LayoutRef {
        let dtype = DType::Struct(
            StructFields::from_iter(
                fields
                    .iter()
                    .map(|(name, layout)| (*name, layout.dtype().clone())),
            ),
            Nullability::NonNullable,
        );
        StructLayout::new(
            6,
            dtype,
            fields.into_iter().map(|(_, layout)| layout).collect(),
        )
        .into_layout()
    }

    const FINE_CHUNKS: &[u64] = &[2, 2, 2];
    const COARSE_CHUNKS: &[u64] = &[4, 2];

    #[rstest]
    #[case::consecutive_duplicates(&[FINE_CHUNKS, FINE_CHUNKS, COARSE_CHUNKS], &[2])]
    #[case::separated_duplicates(&[FINE_CHUNKS, COARSE_CHUNKS, FINE_CHUNKS], &[2])]
    #[case::all_identical(&[FINE_CHUNKS, FINE_CHUNKS, FINE_CHUNKS], &[])]
    fn split_collection_repeated_child_boundaries(
        #[case] chunk_lengths: &[&[u64]],
        #[case] expected_soft: &[u64],
        #[values(BoundaryMode::PositionsOnly, BoundaryMode::WithSoftMarks)] mode: BoundaryMode,
    ) -> VortexResult<()> {
        let fields = ["a", "b", "c"]
            .into_iter()
            .zip(
                chunk_lengths
                    .iter()
                    .map(|lengths| split_test_chunks(lengths)),
            )
            .collect();
        let layout = split_test_struct(fields);
        let reader = layout.new_reader(
            "".into(),
            Arc::new(TestSegments::default()),
            &SESSION,
            &Default::default(),
        )?;
        let (boundaries, soft) =
            register_boundaries(reader.as_ref(), &(0..6), &[FieldMask::All], mode)?
                .into_sorted_deduped_with_soft();
        assert_eq!(boundaries, vec![0, 2, 4, 6]);
        assert_eq!(
            soft,
            if mode == BoundaryMode::WithSoftMarks {
                expected_soft
            } else {
                &[]
            }
        );
        Ok(())
    }

    #[rstest]
    #[case::single_child(true, false)]
    #[case::nested_first(false, true)]
    #[case::nested_last(false, false)]
    fn split_collection_preserves_inherited_soft_marks(
        #[case] single_child: bool,
        #[case] nested_first: bool,
        #[values(BoundaryMode::PositionsOnly, BoundaryMode::WithSoftMarks)] mode: BoundaryMode,
        #[values(0..6, 0..0)] range: std::ops::Range<u64>,
    ) -> VortexResult<()> {
        let nested = split_test_struct(vec![
            ("fine", split_test_chunks(&[2, 2, 2])),
            ("coarse", split_test_chunks(&[6])),
        ]);
        let mut fields = vec![("nested", nested)];
        if !single_child {
            // Identical positions, but only the nested child's interior boundaries are soft.
            fields.push(("aligned", split_test_chunks(&[2, 2, 2])));
            if !nested_first {
                fields.reverse();
            }
        }
        let layout = split_test_struct(fields);
        let reader = layout.new_reader(
            "".into(),
            Arc::new(TestSegments::default()),
            &SESSION,
            &Default::default(),
        )?;
        let (boundaries, soft) =
            register_boundaries(reader.as_ref(), &range, &[FieldMask::All], mode)?
                .into_sorted_deduped_with_soft();
        assert_eq!(
            boundaries,
            if range.is_empty() {
                vec![0]
            } else {
                vec![0, 2, 4, 6]
            }
        );
        assert_eq!(
            soft,
            if !range.is_empty() && mode == BoundaryMode::WithSoftMarks {
                vec![2, 4]
            } else {
                vec![]
            }
        );
        Ok(())
    }

    #[rstest]
    fn split_collection_empty_struct(
        #[values(BoundaryMode::PositionsOnly, BoundaryMode::WithSoftMarks)] mode: BoundaryMode,
    ) -> VortexResult<()> {
        let layout = split_test_struct(vec![]);
        let reader = layout.new_reader(
            "".into(),
            Arc::new(TestSegments::default()),
            &SESSION,
            &Default::default(),
        )?;
        let (boundaries, soft) =
            register_boundaries(reader.as_ref(), &(0..6), &[FieldMask::All], mode)?
                .into_sorted_deduped_with_soft();
        assert_eq!(boundaries, vec![0, 6]);
        assert!(soft.is_empty());
        Ok(())
    }

    #[fixture]
    /// Create a chunked layout with three chunks of primitive arrays.
    fn null_struct_layout() -> (Arc<dyn SegmentSource>, LayoutRef) {
        let ctx = ArrayContext::empty();

        let segments = Arc::new(TestSegments::default());
        let (ptr, eof) = SequenceId::root().split();
        let strategy = TableStrategy::new(
            Arc::new(FlatLayoutStrategy::default()),
            Arc::new(FlatLayoutStrategy::default()),
        );
        let segments2 = Arc::<TestSegments>::clone(&segments);
        let layout = block_on(|handle| async move {
            let session = new_session().with_handle(handle);
            strategy
                .write_stream(
                    ctx.into(),
                    segments2,
                    StructArray::try_from_iter_with_validity(
                        [
                            ("a", buffer![7, 2, 3].into_array()),
                            ("b", buffer![4, 5, 6].into_array()),
                            ("c", buffer![4, 5, 6].into_array()),
                        ],
                        Validity::Array(BoolArray::from_iter([false, true, true]).into_array()),
                    )
                    .unwrap()
                    .into_array()
                    .to_array_stream()
                    .sequenced(ptr),
                    eof,
                    &session,
                )
                .await
        })
        .unwrap();

        (segments, layout)
    }

    /// Writes a nested struct layout with the following values:
    ///
    /// |        a         |
    /// |------------------|
    /// |`{"b": {"c": 4 }}`|
    /// |     `NULL`       |
    /// |`{"b": {"c": 6 }}`|
    #[fixture]
    fn nested_struct_layout() -> (Arc<dyn SegmentSource>, LayoutRef) {
        let ctx = ArrayContext::empty();
        let segments = Arc::new(TestSegments::default());
        let (ptr, eof) = SequenceId::root().split();
        let strategy = TableStrategy::new(
            Arc::new(FlatLayoutStrategy::default()),
            Arc::new(FlatLayoutStrategy::default()),
        );
        let segments2 = Arc::<TestSegments>::clone(&segments);
        let layout = block_on(|handle| async move {
            let session = new_session().with_handle(handle);
            strategy
                .write_stream(
                    ctx.into(),
                    segments2,
                    StructArray::try_from_iter_with_validity(
                        [(
                            "a",
                            StructArray::try_from_iter_with_validity(
                                [(
                                    "b",
                                    StructArray::try_from_iter_with_validity(
                                        [("c", buffer![4, 5, 6].into_array())],
                                        Validity::NonNullable,
                                    )
                                    .unwrap()
                                    .into_array(),
                                )],
                                Validity::Array(
                                    BoolArray::from_iter([true, false, true]).into_array(),
                                ),
                            )
                            .unwrap()
                            .into_array(),
                        )],
                        Validity::NonNullable,
                    )
                    .unwrap()
                    .into_array()
                    .to_array_stream()
                    .sequenced(ptr),
                    eof,
                    &session,
                )
                .await
        })
        .unwrap();

        (segments, layout)
    }

    /// Writes `{id, s: {a, b, c}}`, where the struct `s` is null in row 0.
    #[fixture]
    fn table_with_null_struct_layout() -> (Arc<dyn SegmentSource>, LayoutRef) {
        let segments = Arc::new(TestSegments::default());
        let (ptr, eof) = SequenceId::root().split();
        let strategy = TableStrategy::new(
            Arc::new(FlatLayoutStrategy::default()),
            Arc::new(FlatLayoutStrategy::default()),
        );
        let s = StructArray::try_from_iter_with_validity(
            [
                ("a", buffer![7, 2, 3].into_array()),
                ("b", buffer![4, 5, 6].into_array()),
                ("c", buffer![8, 9, 10].into_array()),
            ],
            Validity::Array(BoolArray::from_iter([false, true, true]).into_array()),
        )
        .unwrap();
        let table = StructArray::try_from_iter([
            ("id", buffer![0, 1, 2].into_array()),
            ("s", s.into_array()),
        ])
        .unwrap();
        let segments2 = Arc::<TestSegments>::clone(&segments);
        let layout = block_on(|handle| async move {
            let session = new_session().with_handle(handle);
            strategy
                .write_stream(
                    ArrayContext::empty().into(),
                    segments2,
                    table.into_array().to_array_stream().sequenced(ptr),
                    eof,
                    &session,
                )
                .await
        })
        .unwrap();

        (segments, layout)
    }

    /// Projecting a nullable struct reads only the fields it keeps, plus the struct validity.
    #[rstest]
    #[case::select_one_field(select(["b"], root()), 2)]
    #[case::whole_struct(root(), 4)]
    fn test_nullable_struct_projection_request_count(
        #[from(null_struct_layout)] (segments, layout): (Arc<dyn SegmentSource>, LayoutRef),
        #[case] expr: Expression,
        #[case] expected_requests: usize,
    ) -> VortexResult<()> {
        let source = Arc::new(CountingSegmentSource::new(segments));
        let reader = layout.new_reader(
            "".into(),
            Arc::clone(&source) as _,
            &SESSION,
            &Default::default(),
        )?;
        let expr = expr.bind(reader.dtype())?;
        let project = reader.projection_evaluation(&(0..3), &expr, MaskFuture::new_true(3))?;
        let result = block_on(move |_| project)?;

        assert_eq!(source.requests(), expected_requests);
        let mut ctx = SESSION.create_execution_ctx();
        let result = result.execute::<StructArray>(&mut ctx)?;
        assert_eq!(
            result.validity()?.execute_mask(3, &mut ctx)?,
            Mask::from_iter([false, true, true])
        );
        assert_arrays_eq!(
            result.unmasked_field_by_name("b")?,
            PrimitiveArray::from_iter([4i32, 5, 6]),
            &mut ctx
        );
        Ok(())
    }

    /// Masking a nullable struct keeps the nullability of its fields.
    #[rstest]
    fn test_nullable_struct_projection_masked_to_null(
        #[from(null_struct_layout)] (segments, layout): (Arc<dyn SegmentSource>, LayoutRef),
    ) -> VortexResult<()> {
        let reader = layout.new_reader("".into(), segments, &SESSION, &Default::default())?;
        let expr = mask(root(), lit(false)).bind(reader.dtype())?;
        let project = reader.projection_evaluation(&(0..3), &expr, MaskFuture::new_true(3))?;
        let result = block_on(move |_| project)?;
        assert_eq!(result.dtype(), expr.dtype());
        Ok(())
    }

    /// Projecting a pruned nullable struct column, with `select` or a masked `pack`, reads only
    /// the fields it keeps, plus the struct validity.
    #[rstest]
    #[case::select(
        select(["b"], get_item("s", root())),
        PrimitiveArray::from_iter([4i32, 5, 6]).into_array(),
    )]
    // Reading `b` through the nullable `s` also nulls it where `s` is null.
    #[case::masked_pack(
        mask(
            pack([("b", get_item("b", get_item("s", root())))], Nullability::NonNullable),
            is_not_null(get_item("s", root())),
        ),
        PrimitiveArray::from_option_iter([None, Some(5i32), Some(6)]).into_array(),
    )]
    fn test_pruned_nullable_struct_column_reads_only_kept_fields(
        #[from(table_with_null_struct_layout)] (segments, layout): (
            Arc<dyn SegmentSource>,
            LayoutRef,
        ),
        #[case] s_projection: Expression,
        #[case] expected_b: ArrayRef,
    ) -> VortexResult<()> {
        let source = Arc::new(CountingSegmentSource::new(segments));
        let reader = layout.new_reader(
            "".into(),
            Arc::clone(&source) as _,
            &SESSION,
            &Default::default(),
        )?;
        let expr = pack(
            [("id", get_item("id", root())), ("s", s_projection)],
            Nullability::NonNullable,
        )
        .bind(reader.dtype())?;
        let project = reader.projection_evaluation(&(0..3), &expr, MaskFuture::new_true(3))?;
        let result = block_on(move |_| project)?;

        // `id`, `s.b` and the validity of `s`; `s.a` and `s.c` are never requested.
        assert_eq!(source.requests(), 3);
        let mut ctx = SESSION.create_execution_ctx();
        let result = result.execute::<StructArray>(&mut ctx)?;
        assert_arrays_eq!(
            result.unmasked_field_by_name("id")?,
            PrimitiveArray::from_iter([0i32, 1, 2]),
            &mut ctx
        );
        let s = result
            .unmasked_field_by_name("s")?
            .clone()
            .execute::<StructArray>(&mut ctx)?;
        assert_eq!(s.names().as_ref(), ["b"].map(FieldName::from));
        assert_eq!(
            s.validity()?.execute_mask(3, &mut ctx)?,
            Mask::from_iter([false, true, true])
        );
        assert_arrays_eq!(s.unmasked_field_by_name("b")?, expected_b, &mut ctx);
        Ok(())
    }

    #[rstest]
    fn test_struct_layout_or(
        #[from(struct_layout)] (segments, layout): (Arc<dyn SegmentSource>, LayoutRef),
    ) {
        let reader = layout
            .new_reader("".into(), segments, &SESSION, &Default::default())
            .unwrap();
        let filt = or(
            eq(col("a"), lit(7)),
            or(eq(col("b"), lit(5)), eq(col("a"), lit(3))),
        )
        .bind(reader.dtype())
        .unwrap();
        let result = block_on(|_| {
            reader
                .filter_evaluation(&(0..3), &filt, MaskFuture::new_true(3))
                .unwrap()
        })
        .unwrap();
        assert_eq!(result, Mask::from_iter([true, true, true]));
    }

    #[test]
    fn prepared_scans_controls_partition_cache() -> VortexResult<()> {
        for enabled in [true, false] {
            let session = new_session().with_some(crate::ScanPreparationOptions { enabled });
            let (segments, layout) = struct_layout();
            let reader =
                layout.new_reader("policy".into(), segments, &session, &Default::default())?;
            let reader = reader
                .as_any()
                .downcast_ref::<ColumnarReader>()
                .expect("struct reader");
            let expr = pack([("a", col("a")), ("b", col("b"))], Nullability::NonNullable);
            let first = reader.partition_expr(
                &expr.bind(&reader.storage_dtype)?,
                super::PartitionMode::Exact,
            )?;
            let second = reader.partition_expr(
                &expr.bind(&reader.storage_dtype)?,
                super::PartitionMode::Exact,
            )?;
            match (&*first, &*second) {
                (Partitioned::Multi(a), Partitioned::Multi(b)) => {
                    assert_eq!(Arc::ptr_eq(a, b), enabled)
                }
                _ => panic!("expected multi-field partitions"),
            }
            assert_eq!(
                reader.prepared_partitions.lock().len(),
                usize::from(enabled)
            );
        }
        Ok(())
    }

    #[test]
    fn test_partition_cache_changes_expression_reader_and_schema() -> VortexResult<()> {
        let (segments, layout) = struct_layout();
        let reader = layout.new_reader(
            "first".into(),
            Arc::clone(&segments),
            &SESSION,
            &Default::default(),
        )?;
        let first = reader
            .as_any()
            .downcast_ref::<ColumnarReader>()
            .expect("struct reader");
        let expr = pack([("a", col("a")), ("b", col("b"))], Nullability::NonNullable);
        let partitioned =
            first.partition_expr(&expr.bind(reader.dtype())?, super::PartitionMode::Exact)?;
        // Independently bound scans must retain the same partition/annotation trees.
        let repeated =
            first.partition_expr(&expr.bind(reader.dtype())?, super::PartitionMode::Exact)?;
        match (&*partitioned, &*repeated) {
            (Partitioned::Multi(a), Partitioned::Multi(b)) => {
                assert!(Arc::ptr_eq(a, b))
            }
            _ => panic!("expected multi-field partitions"),
        }
        assert_eq!(first.prepared_partitions.lock().len(), 1);
        let changed = pack([("a", col("a")), ("c", col("c"))], Nullability::NonNullable);
        let changed =
            first.partition_expr(&changed.bind(reader.dtype())?, super::PartitionMode::Exact)?;
        match (&*partitioned, &*changed) {
            (Partitioned::Multi(a), Partitioned::Multi(b)) => {
                assert!(!Arc::ptr_eq(a, b))
            }
            _ => panic!("expected multi-field partitions"),
        }
        assert_eq!(first.prepared_partitions.lock().len(), 2);
        let other_reader =
            layout.new_reader("second".into(), segments, &SESSION, &Default::default())?;
        let second = other_reader
            .as_any()
            .downcast_ref::<ColumnarReader>()
            .expect("struct reader");
        assert!(second.prepared_partitions.lock().is_empty());
        let other = second.partition_expr(
            &expr.bind(other_reader.dtype())?,
            super::PartitionMode::Exact,
        )?;
        match (&*partitioned, &*other) {
            (Partitioned::Multi(a), Partitioned::Multi(b)) => {
                assert!(!Arc::ptr_eq(a, b))
            }
            _ => panic!("expected multi-field partitions"),
        }
        let (segments, layout) = nested_struct_layout();
        let nested = layout.new_reader("schema".into(), segments, &SESSION, &Default::default())?;
        let schema = nested
            .as_any()
            .downcast_ref::<ColumnarReader>()
            .expect("struct reader");
        assert!(schema.prepared_partitions.lock().is_empty());
        assert!(expr.bind(nested.dtype()).is_err());
        let nested_expr = root().bind(nested.dtype())?;
        let _partition = schema.partition_expr(&nested_expr, super::PartitionMode::Exact)?;
        assert_eq!(schema.prepared_partitions.lock().len(), 1);
        assert_ne!(reader.dtype(), nested.dtype());
        Ok(())
    }

    #[rstest]
    fn test_struct_layout(
        #[from(struct_layout)] (segments, layout): (Arc<dyn SegmentSource>, LayoutRef),
    ) {
        let mut ctx = SESSION.create_execution_ctx();
        let reader = layout
            .new_reader("".into(), segments, &SESSION, &Default::default())
            .unwrap();
        let expr = gt(get_item("a", root()), get_item("b", root()))
            .bind(reader.dtype())
            .unwrap();
        let result = block_on(|_| {
            reader
                .projection_evaluation(&(0..3), &expr, MaskFuture::new_true(3))
                .unwrap()
        })
        .unwrap();
        let expected = BoolArray::from_iter([true, false, false]);
        assert_arrays_eq!(result, expected, &mut ctx);
    }

    #[rstest]
    fn test_struct_layout_row_mask(
        #[from(struct_layout)] (segments, layout): (Arc<dyn SegmentSource>, LayoutRef),
    ) {
        let mut ctx = SESSION.create_execution_ctx();
        let reader = layout
            .new_reader("".into(), segments, &SESSION, &Default::default())
            .unwrap();
        let expr = gt(get_item("a", root()), get_item("b", root()))
            .bind(reader.dtype())
            .unwrap();
        let result = block_on(|_| {
            reader
                .projection_evaluation(
                    &(0..3),
                    &expr,
                    MaskFuture::ready(Mask::from_iter([true, true, false])),
                )
                .unwrap()
        })
        .unwrap();

        let expected = BoolArray::from_iter([true, false]);
        assert_arrays_eq!(result, expected, &mut ctx);
    }

    #[rstest]
    fn test_struct_layout_select(
        #[from(struct_layout)] (segments, layout): (Arc<dyn SegmentSource>, LayoutRef),
    ) {
        let mut ctx = SESSION.create_execution_ctx();
        let reader = layout
            .new_reader("".into(), segments, &SESSION, &Default::default())
            .unwrap();
        let expr = pack(
            [("a", get_item("a", root())), ("b", get_item("b", root()))],
            Nullability::NonNullable,
        )
        .bind(reader.dtype())
        .unwrap();
        let result = block_on(|_| {
            reader
                .projection_evaluation(
                    &(0..3),
                    &expr,
                    // Take rows 0 and 1, skip row 2, and anything after that
                    MaskFuture::ready(Mask::from_iter([true, true, false])),
                )
                .unwrap()
        })
        .unwrap();

        assert_eq!(result.len(), 2);

        let expected_a = PrimitiveArray::from_iter([7i32, 2]);
        let result_struct_a = result.clone().execute::<StructArray>(&mut ctx).unwrap();
        assert_arrays_eq!(
            result_struct_a.unmasked_field_by_name("a").unwrap(),
            expected_a,
            &mut ctx
        );

        let expected_b = PrimitiveArray::from_iter([4i32, 5]);
        let result_struct_b = result.execute::<StructArray>(&mut ctx).unwrap();
        assert_arrays_eq!(
            result_struct_b.unmasked_field_by_name("b").unwrap(),
            expected_b,
            &mut ctx
        );
    }

    /// Pass-through projections skip evaluating the partition root; the rest must match them.
    #[rstest]
    #[case::root(root(), &[("a", [7, 2]), ("b", [4, 5]), ("c", [4, 5])])]
    #[case::select(select(["c", "a"], root()), &[("c", [4, 5]), ("a", [7, 2])])]
    #[case::select_exclude(select_exclude(["b"], root()), &[("a", [7, 2]), ("c", [4, 5])])]
    #[case::pack_renamed(
        pack([("x", get_item("b", root())), ("y", get_item("b", root()))], Nullability::NonNullable),
        &[("x", [4, 5]), ("y", [4, 5])],
    )]
    #[case::pack_nullable(
        pack([("a", get_item("a", root()))], Nullability::Nullable),
        &[("a", [7, 2])],
    )]
    fn test_struct_layout_field_projection(
        #[from(struct_layout)] (segments, layout): (Arc<dyn SegmentSource>, LayoutRef),
        #[case] expr: Expression,
        #[case] expected: &[(&str, [i32; 2])],
    ) -> VortexResult<()> {
        let mut ctx = SESSION.create_execution_ctx();
        let reader = layout.new_reader("".into(), segments, &SESSION, &Default::default())?;
        let expr = expr.bind(reader.dtype())?;
        let future = reader.projection_evaluation(
            &(0..3),
            &expr,
            MaskFuture::ready(Mask::from_iter([true, true, false])),
        )?;
        let result = block_on(|_| future)?;

        assert_eq!(result.dtype(), expr.dtype());
        assert_eq!(result.len(), 2);
        let result = result.execute::<StructArray>(&mut ctx)?;
        assert_eq!(result.names().len(), expected.len());
        for (idx, (name, values)) in expected.iter().enumerate() {
            assert_eq!(result.names()[idx].as_ref(), *name);
            assert_arrays_eq!(
                result.unmasked_field(idx),
                PrimitiveArray::from_iter(values.iter().copied()),
                &mut ctx
            );
        }
        Ok(())
    }

    #[rstest]
    fn test_struct_layout_nulls(
        #[from(null_struct_layout)] (segments, layout): (Arc<dyn SegmentSource>, LayoutRef),
    ) {
        let mut ctx = SESSION.create_execution_ctx();
        // Read the layout source from the top.
        let reader = layout
            .new_reader("".into(), segments, &SESSION, &Default::default())
            .unwrap();
        let expr = get_item("a", root()).bind(reader.dtype()).unwrap();
        let project = reader
            .projection_evaluation(&(0..3), &expr, MaskFuture::new_true(3))
            .unwrap();

        let result = block_on(move |_| project).unwrap();
        // Result should be the primitive array with a single field.
        assert_eq!(
            result.dtype(),
            &DType::Primitive(PType::I32, Nullability::Nullable)
        );

        // ...and the result is masked with the validity of the parent StructArray
        assert_eq!(
            result
                .execute_scalar(0, &mut SESSION.create_execution_ctx())
                .unwrap(),
            Scalar::null(result.dtype().clone()),
        );
        assert_nth_scalar!(result, 1, 2, &mut ctx);
        assert_nth_scalar!(result, 2, 3, &mut ctx);
    }

    #[rstest]
    fn test_is_not_null_over_nullable_struct(
        #[from(null_struct_layout)] (segments, layout): (Arc<dyn SegmentSource>, LayoutRef),
    ) -> VortexResult<()> {
        let reader = layout.new_reader("".into(), segments, &SESSION, &Default::default())?;
        let filter = is_not_null(root()).bind(reader.dtype())?;
        let result = block_on(|_| {
            reader
                .filter_evaluation(&(0..3), &filter, MaskFuture::new_true(3))
                .unwrap()
        })?;
        assert_eq!(result, Mask::from_iter([false, true, true]));
        Ok(())
    }

    #[rstest]
    fn test_predicate_over_nullable_struct(
        #[from(null_struct_layout)] (segments, layout): (Arc<dyn SegmentSource>, LayoutRef),
    ) -> VortexResult<()> {
        let reader = layout.new_reader("".into(), segments, &SESSION, &Default::default())?;
        let filter = eq(get_item("a", root()), lit(7)).bind(reader.dtype())?;
        let result = block_on(|_| {
            reader
                .filter_evaluation(&(0..3), &filter, MaskFuture::new_true(3))
                .unwrap()
        })?;
        assert_eq!(result, Mask::from_iter([false, false, false]));
        Ok(())
    }

    #[rstest]
    fn test_is_null_projection_over_nullable_struct(
        #[from(null_struct_layout)] (segments, layout): (Arc<dyn SegmentSource>, LayoutRef),
    ) -> VortexResult<()> {
        let mut ctx = SESSION.create_execution_ctx();
        let reader = layout.new_reader("".into(), segments, &SESSION, &Default::default())?;
        let expr = is_null(root()).bind(reader.dtype())?;
        let result = block_on(|_| {
            reader
                .projection_evaluation(&(0..3), &expr, MaskFuture::new_true(3))
                .unwrap()
        })?;
        let expected = BoolArray::from_iter([true, false, false]);
        assert_arrays_eq!(result, expected, &mut ctx);
        Ok(())
    }

    #[rstest]
    fn test_constant_projection_over_nullable_struct(
        #[from(null_struct_layout)] (segments, layout): (Arc<dyn SegmentSource>, LayoutRef),
    ) -> VortexResult<()> {
        let mut ctx = SESSION.create_execution_ctx();
        let reader = layout.new_reader("".into(), segments, &SESSION, &Default::default())?;
        let expr = pack([("x", lit(1))], false.into()).bind(reader.dtype())?;

        let result = block_on(|_| {
            reader
                .projection_evaluation(&(0..3), &expr, MaskFuture::new_true(3))
                .unwrap()
        })?;
        let expected_x_dtype = DType::Primitive(PType::I32, false.into());
        let expected_fields = StructFields::from_iter([("x", expected_x_dtype)]);
        let expected_dtype = DType::Struct(expected_fields, false.into());
        assert_eq!(result.dtype(), &expected_dtype);

        let result = result.execute::<StructArray>(&mut ctx)?;
        let field = result.unmasked_field_by_name("x")?;
        let expected = PrimitiveArray::from_iter([1i32, 1, 1]);
        assert_arrays_eq!(field, expected, &mut ctx);
        Ok(())
    }

    #[rstest]
    fn test_constant_mask_projection_preserves_declared_dtype(
        #[from(null_struct_layout)] (segments, layout): (Arc<dyn SegmentSource>, LayoutRef),
    ) -> VortexResult<()> {
        let reader = layout.new_reader("".into(), segments, &SESSION, &Default::default())?;
        let expr = mask(lit(1i32), lit(true)).bind(reader.dtype())?;

        let future = reader.projection_evaluation(&(0..3), &expr, MaskFuture::new_true(3))?;
        let result = block_on(|_| future)?;

        assert_eq!(result.dtype(), expr.dtype());
        let expected = PrimitiveArray::from_option_iter([Some(1i32); 3]);
        assert_arrays_eq!(result, expected, &mut SESSION.create_execution_ctx());
        Ok(())
    }

    #[rstest]
    fn test_constant_projection_evicts_from_partition_cache(
        #[from(null_struct_layout)] (segments, layout): (Arc<dyn SegmentSource>, LayoutRef),
    ) -> VortexResult<()> {
        let reader = layout.new_reader("".into(), segments, &SESSION, &Default::default())?;
        let struct_reader = reader
            .as_any()
            .downcast_ref::<ColumnarReader>()
            .vortex_expect("root reader is ColumnarReader");

        let live = pack([("x", lit(1))], false.into()).bind(reader.dtype())?;
        drop(struct_reader.partition_expr(&live, super::PartitionMode::Exact)?);

        for _ in 0..(WeakExprCache::<Arc<OnceLock<Partitioned>>>::EVICT_INTERVAL - 1) {
            let dead = pack([("x", lit(2))], false.into()).bind(reader.dtype())?;
            drop(struct_reader.partition_expr(&dead, super::PartitionMode::Exact)?);
        }

        // The sweep evicted all earlier dead constant projections while keeping `live` and the
        // final triggering entry.
        assert_eq!(struct_reader.partitioned_expr_cache.len(), 2);
        assert!(
            struct_reader
                .partitioned_expr_cache
                .get_cloned(&live)
                .is_some()
        );
        Ok(())
    }

    #[rstest]
    fn test_root_projection_over_nullable_struct(
        #[from(null_struct_layout)] (segments, layout): (Arc<dyn SegmentSource>, LayoutRef),
    ) -> VortexResult<()> {
        let mut ctx = SESSION.create_execution_ctx();
        let reader = layout.new_reader("".into(), segments, &SESSION, &Default::default())?;
        let expr = root().bind(reader.dtype())?;
        let result = block_on(|_| {
            reader
                .projection_evaluation(&(0..3), &expr, MaskFuture::new_true(3))
                .unwrap()
        })?;
        let expected = StructArray::try_from_iter_with_validity(
            [
                ("a", buffer![7i32, 2, 3].into_array()),
                ("b", buffer![4i32, 5, 6].into_array()),
                ("c", buffer![4i32, 5, 6].into_array()),
            ],
            Validity::Array(BoolArray::from_iter([false, true, true]).into_array()),
        )?;
        assert_arrays_eq!(result, expected, &mut ctx);
        Ok(())
    }

    #[rstest]
    #[case(root(), &["a", "b", "c"])]
    #[case(select(["a", "c"], root()), &["a", "c"])]
    fn test_cast_to_nullable_fields_over_nullable_struct(
        #[from(null_struct_layout)] (segments, layout): (Arc<dyn SegmentSource>, LayoutRef),
        #[case] input: Expression,
        #[case] names: &[&str],
    ) -> VortexResult<()> {
        let reader = layout.new_reader("".into(), segments, &SESSION, &Default::default())?;
        let field = DType::Primitive(PType::I32, Nullability::Nullable);
        let target = DType::struct_(
            names.iter().map(|&name| (name, field.clone())),
            Nullability::Nullable,
        );
        let expr = cast(input, target.clone()).bind(reader.dtype())?;
        let future = reader.projection_evaluation(&(0..3), &expr, MaskFuture::new_true(3))?;
        assert_eq!(block_on(|_| future)?.dtype(), &target);
        Ok(())
    }

    #[rstest]
    #[case(
        Validity::Array(BoolArray::from_iter([false, true, true]).into_array()),
        true
    )]
    #[case(Validity::NonNullable, false)]
    fn test_validity_like_field_name(
        #[case] validity: Validity,
        #[case] nullable: bool,
    ) -> VortexResult<()> {
        let fields = [("__vortex_validity", buffer![10, 20, 30].into_array())];
        let array = StructArray::try_from_iter_with_validity(fields, validity)?;

        let ctx = ArrayContext::empty();
        let segments = Arc::new(TestSegments::default());
        let (ptr, eof) = SequenceId::root().split();
        let strategy = TableStrategy::new(
            Arc::new(FlatLayoutStrategy::default()),
            Arc::new(FlatLayoutStrategy::default()),
        );
        let segments2 = Arc::<TestSegments>::clone(&segments);
        let layout = block_on(|handle| {
            let session = new_session().with_handle(handle);
            async move {
                let array = array.into_array().to_array_stream().sequenced(ptr);
                strategy
                    .write_stream(ctx.into(), segments2, array, eof, &session)
                    .await
            }
        })?;

        let reader = layout.new_reader("".into(), segments, &SESSION, &Default::default())?;
        let expr = get_item("__vortex_validity", root()).bind(reader.dtype())?;
        let future = reader.projection_evaluation(&(0..3), &expr, MaskFuture::new_true(3))?;
        let result = block_on(move |_| future)?;

        let mut ctx = SESSION.create_execution_ctx();
        let expected = if nullable {
            PrimitiveArray::from_option_iter([None, Some(20i32), Some(30)])
        } else {
            PrimitiveArray::from_iter([10i32, 20, 30])
        };
        assert_arrays_eq!(result, expected, &mut ctx);
        Ok(())
    }

    /// Builds `$.a` of [`nested_validity_array`] with the given validity.
    ///
    /// `$.a.b` is null at row 2 and `$.a.b.c` is null at row 3.
    fn nested_validity_a(validity: [bool; 6]) -> VortexResult<StructArray> {
        let b = StructArray::try_from_iter_with_validity(
            [
                (
                    "c",
                    PrimitiveArray::from_option_iter([
                        Some(1i32),
                        Some(2),
                        Some(3),
                        None,
                        Some(5),
                        Some(6),
                    ])
                    .into_array(),
                ),
                ("d", buffer![10i32, 20, 30, 40, 50, 60].into_array()),
            ],
            Validity::Array(
                BoolArray::from_iter([true, true, false, true, true, true]).into_array(),
            ),
        )?;
        StructArray::try_from_iter_with_validity(
            [
                ("e", buffer![100i32, 101, 102, 103, 104, 105].into_array()),
                ("b", b.into_array()),
            ],
            Validity::Array(BoolArray::from_iter(validity).into_array()),
        )
    }

    /// A struct where each row is null at a different level of nesting:
    ///
    /// | row | `$`               | `$.a` | `$.a.b` | `$.a.b.c` | `$.a.b.d` | `$.a.e` | `$.x` |
    /// |-----|-------------------|-------|---------|-----------|-----------|---------|-------|
    /// | 0   | null if nullable  |       |         | 1         | 10        | 100     | 0     |
    /// | 1   |                   | null  |         | 2         | 20        | 101     | 1     |
    /// | 2   |                   |       | null    | 3         | 30        | 102     | 2     |
    /// | 3   |                   |       |         | null      | 40        | 103     | 3     |
    /// | 4   |                   |       |         | 5         | 50        | 104     | 4     |
    /// | 5   |                   |       |         | 6         | 60        | 105     | 5     |
    fn nested_validity_array(root_nullable: bool) -> VortexResult<ArrayRef> {
        let a = nested_validity_a([true, false, true, true, true, true])?;
        let validity = if root_nullable {
            Validity::Array(
                BoolArray::from_iter([false, true, true, true, true, true]).into_array(),
            )
        } else {
            Validity::NonNullable
        };
        Ok(StructArray::try_from_iter_with_validity(
            [
                ("x", buffer![0i32, 1, 2, 3, 4, 5].into_array()),
                ("a", a.into_array()),
            ],
            validity,
        )?
        .into_array())
    }

    fn write_flat_table(array: ArrayRef) -> VortexResult<LayoutReaderRef> {
        let ctx = ArrayContext::empty();
        let segments = Arc::new(TestSegments::default());
        let (ptr, eof) = SequenceId::root().split();
        let strategy = TableStrategy::new(
            Arc::new(FlatLayoutStrategy::default()),
            Arc::new(FlatLayoutStrategy::default()),
        );
        let segments2 = Arc::<TestSegments>::clone(&segments);
        let layout = block_on(|handle| {
            let session = new_session().with_handle(handle);
            async move {
                let stream = array.to_array_stream().sequenced(ptr);
                strategy
                    .write_stream(ctx.into(), segments2, stream, eof, &session)
                    .await
            }
        })?;
        layout.new_reader("".into(), segments, &SESSION, &Default::default())
    }

    fn nested_validity_project(
        root_nullable: bool,
        expr: Expression,
        mask: Mask,
    ) -> VortexResult<ArrayRef> {
        let reader = write_flat_table(nested_validity_array(root_nullable)?)?;
        let expr = expr.bind(reader.dtype())?;
        let future = reader.projection_evaluation(&(0..6), &expr, MaskFuture::ready(mask))?;
        block_on(move |_| future)
    }

    fn nested_validity_filter(root_nullable: bool, expr: Expression) -> VortexResult<Mask> {
        let reader = write_flat_table(nested_validity_array(root_nullable)?)?;
        let expr = expr.bind(reader.dtype())?;
        let future = reader.filter_evaluation(&(0..6), &expr, MaskFuture::new_true(6))?;
        block_on(move |_| future)
    }

    fn a_b() -> Expression {
        get_item("b", col("a"))
    }

    #[test]
    fn test_normalized_nullable_leaves_roundtrip() -> VortexResult<()> {
        // Rows 0 and 1 hold real values behind null structs. Rows 2 and 3 have a null in
        // just one leaf, so both leaves still need their own validity after normalization.
        let numbers = PrimitiveArray::from_option_iter([Some(10i32), Some(20), None, Some(40)]);
        let text = VarBinViewArray::from_iter_nullable_str([
            Some("hidden by root"),
            Some("hidden by s"),
            Some("visible string"),
            None,
        ]);
        let nested = StructArray::try_from_iter_with_validity(
            [("n", numbers.into_array()), ("text", text.into_array())],
            Validity::from_iter([false, false, true, true]),
        )?;
        let input = StructArray::try_from_iter_with_validity(
            [("s", nested.into_array())],
            Validity::from_iter([false, true, true, true]),
        )?
        .into_array();
        let reader = write_flat_table(input.clone())?;

        let numbers = PrimitiveArray::from_option_iter([None, None, None, Some(40i32)]);
        let text =
            VarBinViewArray::from_iter_nullable_str([None, None, Some("visible string"), None]);
        let mut ctx = SESSION.create_execution_ctx();
        for (expr, expected) in [
            (root(), input),
            (get_item("n", col("s")), numbers.into_array()),
            (get_item("text", col("s")), text.into_array()),
        ] {
            let expr = expr.bind(reader.dtype())?;
            let read = reader.projection_evaluation(&(0..4), &expr, MaskFuture::new_true(4))?;
            assert_arrays_eq!(block_on(move |_| read)?, expected, &mut ctx);
        }
        Ok(())
    }

    #[rstest]
    #[case::leaf_nullable(
        get_item("c", a_b()),
        [Some(1), None, None, None, Some(5), Some(6)]
    )]
    #[case::leaf_non_nullable(
        get_item("d", a_b()),
        [Some(10), None, None, Some(40), Some(50), Some(60)]
    )]
    #[case::middle(
        get_item("e", col("a")),
        [Some(100), None, Some(102), Some(103), Some(104), Some(105)]
    )]
    fn test_nested_validity_projection(
        #[values(false, true)] root_nullable: bool,
        #[case] expr: Expression,
        #[case] mut expected: [Option<i32>; 6],
    ) -> VortexResult<()> {
        if root_nullable {
            expected[0] = None;
        }
        let result = nested_validity_project(root_nullable, expr, Mask::new_true(6))?;
        let expected = PrimitiveArray::from_option_iter(expected);
        assert_arrays_eq!(result, expected, &mut SESSION.create_execution_ctx());
        Ok(())
    }

    #[rstest]
    fn test_nested_validity_projection_row_mask(
        #[values(false, true)] root_nullable: bool,
    ) -> VortexResult<()> {
        let mask = Mask::from_iter([true, false, true, false, true, true]);
        let result = nested_validity_project(root_nullable, get_item("c", a_b()), mask)?;
        let first = (!root_nullable).then_some(1i32);
        let expected = PrimitiveArray::from_option_iter([first, None, Some(5), Some(6)]);
        assert_arrays_eq!(result, expected, &mut SESSION.create_execution_ctx());
        Ok(())
    }

    #[rstest]
    fn test_nested_validity_projection_top_level_field(
        #[values(false, true)] root_nullable: bool,
    ) -> VortexResult<()> {
        let result = nested_validity_project(root_nullable, col("x"), Mask::new_true(6))?;
        let expected = if root_nullable {
            PrimitiveArray::from_option_iter([None, Some(1i32), Some(2), Some(3), Some(4), Some(5)])
        } else {
            PrimitiveArray::from_iter([0i32, 1, 2, 3, 4, 5])
        };
        assert_arrays_eq!(result, expected, &mut SESSION.create_execution_ctx());
        Ok(())
    }

    #[rstest]
    fn test_nested_validity_projection_root(
        #[values(false, true)] root_nullable: bool,
    ) -> VortexResult<()> {
        let result = nested_validity_project(root_nullable, root(), Mask::new_true(6))?;
        let expected = nested_validity_array(root_nullable)?;
        assert_arrays_eq!(result, expected, &mut SESSION.create_execution_ctx());
        Ok(())
    }

    #[rstest]
    fn test_nested_validity_projection_nested_struct(
        #[values(false, true)] root_nullable: bool,
    ) -> VortexResult<()> {
        let result = nested_validity_project(root_nullable, col("a"), Mask::new_true(6))?;
        let expected = nested_validity_a([!root_nullable, false, true, true, true, true])?;
        assert_arrays_eq!(result, expected, &mut SESSION.create_execution_ctx());
        Ok(())
    }

    #[rstest]
    fn test_nested_validity_projection_select(
        #[values(false, true)] root_nullable: bool,
    ) -> VortexResult<()> {
        let expr = select(["c"], a_b());
        let result = nested_validity_project(root_nullable, expr, Mask::new_true(6))?;
        let c = PrimitiveArray::from_option_iter([
            Some(1i32),
            Some(2),
            Some(3),
            None,
            Some(5),
            Some(6),
        ]);
        let validity = BoolArray::from_iter([!root_nullable, false, false, true, true, true]);
        let expected = StructArray::try_from_iter_with_validity(
            [("c", c.into_array())],
            Validity::Array(validity.into_array()),
        )?;
        assert_arrays_eq!(result, expected, &mut SESSION.create_execution_ctx());
        Ok(())
    }

    #[test]
    fn test_empty_nested_selection_preserves_nulls() -> VortexResult<()> {
        let projection = select(FieldNames::empty(), a_b());
        let result = nested_validity_project(true, projection, Mask::new_true(6))?;

        let expected = StructArray::try_new(
            FieldNames::empty(),
            [],
            6,
            Validity::from_iter([false, false, false, true, true, true]),
        )?;
        assert_arrays_eq!(result, expected, &mut SESSION.create_execution_ctx());
        Ok(())
    }

    #[rstest]
    fn test_nested_validity_projection_pack_across_levels(
        #[values(false, true)] root_nullable: bool,
    ) -> VortexResult<()> {
        let expr = pack(
            [
                ("c", get_item("c", a_b())),
                ("e", get_item("e", col("a"))),
                ("x", col("x")),
            ],
            Nullability::NonNullable,
        );
        let result = nested_validity_project(root_nullable, expr, Mask::new_true(6))?;

        let first = |value: i32| (!root_nullable).then_some(value);
        let c = PrimitiveArray::from_option_iter([first(1), None, None, None, Some(5), Some(6)]);
        let e = PrimitiveArray::from_option_iter([
            first(100),
            None,
            Some(102),
            Some(103),
            Some(104),
            Some(105),
        ]);
        let x = if root_nullable {
            PrimitiveArray::from_option_iter([None, Some(1i32), Some(2), Some(3), Some(4), Some(5)])
        } else {
            PrimitiveArray::from_iter([0i32, 1, 2, 3, 4, 5])
        };
        let expected = StructArray::try_from_iter_with_validity(
            [
                ("c", c.into_array()),
                ("e", e.into_array()),
                ("x", x.into_array()),
            ],
            Validity::NonNullable,
        )?;
        assert_arrays_eq!(result, expected, &mut SESSION.create_execution_ctx());
        Ok(())
    }

    #[rstest]
    fn test_nested_validity_projection_is_null(
        #[values(false, true)] root_nullable: bool,
    ) -> VortexResult<()> {
        let result = nested_validity_project(root_nullable, is_null(a_b()), Mask::new_true(6))?;
        let expected = BoolArray::from_iter([root_nullable, true, true, false, false, false]);
        assert_arrays_eq!(result, expected, &mut SESSION.create_execution_ctx());
        Ok(())
    }

    #[rstest]
    #[case::leaf_predicate(
        gt(get_item("c", a_b()), lit(0)),
        [true, false, false, false, true, true],
        [false, false, false, false, true, true]
    )]
    #[case::leaf_is_not_null(
        is_not_null(get_item("c", a_b())),
        [true, false, false, false, true, true],
        [false, false, false, false, true, true]
    )]
    #[case::leaf_is_null(
        is_null(get_item("c", a_b())),
        [false, true, true, true, false, false],
        [true, true, true, true, false, false]
    )]
    #[case::inner_is_null(
        is_null(a_b()),
        [false, true, true, false, false, false],
        [true, true, true, false, false, false]
    )]
    #[case::inner_is_not_null(
        is_not_null(a_b()),
        [true, false, false, true, true, true],
        [false, false, false, true, true, true]
    )]
    #[case::outer_is_null(
        is_null(col("a")),
        [false, true, false, false, false, false],
        [true, true, false, false, false, false]
    )]
    #[case::root_is_null(
        is_null(root()),
        [false, false, false, false, false, false],
        [true, false, false, false, false, false]
    )]
    #[case::root_is_not_null(
        is_not_null(root()),
        [true, true, true, true, true, true],
        [false, true, true, true, true, true]
    )]
    #[case::top_level_or_leaf(
        or(eq(col("x"), lit(0)), gt(get_item("c", a_b()), lit(5))),
        [true, false, false, false, false, true],
        [false, false, false, false, false, true]
    )]
    #[case::middle_or_leaf(
        or(gt(get_item("e", col("a")), lit(99)), gt(get_item("d", a_b()), lit(25))),
        [true, false, true, true, true, true],
        [false, false, true, true, true, true]
    )]
    #[case::middle_and_inner_is_null(
        and(gt(get_item("e", col("a")), lit(99)), is_null(a_b())),
        [false, false, true, false, false, false],
        [false, false, true, false, false, false]
    )]
    #[case::leaf_compared_to_top_level(
        gt(get_item("d", a_b()), col("x")),
        [true, false, false, true, true, true],
        [false, false, false, true, true, true]
    )]
    fn test_nested_validity_filter(
        #[values(false, true)] root_nullable: bool,
        #[case] expr: Expression,
        #[case] non_nullable_root: [bool; 6],
        #[case] nullable_root: [bool; 6],
    ) -> VortexResult<()> {
        let expected = if root_nullable {
            nullable_root
        } else {
            non_nullable_root
        };
        let result = nested_validity_filter(root_nullable, expr)?;
        assert_eq!(result, Mask::from_iter(expected));
        Ok(())
    }

    /// A reserved field name can resolve the integer field as a boolean validity mask or the
    /// validity mask as the integer field, depending on partition order. Both failures mention bool.
    #[test]
    #[should_panic(expected = "bool")]
    fn test_validity_partition_name_clash() {
        validity_partition_name_clash().unwrap();
    }

    fn validity_partition_name_clash() -> VortexResult<()> {
        let validity = Validity::Array(BoolArray::from_iter([false, true]).into_array());
        let array = StructArray::try_from_iter_with_validity(
            [(RESERVED_VALIDITY_FIELD_NAME, buffer![1i32, 2])],
            validity,
        )?;

        let segments = Arc::new(TestSegments::default());
        let (ptr, eof) = SequenceId::root().split();
        let segments2 = Arc::<TestSegments>::clone(&segments);
        let layout = block_on(|handle| {
            let session = new_session().with_handle(handle);
            async move {
                let stream = array.into_array().to_array_stream().sequenced(ptr);
                let flat = Arc::new(FlatLayoutStrategy::default());
                TableStrategy::new(Arc::clone(&flat) as _, flat)
                    .write_stream(
                        ArrayContext::empty().into(),
                        segments2,
                        stream,
                        eof,
                        &session,
                    )
                    .await
            }
        })?;
        let reader = layout.new_reader("".into(), segments, &SESSION, &Default::default())?;

        let expr = col(RESERVED_VALIDITY_FIELD_NAME).bind(reader.dtype())?;
        let future = reader.projection_evaluation(&(0..2), &expr, MaskFuture::new_true(2))?;
        let result = block_on(move |_| future)?;

        let expected = PrimitiveArray::from_option_iter([None, Some(2i32)]);
        assert_arrays_eq!(result, expected, &mut SESSION.create_execution_ctx());
        Ok(())
    }

    #[rstest]
    fn test_struct_layout_nested(
        #[from(nested_struct_layout)] (segments, layout): (Arc<dyn SegmentSource>, LayoutRef),
    ) {
        // Project out the nested struct field.
        // The projection should preserve the nulls of the `b` struct when we select out the
        // child column `c`.
        let expr = select(
            vec![FieldName::from("c")],
            get_item("b", get_item("a", root())),
        );
        let result = block_on(move |handle| {
            let session = new_session().with_handle(handle);
            async move {
                let reader =
                    layout.new_reader("".into(), segments, &session, &Default::default())?;
                let expr = expr.bind(reader.dtype())?;
                reader
                    .projection_evaluation(&(0..3), &expr, MaskFuture::new_true(3))?
                    .await
            }
        })
        .unwrap();

        // The result is a nullable struct (because root.a.b is nullable) with a non-nullable
        // field "c" (because the original field was non-nullable).
        assert_eq!(
            result.dtype(),
            &DType::Struct(
                StructFields::from_iter([(
                    "c",
                    DType::Primitive(PType::I32, Nullability::NonNullable)
                )]),
                Nullability::Nullable,
            )
        );

        // Row 0: struct is valid, field "c" is 4.
        assert_eq!(
            result
                .execute_scalar(0, &mut SESSION.create_execution_ctx())
                .unwrap()
                .as_struct()
                .field_by_idx(0)
                .unwrap(),
            Scalar::primitive(4, Nullability::NonNullable)
        );

        // Row 1: struct is null (because root.a.b was null at this row).
        assert!(
            result
                .execute_scalar(1, &mut SESSION.create_execution_ctx())
                .unwrap()
                .as_struct()
                .is_null()
        );

        // Row 2: struct is valid, field "c" is 6.
        assert_eq!(
            result
                .execute_scalar(2, &mut SESSION.create_execution_ctx())
                .unwrap()
                .as_struct()
                .field_by_idx(0)
                .unwrap(),
            Scalar::primitive(6, Nullability::NonNullable)
        );
    }

    #[rstest]
    fn test_empty_struct(
        #[from(empty_struct)] (segments, layout): (Arc<dyn SegmentSource>, LayoutRef),
    ) {
        let reader = layout
            .new_reader("".into(), segments, &SESSION, &Default::default())
            .unwrap();
        let expr = pack(Vec::<(String, Expression)>::new(), Nullability::Nullable)
            .bind(reader.dtype())
            .unwrap();

        let project = reader
            .projection_evaluation(&(0..5), &expr, MaskFuture::new_true(5))
            .unwrap();

        let result = block_on(move |_| project).unwrap();
        let expected = StructArray::try_new(
            Vec::<FieldName>::new().into(),
            vec![],
            5,
            Validity::AllValid,
        )
        .unwrap();
        assert_arrays_eq!(result, expected, &mut SESSION.create_execution_ctx());
    }

    /// Regression test for https://github.com/vortex-data/vortex/issues/7808
    ///
    /// A filter expression whose DType is incompatible with the scanned schema
    /// (e.g. comparing a u8 column to an i32 literal) must return an error, not panic.
    #[test]
    fn test_struct_filter_dtype_mismatch_fails_binding() {
        let ctx = ArrayContext::empty();
        let segments = Arc::new(TestSegments::default());
        let (ptr, eof) = SequenceId::root().split();
        let strategy = TableStrategy::new(
            Arc::new(FlatLayoutStrategy::default()),
            Arc::new(FlatLayoutStrategy::default()),
        );
        let segments2 = Arc::<TestSegments>::clone(&segments);
        let layout = block_on(|handle| async move {
            let session = new_session().with_handle(handle);
            strategy
                .write_stream(
                    ctx.into(),
                    segments2,
                    StructArray::from_fields(
                        [
                            ("age", buffer![7u8, 2, 3].into_array()),
                            ("score", buffer![4u8, 5, 6].into_array()),
                        ]
                        .as_slice(),
                    )
                    .unwrap()
                    .into_array()
                    .to_array_stream()
                    .sequenced(ptr),
                    eof,
                    &session,
                )
                .await
        })
        .unwrap();

        let reader = layout
            .new_reader("".into(), segments, &SESSION, &Default::default())
            .unwrap();

        // DType mismatch: "age" is u8 but literal is i32
        let filt = eq(col("age"), lit(67i32));

        let error = filt
            .bind(reader.dtype())
            .expect_err("the u8 column cannot be compared with an i32 literal");
        assert!(
            error
                .to_string()
                .contains("Comparison requires equal dtypes ignoring nullability")
        );
    }

    /// Nine rows sorted by `(a, b)`; three zones of three; `c` copies `b` with nulls.
    /// All three columns are zoned.
    #[fixture]
    fn sorted_zoned_layout() -> (Arc<dyn SegmentSource>, LayoutRef) {
        let ctx = ArrayContext::empty();
        let segments = Arc::new(TestSegments::default());
        let (ptr, eof) = SequenceId::root().split();
        let zoned = ZonedStrategy::new(
            ChunkedLayoutStrategy::new(FlatLayoutStrategy::default()),
            FlatLayoutStrategy::default(),
            ZonedLayoutOptions {
                block_size: NonZeroUsize::new(3).unwrap(),
                ..Default::default()
            },
        );
        let strategy = TableStrategy::new(Arc::new(FlatLayoutStrategy::default()), Arc::new(zoned));
        let chunk = |a: [i32; 3], b: [i32; 3]| {
            StructArray::from_fields(
                [
                    ("a", buffer![a[0], a[1], a[2]].into_array()),
                    ("b", buffer![b[0], b[1], b[2]].into_array()),
                    (
                        "c",
                        PrimitiveArray::from_option_iter([Some(b[0]), Some(b[1]), None])
                            .into_array(),
                    ),
                ]
                .as_slice(),
            )
            .unwrap()
            .into_array()
        };
        let array_stream = ChunkedArray::from_iter([
            chunk([1, 1, 1], [1, 2, 3]),
            chunk([1, 2, 2], [4, 1, 2]),
            chunk([2, 2, 3], [3, 4, 1]),
        ])
        .into_array()
        .to_array_stream()
        .sequenced(ptr);
        let segments2 = Arc::<TestSegments>::clone(&segments);
        let layout = block_on(|handle| async move {
            let session = new_session().with_handle(handle);
            strategy
                .write_stream(ctx.into(), segments2, array_stream, eof, &session)
                .await
        })
        .unwrap();
        (segments, layout)
    }

    #[rstest]
    #[case::lexicographic_bound(
        or(
            gt(col("a"), lit(1)),
            and(eq(col("a"), lit(1)), gt(col("b"), lit(4))),
        ),
        [false, true, true],
    )]
    #[case::nested_and_or(
        and(
            or(gt(col("a"), lit(1)), gt(col("b"), lit(4))),
            or(eq(col("a"), lit(1)), gt(col("b"), lit(2))),
        ),
        [false, true, true],
    )]
    #[case::single_field_compound(
        or(
            and(gt(col("a"), lit(1)), eq(col("a"), lit(3))),
            gt(col("b"), lit(4)),
        ),
        [false, false, true],
    )]
    #[case::unsupported_and_branch(
        and(gt(col("a"), lit(1)), gt(col("a"), col("b"))),
        [false, true, true],
    )]
    #[case::unsupported_or_branch(
        or(gt(col("a"), lit(2)), gt(col("a"), col("b"))),
        [true, true, true],
    )]
    #[case::multi_field_negation(
        not(or(
            gt(col("a"), lit(1)),
            and(eq(col("a"), lit(1)), gt(col("b"), lit(4))),
        )),
        [true, true, true],
    )]
    #[case::nullable_and(
        and(lt(col("a"), lit(2)), gt(col("c"), lit(3))),
        [false, true, false],
    )]
    #[case::nullable_or(
        or(gt(col("a"), lit(2)), gt(col("c"), lit(4))),
        [false, false, true],
    )]
    fn multi_field_predicates_prune(
        #[from(sorted_zoned_layout)] (segments, layout): (Arc<dyn SegmentSource>, LayoutRef),
        #[case] expr: Expression,
        #[case] expected_zones: [bool; 3],
        #[values(
            Mask::new_true(9),
            Mask::new_false(9),
            Mask::from_iter([true, false, true, false, true, false, true, false, true]),
        )]
        mask: Mask,
    ) -> VortexResult<()> {
        block_on(|handle| async {
            let session = new_session().with_handle(handle);
            let reader = layout.new_reader("".into(), segments, &session, &Default::default())?;
            let expr = expr.bind(reader.dtype())?;
            let result = reader
                .pruning_evaluation(&(0..layout.row_count()), &expr, mask.clone())?
                .await?;
            let expected = Mask::from_iter(expected_zones.into_iter().flat_map(|keep| [keep; 3]));
            assert_eq!(result, &mask & &expected);
            Ok(())
        })
    }
}
