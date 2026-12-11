// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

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
use vortex_array::scalar_fn::builtin::get_item::GetItem;
use vortex_array::scalar_fn::builtin::is_not_null::IsNotNull;
use vortex_array::scalar_fn::builtin::mask::Mask as MaskFn;
use vortex_array::scalar_fn::builtin::operators::BooleanOperator;
use vortex_error::VortexExpect;
use vortex_error::VortexResult;
use vortex_error::vortex_err;
use vortex_expr::analysis::AnnotationFn;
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
use vortex_session::VortexSession;
use vortex_utils::aliases::hash_map::HashMap;

use crate::ArrayFuture;
use crate::BoundaryMode;
use crate::LayoutReader;
use crate::LayoutReaderRef;
use crate::LazyReaderChildren;
use crate::RowSplits;
use crate::SplitRange;
use crate::analysis::make_bound_free_field_annotator;
use crate::expr_cache::WeakExprCache;
use crate::layouts::partitioned::PartitionedEval;
use crate::layouts::struct_::StructLayout;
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

pub struct StructReader {
    layout: StructLayout,
    name: Arc<str>,
    lazy_children: LazyReaderChildren,
    session: VortexSession,

    /// For a non-nullable struct, pack(f: $.f, ...) for every f in struct
    /// fields. For a nullable struct, mask(pack(f: $.f, ...), is_not_null($))
    /// for every f in fields.
    expanded_root_expr: BoundExpression,

    field_lookup: Option<HashMap<FieldName, usize>>,
    partitioned_expr_cache: WeakExprCache<Arc<OnceLock<Partitioned>>>,
}

impl StructReader {
    pub(super) fn try_new(
        layout: StructLayout,
        name: Arc<str>,
        segment_source: Arc<dyn SegmentSource>,
        session: VortexSession,
        ctx: crate::LayoutReaderContext,
    ) -> VortexResult<Self> {
        let struct_dt = layout.struct_fields();

        // NOTE: This number is arbitrary and likely depends on the longest common prefix of field names
        let field_lookup = (struct_dt.nfields() > 80).then(|| {
            struct_dt
                .names()
                .iter()
                .enumerate()
                .map(|(i, n)| (n.clone(), i))
                .collect()
        });

        let nullable = layout.dtype().is_nullable();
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
            Arc::clone(&segment_source),
            session.clone(),
            ctx,
        );

        // Create an expanded root expression that contains all fields of the struct.
        let expanded_root_expr = expanded_struct_root(layout.dtype(), struct_dt)?;

        // This is where we need to do some complex things with the scan in order to split it into
        // different scans for different fields.
        Ok(Self {
            layout,
            name,
            session,
            expanded_root_expr,
            lazy_children,
            field_lookup,
            partitioned_expr_cache: WeakExprCache::with_shard_amount(8),
        })
    }

    /// Return the [`StructFields`] of this layout.
    fn struct_fields(&self) -> &StructFields {
        self.layout.struct_fields()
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
            .layout
            .slot_to_child(idx + 1)
            .vortex_expect("struct field slot is always present");
        self.lazy_children.get(child_index)
    }

    /// Return the reader for the struct validity, if present
    fn validity(&self) -> VortexResult<Option<&LayoutReaderRef>> {
        self.layout
            .slot_to_child(0)
            .map(|child_index| self.lazy_children.get(child_index))
            .transpose()
    }

    /// Utility for partitioning an expression over the fields of a struct.
    fn partition_expr(&self, expr: &BoundExpression) -> VortexResult<CachedPartitioned> {
        // Look up the cell under a shared shard lock; only a miss takes a write lock to insert an
        // empty cell (and periodically sweeps dead keys).
        let cell = self
            .partitioned_expr_cache
            .get_or_insert_with(expr, || Arc::new(OnceLock::new()));
        // All map guards are dropped here, so partitioning runs outside any shard lock.
        // Concurrent misses may compute redundantly; `get_or_init` keeps a single winner.

        if cell.get().is_none() {
            // Cache the bound trees themselves: rebinding would create fresh child identity and
            // defeat downstream identity-keyed caches on every split.
            let result = self.compute_partitioned_expr(expr)?;
            cell.get_or_init(|| result);
        }
        Ok(CachedPartitioned(cell))
    }

    fn compute_partitioned_expr(&self, expr: &BoundExpression) -> VortexResult<Partitioned> {
        let expanded =
            expand_struct_root(expr.clone(), &self.expanded_root_expr, self.struct_fields())?;

        // Expansion can turn `$.a.b` into `mask($.a, is_not_null($)).b`. Optimizing moves the
        // field read below the mask so the partition reads only `a.b`. The scan has already
        // declared its dtype, so keep the expanded expression if optimization changes its dtype.
        let expr = if self.dtype().is_nullable()
            && let Some(optimized) = expanded.try_optimize_recursive()?
            && optimized.dtype() == expanded.dtype()
        {
            optimized
        } else {
            expanded
        };

        // Partition the expression into expressions that can be evaluated
        // over individual coordinates.
        let fields = self
            .dtype()
            .as_struct_fields_opt()
            .vortex_expect("struct dtype");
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

    Ok(expr
        .transform_down(|node| {
            if node.is_root() {
                return Ok(Transformed {
                    value: expanded_root.clone(),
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
                return Ok(Transformed {
                    value: with_validity(pack(
                        names.into_iter().zip(children),
                        Nullability::NonNullable,
                    )),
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
struct CachedPartitioned(Arc<OnceLock<Partitioned>>);

impl Deref for CachedPartitioned {
    type Target = Partitioned;

    fn deref(&self) -> &Partitioned {
        self.0
            .get()
            .vortex_expect("partition_expr initializes the cell")
    }
}

impl LayoutReader for StructReader {
    fn name(&self) -> &Arc<str> {
        &self.name
    }

    fn dtype(&self) -> &DType {
        self.layout.dtype()
    }

    fn row_count(&self) -> u64 {
        self.layout.row_count()
    }

    fn register_splits(
        &self,
        field_mask: &[FieldMask],
        split_range: &SplitRange,
        splits: &mut RowSplits,
    ) -> VortexResult<()> {
        if splits.mode() == BoundaryMode::PositionsOnly {
            if let Some(validity_ref) = self.validity()? {
                validity_ref.register_splits(field_mask, split_range, splits)?;
            }
            self.layout.matching_fields(field_mask, |mask, idx| {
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
        self.layout.matching_fields(field_mask, |mask, idx| {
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
        match &*self.partition_expr(expr)? {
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
        match &*self.partition_expr(expr)? {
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
        match &*self.partition_expr(expr)? {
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
mod tests;
