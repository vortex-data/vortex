// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! Narrows the struct columns of a raw scan to the children that DataFusion reads.
//!
//! When a projection stays in DataFusion, the scan reads each column that the projection references
//! as a raw input. A struct column that the projection reads only through [`get_field`] needs only
//! the children on those field paths. [`column_uses`] finds those paths, and [`prune_read`] narrows
//! the scan column to them. The column keeps its name and the DataFusion expressions do not change:
//! `get_field` finds a child by name and applies the nulls of every parent on the path, so it reads
//! the same values from the narrowed struct.
//!
//! A path ends at the result of one `get_field` call, and the scan reads that result whole.
//! DataFusion fixes the Arrow type of each call's result at planning time, so a call that returns a
//! struct must return all of it. In nested calls such as `get_field(get_field(s, "a"), "b")`, the
//! inner call returns `s.a`, so the scan reads all of `s.a`. DataFusion's simplifier flattens
//! nested calls into one call, `get_field(s, "a", "b")`, which reads only `s.a.b`.
//!
//! Any other use of a column, such as an argument to a function or a cast, reads it whole. A path
//! also stops narrowing where it cannot name one child for certain: at a key that is not a non-null
//! string literal, a missing child, a struct with duplicate child names, an Arrow extension type,
//! or a type that is not a struct.
//!
//! [`get_field`]: GetFieldFunc

use std::collections::BTreeMap;
use std::sync::Arc;

use arrow_schema::DataType;
use arrow_schema::Field;
use arrow_schema::FieldRef;
use arrow_schema::Fields;
use arrow_schema::Schema;
use arrow_schema::SchemaRef;
use arrow_schema::extension::EXTENSION_TYPE_NAME_KEY;
use datafusion_common::Result as DFResult;
use datafusion_common::tree_node::TreeNode;
use datafusion_common::tree_node::TreeNodeRecursion;
use datafusion_functions::core::getfield::GetFieldFunc;
use datafusion_physical_expr::PhysicalExpr;
use datafusion_physical_expr::ScalarFunctionExpr;
use datafusion_physical_plan::expressions as df_expr;
use vortex::dtype::DType;
use vortex::dtype::FieldNames;
use vortex::dtype::Nullability;
use vortex::dtype::StructFields;
use vortex::expr::Expression;
use vortex::expr::get_item;
use vortex::expr::pack;
use vortex::expr::select;
use vortex_utils::aliases::hash_set::HashSet;

use super::column_field;

/// How a set of expressions uses a field.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(super) enum FieldUse {
    /// The expressions read the whole field.
    Whole,
    /// The expressions read only these children of a struct field, keyed by child index.
    ///
    /// Only a field that [`struct_children`] accepts has child uses. The map is never empty. It can
    /// hold a whole use for every child, because a schema narrowed by [`ReadColumns`] lists fewer
    /// children than the file stores, so the scan must still select them.
    Children(BTreeMap<usize, FieldUse>),
}

impl FieldUse {
    /// The use of `field` by a `get_field` call that reads `path` from it.
    fn of_path(field: &Field, path: &[&str]) -> Self {
        let Some((name, rest)) = path.split_first() else {
            return Self::Whole;
        };
        let Some(children) = struct_children(field) else {
            return Self::Whole;
        };
        let Some((child_idx, child)) = children.find(name) else {
            return Self::Whole;
        };

        Self::Children(BTreeMap::from([(child_idx, Self::of_path(child, rest))]))
    }

    /// The use of `field` by the expressions that use it as `self` and as `other`.
    ///
    /// A field that either side reads whole is read whole.
    fn merge(self, other: Self, field: &Field) -> Self {
        let (Self::Children(mut child_uses), Self::Children(other_child_uses), Some(children)) =
            (self, other, read_children(field))
        else {
            return Self::Whole;
        };

        for (child_idx, other_use) in other_child_uses {
            let child_use = match child_uses.remove(&child_idx) {
                Some(child_use) => child_use.merge(other_use, &children[child_idx]),
                None => other_use,
            };
            child_uses.insert(child_idx, child_use);
        }

        Self::Children(child_uses)
    }
}

/// Collect how `exprs` use each column of `schema` that they reference, keyed by column index.
///
/// A `get_field` read of a column uses only the children on its path. Every other reference reads
/// the column whole. Every key is a column index of `schema`, and a reference to a column outside
/// `schema` is an error.
pub(super) fn column_uses<'a>(
    exprs: impl IntoIterator<Item = &'a Arc<dyn PhysicalExpr>>,
    schema: &Schema,
) -> DFResult<BTreeMap<usize, FieldUse>> {
    let mut uses = BTreeMap::<usize, FieldUse>::new();
    let mut record = |column: &df_expr::Column, path: &[&str]| -> DFResult<()> {
        let (column_idx, field) = resolve_column(column, schema)?;
        let path_use = FieldUse::of_path(field, path);
        let column_use = match uses.remove(&column_idx) {
            Some(column_use) => column_use.merge(path_use, field),
            None => path_use,
        };
        uses.insert(column_idx, column_use);

        Ok(())
    };

    for expr in exprs {
        expr.apply(|node| {
            // The path already records its column. Skip the arguments of the call, because a visit
            // to the column below it would record a bare use, which reads the column whole.
            if let Some((column, path)) = field_path(node) {
                record(column, &path)?;
                return Ok(TreeNodeRecursion::Jump);
            }

            if let Some(column) = node.downcast_ref::<df_expr::Column>() {
                record(column, &[])?;
            }

            Ok(TreeNodeRecursion::Continue)
        })?;
    }

    Ok(uses)
}

/// The index and field of `column` in `schema`. A column whose index names another field, as in an
/// expression planned against an older schema, resolves by name, as DataFusion's expression
/// adapter does.
fn resolve_column<'a>(
    column: &df_expr::Column,
    schema: &'a Schema,
) -> DFResult<(usize, &'a Field)> {
    let slot = schema.fields().get(column.index());
    if slot.is_some_and(|field| field.name() == column.name()) {
        return Ok((column.index(), column_field(column, schema)?));
    }
    if let Ok(column_idx) = schema.index_of(column.name()) {
        return Ok((column_idx, schema.field(column_idx)));
    }

    Ok((column.index(), column_field(column, schema)?))
}

/// Narrow `read`, the Vortex read of `field`, to the children that `field_use` keeps.
///
/// Returns the narrowed read and its Arrow field. The field keeps its name, nullability, and
/// metadata, and its kept children keep their Arrow fields, since they choose the Arrow types of
/// the scan output.
///
/// A struct whose kept children are all read whole becomes a [`select`], which keeps the struct's
/// validity. Otherwise the struct becomes a non-nullable [`pack`] of its narrowed children. Each
/// child is read through the struct, so it carries the struct's nulls, and `get_field` reads the
/// same values from either form. A pack that kept the struct's validity would have to know whether
/// the stored struct is nullable, which `field` does not tell: a source can declare a nullable
/// field over non-nullable storage.
pub(super) fn prune_read(
    read: Expression,
    field: &FieldRef,
    field_use: &FieldUse,
) -> (Expression, FieldRef) {
    let (FieldUse::Children(child_uses), Some(children)) = (field_use, read_children(field)) else {
        return (read, Arc::clone(field));
    };

    let (child_reads, child_fields): (Vec<_>, Vec<_>) = child_uses
        .iter()
        .map(|(&child_idx, child_use)| {
            let child = &children[child_idx];
            let child_read = get_item(child.name().as_str(), read.clone());
            let (child_read, child_field) = prune_read(child_read, child, child_use);
            ((child.name().clone(), child_read), child_field)
        })
        .unzip();

    let reads_whole_children = child_uses
        .values()
        .all(|child_use| *child_use == FieldUse::Whole);
    let pruned_read = if reads_whole_children {
        let names = child_reads
            .into_iter()
            .map(|(name, _)| name)
            .collect::<FieldNames>();
        select(names, read)
    } else {
        pack(child_reads, Nullability::NonNullable)
    };

    let pruned_field = field
        .as_ref()
        .clone()
        .with_data_type(DataType::Struct(child_fields.into()));

    (pruned_read, Arc::new(pruned_field))
}

/// The columns of a file schema that a scan reads, narrowed to the children it reads.
///
/// The scan checks only these parts of each file against the table, so a column or child that the
/// query never reads can differ from the table without failing the scan. It also keeps most of the
/// check's cost from growing with the width of the table, though resolving each `get_field` path
/// still scans the names of its struct's children.
#[derive(Debug, PartialEq, Eq)]
pub(crate) struct ReadColumns {
    schema: SchemaRef,
    columns: Vec<(FieldRef, FieldUse)>,
}

impl ReadColumns {
    /// The parts of `file_schema` that `exprs` read. `exprs` reference columns of `table_schema`,
    /// which is `file_schema` followed by the partition columns.
    pub(crate) fn try_new<'a>(
        exprs: impl IntoIterator<Item = &'a Arc<dyn PhysicalExpr>>,
        table_schema: &Schema,
        file_schema: &Schema,
    ) -> DFResult<Self> {
        let columns = column_uses(exprs, table_schema)?
            .into_iter()
            .filter_map(|(column_idx, column_use)| {
                let field = file_schema.fields().get(column_idx)?;
                Some((Arc::clone(field), column_use))
            })
            .collect::<Vec<_>>();
        let fields = columns
            .iter()
            .map(|(field, column_use)| prune_field(field, column_use))
            .collect::<Vec<_>>();
        let schema = Arc::new(Schema::new_with_metadata(
            fields,
            file_schema.metadata().clone(),
        ));

        Ok(Self { schema, columns })
    }

    /// The file schema narrowed to the read columns and children.
    pub(crate) fn schema(&self) -> &SchemaRef {
        &self.schema
    }

    /// Narrow `dtype`, the struct dtype a file stores, to the read columns and children it has.
    pub(crate) fn prune_dtype(&self, dtype: &DType) -> DType {
        let DType::Struct(stored, nullability) = dtype else {
            return dtype.clone();
        };
        let mut read = self
            .columns
            .iter()
            .map(|(field, column_use)| (field.as_ref(), column_use));

        DType::Struct(prune_stored(stored, &mut read), *nullability)
    }
}

/// `field` narrowed to the children that `field_use` reads.
fn prune_field(field: &FieldRef, field_use: &FieldUse) -> FieldRef {
    let (FieldUse::Children(child_uses), Some(children)) = (field_use, read_children(field)) else {
        return Arc::clone(field);
    };
    let children = child_uses
        .iter()
        .map(|(&child_idx, child_use)| prune_field(&children[child_idx], child_use))
        .collect::<Fields>();

    Arc::new(
        field
            .as_ref()
            .clone()
            .with_data_type(DataType::Struct(children)),
    )
}

/// The children of `stored` that `read` names, each narrowed to the children its use reads.
fn prune_stored<'a>(
    stored: &StructFields,
    read: &mut dyn Iterator<Item = (&'a Field, &'a FieldUse)>,
) -> StructFields {
    StructFields::from_iter(read.filter_map(|(field, field_use)| {
        let stored_idx = stored.find(field.name())?;
        let stored_dtype = stored.field_by_index(stored_idx)?;
        let dtype = match (field_use, read_children(field), &stored_dtype) {
            (
                FieldUse::Children(child_uses),
                Some(children),
                DType::Struct(stored_children, nullability),
            ) => {
                let mut read = child_uses
                    .iter()
                    .map(|(&child_idx, child_use)| (children[child_idx].as_ref(), child_use));
                DType::Struct(prune_stored(stored_children, &mut read), *nullability)
            }
            _ => stored_dtype,
        };
        Some((field.name().as_str(), dtype))
    }))
}

/// The column and child names that `expr` reads, if `expr` is a `get_field` call on a column with
/// non-null string literal keys.
fn field_path(expr: &Arc<dyn PhysicalExpr>) -> Option<(&df_expr::Column, Vec<&str>)> {
    let get_field = ScalarFunctionExpr::try_downcast_func::<GetFieldFunc>(expr.as_ref())?;
    let [source, keys @ ..] = get_field.args() else {
        return None;
    };
    let column = source.downcast_ref::<df_expr::Column>()?;
    let keys = keys
        .iter()
        .map(|key| {
            key.downcast_ref::<df_expr::Literal>()?
                .value()
                .try_as_str()
                .flatten()
        })
        .collect::<Option<Vec<_>>>()?;

    Some((column, keys))
}

/// The children of `field`, if the scan can read them one at a time.
///
/// An Arrow extension type keeps the Vortex extension opaque, so reading its storage children
/// needs [`ext_storage`], and its plugin may export the storage differently. Duplicate child names
/// make a name-based read ambiguous.
///
/// [`ext_storage`]: vortex::expr::ext_storage
fn struct_children(field: &Field) -> Option<&Fields> {
    if field.metadata().contains_key(EXTENSION_TYPE_NAME_KEY) {
        return None;
    }

    let DataType::Struct(children) = field.data_type() else {
        return None;
    };

    let mut names = HashSet::with_capacity(children.len());
    children
        .iter()
        .all(|child| names.insert(child.name().as_str()))
        .then_some(children)
}

/// The children of `field`, which has child uses, so [`struct_children`] already accepted it when
/// [`FieldUse::of_path`] found the path. Checking again would hash every child name once more.
fn read_children(field: &Field) -> Option<&Fields> {
    match field.data_type() {
        DataType::Struct(children) => Some(children),
        _ => None,
    }
}

#[cfg(test)]
mod tests;
