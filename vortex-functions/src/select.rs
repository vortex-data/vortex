// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

use std::fmt::Display;
use std::fmt::Formatter;

use itertools::Itertools;
use prost::Message;
use vortex_array::ArrayRef;
use vortex_array::ArrayView;
use vortex_array::ExecutionCtx;
use vortex_array::IntoArray;
use vortex_array::arrays::Constant;
use vortex_array::arrays::ConstantArray;
use vortex_array::arrays::Filter;
use vortex_array::arrays::Masked;
use vortex_array::arrays::MaskedArray;
use vortex_array::arrays::ScalarFnArray;
use vortex_array::arrays::Struct;
use vortex_array::arrays::StructArray;
use vortex_array::arrays::filter::FilterArraySlotsExt;
use vortex_array::arrays::masked::MaskedArrayExt;
use vortex_array::arrays::masked::MaskedArraySlotsExt;
use vortex_array::arrays::scalar_fn::ExactScalarFn;
use vortex_array::arrays::scalar_fn::ScalarFnArrayView;
use vortex_array::arrays::struct_::StructArrayExt;
use vortex_array::dtype::DType;
use vortex_array::dtype::FieldName;
use vortex_array::dtype::FieldNames;
use vortex_array::kernel::SupportsFn;
use vortex_array::optimizer::kernels::ArrayKernelsExt;
use vortex_array::optimizer::rules::ArrayParentReduceRule;
use vortex_array::proto::expr::FieldNames as ProtoFieldNames;
use vortex_array::proto::expr::SelectOpts;
use vortex_array::proto::expr::select_opts::Opts;
use vortex_array::scalar_fn::Arity;
use vortex_array::scalar_fn::ChildName;
use vortex_array::scalar_fn::EmptyOptions;
use vortex_array::scalar_fn::ExecutionArgs;
use vortex_array::scalar_fn::ReduceNode;
use vortex_array::scalar_fn::ScalarFnId;
use vortex_array::scalar_fn::ScalarFnVTable;
use vortex_array::scalar_fn::ScalarFnVTableExt;
use vortex_array::scalar_fn::builtin::mask::Mask;
use vortex_array::scalar_fn::builtin::pack::Pack;
use vortex_array::scalar_fn::builtin::pack::PackOptions;
use vortex_array::scalar_fn::display::ExprDisplay;
use vortex_array::scalar_fn::is_not_null_node;
use vortex_array::session::SessionRegisterExt;
use vortex_error::VortexError;
use vortex_error::VortexExpect;
use vortex_error::VortexResult;
use vortex_error::vortex_bail;
use vortex_error::vortex_err;
use vortex_session::VortexSession;
use vortex_session::registry::CachedId;
use vortex_utils::aliases::hash_set::HashSet;

use crate::field::DisplayFieldNames;

/// Registers [`Select`] and its rules with the session.
pub(crate) fn initialize(session: &VortexSession) {
    session.register_scalar_fn(Select);
    let kernels = session.kernels();
    kernels.register_reduce_parent_rule(Select, Struct, const { &StructSelectRule });
    kernels.register_reduce_parent_rule(Select, Masked, const { &MaskedSelectRule });
    kernels.register_reduce_parent_rule(Select, Filter, const { &FilterSelectRule });
}

/// Projects a struct array onto the selected fields, so the other fields are never read.
#[derive(Debug)]
struct StructSelectRule;

impl ArrayParentReduceRule<Struct> for StructSelectRule {
    type Parent = ExactScalarFn<Select>;

    fn reduce_parent(
        &self,
        child: ArrayView<'_, Struct>,
        parent: ScalarFnArrayView<'_, Select>,
        _child_idx: usize,
    ) -> VortexResult<Option<ArrayRef>> {
        let included = parent.options.normalize_to_included_fields(child.names())?;
        Ok(Some(
            child.into_owned().project(included.as_ref())?.into_array(),
        ))
    }
}

/// Pushes field selection beneath a [`Masked`] wrapper, matching [`Select::simplify`]'s pushdown
/// beneath [`Mask`] so dropped fields are never read when probing masked structs.
#[derive(Debug)]
struct MaskedSelectRule;

impl ArrayParentReduceRule<Masked> for MaskedSelectRule {
    type Parent = ExactScalarFn<Select>;

    fn reduce_parent(
        &self,
        child: ArrayView<'_, Masked>,
        parent: ScalarFnArrayView<'_, Select>,
        _child_idx: usize,
    ) -> VortexResult<Option<ArrayRef>> {
        let selected =
            ScalarFnArray::try_new(Select.bind(parent.options.clone()), [child.child().clone()])?
                .into_array();
        // SAFETY: `child.child()` contains no nulls and `Select` preserves row validity,
        // `child.masked_validity()` is nullable, and `selected.len() == child.len()`.
        Ok(Some(
            unsafe { MaskedArray::new_unchecked(selected, child.masked_validity()) }.into_array(),
        ))
    }
}

/// Pushes field selection beneath a [`Filter`] wrapper, matching `FilterGetItemRule` so dropped
/// fields are never read when probing filtered structs.
#[derive(Debug)]
struct FilterSelectRule;

impl ArrayParentReduceRule<Filter> for FilterSelectRule {
    type Parent = ExactScalarFn<Select>;

    fn reduce_parent(
        &self,
        child: ArrayView<'_, Filter>,
        parent: ScalarFnArrayView<'_, Select>,
        _child_idx: usize,
    ) -> VortexResult<Option<ArrayRef>> {
        let selected =
            ScalarFnArray::try_new(Select.bind(parent.options.clone()), [child.child().clone()])?
                .into_array();
        Ok(Some(selected.filter(child.filter_mask().clone())?))
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub enum FieldSelection {
    Include(FieldNames),
    Exclude(FieldNames),
}

#[derive(Clone)]
pub struct Select;

impl ScalarFnVTable for Select {
    type Options = FieldSelection;

    fn id(&self) -> ScalarFnId {
        static ID: CachedId = CachedId::new("vortex.select");
        *ID
    }

    fn serialize(&self, instance: &FieldSelection) -> VortexResult<Option<Vec<u8>>> {
        let opts = match instance {
            FieldSelection::Include(fields) => Opts::Include(ProtoFieldNames {
                names: fields.iter().map(|f| f.as_ref().to_owned()).collect(),
            }),
            FieldSelection::Exclude(fields) => Opts::Exclude(ProtoFieldNames {
                names: fields.iter().map(|f| f.as_ref().to_owned()).collect(),
            }),
        };

        let select_opts = SelectOpts { opts: Some(opts) };
        Ok(Some(select_opts.encode_to_vec()))
    }

    fn deserialize(
        &self,
        _metadata: &[u8],
        _session: &VortexSession,
    ) -> VortexResult<FieldSelection> {
        let prost_metadata = SelectOpts::decode(_metadata)?;

        let select_opts = prost_metadata
            .opts
            .ok_or_else(|| vortex_err!("SelectOpts missing opts field"))?;

        let field_selection = match select_opts {
            Opts::Include(field_names) => FieldSelection::Include(FieldNames::from_iter(
                field_names.names.iter().map(|s| s.as_str()),
            )),
            Opts::Exclude(field_names) => FieldSelection::Exclude(FieldNames::from_iter(
                field_names.names.iter().map(|s| s.as_str()),
            )),
        };

        Ok(field_selection)
    }

    fn arity(&self, _options: &FieldSelection) -> Arity {
        Arity::Exact(1)
    }

    fn child_name(&self, _instance: &FieldSelection, child_idx: usize) -> ChildName {
        match child_idx {
            0 => ChildName::from("child"),
            _ => unreachable!(),
        }
    }

    fn fmt_sql(
        &self,
        selection: &FieldSelection,
        expr: &dyn ExprDisplay,
        f: &mut Formatter<'_>,
    ) -> std::fmt::Result {
        Display::fmt(expr.display_child(0), f)?;
        match selection {
            FieldSelection::Include(fields) => {
                write!(f, "{{{}}}", DisplayFieldNames(fields))
            }
            FieldSelection::Exclude(fields) => {
                write!(f, "{{~ {}}}", DisplayFieldNames(fields))
            }
        }
    }

    fn return_dtype(
        &self,
        selection: &FieldSelection,
        arg_dtypes: &[DType],
    ) -> VortexResult<DType> {
        let child_dtype = &arg_dtypes[0];
        let child_struct_dtype = child_dtype
            .as_struct_fields_opt()
            .ok_or_else(|| vortex_err!("Select child not a struct dtype"))?;

        let projected = match selection {
            FieldSelection::Include(fields) => child_struct_dtype.project(fields.as_ref())?,
            FieldSelection::Exclude(fields) => child_struct_dtype
                .names()
                .iter()
                .cloned()
                .zip_eq(child_struct_dtype.fields())
                .filter(|(name, _)| !fields.as_ref().contains(name))
                .collect(),
        };

        Ok(DType::Struct(projected, child_dtype.nullability()))
    }

    fn supports(
        &self,
        _supports: SupportsFn<'_>,
        selection: &FieldSelection,
        args: &[DType],
    ) -> bool {
        match args {
            [DType::Struct(fields, _)] => selection
                .normalize_to_included_fields(fields.names())
                .is_ok(),
            _ => false,
        }
    }

    fn execute(
        &self,
        selection: &FieldSelection,
        args: &dyn ExecutionArgs,
        ctx: &mut ExecutionCtx,
    ) -> VortexResult<ArrayRef> {
        let child = args.get(0)?;
        if let Some(constant) = child.as_opt::<Constant>() {
            let child_struct_dtype = child
                .dtype()
                .as_struct_fields_opt()
                .ok_or_else(|| vortex_err!("Select child not a struct dtype"))?;
            let included = selection.normalize_to_included_fields(child_struct_dtype.names())?;
            let scalar = constant.scalar().as_struct().project(included.as_ref())?;

            return Ok(ConstantArray::new(scalar, child.len()).into_array());
        }

        let child = child.execute::<StructArray>(ctx)?;

        let result = match selection {
            FieldSelection::Include(f) => child.project(f.as_ref()),
            FieldSelection::Exclude(names) => {
                let included_names = child
                    .names()
                    .iter()
                    .filter(|&f| !names.as_ref().contains(f))
                    .cloned()
                    .collect::<Vec<_>>();
                child.project(included_names.as_slice())
            }
        }?;

        result.into_array().execute(ctx)
    }

    fn reduce<T: ReduceNode>(
        &self,
        selection: &FieldSelection,
        node: &T,
    ) -> VortexResult<Option<T>> {
        let child = node.child(0);
        let dtype = child.node_dtype()?;
        let names = dtype.as_struct_fields().names();
        if !selection.normalize_to_included_fields(names)?.is_empty() {
            return Ok(None);
        }

        let nullability = dtype.nullability();
        let names = FieldNames::empty();
        let options = PackOptions { names, nullability };
        let empty = node.new_node(Pack.bind(options), &[])?;
        if !nullability.is_nullable() {
            return Ok(Some(empty));
        }

        let validity = is_not_null_node(&child)?;
        let mask = Mask.bind(EmptyOptions);
        Ok(Some(node.new_node(mask, &[empty, validity])?))
    }

    fn simplify<T: ReduceNode>(
        &self,
        selection: &FieldSelection,
        node: &T,
    ) -> VortexResult<Option<T>> {
        let child_struct = node.child(0);
        let struct_dtype = child_struct.node_dtype()?;
        let struct_nullability = struct_dtype.nullability();

        let struct_fields = struct_dtype.as_struct_fields_opt().ok_or_else(|| {
            vortex_err!(
                "Select child must return a struct dtype, however it was a {}",
                struct_dtype
            )
        })?;

        let included_fields = selection.normalize_to_included_fields(struct_fields.names())?;
        if included_fields.is_empty() {
            // reduce handles this case
            return Ok(None);
        }

        // Selecting below the mask keeps the same fields and row validity. The reader can then
        // fetch just those fields from the mask's input.
        if child_struct
            .scalar_fn()
            .is_some_and(|scalar_fn| scalar_fn.is::<Mask>())
        {
            let selected =
                node.new_node(Select.bind(selection.clone()), &[child_struct.child(0)])?;
            return Ok(Some(node.new_node(
                Mask.bind(EmptyOptions),
                &[selected, child_struct.child(1)],
            )?));
        }

        let Some(child_pack) = child_struct.scalar_fn().and_then(|f| f.as_opt::<Pack>()) else {
            return Ok(None);
        };

        // A selection keeps field dtypes as declared. Reading a non-nullable field from a nullable
        // struct makes the field nullable, so only rewrite when the field reads keep their dtypes.
        if struct_nullability.is_nullable()
            && included_fields.iter().any(|name| {
                !struct_fields
                    .field(name)
                    .vortex_expect("normalized selection fields must exist in the input struct")
                    .is_nullable()
            })
        {
            return Ok(None);
        }

        let fields: Vec<T> = included_fields
            .iter()
            .map(|name| {
                let idx = child_pack.names.find(name).ok_or_else(|| {
                    vortex_err!(
                        "Cannot find field {} in pack fields {:?}",
                        name,
                        child_pack.names
                    )
                })?;

                Ok(child_struct.child(idx))
            })
            .try_collect::<_, _, VortexError>()?;

        Ok(Some(node.new_node(
            Pack.bind(PackOptions {
                names: included_fields,
                nullability: struct_nullability,
            }),
            &fields,
        )?))
    }

    fn is_strict(&self, _options: &FieldSelection) -> bool {
        true
    }

    fn is_infallible(&self, _instance: &FieldSelection) -> bool {
        // If this type-checks, it is infallible.
        true
    }

    fn forwarded_field(&self, selection: &FieldSelection, field: &FieldName) -> Option<usize> {
        // The selection keeps the child's validity, so every field it keeps is the child's field.
        let kept = match selection {
            FieldSelection::Include(fields) => fields.as_ref().contains(field),
            FieldSelection::Exclude(fields) => !fields.as_ref().contains(field),
        };
        kept.then_some(0)
    }
}

impl FieldSelection {
    pub fn include(columns: FieldNames) -> Self {
        assert_eq!(columns.iter().unique().collect_vec().len(), columns.len());
        Self::Include(columns)
    }

    pub fn exclude(columns: FieldNames) -> Self {
        assert_eq!(columns.iter().unique().collect_vec().len(), columns.len());
        Self::Exclude(columns)
    }

    pub fn is_include(&self) -> bool {
        matches!(self, Self::Include(_))
    }

    pub fn is_exclude(&self) -> bool {
        matches!(self, Self::Exclude(_))
    }

    pub fn field_names(&self) -> &FieldNames {
        let (FieldSelection::Include(fields) | FieldSelection::Exclude(fields)) = self;

        fields
    }

    pub fn normalize_to_included_fields(
        &self,
        available_fields: &FieldNames,
    ) -> VortexResult<FieldNames> {
        // Hash the available fields so that wide selections stay linear.
        let available: HashSet<&FieldName> = available_fields.iter().collect();

        // Check that all of the field names exist in the available fields.
        if self.field_names().iter().any(|f| !available.contains(f)) {
            vortex_bail!(
                "Select fields {:?} must be a subset of child fields {:?}",
                self,
                available_fields
            );
        }

        match self {
            FieldSelection::Include(fields) => Ok(fields.clone()),
            FieldSelection::Exclude(exc_fields) => {
                let excluded: HashSet<&FieldName> = exc_fields.iter().collect();
                Ok(available_fields
                    .iter()
                    .filter(|f| !excluded.contains(f))
                    .cloned()
                    .collect())
            }
        }
    }
}

impl Display for FieldSelection {
    fn fmt(&self, f: &mut Formatter<'_>) -> std::fmt::Result {
        match self {
            FieldSelection::Include(fields) => write!(f, "{{{}}}", DisplayFieldNames(fields)),
            FieldSelection::Exclude(fields) => write!(f, "~{{{}}}", DisplayFieldNames(fields)),
        }
    }
}
