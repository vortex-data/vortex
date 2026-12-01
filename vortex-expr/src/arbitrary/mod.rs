// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! Type-directed synthesis of arbitrary, well-typed [`Expression`] trees.
//!
//! Generation runs backwards from a target [`DType`]: the [`Synthesizer`] picks a scalar function
//! that can return the target, and that function's [`SynthesizeExpr`] hook returns a [`Call`]:
//! the function's options and the dtypes of its arguments. The synthesizer synthesizes the
//! arguments recursively and builds the expression. Leaves are literals and field paths of the scope. Every synthesized
//! expression has [`Expression::return_dtype`] equal to its target, so consumers can check type
//! inference, the optimizer and execution against that target.
//!
//! # Adding a scalar function
//!
//! Implement [`SynthesizeExpr`] on the function's vtable, then register it where the crate
//! registers its other hooks: [`builtins`] for `vortex-array` functions, or the `arbitrary`
//! module of the crate that defines the function. A coverage test in the fuzz crate fails for
//! any scalar function in the default session that has no hook and no recorded reason.
//!
//! For example, the hook of `lower(utf8) -> utf8` in `vortex-functions`:
//!
//! ```text
//! impl SynthesizeExpr for Lower {
//!     fn applies(&self, target: &DType) -> bool {
//!         target.is_utf8()
//!     }
//!
//!     fn call(&self, _: &Synthesizer, _: &mut Unstructured<'_>, target: &DType)
//!         -> arbitrary::Result<Option<Call<EmptyOptions>>> {
//!         Ok(Some(Call::new(EmptyOptions, [Arg::Expr(target.clone())])))
//!     }
//! }
//! ```

use arbitrary::Result as AResult;
use arbitrary::Unstructured;
use vortex_array::dtype::DType;
use vortex_array::dtype::FieldName;
use vortex_array::dtype::Nullability;
use vortex_array::dtype::StructFields;
use vortex_array::scalar::Scalar;
use vortex_array::scalar::arbitrary::random_scalar;
use vortex_array::scalar_fn::ScalarFnId;
use vortex_array::scalar_fn::ScalarFnRef;
use vortex_array::scalar_fn::ScalarFnVTable;
use vortex_array::scalar_fn::ScalarFnVTableExt;
use vortex_array::scalar_fn::builtin::fill_null::FillNull;

use crate::Expression;
use crate::cast;
use crate::fill_null;
use crate::get_item;
use crate::lit;
use crate::root;

pub mod builtins;

/// Default depth budget: the number of functions on any root-to-leaf path.
pub const MAX_DEPTH: usize = 4;

/// Maximum number of scope field paths available as leaves.
const MAX_PATHS: usize = 32;

/// An argument of a [`Call`], in the function's child order.
pub enum Arg {
    /// An expression of this dtype, which the [`Synthesizer`] synthesizes.
    Expr(DType),
    /// A constant, for arguments that execution requires to be constant, such as a fill value.
    Literal(Scalar),
}

/// One application of a scalar function: its options and its arguments.
pub struct Call<O> {
    /// The options to bind the function with.
    pub options: O,
    /// The arguments, in the function's child order.
    pub args: Vec<Arg>,
    /// Whether to keep the application only if its return dtype is the target.
    ///
    /// Set it when the function's typing is easier to check than to invert, such as a sum
    /// whose result type widens its input. Otherwise the target is the hook's claim about the
    /// return dtype, which the consumer checks against type inference.
    pub checked: bool,
}

impl<O> Call<O> {
    /// An application whose return dtype is exactly the target.
    pub fn new(options: O, args: impl IntoIterator<Item = Arg>) -> Self {
        Self {
            options,
            args: args.into_iter().collect(),
            checked: false,
        }
    }

    /// Keeps the application only if its return dtype is the target.
    pub fn checked(mut self) -> Self {
        self.checked = true;
        self
    }
}

/// The synthesis hook of a scalar function.
///
/// Implemented on the function's vtable. Given a target dtype, a hook chooses the function's
/// options and the dtypes of its arguments, and the [`Synthesizer`] synthesizes the arguments,
/// binds the options into a [`ScalarFnRef`] and builds the [`Expression`].
pub trait SynthesizeExpr: ScalarFnVTable {
    /// Whether the function may error at runtime on valid input, such as an overflowing add.
    /// Fallible functions are only synthesized by [`Synthesizer::with_fallible`].
    fn fallible(&self) -> bool {
        false
    }

    /// Whether every application takes only literal arguments, so the hook can end a branch
    /// once the depth budget is spent.
    fn leaf(&self) -> bool {
        false
    }

    /// Whether the function can return `target`.
    fn applies(&self, target: &DType) -> bool;

    /// Chooses an application of this function that returns exactly `target`, or `None` to fall
    /// back to a leaf.
    fn call(
        &self,
        g: &Synthesizer,
        u: &mut Unstructured<'_>,
        target: &DType,
    ) -> AResult<Option<Call<Self::Options>>>;
}

/// A [`Call`] with its options bound into a [`ScalarFnRef`].
struct BoundCall {
    scalar_fn: ScalarFnRef,
    args: Vec<Arg>,
    checked: bool,
}

/// Object-safe form of [`SynthesizeExpr`], which has the vtable's associated types.
trait DynSynthesizeExpr: Send + Sync {
    fn fn_id(&self) -> ScalarFnId;
    fn fallible(&self) -> bool;
    fn leaf(&self) -> bool;
    fn applies(&self, target: &DType) -> bool;
    fn call(
        &self,
        g: &Synthesizer,
        u: &mut Unstructured<'_>,
        target: &DType,
    ) -> AResult<Option<BoundCall>>;
}

impl<F: SynthesizeExpr> DynSynthesizeExpr for F {
    fn fn_id(&self) -> ScalarFnId {
        ScalarFnVTable::id(self)
    }

    fn fallible(&self) -> bool {
        SynthesizeExpr::fallible(self)
    }

    fn leaf(&self) -> bool {
        SynthesizeExpr::leaf(self)
    }

    fn applies(&self, target: &DType) -> bool {
        SynthesizeExpr::applies(self, target)
    }

    fn call(
        &self,
        g: &Synthesizer,
        u: &mut Unstructured<'_>,
        target: &DType,
    ) -> AResult<Option<BoundCall>> {
        Ok(
            SynthesizeExpr::call(self, g, u, target)?.map(|call| BoundCall {
                scalar_fn: self.bind(call.options),
                args: call.args,
                checked: call.checked,
            }),
        )
    }
}

/// Generates well-typed expressions over a scope dtype.
pub struct Synthesizer {
    scope: DType,
    /// Field paths of the scope with their dtypes, the root included.
    paths: Vec<(Expression, DType)>,
    hooks: Vec<Box<dyn DynSynthesizeExpr>>,
    fallible: bool,
}

impl Synthesizer {
    /// Creates a synthesizer over `scope` with the hooks of the `vortex-array` functions.
    pub fn new(scope: &DType) -> Self {
        let mut paths = Vec::new();
        collect_paths(root(), scope, &mut paths);
        builtins::register(Self {
            scope: scope.clone(),
            paths,
            hooks: Vec::new(),
            fallible: false,
        })
    }

    /// Also synthesizes functions that may legitimately error at runtime.
    pub fn with_fallible(mut self) -> Self {
        self.fallible = true;
        self
    }

    /// Registers the synthesis hook of a scalar function.
    pub fn with<F: SynthesizeExpr>(mut self, function: F) -> Self {
        self.hooks.push(Box::new(function));
        self
    }

    /// Ids of the scalar functions this synthesizer can produce.
    pub fn function_ids(&self) -> impl Iterator<Item = ScalarFnId> + '_ {
        self.hooks.iter().map(|hook| hook.fn_id())
    }

    /// Field paths of the scope with their dtypes.
    pub fn paths(&self) -> &[(Expression, DType)] {
        &self.paths
    }

    /// Synthesizes an expression returning exactly `target` with the default depth budget.
    ///
    /// Retries a few times when the expression does not read the scope, since an expression of
    /// only literals folds to a constant and never runs a kernel on the input.
    pub fn synthesize(&self, u: &mut Unstructured<'_>, target: &DType) -> AResult<Expression> {
        let mut expr = self.expr(u, target, MAX_DEPTH)?;
        for _ in 0..3 {
            if reads_scope(&expr) {
                break;
            }
            expr = self.expr(u, target, MAX_DEPTH)?;
        }
        Ok(expr)
    }

    /// Synthesizes an expression returning exactly `target` using at most `depth` functions on
    /// any path.
    fn expr(&self, u: &mut Unstructured<'_>, target: &DType, depth: usize) -> AResult<Expression> {
        if depth > 0
            && !u.ratio(1, 4)?
            && let Some(call) = self.choose_call(u, target, false)?
        {
            return self.apply(u, target, call, depth - 1);
        }
        self.leaf(u, target)
    }

    /// Calls a random hook that applies to `target`, from the leaf hooks if `leaf` and from the
    /// others otherwise, so that leaves such as literals only end branches.
    fn choose_call(
        &self,
        u: &mut Unstructured<'_>,
        target: &DType,
        leaf: bool,
    ) -> AResult<Option<BoundCall>> {
        let hooks: Vec<&dyn DynSynthesizeExpr> = self
            .hooks
            .iter()
            .map(Box::as_ref)
            .filter(|hook| {
                (self.fallible || !hook.fallible()) && hook.leaf() == leaf && hook.applies(target)
            })
            .collect();
        if hooks.is_empty() {
            return Ok(None);
        }
        u.choose(&hooks)?.call(self, u, target)
    }

    /// Synthesizes the arguments of `call` and builds its expression.
    fn apply(
        &self,
        u: &mut Unstructured<'_>,
        target: &DType,
        call: BoundCall,
        depth: usize,
    ) -> AResult<Expression> {
        let children = call
            .args
            .into_iter()
            .map(|arg| match arg {
                Arg::Expr(dtype) => self.expr(u, &dtype, depth),
                Arg::Literal(scalar) => Ok(lit(scalar)),
            })
            .collect::<AResult<Vec<_>>>()?;
        // An arity mismatch is a hook bug; the hook reachability tests catch hooks that never
        // produce an expression.
        let Ok(expr) = Expression::try_new(call.scalar_fn, children) else {
            return self.leaf(u, target);
        };
        if call.checked && expr.return_dtype(&self.scope).ok().as_ref() != Some(target) {
            return self.leaf(u, target);
        }
        Ok(expr)
    }

    /// A scope path of exactly `target`, or else an application of a leaf hook.
    ///
    /// The scope is the only leaf without a hook, since the root of an expression is not a
    /// scalar function.
    pub fn leaf(&self, u: &mut Unstructured<'_>, target: &DType) -> AResult<Expression> {
        let paths: Vec<&Expression> = self
            .paths
            .iter()
            .filter(|(_, dtype)| dtype == target)
            .map(|(expr, _)| expr)
            .collect();
        if !paths.is_empty() && u.ratio(7, 8)? {
            return Ok((*u.choose(&paths)?).clone());
        }
        // Otherwise read a path that differs only in nullability, so that most expressions read
        // the input rather than fold to constants.
        if paths.is_empty()
            && u.ratio(3, 4)?
            && let Some(expr) = self.adjusted_path(u, target)?
        {
            return Ok(expr);
        }
        match self.choose_call(u, target, true)? {
            // A leaf hook that asks for an expression would recurse without bound.
            Some(call) if call.args.iter().all(|arg| matches!(arg, Arg::Literal(_))) => {
                self.apply(u, target, call, 0)
            }
            Some(_) | None => Err(arbitrary::Error::IncorrectFormat),
        }
    }

    /// A scope path of `target`'s dtype with the other top-level nullability, adjusted to `target`: cast
    /// to widen it to nullable, or with nulls filled to narrow it.
    fn adjusted_path(
        &self,
        u: &mut Unstructured<'_>,
        target: &DType,
    ) -> AResult<Option<Expression>> {
        let paths: Vec<&Expression> = self
            .paths
            .iter()
            // Only the top-level nullability may differ: nested nullability is part of the dtype
            // that neither the cast nor the fill changes.
            .filter(|(_, dtype)| dtype.with_nullability(target.nullability()) == *target)
            .map(|(expr, _)| expr)
            .collect();
        if paths.is_empty() {
            return Ok(None);
        }
        let path = (*u.choose(&paths)?).clone();
        if target.is_nullable() {
            return Ok(Some(cast(path, target.clone())));
        }
        if !FillNull::supports_dtype(target) {
            return Ok(None);
        }
        Ok(Some(fill_null(path, lit(random_scalar(u, target)?))))
    }

    /// A dtype for an operand whose own dtype the target does not determine, such as the input
    /// of a comparison. Prefers the dtypes of scope paths so that expressions read the data.
    pub fn operand_dtype(
        &self,
        u: &mut Unstructured<'_>,
        accept: fn(&DType) -> bool,
    ) -> AResult<DType> {
        let dtypes: Vec<&DType> = self
            .paths
            .iter()
            .map(|(_, dtype)| dtype)
            .filter(|dtype| accept(dtype))
            .collect();
        if !dtypes.is_empty() && u.ratio(3, 4)? {
            // Mostly keep the path's nullability, so the operand can read it directly.
            let dtype = (*u.choose(&dtypes)?).clone();
            if u.ratio(3, 4)? {
                return Ok(dtype);
            }
            return Ok(dtype.with_nullability(u.arbitrary()?));
        }
        Ok(random_scalar_dtype(u)?.with_nullability(u.arbitrary()?))
    }
}

/// Whether `expr` reads its input, rather than only literals.
pub fn reads_scope(expr: &Expression) -> bool {
    expr.is_root() || expr.children().iter().any(reads_scope)
}

/// Splits a result nullability over `N` operands whose nullabilities are OR-ed into it.
pub fn split_nullability<const N: usize>(
    u: &mut Unstructured<'_>,
    result: Nullability,
) -> AResult<[Nullability; N]> {
    let mut split = [Nullability::NonNullable; N];
    if result == Nullability::Nullable {
        for n in &mut split {
            *n = u.arbitrary()?;
        }
        split[u.choose_index(N)?] = Nullability::Nullable;
    }
    Ok(split)
}

/// A primitive, boolean or string dtype, which every comparison supports.
pub fn random_scalar_dtype(u: &mut Unstructured<'_>) -> AResult<DType> {
    let nullability = u.arbitrary()?;
    Ok(match u.int_in_range(0..=3)? {
        0 => DType::Bool(nullability),
        1 => DType::Utf8(nullability),
        _ => DType::Primitive(u.arbitrary()?, nullability),
    })
}

/// Whether comparisons can execute on `dtype`.
pub fn is_comparable(dtype: &DType) -> bool {
    matches!(
        dtype,
        DType::Bool(_)
            | DType::Primitive(..)
            | DType::Decimal(..)
            | DType::Utf8(_)
            | DType::Binary(_)
    )
}

fn collect_paths(expr: Expression, dtype: &DType, paths: &mut Vec<(Expression, DType)>) {
    if paths.len() >= MAX_PATHS {
        return;
    }
    if let DType::Struct(fields, nullability) = dtype {
        for (name, field) in fields.names().iter().zip(fields.fields()) {
            // A field of a nullable struct is nullable.
            let field = field.union_nullability(*nullability);
            collect_paths(get_item(name.clone(), expr.clone()), &field, paths);
        }
    }
    paths.push((expr, dtype.clone()));
}

pub(crate) fn has_unique_names(fields: &StructFields) -> bool {
    let names = fields.names();
    names
        .iter()
        .enumerate()
        .all(|(i, name)| !names.iter().skip(i + 1).any(|other| other == name))
}

/// Generates a projection packing synthesized fields, or `None` to scan with the identity
/// projection. Uses only infallible functions.
pub fn projection_expr(u: &mut Unstructured<'_>, scope: &DType) -> AResult<Option<Expression>> {
    if scope.as_struct_fields_opt().is_none() || u.ratio(1, 8)? {
        return Ok(None);
    }
    let synthesizer = Synthesizer::new(scope);
    let fields = (0..u.int_in_range(0..=4usize)?)
        .map(|i| {
            let dtype = if u.ratio(2, 3)? {
                u.choose(synthesizer.paths())?.1.clone()
            } else {
                random_scalar_dtype(u)?
            };
            Ok((FieldName::from(format!("f{i}")), dtype))
        })
        .collect::<AResult<Vec<_>>>()?;
    let (names, dtypes): (Vec<_>, Vec<_>) = fields.into_iter().unzip();
    let target = DType::Struct(StructFields::new(names.into(), dtypes), u.arbitrary()?);
    synthesizer.synthesize(u, &target).map(Some)
}

/// Generates a boolean filter, or `None` to scan unfiltered. Uses only infallible functions.
pub fn filter_expr(u: &mut Unstructured<'_>, scope: &DType) -> AResult<Option<Expression>> {
    if scope.as_struct_fields_opt().is_none() || u.ratio(1, 8)? {
        return Ok(None);
    }
    let target = DType::Bool(u.arbitrary()?);
    Synthesizer::new(scope).synthesize(u, &target).map(Some)
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeSet;

    use arbitrary::Unstructured;
    use vortex_array::dtype::DType;
    use vortex_array::dtype::Nullability;
    use vortex_array::dtype::PType;
    use vortex_array::dtype::StructFields;
    use vortex_array::scalar_fn::builtin::get_item::GetItem;
    use vortex_error::VortexResult;
    use vortex_error::vortex_err;

    use super::Synthesizer;
    use super::random_scalar_dtype;
    use crate::Expression;

    fn ar<T>(result: arbitrary::Result<T>) -> VortexResult<T> {
        result.map_err(|err| vortex_err!("{err}"))
    }

    fn scope() -> DType {
        let inner = DType::Struct(
            StructFields::new(
                ["x", "s"].into(),
                vec![
                    DType::Primitive(PType::I32, Nullability::NonNullable),
                    DType::Utf8(Nullability::Nullable),
                ],
            ),
            Nullability::Nullable,
        );
        DType::Struct(
            StructFields::new(
                ["a", "b", "inner"].into(),
                vec![
                    DType::Primitive(PType::I64, Nullability::Nullable),
                    DType::Bool(Nullability::NonNullable),
                    inner,
                ],
            ),
            Nullability::NonNullable,
        )
    }

    /// Deterministic bytes from a 64-bit LCG, so tests need no RNG dependency.
    fn entropy(seed: u64) -> Vec<u8> {
        let mut state = seed.wrapping_add(1);
        (0..4096)
            .map(|_| {
                state = state
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
                (state >> 56) as u8
            })
            .collect()
    }

    /// Whether `expr` reads a field of a synthesized struct, rather than of a scope path.
    fn reads_computed_field(expr: &Expression) -> bool {
        let computed = expr.as_opt::<GetItem>().is_some()
            && !expr
                .children()
                .iter()
                .all(|child| child.is_root() || child.as_opt::<GetItem>().is_some());
        computed || expr.children().iter().any(reads_computed_field)
    }

    fn collect_ids(expr: &Expression, ids: &mut BTreeSet<String>) {
        if let Expression::Scalar { scalar_fn, .. } = expr {
            ids.insert(scalar_fn.id().to_string());
        }
        for child in expr.children().iter() {
            collect_ids(child, ids);
        }
    }

    #[test]
    fn synthesized_expressions_have_target_dtype() -> VortexResult<()> {
        let scope = scope();
        let synthesizer = Synthesizer::new(&scope).with_fallible();
        let mut ids = BTreeSet::new();
        let mut computed_field = false;
        for seed in 0..500usize {
            let bytes = entropy(seed as u64);
            let mut u = Unstructured::new(&bytes);
            let target = if seed % 2 == 0 {
                ar(random_scalar_dtype(&mut u))?
            } else {
                synthesizer.paths()[seed % synthesizer.paths().len()]
                    .1
                    .clone()
            };
            let expr = ar(synthesizer.synthesize(&mut u, &target))?;
            assert_eq!(expr.return_dtype(&scope)?, target, "{expr}");
            assert_eq!(expr.bind(&scope)?.dtype(), &target, "{expr}");
            collect_ids(&expr, &mut ids);
            computed_field |= reads_computed_field(&expr);
        }
        assert!(computed_field, "get_item never read a synthesized struct");
        for id in synthesizer.function_ids() {
            assert!(
                ids.contains(id.as_str()),
                "{id} never synthesized, got {ids:?}"
            );
        }
        Ok(())
    }
}
