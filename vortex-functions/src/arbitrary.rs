// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! Synthesis hooks for the `vortex-functions` scalar functions.
//!
//! See [`vortex_expr::arbitrary`] for how the synthesizer uses them. Add a hook here, and to
//! [`register`], with every new function in this crate.

use std::sync::Arc;

use arbitrary::Arbitrary;
use arbitrary::Result as AResult;
use arbitrary::Unstructured;
use vortex_array::aggregate_fn::NumericalAggregateOpts;
use vortex_array::dtype::DType;
use vortex_array::dtype::FieldName;
use vortex_array::dtype::Nullability;
use vortex_array::dtype::PType;
use vortex_array::dtype::StructFields;
use vortex_array::scalar::Scalar;
use vortex_array::scalar_fn::EmptyOptions;
use vortex_array::scalar_fn::builtin::operators::CompareMode;
use vortex_array::scalar_fn::builtin::operators::FloatOrder;
use vortex_expr::arbitrary::Arg;
use vortex_expr::arbitrary::Call;
use vortex_expr::arbitrary::SynthesizeExpr;
use vortex_expr::arbitrary::Synthesizer;
use vortex_expr::arbitrary::is_comparable;
use vortex_expr::arbitrary::random_scalar_dtype;
use vortex_expr::arbitrary::split_nullability;

use crate::between::Between;
use crate::between::BetweenOptions;
use crate::between::StrictComparison;
use crate::byte_length::ByteLength;
use crate::case_when::CaseWhen;
use crate::case_when::CaseWhenOptions;
use crate::is_nan::IsNan;
use crate::is_null::IsNull;
use crate::like::Like;
use crate::like::LikeOptions;
use crate::list_contains::ListContains;
use crate::list_contains::ListContainsOptions;
use crate::list_length::ListLength;
use crate::list_sum::ListSum;
use crate::lower::Lower;
use crate::merge::DuplicateHandling;
use crate::merge::Merge;
use crate::select::FieldSelection;
use crate::select::Select;
use crate::strpos::Strpos;
use crate::zip::Zip;

/// Registers the hooks of the `vortex-functions` scalar functions.
pub fn register(synthesizer: Synthesizer) -> Synthesizer {
    synthesizer
        .with(Between)
        .with(ByteLength)
        .with(CaseWhen)
        .with(IsNan)
        .with(IsNull)
        .with(Like)
        .with(ListContains)
        .with(ListLength)
        .with(ListSum)
        .with(Lower)
        .with(Merge)
        .with(Select)
        .with(Strpos)
        .with(Zip)
}

fn float_order(u: &mut Unstructured<'_>) -> AResult<FloatOrder> {
    Ok(*u.choose(&[
        FloatOrder::ZerosEqual,
        FloatOrder::TotalOrder,
        FloatOrder::Canonical,
        FloatOrder::Ieee754,
    ])?)
}

impl SynthesizeExpr for Between {
    fn applies(&self, target: &DType) -> bool {
        target.is_boolean()
    }

    fn call(
        &self,
        g: &Synthesizer,
        u: &mut Unstructured<'_>,
        target: &DType,
    ) -> AResult<Option<Call<BetweenOptions>>> {
        let operand = g.operand_dtype(u, is_comparable)?;
        let [value, low, high] = split_nullability(u, target.nullability())?;
        let strictness = [StrictComparison::Strict, StrictComparison::NonStrict];
        let options = BetweenOptions {
            lower_strict: *u.choose(&strictness)?,
            upper_strict: *u.choose(&strictness)?,
        };
        Ok(Some(Call::new(
            options,
            [
                Arg::Expr(operand.with_nullability(value)),
                Arg::Expr(operand.with_nullability(low)),
                Arg::Expr(operand.with_nullability(high)),
            ],
        )))
    }
}

impl SynthesizeExpr for ByteLength {
    fn applies(&self, target: &DType) -> bool {
        matches!(target, DType::Primitive(PType::U64, _))
    }

    fn call(
        &self,
        _g: &Synthesizer,
        u: &mut Unstructured<'_>,
        target: &DType,
    ) -> AResult<Option<Call<EmptyOptions>>> {
        let input = if u.arbitrary()? {
            DType::Utf8(target.nullability())
        } else {
            DType::Binary(target.nullability())
        };
        Ok(Some(Call::new(EmptyOptions, [Arg::Expr(input)])))
    }
}

impl SynthesizeExpr for CaseWhen {
    /// Branches union their nullability at every nesting level, so only flat dtypes are
    /// synthesized.
    fn applies(&self, target: &DType) -> bool {
        is_comparable(target)
    }

    fn call(
        &self,
        _g: &Synthesizer,
        u: &mut Unstructured<'_>,
        target: &DType,
    ) -> AResult<Option<Call<CaseWhenOptions>>> {
        let pairs = u.int_in_range(1..=3u32)?;
        // Without an ELSE, unmatched rows are null.
        let has_else = !(target.is_nullable() && u.arbitrary()?);
        let mut args = Vec::new();
        for _ in 0..pairs {
            args.push(Arg::Expr(DType::Bool(u.arbitrary()?)));
            args.push(Arg::Expr(target.clone()));
        }
        if has_else {
            args.push(Arg::Expr(target.clone()));
        }
        let options = CaseWhenOptions {
            num_when_then_pairs: pairs,
            has_else,
        };
        Ok(Some(Call::new(options, args)))
    }
}

impl SynthesizeExpr for IsNan {
    fn applies(&self, target: &DType) -> bool {
        target.is_boolean()
    }

    fn call(
        &self,
        _g: &Synthesizer,
        u: &mut Unstructured<'_>,
        target: &DType,
    ) -> AResult<Option<Call<EmptyOptions>>> {
        let float = *u.choose(&[PType::F16, PType::F32, PType::F64])?;
        Ok(Some(Call::new(
            EmptyOptions,
            [Arg::Expr(DType::Primitive(float, target.nullability()))],
        )))
    }
}

impl SynthesizeExpr for IsNull {
    fn applies(&self, target: &DType) -> bool {
        *target == DType::Bool(Nullability::NonNullable)
    }

    fn call(
        &self,
        g: &Synthesizer,
        u: &mut Unstructured<'_>,
        _target: &DType,
    ) -> AResult<Option<Call<EmptyOptions>>> {
        let operand = g.operand_dtype(u, |_| true)?;
        Ok(Some(Call::new(EmptyOptions, [Arg::Expr(operand)])))
    }
}

impl SynthesizeExpr for Like {
    fn applies(&self, target: &DType) -> bool {
        target.is_boolean()
    }

    fn call(
        &self,
        _g: &Synthesizer,
        u: &mut Unstructured<'_>,
        target: &DType,
    ) -> AResult<Option<Call<LikeOptions>>> {
        let [input, pattern] = split_nullability(u, target.nullability())?;
        // A constant, non-null pattern: execution reads it once.
        let mut pattern_value = Scalar::utf8(u.arbitrary::<String>()?, Nullability::NonNullable);
        if pattern.is_nullable() {
            pattern_value = pattern_value.into_nullable();
        }
        let options = LikeOptions {
            negated: u.arbitrary()?,
            case_insensitive: u.arbitrary()?,
        };
        Ok(Some(Call::new(
            options,
            [Arg::Expr(DType::Utf8(input)), Arg::Literal(pattern_value)],
        )))
    }
}

impl SynthesizeExpr for ListContains {
    fn applies(&self, target: &DType) -> bool {
        target.is_boolean()
    }

    /// SQL null semantics make the result nullable when the elements are, so the result dtype
    /// is checked rather than inverted.
    fn call(
        &self,
        g: &Synthesizer,
        u: &mut Unstructured<'_>,
        target: &DType,
    ) -> AResult<Option<Call<ListContainsOptions>>> {
        let element = g.operand_dtype(u, is_comparable)?;
        let [list, needle] = split_nullability(u, target.nullability())?;
        let options = ListContainsOptions {
            sql_null_semantics: u.arbitrary()?,
            compare_mode: CompareMode::new(float_order(u)?),
        };
        Ok(Some(
            Call::new(
                options,
                [
                    Arg::Expr(DType::List(Arc::new(element.clone()), list)),
                    Arg::Expr(element.with_nullability(needle)),
                ],
            )
            .checked(),
        ))
    }
}

impl SynthesizeExpr for ListLength {
    fn applies(&self, target: &DType) -> bool {
        matches!(target, DType::Primitive(PType::U64, _))
    }

    fn call(
        &self,
        g: &Synthesizer,
        u: &mut Unstructured<'_>,
        target: &DType,
    ) -> AResult<Option<Call<EmptyOptions>>> {
        let element = g.operand_dtype(u, |_| true)?;
        Ok(Some(Call::new(
            EmptyOptions,
            [Arg::Expr(DType::List(
                Arc::new(element),
                target.nullability(),
            ))],
        )))
    }
}

impl SynthesizeExpr for ListSum {
    /// Sums can overflow.
    fn fallible(&self) -> bool {
        true
    }

    fn applies(&self, target: &DType) -> bool {
        matches!(target, DType::Primitive(..))
    }

    /// The sum widens its element type, so the result dtype is checked rather than inverted.
    fn call(
        &self,
        _g: &Synthesizer,
        u: &mut Unstructured<'_>,
        target: &DType,
    ) -> AResult<Option<Call<NumericalAggregateOpts>>> {
        let element = DType::Primitive(PType::arbitrary(u)?, u.arbitrary()?);
        let options = NumericalAggregateOpts {
            skip_nans: u.arbitrary()?,
        };
        Ok(Some(
            Call::new(
                options,
                [Arg::Expr(DType::List(
                    Arc::new(element),
                    target.nullability(),
                ))],
            )
            .checked(),
        ))
    }
}

impl SynthesizeExpr for Lower {
    fn applies(&self, target: &DType) -> bool {
        target.is_utf8()
    }

    fn call(
        &self,
        _g: &Synthesizer,
        _u: &mut Unstructured<'_>,
        target: &DType,
    ) -> AResult<Option<Call<EmptyOptions>>> {
        Ok(Some(Call::new(EmptyOptions, [Arg::Expr(target.clone())])))
    }
}

impl SynthesizeExpr for Merge {
    fn applies(&self, target: &DType) -> bool {
        !target.is_nullable() && target.as_struct_fields_opt().is_some()
    }

    fn call(
        &self,
        _g: &Synthesizer,
        u: &mut Unstructured<'_>,
        target: &DType,
    ) -> AResult<Option<Call<DuplicateHandling>>> {
        let Some(fields) = target.as_struct_fields_opt() else {
            return Ok(None);
        };
        // Split the target's fields over two non-nullable structs.
        let split = u.int_in_range(0..=fields.nfields())?;
        let names: Vec<FieldName> = fields.names().iter().cloned().collect();
        let dtypes: Vec<DType> = fields.fields().collect();
        let part = |from: usize, to: usize| {
            Arg::Expr(DType::Struct(
                StructFields::new(names[from..to].into(), dtypes[from..to].to_vec()),
                Nullability::NonNullable,
            ))
        };
        Ok(Some(
            Call::new(
                DuplicateHandling::Error,
                [part(0, split), part(split, names.len())],
            )
            .checked(),
        ))
    }
}

impl SynthesizeExpr for Select {
    fn applies(&self, target: &DType) -> bool {
        target.as_struct_fields_opt().is_some()
    }

    fn call(
        &self,
        _g: &Synthesizer,
        u: &mut Unstructured<'_>,
        target: &DType,
    ) -> AResult<Option<Call<FieldSelection>>> {
        let Some(fields) = target.as_struct_fields_opt() else {
            return Ok(None);
        };
        // Select the target's fields out of a struct with an extra field.
        let mut names: Vec<FieldName> = fields.names().iter().cloned().collect();
        let mut dtypes: Vec<DType> = fields.fields().collect();
        names.push(FieldName::from("__extra"));
        dtypes.push(random_scalar_dtype(u)?);
        let child = DType::Struct(
            StructFields::new(names.into(), dtypes),
            target.nullability(),
        );
        Ok(Some(
            Call::new(
                FieldSelection::Include(fields.names().clone()),
                [Arg::Expr(child)],
            )
            .checked(),
        ))
    }
}

impl SynthesizeExpr for Strpos {
    fn applies(&self, target: &DType) -> bool {
        matches!(target, DType::Primitive(PType::I64, _))
    }

    fn call(
        &self,
        _g: &Synthesizer,
        u: &mut Unstructured<'_>,
        target: &DType,
    ) -> AResult<Option<Call<EmptyOptions>>> {
        let [input, search] = split_nullability(u, target.nullability())?;
        Ok(Some(Call::new(
            EmptyOptions,
            [
                Arg::Expr(DType::Utf8(input)),
                Arg::Expr(DType::Utf8(search)),
            ],
        )))
    }
}

impl SynthesizeExpr for Zip {
    fn applies(&self, target: &DType) -> bool {
        is_comparable(target)
    }

    fn call(
        &self,
        _g: &Synthesizer,
        u: &mut Unstructured<'_>,
        target: &DType,
    ) -> AResult<Option<Call<EmptyOptions>>> {
        let [if_true, if_false] = split_nullability(u, target.nullability())?;
        // Child order is if_true, if_false, mask.
        Ok(Some(Call::new(
            EmptyOptions,
            [
                Arg::Expr(target.with_nullability(if_true)),
                Arg::Expr(target.with_nullability(if_false)),
                Arg::Expr(DType::Bool(u.arbitrary()?)),
            ],
        )))
    }
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeSet;
    use std::sync::Arc;

    use arbitrary::Unstructured;
    use vortex_array::dtype::DType;
    use vortex_array::dtype::Nullability;
    use vortex_array::dtype::PType;
    use vortex_array::dtype::StructFields;
    use vortex_error::VortexResult;
    use vortex_error::vortex_err;
    use vortex_expr::Expression;
    use vortex_expr::arbitrary::Synthesizer;
    use vortex_expr::arbitrary::random_scalar_dtype;

    use super::register;

    fn ar<T>(result: arbitrary::Result<T>) -> VortexResult<T> {
        result.map_err(|err| vortex_err!("{err}"))
    }

    /// Deterministic bytes from a 64-bit LCG.
    fn entropy(seed: u64) -> Vec<u8> {
        let mut state = seed.wrapping_add(1);
        (0..4096)
            .map(|_| {
                state = state
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
                state.to_le_bytes()[7]
            })
            .collect()
    }

    fn collect_ids(expr: &Expression, ids: &mut BTreeSet<String>) {
        if let Expression::Scalar { scalar_fn, .. } = expr {
            ids.insert(scalar_fn.id().to_string());
        }
        for child in expr.children() {
            collect_ids(child, ids);
        }
    }

    /// Every registered hook typechecks and is reachable from a scope with a list, a string and
    /// a nullable number.
    #[test]
    fn hooks_typecheck_and_are_reachable() -> VortexResult<()> {
        let scope = DType::Struct(
            StructFields::new(
                ["n", "s", "l"].into(),
                vec![
                    DType::Primitive(PType::I64, Nullability::Nullable),
                    DType::Utf8(Nullability::NonNullable),
                    DType::List(
                        Arc::new(DType::Primitive(PType::I32, Nullability::Nullable)),
                        Nullability::Nullable,
                    ),
                ],
            ),
            Nullability::NonNullable,
        );
        let synthesizer = register(Synthesizer::new(&scope)).with_fallible();
        let mut ids = BTreeSet::new();
        for seed in 0..2000u64 {
            let bytes = entropy(seed);
            let mut u = Unstructured::new(&bytes);
            let target = match seed % 3 {
                0 => ar(random_scalar_dtype(&mut u))?,
                1 => DType::Primitive(PType::U64, ar(u.arbitrary())?),
                _ => ar(u.choose(synthesizer.paths()))?.1.clone(),
            };
            let expr = ar(synthesizer.synthesize(&mut u, &target))?;
            assert_eq!(expr.return_dtype(&scope)?, target, "{expr}");
            collect_ids(&expr, &mut ids);
        }
        for id in synthesizer.function_ids() {
            assert!(
                ids.contains(id.as_str()),
                "{id} never synthesized, got {ids:?}"
            );
        }
        Ok(())
    }
}
