// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

use vortex_array::ArrayRef;
use vortex_array::ArrayView;
use vortex_array::ExecutionCtx;
use vortex_array::IntoArray;
use vortex_array::arrays::BoolArray;
use vortex_array::arrays::ConstantArray;
use vortex_array::arrays::Patched;
use vortex_array::arrays::patched::BoolPatchStrategy;
use vortex_array::arrays::patched::FloatPatchStrategy;
use vortex_array::arrays::patched::IntegerPatchStrategy;
use vortex_array::arrays::patched::PatchStrategy;
use vortex_array::arrays::patched::PatchedArrayExt;
use vortex_array::arrays::patched::PatchedArraySlotsExt;
use vortex_error::VortexResult;

use crate::between::BetweenKernel;
use crate::between::BetweenOptions;
use crate::builtins::ArrayFunctions;

impl BetweenKernel for Patched {
    fn between(
        array: ArrayView<'_, Self>,
        lower: &ArrayRef,
        upper: &ArrayRef,
        options: &BetweenOptions,
        ctx: &mut ExecutionCtx,
    ) -> VortexResult<Option<ArrayRef>> {
        if !matches!(
            array.strategy(),
            PatchStrategy::Bool(BoolPatchStrategy::Replace)
                | PatchStrategy::Integer(IntegerPatchStrategy::Replace)
                | PatchStrategy::Float(FloatPatchStrategy::Replace)
        ) {
            return Ok(None);
        }
        let (Some(lower_value), Some(upper_value)) = (lower.as_constant(), upper.as_constant())
        else {
            return Ok(None);
        };
        let base = array
            .inner()
            .clone()
            .between(lower.clone(), upper.clone(), options.clone())?
            .execute::<BoolArray>(ctx)?;
        let patches = array.absolute_patches(ctx)?.map_values(|values| {
            let len = values.len();
            values.between(
                ConstantArray::new(lower_value.clone(), len).into_array(),
                ConstantArray::new(upper_value.clone(), len).into_array(),
                options.clone(),
            )
        })?;
        Ok(Some(base.patch(&patches, ctx)?.into_array()))
    }
}

#[cfg(test)]
mod tests {
    use hegel::TestCase;
    use hegel::generators as gs;
    use vortex_array::IntoArray;
    use vortex_array::VortexSessionExecute;
    use vortex_array::arrays::BoolArray;
    use vortex_array::arrays::ConstantArray;
    use vortex_array::arrays::Patched;
    use vortex_array::arrays::PrimitiveArray;
    use vortex_array::arrays::slice::SliceKernel;
    use vortex_array::assert_arrays_eq;
    use vortex_array::patches::Patches;
    use vortex_session::VortexSession;

    use crate::between::BetweenKernel;
    use crate::between::BetweenOptions;
    use crate::between::StrictComparison;

    #[hegel::test]
    fn between_matches_canonical(tc: TestCase) {
        let session = VortexSession::empty();
        vortex_array::initialize(&session);
        crate::initialize(&session);
        let mut ctx = session.create_execution_ctx();
        let len = tc.draw(gs::integers::<usize>().min_value(1).max_value(2100));
        let mut positions =
            tc.draw(gs::vecs(gs::integers::<usize>().max_value(len - 1)).max_size(20));
        positions.push(len - 1);
        positions.sort_unstable();
        positions.dedup();
        let mut rows: Vec<_> = (0..len)
            .map(|i| (i % 5 != 0).then_some(i32::try_from(i % 11).unwrap()))
            .collect();
        let inner = PrimitiveArray::from_option_iter(rows.iter().copied()).into_array();
        let values: Vec<_> = positions
            .iter()
            .enumerate()
            .map(|(i, &row)| {
                let value = (i % 3 != 0).then_some(i32::try_from(i % 7).unwrap() * 4 - 6);
                rows[row] = value;
                value
            })
            .collect();
        let patches = Patches::new(
            len,
            0,
            PrimitiveArray::from_iter(positions.iter().map(|&i| u32::try_from(i).unwrap()))
                .into_array(),
            PrimitiveArray::from_option_iter(values).into_array(),
            None,
            &mut ctx,
        )
        .unwrap();
        let array = Patched::from_array_and_patches(inner, &patches, &mut ctx).unwrap();
        let start = tc.draw(gs::integers::<usize>().max_value(len - 1));
        let sliced = <Patched as SliceKernel>::slice(array.as_view(), start..len, &mut ctx)
            .unwrap()
            .unwrap();

        let lower = tc.draw(gs::integers::<i32>().min_value(-8).max_value(20));
        let upper = tc.draw(gs::integers::<i32>().min_value(-8).max_value(20));
        let strictness = |strict| {
            if strict {
                StrictComparison::Strict
            } else {
                StrictComparison::NonStrict
            }
        };
        let options = BetweenOptions {
            lower_strict: strictness(tc.draw(gs::booleans())),
            upper_strict: strictness(tc.draw(gs::booleans())),
        };
        let result = <Patched as BetweenKernel>::between(
            sliced.as_::<Patched>(),
            &ConstantArray::new(lower, sliced.len()).into_array(),
            &ConstantArray::new(upper, sliced.len()).into_array(),
            &options,
            &mut ctx,
        )
        .unwrap()
        .unwrap();
        let lower_ok = options.lower_strict.to_predicate::<i32>();
        let upper_ok = options.upper_strict.to_predicate::<i32>();
        assert_arrays_eq!(
            result,
            BoolArray::from_iter(
                rows[start..]
                    .iter()
                    .map(|v| v.map(|v| lower_ok(lower, v) && upper_ok(v, upper)))
            ),
            &mut ctx
        );
    }
}
