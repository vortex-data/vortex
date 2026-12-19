// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

use vortex_array::ArrayRef;
use vortex_array::ArrayView;
use vortex_array::IntoArray;
use vortex_array::arrays::Constant;
use vortex_array::arrays::ConstantArray;
use vortex_array::dtype::Claim;
use vortex_array::scalar::Scalar;
use vortex_error::VortexResult;

use crate::between::BetweenOptions;
use crate::between::BetweenReduce;

impl BetweenReduce for Constant {
    fn between(
        array: ArrayView<'_, Constant>,
        lower: &ArrayRef,
        upper: &ArrayRef,
        options: &BetweenOptions,
    ) -> VortexResult<Option<ArrayRef>> {
        if !array.dtype().holds(Claim::Ord) {
            return Ok(None);
        }

        let (Some(lower), Some(upper)) = (lower.as_constant(), upper.as_constant()) else {
            return Ok(None);
        };

        // The reduce adaptor handles nulls before scalar ordering can place them below a bound.
        let value = array.scalar();
        let above_lower = if options.lower_strict.is_strict() {
            lower < value
        } else {
            lower <= value
        };
        let below_upper = if options.upper_strict.is_strict() {
            value < upper
        } else {
            value <= upper
        };

        let nullability =
            array.dtype().nullability() | lower.dtype().nullability() | upper.dtype().nullability();
        let result = Scalar::bool(above_lower && below_upper, nullability);

        Ok(Some(ConstantArray::new(result, array.len()).into_array()))
    }
}
