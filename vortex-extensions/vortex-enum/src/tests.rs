// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

use rstest::rstest;
use vortex_array::ArrayRef;
use vortex_array::IntoArray;
use vortex_array::VortexSessionExecute;
use vortex_array::aggregate_fn::Accumulator;
use vortex_array::aggregate_fn::AggregateFnVTable;
use vortex_array::aggregate_fn::DynAccumulator;
use vortex_array::aggregate_fn::ExtensionStoragePushdown;
use vortex_array::aggregate_fn::NumericalAggregateOpts;
use vortex_array::aggregate_fn::fns::is_sorted::IsSorted;
use vortex_array::aggregate_fn::fns::is_sorted::IsSortedOptions;
use vortex_array::aggregate_fn::fns::min_max::MinMaxResult;
use vortex_array::aggregate_fn::fns::min_max::min_max;
use vortex_array::aggregate_fn::session::AggregateFnSessionExt;
use vortex_array::arrays::ExtensionArray;
use vortex_array::arrays::PrimitiveArray;
use vortex_array::scalar::Scalar;
use vortex_array::scalar::ScalarValue;
use vortex_error::VortexResult;

use crate::Enum;
use crate::EnumMetadata;
use crate::SESSION;

pub(super) fn enum_array(variants: &[&str], codes: &[Option<u32>]) -> VortexResult<ArrayRef> {
    let storage = PrimitiveArray::from_option_iter(codes.iter().copied()).into_array();
    let metadata = EnumMetadata::try_new(variants)?;

    Ok(ExtensionArray::try_new_from_vtable(Enum, metadata, storage)?.into_array())
}

/// Variants in the reverse of their lexical order.
const VARIANTS: [&str; 2] = ["d", "a"];

#[test]
fn test_min_max_follows_variant_order() -> VortexResult<()> {
    let mut ctx = SESSION.create_execution_ctx();
    let array = enum_array(&VARIANTS, &[Some(1), None, Some(0)])?;
    let dtype = array.dtype().as_nonnullable();
    let variant = |code: u32| Scalar::try_new(dtype.clone(), Some(ScalarValue::from(code)));

    let result = min_max(&array, &mut ctx, NumericalAggregateOpts::default())?;
    assert_eq!(
        result,
        Some(MinMaxResult {
            min: variant(0)?,
            max: variant(1)?,
        })
    );
    assert_eq!(
        result.map(|result| result.min.to_string()).as_deref(),
        Some("d")
    );

    Ok(())
}

#[rstest]
// Nulls sort first.
#[case::variant_order(&[None, Some(0), Some(1)], true)]
#[case::string_order(&[Some(1), Some(0)], false)]
fn test_is_sorted_follows_variant_order(
    #[case] codes: &[Option<u32>],
    #[case] expected: bool,
) -> VortexResult<()> {
    let is_sorted = ExtensionStoragePushdown::new(IsSorted, Enum);
    assert!(
        SESSION
            .aggregate_fns()
            .find_plugin(&is_sorted.id())
            .is_some()
    );

    let array = enum_array(&VARIANTS, codes)?;
    let mut acc = Accumulator::try_new(
        is_sorted,
        IsSortedOptions { strict: false },
        array.dtype().clone(),
    )?;
    acc.accumulate(&array, &mut SESSION.create_execution_ctx())?;
    assert_eq!(bool::try_from(&acc.finish()?)?, expected);

    Ok(())
}
