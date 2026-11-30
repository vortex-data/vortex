// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! The expression synthesizer for fuzzing, with the hooks of every crate in the default session.

use vortex_array::dtype::DType;
use vortex_expr::arbitrary::Synthesizer;
use vortex_functions::arbitrary::register;

/// A synthesizer over `scope` with every registered synthesis hook.
pub fn synthesizer(scope: &DType) -> Synthesizer {
    register(Synthesizer::new(scope))
}

/// Scalar functions in the default session that are deliberately not synthesized, with why.
///
/// A new scalar function must either get a `SynthesizeExpr` hook or an entry here.
pub const NOT_SYNTHESIZED: &[(&str, &str)] = &[
    (
        "vortex.binary",
        "reads expressions serialized by older versions and is never constructed",
    ),
    (
        "vortex.list.prepared_set",
        "internal form of list_contains that the optimizer builds",
    ),
    (
        "vortex.stat",
        "reads statistics of a layout, so it has no value outside a scan",
    ),
    // The array generators do not yet produce extension or variant dtypes.
    ("vortex.change_time_unit", "needs temporal extension dtypes"),
    (
        "vortex.convert_time_zone",
        "needs temporal extension dtypes",
    ),
    (
        "vortex.replace_time_zone",
        "needs temporal extension dtypes",
    ),
    (
        "vortex.timestamp_to_date",
        "needs temporal extension dtypes",
    ),
    (
        "vortex.timestamp_to_time",
        "needs temporal extension dtypes",
    ),
    ("vortex.ext.storage", "needs extension dtypes"),
    ("vortex.format_uuid", "needs the UUID extension dtype"),
    ("vortex.parse_uuid", "needs the UUID extension dtype"),
    ("vortex.json_to_variant", "needs the variant dtype"),
    ("vortex.variant_get", "needs the variant dtype"),
    ("vortex.variant_pack", "needs the variant dtype"),
];

#[cfg(test)]
mod tests {
    use std::collections::BTreeSet;

    use vortex_array::dtype::DType;
    use vortex_array::dtype::Nullability;
    use vortex_array::scalar_fn::session::ScalarFnSessionExt;

    use super::NOT_SYNTHESIZED;
    use super::synthesizer;
    use crate::SESSION;

    /// Every scalar function in the default session has a synthesis hook or a recorded reason,
    /// and no reason is recorded for a function that has a hook or no longer exists.
    #[test]
    fn every_scalar_fn_is_synthesized_or_excluded() {
        let registered: BTreeSet<String> = SESSION
            .scalar_fns()
            .registry()
            .snapshot()
            .keys()
            .map(ToString::to_string)
            .collect();
        let hooked: BTreeSet<String> = synthesizer(&DType::Bool(Nullability::NonNullable))
            .function_ids()
            .map(|id| id.to_string())
            .collect();
        let excluded: BTreeSet<String> = NOT_SYNTHESIZED
            .iter()
            .map(|(id, _)| (*id).to_string())
            .collect();

        let missing: Vec<_> = registered
            .iter()
            .filter(|id| !hooked.contains(*id) && !excluded.contains(*id))
            .collect();
        assert!(
            missing.is_empty(),
            "scalar functions with no SynthesizeExpr hook and no NOT_SYNTHESIZED entry: {missing:?}"
        );
        let stale: Vec<_> = excluded
            .iter()
            .filter(|id| hooked.contains(*id) || !registered.contains(*id))
            .collect();
        assert!(
            stale.is_empty(),
            "NOT_SYNTHESIZED entries that are hooked or not registered: {stale:?}"
        );
    }
}
