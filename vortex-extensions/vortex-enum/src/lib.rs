// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! Enum extension type for Vortex.
//!
//! An enum column holds values drawn from a fixed, ordered list of unique string variants, such
//! as a Polars `Enum` or a pandas ordered categorical. Each value is stored as a `u32` code that
//! indexes into the variant list, and the list itself lives in the dtype's [`EnumMetadata`].
//! Values order by their position in the list, not by their text, so the codes compare exactly
//! like the values they encode.
//!
//! An enum may have no variants, in which case every value is null. A non-nullable enum with no
//! variants has no values at all, so materializing a null struct or fixed-size list that holds
//! one panics, since [`Scalar::default_value`] has no code to fill the masked rows with.
//!
//! Call [`initialize`] to enable enum support in a session. Use [`enum_to_utf8()`] to read the
//! variants as text and [`utf8_to_enum()`] to look text up in a variant list.
//!
//! [`Scalar::default_value`]: vortex_array::scalar::Scalar::default_value

mod metadata;
pub use metadata::EnumMetadata;

mod utf8;
pub use utf8::EnumToUtf8;
pub use utf8::Utf8ToEnum;
pub use utf8::enum_to_utf8;
pub use utf8::utf8_to_enum;

mod vtable;

#[cfg(test)]
use std::sync::LazyLock;

use vortex_array::aggregate_fn::session::AggregateFnSessionExt;
use vortex_array::dtype::session::DTypeSessionExt;
use vortex_array::session::SessionRegisterExt;
use vortex_session::VortexSession;

/// The VTable for the enum extension type.
#[derive(Clone, Debug, Default, PartialEq, Eq, Hash)]
pub struct Enum;

/// Registers enum support with a session.
///
/// Registers the enum dtype and UTF-8 conversions. Sorting and extrema follow variant order,
/// not string order.
pub fn initialize(session: &VortexSession) {
    session.dtypes().register(Enum);
    session.register_scalar_fn(EnumToUtf8);
    session.register_scalar_fn(Utf8ToEnum);
    session.aggregate_fns().register_storage_ordered(Enum);
}

/// A session with enum support registered for tests.
#[cfg(test)]
static SESSION: LazyLock<VortexSession> = LazyLock::new(|| {
    let session = VortexSession::empty();
    initialize(&session);
    session
});

#[cfg(test)]
mod tests {
    use hegel::TestCase;
    use hegel::generators as gs;
    use vortex_array::Canonical;
    use vortex_array::IntoArray;
    use vortex_array::VortexSessionExecute;
    use vortex_array::aggregate_fn::AggregateFnVTable;
    use vortex_array::aggregate_fn::ExtensionStoragePushdown;
    use vortex_array::aggregate_fn::NumericalAggregateOpts;
    use vortex_array::aggregate_fn::fns::is_sorted::IsSorted;
    use vortex_array::aggregate_fn::fns::is_sorted::IsSortedOptions;
    use vortex_array::aggregate_fn::fns::min_max::min_max;
    use vortex_array::aggregate_fn::session::AggregateFnSessionExt;
    use vortex_array::arrays::ExtensionArray;
    use vortex_array::arrays::PrimitiveArray;
    use vortex_array::arrays::VarBinViewArray;
    use vortex_array::assert_arrays_eq;
    use vortex_array::validity::Validity;
    use vortex_buffer::Buffer;
    use vortex_buffer::buffer;
    use vortex_error::VortexExpect;
    use vortex_error::VortexResult;
    use vortex_expr::ArrayExprExt;
    use vortex_expr::root;

    use super::Enum;
    use super::EnumMetadata;
    use super::SESSION;
    use super::enum_to_utf8;
    use super::utf8_to_enum;

    fn check_round_trip(tc: &TestCase) -> VortexResult<()> {
        let mut ctx = SESSION.create_execution_ctx();
        let variant_count = tc.draw(gs::integers::<u32>().max_value(3));
        let variants = &["red", "green", "雪のふる日"][..variant_count as usize];
        let code = gs::integers::<u32>().max_value(variant_count.saturating_sub(1));
        let rows = tc.draw(gs::vecs(gs::optional(code)).max_size(8));
        let codes = rows
            .into_iter()
            .map(|code| code.filter(|_| variant_count > 0));
        let strings = codes
            .clone()
            .map(|code| code.map(|code| variants[code as usize]));

        let (storage, expected_text) = if variants.is_empty() || tc.draw(gs::booleans()) {
            let storage = PrimitiveArray::new(
                codes
                    .clone()
                    .map(|code| code.unwrap_or(u32::MAX))
                    .collect::<Buffer<_>>(),
                Validity::from_iter(codes.map(|code| code.is_some())),
            );
            (storage, VarBinViewArray::from_iter_nullable_str(strings))
        } else {
            let storage = PrimitiveArray::new(
                codes.flatten().collect::<Buffer<_>>(),
                Validity::NonNullable,
            );
            (storage, VarBinViewArray::from_iter_str(strings.flatten()))
        };

        let metadata = EnumMetadata::try_new(variants.iter())?;
        let input =
            ExtensionArray::try_new_from_vtable(Enum, metadata.clone(), storage.into_array())?
                .into_array();
        let text = input.clone().apply(&enum_to_utf8(root()))?;

        assert_arrays_eq!(text, expected_text, &mut ctx);
        assert_arrays_eq!(
            text.apply(&utf8_to_enum(root(), metadata))?,
            input,
            &mut ctx
        );

        Ok(())
    }

    #[vortex_hegel::test(test_cases = 100, print_blob = true)]
    fn test_enum_utf8_round_trip(tc: TestCase) {
        check_round_trip(&tc).vortex_expect("enum values must round-trip through UTF-8 text");
    }

    #[test]
    fn test_enum_utf8_rejects_unknown_values() -> VortexResult<()> {
        let mut ctx = SESSION.create_execution_ctx();
        let metadata = EnumMetadata::try_new(["red", "green"])?;
        let storage = PrimitiveArray::new(buffer![0u32, 2], Validity::NonNullable);
        let invalid_enum =
            ExtensionArray::try_new_from_vtable(Enum, metadata.clone(), storage.into_array())?
                .into_array();
        let invalid_text = VarBinViewArray::from_iter_str(["red", "blue"]).into_array();

        for (input, expr, expected) in [
            (
                invalid_enum,
                enum_to_utf8(root()),
                "enum code must be less than the variant count 2, got 2",
            ),
            (
                invalid_text,
                utf8_to_enum(root(), metadata),
                r#"must be one of the variants ["red", "green"], got "blue""#,
            ),
        ] {
            let result = input.apply(&expr)?.execute::<Canonical>(&mut ctx);
            assert!(result.is_err_and(|error| error.to_string().contains(expected)));
        }

        Ok(())
    }

    #[test]
    fn test_aggregates_follow_variant_order() -> VortexResult<()> {
        let mut ctx = SESSION.create_execution_ctx();
        let metadata = EnumMetadata::try_new(["red", "green"])?;
        let is_sorted = ExtensionStoragePushdown::new(IsSorted, Enum);
        let options = is_sorted
            .serialize(&IsSortedOptions { strict: false })?
            .vortex_expect("IsSorted supports serialization");
        let is_sorted = SESSION
            .aggregate_fns()
            .find_plugin(&is_sorted.id())
            .vortex_expect("initialize registers sortedness for enums")
            .deserialize(&options, &SESSION)?;

        for (codes, expected_sorted) in [([0u32, 1], true), ([1, 0], false)] {
            let storage = PrimitiveArray::new(Buffer::copy_from(codes), Validity::NonNullable);
            let input =
                ExtensionArray::try_new_from_vtable(Enum, metadata.clone(), storage.into_array())?
                    .into_array();

            let extrema = min_max(&input, &mut ctx, NumericalAggregateOpts::default())?
                .vortex_expect("the input contains two enum values");
            assert_eq!(extrema.min.to_string(), "red");
            assert_eq!(extrema.max.to_string(), "green");

            let mut acc = is_sorted.accumulator(input.dtype())?;
            acc.accumulate(&input, &mut ctx)?;
            assert_eq!(bool::try_from(&acc.finish()?)?, expected_sorted);
        }

        Ok(())
    }
}
