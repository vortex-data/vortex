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
//! Use [`enum_to_utf8()`] to read the variants as UTF-8 text and [`utf8_to_enum()`] to look text
//! up in a variant list. [`initialize`] registers the `vortex.enum` extension dtype, both UTF-8
//! conversions, and `is_sorted` and `min_max` over the codes.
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
/// This registers the `vortex.enum` extension dtype, the
/// `vortex.enum_to_utf8` and `vortex.utf8_to_enum` scalar functions, and `is_sorted` and `min_max`
/// over the storage codes, since codes order like the variants they encode.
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

    /// Variants whose declared order is the reverse of their string order.
    const VARIANTS: [&str; 2] = ["d", "a"];

    fn enum_array(codes: &[Option<u32>]) -> VortexResult<ArrayRef> {
        let storage = PrimitiveArray::from_option_iter(codes.iter().copied()).into_array();
        let metadata = EnumMetadata::try_new(VARIANTS)?;

        Ok(ExtensionArray::try_new_from_vtable(Enum, metadata, storage)?.into_array())
    }

    #[test]
    fn test_min_max_follows_variant_order() -> VortexResult<()> {
        let mut ctx = SESSION.create_execution_ctx();
        let array = enum_array(&[Some(1), None, Some(0)])?;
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

        let array = enum_array(codes)?;
        let mut acc = Accumulator::try_new(
            is_sorted,
            IsSortedOptions { strict: false },
            array.dtype().clone(),
        )?;
        acc.accumulate(&array, &mut SESSION.create_execution_ctx())?;
        assert_eq!(bool::try_from(&acc.finish()?)?, expected);
        Ok(())
    }
}
