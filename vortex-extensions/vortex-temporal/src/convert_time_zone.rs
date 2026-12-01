// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! Change the time zone of a timestamp and keep its instant.
//!
//! A timestamp with a time zone stores an instant, so the stored count stays the same and only the
//! zone in the dtype changes. [`replace_time_zone`](crate::expr::replace_time_zone) keeps the
//! local clock time instead, which changes the stored count.

use std::fmt;
use std::sync::Arc;

use prost::Message;
use vortex_array::ArrayRef;
use vortex_array::ExecutionCtx;
use vortex_array::IntoArray;
use vortex_array::arrays::ConstantArray;
use vortex_array::arrays::ExtensionArray;
use vortex_array::arrays::extension::ExtensionArrayExt;
use vortex_array::dtype::DType;
use vortex_array::kernel::SupportsFn;
use vortex_array::proto::expr as pb;
use vortex_array::scalar::Scalar;
use vortex_array::scalar_fn::Arity;
use vortex_array::scalar_fn::ChildName;
use vortex_array::scalar_fn::ExecutionArgs;
use vortex_array::scalar_fn::ScalarFnId;
use vortex_array::scalar_fn::ScalarFnVTable;
use vortex_error::VortexResult;
use vortex_error::vortex_bail;
use vortex_error::vortex_panic;
use vortex_session::VortexSession;
use vortex_session::registry::CachedId;

use crate::datetime::Timestamp;
use crate::datetime::TimestampOptions;

/// Options for [`ConvertTimeZone`].
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct ConvertTimeZoneOptions {
    /// The target time zone, as an IANA name or a fixed UTC offset.
    pub time_zone: Arc<str>,
}

impl fmt::Display for ConvertTimeZoneOptions {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "tz={}", self.time_zone)
    }
}

/// Change the time zone of a [`Timestamp`] and keep its instant.
///
/// See [`convert_time_zone`](crate::expr::convert_time_zone) for the contract.
#[derive(Clone)]
pub struct ConvertTimeZone;

impl ScalarFnVTable for ConvertTimeZone {
    type Options = ConvertTimeZoneOptions;

    fn id(&self) -> ScalarFnId {
        static ID: CachedId = CachedId::new("vortex.convert_time_zone");
        *ID
    }

    fn serialize(&self, options: &Self::Options) -> VortexResult<Option<Vec<u8>>> {
        Ok(Some(
            pb::ConvertTimeZoneOpts {
                time_zone: options.time_zone.to_string(),
            }
            .encode_to_vec(),
        ))
    }

    fn deserialize(
        &self,
        metadata: &[u8],
        _session: &VortexSession,
    ) -> VortexResult<Self::Options> {
        let options = pb::ConvertTimeZoneOpts::decode(metadata)?;
        Ok(ConvertTimeZoneOptions {
            time_zone: Arc::from(options.time_zone),
        })
    }

    fn arity(&self, _options: &Self::Options) -> Arity {
        Arity::Exact(1)
    }

    fn child_name(&self, _options: &Self::Options, _child_idx: usize) -> ChildName {
        ChildName::from("input")
    }

    fn return_dtype(&self, options: &Self::Options, arg_dtypes: &[DType]) -> VortexResult<DType> {
        let input = &arg_dtypes[0];
        let Some(TimestampOptions { unit, tz: Some(_) }) = input
            .as_extension_opt()
            .and_then(|ext| ext.metadata_opt::<Timestamp>())
        else {
            vortex_bail!("Expected a timestamp with a time zone, got {input}");
        };

        let target = Timestamp::try_new_with_tz(
            *unit,
            Some(Arc::clone(&options.time_zone)),
            input.nullability(),
        )?;
        Ok(DType::Extension(target.erased()))
    }

    fn supports(&self, _supports: SupportsFn<'_>, options: &Self::Options, args: &[DType]) -> bool {
        match args {
            [_] => self.return_dtype(options, args).is_ok(),
            _ => false,
        }
    }

    fn execute(
        &self,
        options: &Self::Options,
        args: &dyn ExecutionArgs,
        ctx: &mut ExecutionCtx,
    ) -> VortexResult<ArrayRef> {
        let input = args.get(0)?;
        let DType::Extension(target) =
            self.return_dtype(options, std::slice::from_ref(input.dtype()))?
        else {
            vortex_panic!("`return_dtype` returns a timestamp dtype");
        };

        // A constant keeps its one stored instant, so the result stays constant.
        if let Some(scalar) = input.as_constant() {
            let output =
                Scalar::try_extension_ref(target, scalar.as_extension().to_storage_scalar())?;
            return Ok(ConstantArray::new(output, input.len()).into_array());
        }

        let input = input.execute::<ExtensionArray>(ctx)?;
        Ok(ExtensionArray::try_new(target, input.storage_array().clone())?.into_array())
    }

    fn is_strict(&self, _options: &Self::Options) -> bool {
        true
    }

    fn is_infallible(&self, _options: &Self::Options) -> bool {
        // Changing the zone keeps every stored instant, so no value can fail.
        true
    }
}

#[cfg(test)]
mod tests {
    use hegel::TestCase;
    use hegel::generators as gs;
    use rstest::rstest;
    use vortex_array::IntoArray;
    use vortex_array::VortexSessionExecute;
    use vortex_array::arrays::Dict;
    use vortex_array::arrays::DictArray;
    use vortex_array::arrays::ExtensionArray;
    use vortex_array::arrays::PrimitiveArray;
    use vortex_array::assert_arrays_eq;
    use vortex_array::dtype::DType;
    use vortex_array::dtype::Nullability;
    use vortex_array::dtype::extension::ExtDTypeRef;
    use vortex_array::optimizer::kernels::ArrayKernelsExt;
    use vortex_array::scalar_fn::ScalarFnVTableExt;
    use vortex_array::test_harness::ExpectedOutcome;
    use vortex_array::test_harness::assert_execution_paths;
    use vortex_buffer::buffer;
    use vortex_error::VortexExpect;
    use vortex_error::VortexResult;
    use vortex_expr::ArrayExprExt;
    use vortex_expr::Expression;
    use vortex_expr::proto::ExprSerializeProtoExt;
    use vortex_expr::root;
    use vortex_session::VortexSession;

    use super::ConvertTimeZone;
    use super::ConvertTimeZoneOptions;
    use crate::datetime::Date;
    use crate::datetime::TimeUnit;
    use crate::datetime::Timestamp;
    use crate::expr::convert_time_zone;
    use crate::tests::common::SESSION;
    use crate::tests::common::timestamp_array;

    fn zoned(zone: &str, nullability: Nullability) -> ExtDTypeRef {
        Timestamp::new_with_tz(TimeUnit::Seconds, Some(zone.into()), nullability).erased()
    }

    #[rstest]
    #[case::zoned(
        vec![DType::Extension(zoned("America/New_York", Nullability::NonNullable))],
        "UTC",
        true
    )]
    #[case::naive(
        vec![DType::Extension(
            Timestamp::new(TimeUnit::Seconds, Nullability::NonNullable).erased()
        )],
        "UTC",
        false
    )]
    #[case::invalid_zone(
        vec![DType::Extension(zoned("America/New_York", Nullability::NonNullable))],
        "Not/A/Timezone",
        false
    )]
    #[case::date(
        vec![DType::Extension(Date::new(TimeUnit::Days, Nullability::NonNullable).erased())],
        "UTC",
        false
    )]
    #[case::no_args(vec![], "UTC", false)]
    fn test_convert_time_zone_supports_zoned_timestamps(
        #[case] args: Vec<DType>,
        #[case] time_zone: &str,
        #[case] supported: bool,
    ) {
        let options = ConvertTimeZoneOptions {
            time_zone: time_zone.into(),
        };
        assert_eq!(
            SESSION
                .kernels()
                .supports(&ConvertTimeZone.bind(options), &args),
            supported
        );
    }

    fn check_convert_time_zone_roundtrip(tc: &TestCase) -> VortexResult<()> {
        const ZONES: [&str; 3] = ["UTC", "America/New_York", "Asia/Tokyo"];
        const UNITS: [TimeUnit; 4] = [
            TimeUnit::Nanoseconds,
            TimeUnit::Microseconds,
            TimeUnit::Milliseconds,
            TimeUnit::Seconds,
        ];

        let source_index = tc.draw(gs::integers::<usize>().max_value(ZONES.len() - 1));
        let target_offset = tc.draw(gs::integers::<usize>().max_value(ZONES.len() - 2)) + 1;
        let target_index = (source_index + target_offset) % ZONES.len();
        let source_zone = ZONES[source_index];
        let target_zone = ZONES[target_index];
        let unit = UNITS[tc.draw(gs::integers::<usize>().max_value(UNITS.len() - 1))];
        let len = tc.draw(gs::integers::<usize>().max_value(4));
        let nullable = tc.draw(gs::booleans());
        let has_nulls = nullable && tc.draw(gs::booleans());
        let nullability = if nullable {
            Nullability::Nullable
        } else {
            Nullability::NonNullable
        };
        let mut counts = Vec::with_capacity(len);
        for _ in 0..len {
            if has_nulls && tc.draw(gs::booleans()) {
                counts.push(None);
            } else {
                counts.push(Some(tc.draw(gs::integers::<i64>())));
            }
        }
        if has_nulls && !counts.is_empty() && !counts.iter().any(Option::is_none) {
            *counts.last_mut().expect("nonempty generated array") = None;
        }

        let input = timestamp_array(source_zone, unit, &counts, nullability)?;
        let expected_target = timestamp_array(target_zone, unit, &counts, nullability)?;
        let expected_source = timestamp_array(source_zone, unit, &counts, nullability)?;
        let to_target = Expression::from_proto(
            &convert_time_zone(root(), target_zone).serialize_proto()?,
            &SESSION,
        )?;
        let to_source = Expression::from_proto(
            &convert_time_zone(root(), source_zone).serialize_proto()?,
            &SESSION,
        )?;
        let mut ctx = SESSION.create_execution_ctx();

        assert_execution_paths(
            &[input.clone()],
            |inputs| inputs[0].clone().apply(&to_target),
            ExpectedOutcome::Array(expected_target),
            &mut ctx,
        );
        assert_execution_paths(
            &[input],
            |inputs| inputs[0].clone().apply(&to_target)?.apply(&to_source),
            ExpectedOutcome::Array(expected_source),
            &mut ctx,
        );
        Ok(())
    }

    #[hegel::test(test_cases = 100, print_blob = true)]
    fn test_convert_time_zone_roundtrips_preserved_instants(tc: TestCase) {
        check_convert_time_zone_roundtrip(&tc)
            .vortex_expect("converting timestamp zones must preserve stored instants");
    }

    #[test]
    fn test_convert_time_zone_pushes_into_dictionary_values() -> VortexResult<()> {
        // The null code needs a strict function, and the unused value `1` needs an infallible one.
        let input = DictArray::try_new(
            PrimitiveArray::from_option_iter([Some(0u8), None, Some(0)]).into_array(),
            ExtensionArray::try_new(
                zoned("America/New_York", Nullability::NonNullable),
                buffer![0i64, 1].into_array(),
            )?
            .into_array(),
        )?;
        let session = VortexSession::empty();
        crate::initialize(&session);
        let mut ctx = session.create_execution_ctx();

        let result = input
            .into_array()
            .apply(&convert_time_zone(root(), "UTC"))?
            .execute_until::<Dict>(&mut ctx)?;

        assert!(result.is::<Dict>());
        let expected = ExtensionArray::try_new(
            zoned("UTC", Nullability::Nullable),
            PrimitiveArray::from_option_iter([Some(0i64), None, Some(0)]).into_array(),
        )?;
        assert_arrays_eq!(result, expected.into_array(), &mut ctx);
        Ok(())
    }
}
