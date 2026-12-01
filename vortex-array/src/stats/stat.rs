// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

use std::fmt::Debug;
use std::fmt::Display;
use std::fmt::Formatter;

use enum_iterator::Sequence;
use enum_iterator::all;
use num_enum::IntoPrimitive;
use num_enum::TryFromPrimitive;
use vortex_error::VortexResult;
use vortex_session::VortexSession;
use vortex_session::registry::CachedId;

use crate::aggregate_fn::AggregateFnId;
use crate::aggregate_fn::AggregateFnRef;
use crate::aggregate_fn::EmptyOptions;
use crate::aggregate_fn::NumericalAggregateOpts;
use crate::aggregate_fn::session::AggregateFnSessionExt;
use crate::dtype::DType;
use crate::dtype::DecimalDType;
use crate::dtype::MAX_PRECISION;
use crate::dtype::Nullability::NonNullable;
use crate::dtype::Nullability::Nullable;
use crate::dtype::PType;
use crate::stats::LowerBound;
use crate::stats::Precision;
use crate::stats::StatType;
use crate::stats::UpperBound;

#[derive(
    Debug,
    Clone,
    Copy,
    PartialEq,
    Eq,
    PartialOrd,
    Ord,
    Hash,
    Sequence,
    IntoPrimitive,
    TryFromPrimitive,
)]
#[repr(u8)]
pub enum Stat {
    /// Whether all values are the same (nulls are not equal to other non-null values,
    /// so this is true iff all values are null or all values are the same non-null value)
    IsConstant = 0,
    /// Whether the non-null values in the array are sorted in ascending order (i.e., we skip nulls)
    /// This may later be extended to support descending order, but for now we only support ascending order.
    IsSorted = 1,
    /// Whether the non-null values in the array are strictly sorted in ascending order (i.e., sorted with no duplicates)
    /// This may later be extended to support descending order, but for now we only support ascending order.
    IsStrictSorted = 2,
    /// The maximum value in the array (ignoring nulls, unless all values are null)
    Max = 3,
    /// The minimum value in the array (ignoring nulls, unless all values are null)
    Min = 4,
    /// The sum of the non-null values of the array.
    Sum = 5,
    /// The number of null values in the array
    NullCount = 6,
    /// The uncompressed size of the array in bytes
    UncompressedSizeInBytes = 7,
    /// The number of NaN values in the array
    NaNCount = 8,
}

/// These structs allow the extraction of the bound from the `Precision` value.
/// They tie together the Stat and the StatBound, which allows the bound to be extracted.
pub struct Max;

pub struct Min;

pub struct Sum;

pub struct IsConstant;

pub struct IsSorted;

pub struct IsStrictSorted;

pub struct NullCount;

pub struct UncompressedSizeInBytes;

pub struct NaNCount;

impl StatType<bool> for IsConstant {
    type Bound = Precision<bool>;

    const STAT: Stat = Stat::IsConstant;
}

impl StatType<bool> for IsSorted {
    type Bound = Precision<bool>;

    const STAT: Stat = Stat::IsSorted;
}

impl StatType<bool> for IsStrictSorted {
    type Bound = Precision<bool>;

    const STAT: Stat = Stat::IsStrictSorted;
}

impl<T: PartialOrd + Clone> StatType<T> for NullCount {
    type Bound = UpperBound<T>;

    const STAT: Stat = Stat::NullCount;
}

impl<T: PartialOrd + Clone> StatType<T> for UncompressedSizeInBytes {
    type Bound = UpperBound<T>;

    const STAT: Stat = Stat::UncompressedSizeInBytes;
}

impl<T: PartialOrd + Clone + Debug> StatType<T> for Max {
    type Bound = UpperBound<T>;

    const STAT: Stat = Stat::Max;
}

impl<T: PartialOrd + Clone + Debug> StatType<T> for Min {
    type Bound = LowerBound<T>;

    const STAT: Stat = Stat::Min;
}

impl<T: PartialOrd + Clone + Debug> StatType<T> for Sum {
    type Bound = Precision<T>;

    const STAT: Stat = Stat::Sum;
}

impl<T: PartialOrd + Clone> StatType<T> for NaNCount {
    type Bound = UpperBound<T>;

    const STAT: Stat = Stat::NaNCount;
}

impl Stat {
    /// Whether the statistic is commutative (i.e., whether merging can be done independently of ordering)
    /// e.g., min/max are commutative, but is_sorted is not
    pub fn is_commutative(&self) -> bool {
        // NOTE: we prefer this syntax to force a compile error if we add a new stat
        match self {
            Self::IsConstant
            | Self::Max
            | Self::Min
            | Self::NullCount
            | Self::Sum
            | Self::NaNCount
            | Self::UncompressedSizeInBytes => true,
            Self::IsSorted | Self::IsStrictSorted => false,
        }
    }

    /// Whether the statistic has the same dtype as the array it's computed on
    pub fn has_same_dtype_as_array(&self) -> bool {
        matches!(self, Stat::Min | Stat::Max)
    }

    /// Return the [`DType`] of the statistic scalar assuming the array is of the given [`DType`].
    pub fn dtype(&self, data_type: &DType) -> Option<DType> {
        Some(match self {
            Self::IsConstant => DType::Bool(NonNullable),
            Self::IsSorted => DType::Bool(NonNullable),
            Self::IsStrictSorted => DType::Bool(NonNullable),
            Self::Max if matches!(data_type, DType::Null) => return None,
            Self::Max => data_type.clone(),
            Self::Min if matches!(data_type, DType::Null) => return None,
            Self::Min => data_type.clone(),
            Self::NullCount => DType::Primitive(PType::U64, NonNullable),
            Self::UncompressedSizeInBytes => {
                return supports_uncompressed_size_in_bytes(data_type)
                    .then_some(DType::Primitive(PType::U64, NonNullable));
            }
            Self::NaNCount => {
                return matches!(data_type, DType::Primitive(ptype, _) if ptype.is_float())
                    .then_some(DType::Primitive(PType::U64, NonNullable));
            }
            Self::Sum => return sum_return_dtype(data_type),
        })
    }

    /// The ID of the aggregate function that computes this statistic.
    pub fn aggregate_fn_id(&self) -> AggregateFnId {
        static IS_CONSTANT_ID: CachedId = CachedId::new("vortex.is_constant");
        static IS_SORTED_ID: CachedId = CachedId::new("vortex.is_sorted");
        static MAX_ID: CachedId = CachedId::new("vortex.max");
        static MIN_ID: CachedId = CachedId::new("vortex.min");
        static NULL_COUNT_ID: CachedId = CachedId::new("vortex.null_count");
        static UNCOMPRESSED_SIZE_IN_BYTES_ID: CachedId =
            CachedId::new("vortex.uncompressed_size_in_bytes");
        static SUM_ID: CachedId = CachedId::new("vortex.sum");
        static NAN_COUNT_ID: CachedId = CachedId::new("vortex.nan_count");

        **match self {
            Self::IsConstant => &IS_CONSTANT_ID,
            Self::IsSorted | Self::IsStrictSorted => &IS_SORTED_ID,
            Self::Max => &MAX_ID,
            Self::Min => &MIN_ID,
            Self::NullCount => &NULL_COUNT_ID,
            Self::UncompressedSizeInBytes => &UNCOMPRESSED_SIZE_IN_BYTES_ID,
            Self::Sum => &SUM_ID,
            Self::NaNCount => &NAN_COUNT_ID,
        }
    }

    /// The serialized options the aggregate function computing this statistic is bound to.
    ///
    /// Min/max/sum statistics skip NaN values, and `vortex.is_sorted` encodes `strict` as a single
    /// `0`/`1` byte.
    pub fn aggregate_fn_options(&self) -> Vec<u8> {
        self.aggregate_fn_options_slice().to_vec()
    }

    fn aggregate_fn_options_slice(&self) -> &'static [u8] {
        match self {
            Self::Max | Self::Min | Self::Sum => NumericalAggregateOpts::skip_nans_bytes(),
            Self::IsSorted => &[0],
            Self::IsStrictSorted => &[1],
            Self::IsConstant | Self::NullCount | Self::NaNCount | Self::UncompressedSizeInBytes => {
                &[]
            }
        }
    }

    /// Resolve the aggregate function computing this statistic from the session's registry.
    ///
    /// Returns `None` if no aggregate function with this statistic's ID is registered.
    pub fn resolve_aggregate_fn(
        &self,
        session: &VortexSession,
    ) -> VortexResult<Option<AggregateFnRef>> {
        session.aggregate_fns().resolve_bound(
            self.aggregate_fn_id(),
            self.aggregate_fn_options_slice(),
            session,
        )
    }

    /// Return the statistic represented by `aggregate_fn`, if it has a legacy stat slot.
    ///
    /// The aggregate must have this statistic's ID and options. Min/max/sum statistics skip NaN
    /// values, so NaN-including configurations of those aggregates have no stat slot. Sortedness
    /// and constancy have no stat slot.
    pub fn from_aggregate_fn(aggregate_fn: &AggregateFnRef) -> Option<Self> {
        let id = aggregate_fn.id();
        let stat = [
            Self::Min,
            Self::Max,
            Self::Sum,
            Self::NullCount,
            Self::NaNCount,
            Self::UncompressedSizeInBytes,
        ]
        .into_iter()
        .find(|stat| stat.aggregate_fn_id() == id)?;
        let options = aggregate_fn.options();
        let matches_options = match stat {
            Self::Min | Self::Max | Self::Sum => {
                match options.as_any().downcast_ref::<NumericalAggregateOpts>() {
                    Some(opts) => opts.skip_nans,
                    None => {
                        options.serialize().ok()??.as_slice() == stat.aggregate_fn_options_slice()
                    }
                }
            }
            Self::NullCount | Self::NaNCount | Self::UncompressedSizeInBytes => {
                if options.as_any().is::<EmptyOptions>() {
                    true
                } else {
                    options.serialize().ok()??.as_slice() == stat.aggregate_fn_options_slice()
                }
            }
            Self::IsConstant | Self::IsSorted | Self::IsStrictSorted => unreachable!(),
        };
        matches_options.then_some(stat)
    }

    pub fn name(&self) -> &str {
        match self {
            Self::IsConstant => "is_constant",
            Self::IsSorted => "is_sorted",
            Self::IsStrictSorted => "is_strict_sorted",
            Self::Max => "max",
            Self::Min => "min",
            Self::NullCount => "null_count",
            Self::UncompressedSizeInBytes => "uncompressed_size_in_bytes",
            Self::Sum => "sum",
            Self::NaNCount => "nan_count",
        }
    }

    pub fn all() -> impl Iterator<Item = Stat> {
        all::<Self>()
    }
}

impl Display for Stat {
    fn fmt(&self, f: &mut Formatter<'_>) -> std::fmt::Result {
        write!(f, "{}", self.name())
    }
}

// Both Spark and DataFusion use this heuristic.
// - https://github.com/apache/spark/blob/fcf636d9eb8d645c24be3db2d599aba2d7e2955a/sql/catalyst/src/main/scala/org/apache/spark/sql/catalyst/expressions/aggregate/Sum.scala#L66
// - https://github.com/apache/datafusion/blob/4153adf2c0f6e317ef476febfdc834208bd46622/datafusion/functions-aggregate/src/sum.rs#L188
/// Returns the decimal dtype a sum over `input` widens to.
pub fn sum_decimal_dtype(input: &DecimalDType) -> DecimalDType {
    DecimalDType::new(
        u8::min(MAX_PRECISION, input.precision() + 10),
        input.scale(),
    )
}

fn sum_return_dtype(input_dtype: &DType) -> Option<DType> {
    Some(match input_dtype {
        DType::Bool(_) => DType::Primitive(PType::U64, Nullable),
        DType::Primitive(ptype, _) => match ptype {
            PType::U8 | PType::U16 | PType::U32 | PType::U64 => {
                DType::Primitive(PType::U64, Nullable)
            }
            PType::I8 | PType::I16 | PType::I32 | PType::I64 => {
                DType::Primitive(PType::I64, Nullable)
            }
            // Float sums cannot overflow, but all-null floats still sum to null.
            PType::F16 | PType::F32 | PType::F64 => DType::Primitive(PType::F64, Nullable),
        },
        DType::Decimal(decimal_dtype, _) => {
            DType::Decimal(sum_decimal_dtype(decimal_dtype), Nullable)
        }
        _ => return None,
    })
}

fn supports_uncompressed_size_in_bytes(dtype: &DType) -> bool {
    match dtype {
        DType::FixedSizeBinary(..) => false,
        DType::Null
        | DType::Bool(_)
        | DType::Primitive(..)
        | DType::Decimal(..)
        | DType::Utf8(_)
        | DType::Binary(_) => true,
        DType::List(element_dtype, _) | DType::FixedSizeList(element_dtype, ..) => {
            supports_uncompressed_size_in_bytes(element_dtype)
        }
        DType::Map(map_dtype, _) => {
            supports_uncompressed_size_in_bytes(&map_dtype.key_dtype())
                && supports_uncompressed_size_in_bytes(&map_dtype.value_dtype())
        }
        DType::Struct(fields, _) => fields
            .fields()
            .all(|field| supports_uncompressed_size_in_bytes(&field)),
        DType::Union(variants, _) => variants
            .variants()
            .all(|variant| supports_uncompressed_size_in_bytes(&variant)),
        DType::Variant(_) => false,
        DType::Extension(ext_dtype) => {
            supports_uncompressed_size_in_bytes(ext_dtype.storage_dtype())
        }
    }
}

#[cfg(test)]
mod test {
    use std::sync::LazyLock;

    use enum_iterator::all;
    use vortex_session::VortexSession;

    use crate::VortexSessionExecute;
    use crate::arrays::PrimitiveArray;
    use crate::stats::Stat;

    static SESSION: LazyLock<VortexSession> = LazyLock::new(VortexSession::empty);

    #[test]
    fn min_of_nulls_is_not_panic() {
        let min = PrimitiveArray::from_option_iter::<i32, _>([None, None, None, None])
            .statistics()
            .compute_as::<i64>(Stat::Min, &mut SESSION.create_execution_ctx());

        assert_eq!(min, None);
    }

    #[test]
    fn has_same_dtype_as_array() {
        assert!(Stat::Min.has_same_dtype_as_array());
        assert!(Stat::Max.has_same_dtype_as_array());
        for stat in all::<Stat>().filter(|s| !matches!(s, Stat::Min | Stat::Max)) {
            assert!(!stat.has_same_dtype_as_array());
        }
    }
}
