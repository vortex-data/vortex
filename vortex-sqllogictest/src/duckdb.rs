// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

use std::process::Command;
use std::str::FromStr;
use std::sync::Arc;
use std::time::Duration;

use async_trait::async_trait;
use bigdecimal::BigDecimal;
use bigdecimal::RoundingMode;
use regex::RegexBuilder;
use sqllogictest::ColumnType;
use sqllogictest::DBOutput;
use sqllogictest::Normalizer;
use sqllogictest::runner::AsyncDB;
use vortex::error::VortexError;
use vortex::error::VortexExpect;
use vortex_duckdb::duckdb::Connection;
use vortex_duckdb::duckdb::Database;
use vortex_duckdb::duckdb::ExtractedValue;
use vortex_duckdb::duckdb::LogicalType;
use vortex_duckdb::duckdb::LogicalTypeRef;
use vortex_duckdb::duckdb::Value;
use vortex_duckdb::initialize;

#[derive(Debug, thiserror::Error)]
pub enum DuckDBTestError {
    #[error("Other: {0}")]
    Other(String),
    #[error("Vortex: {0}")]
    Vortex(#[from] VortexError),
}

#[derive(Debug, PartialEq, Eq, Clone)]
pub enum DuckDBColumnType {
    Boolean,
    DateTime,
    Integer,
    Float,
    Text,
    Timestamp,
    Another,
}

impl ColumnType for DuckDBColumnType {
    fn from_char(value: char) -> Option<Self> {
        match value {
            'B' => Some(Self::Boolean),
            'D' => Some(Self::DateTime),
            'I' => Some(Self::Integer),
            'P' => Some(Self::Timestamp),
            'R' => Some(Self::Float),
            'T' => Some(Self::Text),
            _ => Some(Self::Another),
        }
    }

    fn to_char(&self) -> char {
        match self {
            Self::Boolean => 'B',
            Self::DateTime => 'D',
            Self::Integer => 'I',
            Self::Timestamp => 'P',
            Self::Float => 'R',
            Self::Text => 'T',
            Self::Another => '?',
        }
    }
}

#[expect(clippy::ptr_arg)]
pub fn value_normalizer(s: &String) -> String {
    s.trim_end().to_string()
}

struct Inner {
    conn: Connection,
    _db: Database,
}

unsafe impl Sync for Inner {}

unsafe impl Send for Inner {}

pub struct DuckDB {
    inner: Arc<Inner>,
}

impl DuckDB {
    pub fn try_new(threads: Option<usize>) -> Result<Self, DuckDBTestError> {
        let threads = threads.map(|threads| threads.to_string());
        let mut options = vec![("async_threads", "1")];
        if let Some(threads) = &threads {
            options.push(("threads", threads.as_str()));
        }
        let db = Database::open_in_memory_with_config(&options)?;
        db.register_vortex_scan_replacement()?;
        initialize(&db)?;

        let conn = db.connect()?;

        Ok(Self {
            inner: Arc::new(Inner { conn, _db: db }),
        })
    }

    fn normalize_column_type(logical_type: &LogicalTypeRef) -> DuckDBColumnType {
        let type_id = logical_type.as_type_id();

        if type_id == LogicalType::int8().as_type_id()
            || type_id == LogicalType::int16().as_type_id()
            || type_id == LogicalType::int32().as_type_id()
            || type_id == LogicalType::int64().as_type_id()
            || type_id == LogicalType::int128().as_type_id()
            || type_id == LogicalType::uint8().as_type_id()
            || type_id == LogicalType::uint16().as_type_id()
            || type_id == LogicalType::uint32().as_type_id()
            || type_id == LogicalType::uint64().as_type_id()
            || type_id == LogicalType::uint128().as_type_id()
        {
            DuckDBColumnType::Integer
        } else if type_id == LogicalType::varchar().as_type_id() {
            DuckDBColumnType::Text
        } else if type_id == LogicalType::bool().as_type_id() {
            DuckDBColumnType::Boolean
        } else if type_id == LogicalType::float32().as_type_id()
            || type_id == LogicalType::float64().as_type_id()
            || logical_type.is_decimal()
        {
            DuckDBColumnType::Float
        } else if type_id == LogicalType::timestamp().as_type_id()
            || type_id == LogicalType::timestamp_tz().as_type_id()
        {
            DuckDBColumnType::Timestamp
        } else if type_id == LogicalType::date().as_type_id() {
            DuckDBColumnType::DateTime
        } else {
            DuckDBColumnType::Another
        }
    }
}

// Regex matching for output inspired by Duckdb's .test files. Rows joined
// by newline are matched against positive or negative match.
const REGEX_MARKER: &str = "<REGEX>:";
const NEG_REGEX_MARKER: &str = "<!REGEX>:";

/// Compiles `pattern` and tests it against `text`.
///
/// Returns `None` when the pattern fails to compile so callers can fail the
/// assertion. A malformed `<REGEX>` directive is a test authoring error; it
/// must not panic and abort the whole test binary.
fn try_regex_match(pattern: &str, text: &str) -> Option<bool> {
    match RegexBuilder::new(pattern)
        .dot_matches_new_line(true)
        .build()
    {
        Ok(regex) => Some(regex.is_match(text)),
        Err(e) => {
            eprintln!("invalid <REGEX> pattern '{pattern}': {e}");
            None
        }
    }
}

pub fn duckdb_validator(
    normalizer: Normalizer,
    actual: &[Vec<String>],
    expected: &[String],
) -> bool {
    let actual = actual
        .iter()
        .flat_map(|strings| {
            strings
                .join(" ")
                .trim_end()
                .split('\n')
                .map(|line| line.trim_end().to_string())
                .collect::<Vec<_>>()
        })
        .collect::<Vec<_>>();
    let expected = expected.iter().map(normalizer).collect::<Vec<_>>();

    if let [line] = expected.as_slice() {
        // An invalid pattern yields `None`, which fails validation regardless of
        // the marker direction (so a bad `<!REGEX>` cannot spuriously pass).
        if let Some(pattern) = line.strip_prefix(NEG_REGEX_MARKER) {
            return try_regex_match(pattern, &actual.join("\n")).is_some_and(|matched| !matched);
        }
        if let Some(pattern) = line.strip_prefix(REGEX_MARKER) {
            return try_regex_match(pattern, &actual.join("\n")).unwrap_or(false);
        }
    }

    actual.len() == expected.len()
        && actual
            .iter()
            .zip(expected.iter())
            .all(|(actual, expected)| line_matches(actual, expected))
}

/// Compares one output line value by value, see [`value_matches`].
fn line_matches(actual: &str, expected: &str) -> bool {
    let actual = actual.split(' ').collect::<Vec<_>>();
    let expected = expected.split(' ').collect::<Vec<_>>();

    actual.len() == expected.len()
        && actual
            .iter()
            .zip(expected.iter())
            .all(|(actual, expected)| value_matches(actual, expected))
}

/// Whether `actual` is equal to `expected`, is the same number at a different scale, or is the
/// same number with more fractional digits.
///
/// TPC-H and TPC-DS share their expected results between DataFusion and DuckDB. DataFusion
/// prints decimals at their full scale (`4.10`), while this adapter strips trailing zeros
/// (`4.1`). DataFusion also truncates decimal division and `avg`, where DuckDB calculates them
/// as `DOUBLE` and prints more fractional digits. Thus a DuckDB value with more fractional
/// digits than the expected value matches when it truncates to the expected value, ignoring the
/// expected value's trailing zeros (`96.075905…` matches `96.075900`).
fn value_matches(actual: &str, expected: &str) -> bool {
    if actual == expected {
        return true;
    }

    let (Ok(actual_number), Ok(expected_number)) =
        (BigDecimal::from_str(actual), BigDecimal::from_str(expected))
    else {
        return false;
    };
    if actual_number == expected_number {
        return true;
    }

    let truncated_scale = expected_number.normalized().fractional_digit_count();
    expected.contains('.')
        && truncated_scale > 0
        && actual_number.fractional_digit_count() > expected_number.fractional_digit_count()
        && actual_number.with_scale_round(truncated_scale, RoundingMode::Down) == expected_number
}

#[async_trait]
impl AsyncDB for DuckDB {
    type Error = DuckDBTestError;
    type ColumnType = DuckDBColumnType;

    async fn run(&mut self, sql: &str) -> Result<DBOutput<Self::ColumnType>, Self::Error> {
        let r = self.inner.conn.query(sql)?;

        if r.column_count() == 0 && r.row_count() == 0 {
            Ok(DBOutput::StatementComplete(0))
        } else {
            let mut types = Vec::default();
            let mut rows = Vec::default();

            for col_idx in 0..r.column_count() {
                let col_idx = usize::try_from(col_idx).map_err(VortexError::from)?;
                let dtype = r.column_type(col_idx);
                types.push(Self::normalize_column_type(&dtype));
            }

            for chunk in r.into_iter() {
                for row_idx in 0..chunk.len() {
                    let mut current_row = Vec::new();
                    for col_idx in 0..chunk.column_count() {
                        let vector = chunk.get_vector(col_idx);
                        match vector.get_value(row_idx, chunk.len()) {
                            Some(value) => current_row.push(ValueDisplayAdapter(value).to_string()),
                            None => {
                                current_row.push(Value::null(&vector.logical_type()).to_string())
                            }
                        }
                    }

                    rows.push(current_row);
                }
            }

            Ok(DBOutput::Rows { types, rows })
        }
    }

    async fn shutdown(&mut self) {}

    fn engine_name(&self) -> &str {
        "DuckDB"
    }

    async fn sleep(dur: Duration) {
        tokio::time::sleep(dur).await
    }

    async fn run_command(command: Command) -> std::io::Result<std::process::Output> {
        tokio::process::Command::from(command).output().await
    }
}

/// Rounds a floating-point value via BigDecimal to 12 decimal places,
/// matching the behavior of `big_decimal_to_str` from `datafusion_sqllogictest`.
fn big_decimal_to_str(value: BigDecimal) -> String {
    value.round(12).normalized().to_plain_string()
}

fn f32_to_str(value: f32) -> String {
    if value.is_nan() {
        "NaN".to_string()
    } else if value == f32::INFINITY {
        "Infinity".to_string()
    } else if value == f32::NEG_INFINITY {
        "-Infinity".to_string()
    } else {
        big_decimal_to_str(
            BigDecimal::from_str(&value.to_string())
                .ok()
                .vortex_expect("value can't be parsed to decimal"),
        )
    }
}

fn f64_to_str(value: f64) -> String {
    if value.is_nan() {
        "NaN".to_string()
    } else if value == f64::INFINITY {
        "Infinity".to_string()
    } else if value == f64::NEG_INFINITY {
        "-Infinity".to_string()
    } else {
        big_decimal_to_str(
            BigDecimal::from_str(&value.to_string())
                .ok()
                .vortex_expect("value can't be parsed to decimal"),
        )
    }
}

fn decimal_to_str(value: i128, scale: i8) -> String {
    let bd = BigDecimal::new(value.into(), scale as i64);
    big_decimal_to_str(bd)
}

fn varchar_to_str(value: &str) -> String {
    if value.is_empty() {
        "(empty)".to_string()
    } else {
        value.trim_end_matches('\n').replace('\0', "\\0")
    }
}

/// Adapter type to control how duckdb values are displayed.
/// Matches the behavior of `cell_to_string` from `datafusion_sqllogictest`.
struct ValueDisplayAdapter(Value);

impl std::fmt::Display for ValueDisplayAdapter {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self.0.extract() {
            ExtractedValue::Null => write!(f, "NULL"),
            ExtractedValue::TinyInt(v) => write!(f, "{v}"),
            ExtractedValue::SmallInt(v) => write!(f, "{v}"),
            ExtractedValue::Integer(v) => write!(f, "{v}"),
            ExtractedValue::BigInt(v) => write!(f, "{v}"),
            ExtractedValue::HugeInt(v) => write!(f, "{v}"),
            ExtractedValue::UTinyInt(v) => write!(f, "{v}"),
            ExtractedValue::USmallInt(v) => write!(f, "{v}"),
            ExtractedValue::UInteger(v) => write!(f, "{v}"),
            ExtractedValue::UBigInt(v) => write!(f, "{v}"),
            ExtractedValue::UHugeInt(v) => write!(f, "{v}"),
            ExtractedValue::Float(v) => write!(f, "{}", f32_to_str(v)),
            ExtractedValue::Double(v) => write!(f, "{}", f64_to_str(v)),
            ExtractedValue::Boolean(v) => write!(f, "{v}"),
            ExtractedValue::Varchar(s) => write!(f, "{}", varchar_to_str(s.as_str())),
            ExtractedValue::Decimal(_, scale, value) => {
                write!(f, "{}", decimal_to_str(value, scale))
            }
            // For types not specially handled by cell_to_string (dates, times, timestamps,
            // blobs, lists), delegate to DuckDB's native string representation.
            ExtractedValue::Blob(_)
            | ExtractedValue::Date(_)
            | ExtractedValue::Time(_)
            | ExtractedValue::TimeNs(_)
            | ExtractedValue::TimestampNs(_)
            | ExtractedValue::Timestamp(_)
            | ExtractedValue::TimestampMs(_)
            | ExtractedValue::TimestampS(_)
            | ExtractedValue::TimestampTz(_)
            | ExtractedValue::TimestampTzNs(_)
            | ExtractedValue::List(_)
            | ExtractedValue::Unsupported(_) => write!(f, "{}", self.0),
        }
    }
}

#[cfg(test)]
mod tests {
    use rstest::rstest;
    use vortex_duckdb::duckdb::LogicalType;
    use vortex_duckdb::duckdb::Value;

    use super::DuckDB;
    use super::DuckDBColumnType;
    use super::ValueDisplayAdapter;
    use super::duckdb_validator;
    use super::try_regex_match;

    fn display(value: Value) -> String {
        ValueDisplayAdapter(value).to_string()
    }

    #[rstest]
    #[case("foo", "foo", Some(true))]
    #[case("foo", "xfooy", Some(true))]
    #[case("foo", "bar", Some(false))]
    #[case("^foo$", "foo", Some(true))]
    #[case("^foo$", "xfoo", Some(false))]
    #[case("a.*b", "axxxb", Some(true))]
    #[case("a.*b", "a\nxx\nb", Some(true))]
    #[case("needle", "line1\nneedle here\nline3", Some(true))]
    #[case("missing", "line1\nline2\nline3", Some(false))]
    // An invalid pattern returns `None` instead of panicking.
    #[case("(unclosed", "anything", None)]
    fn test_try_regex_match(
        #[case] pattern: &str,
        #[case] text: &str,
        #[case] expected: Option<bool>,
    ) {
        assert_eq!(try_regex_match(pattern, text), expected);
    }

    #[rstest]
    #[case(LogicalType::int32(), DuckDBColumnType::Integer)]
    #[case(LogicalType::int64(), DuckDBColumnType::Integer)]
    #[case(LogicalType::uint32(), DuckDBColumnType::Integer)]
    #[case(LogicalType::uint64(), DuckDBColumnType::Integer)]
    #[case(LogicalType::int128(), DuckDBColumnType::Integer)]
    #[case(LogicalType::uint128(), DuckDBColumnType::Integer)]
    #[case(LogicalType::varchar(), DuckDBColumnType::Text)]
    #[case(LogicalType::bool(), DuckDBColumnType::Boolean)]
    #[case(LogicalType::float32(), DuckDBColumnType::Float)]
    #[case(LogicalType::float64(), DuckDBColumnType::Float)]
    #[case(LogicalType::date(), DuckDBColumnType::DateTime)]
    #[case(LogicalType::timestamp(), DuckDBColumnType::Timestamp)]
    #[case(LogicalType::timestamp_tz(), DuckDBColumnType::Timestamp)]
    fn test_normalize_column_type(
        #[case] logical_type: LogicalType,
        #[case] expected: DuckDBColumnType,
    ) {
        assert_eq!(DuckDB::normalize_column_type(&logical_type), expected);
    }

    #[test]
    fn validator_invalid_regex_pattern_fails_without_panicking() {
        let actual = vec![vec!["anything".to_string()]];
        // Both directions must fail (return false) on a malformed pattern.
        assert!(!duckdb_validator(
            identity,
            &actual,
            &["<REGEX>:(unclosed".to_string()]
        ));
        assert!(!duckdb_validator(
            identity,
            &actual,
            &["<!REGEX>:(unclosed".to_string()]
        ));
    }

    // clippy: Signature must match sqllogictest::Normalizer
    #[expect(clippy::ptr_arg)]
    fn identity(s: &String) -> String {
        s.clone()
    }

    #[test]
    fn validator_regex_directive_spans_multiple_lines() {
        let actual = vec![vec![
            "physical_plan".to_string(),
            "[\n  {\n    \"SELECT projections\": \"str\"\n  }\n]".to_string(),
        ]];

        assert!(duckdb_validator(
            identity,
            &actual,
            &["<REGEX>:physical_plan.*SELECT projections".to_string()]
        ));
        assert!(!duckdb_validator(
            identity,
            &actual,
            &["<REGEX>:NOT PRESENT".to_string()]
        ));

        assert!(duckdb_validator(
            identity,
            &actual,
            &["<!REGEX>:NOT PRESENT".to_string()]
        ));
        assert!(!duckdb_validator(
            identity,
            &actual,
            &["<!REGEX>:physical_plan.*SELECT projections".to_string()]
        ));
    }

    #[test]
    fn validator_without_marker_requires_exact_match() {
        let actual = vec![vec!["5".to_string()], vec!["3".to_string()]];
        assert!(duckdb_validator(
            identity,
            &actual,
            &["5".to_string(), "3".to_string()]
        ));
        assert!(!duckdb_validator(
            identity,
            &actual,
            &["5".to_string(), "2".to_string()]
        ));
    }

    #[rstest]
    #[case("25.537587116855", "25.537587", true)]
    #[case("-31.91907079646", "-31.91907", true)]
    #[case("104.161099446459", "104.161", true)]
    #[case("A F 0.050144597063 147790", "A F 0.050144 147790", true)]
    #[case("4.1", "4.10", true)]
    #[case("8622", "8622.00", true)]
    #[case("A 2888.4 21.8", "A 2888.40 21.800000", true)]
    #[case("96.075905070942", "96.075900", true)]
    #[case("10842.586666666666", "10842.586666", true)]
    #[case("-31.91907079646", "-31.919070", true)]
    #[case("4.11", "4.10", false)]
    #[case("96.075995", "96.075900", false)]
    #[case("4.593670124475", "4.593669", false)]
    #[case("1.9", "1", false)]
    #[case("12", "1", false)]
    #[case("0.5x", "0.5", false)]
    #[case("A F 0.05", "A F 0.05 1", false)]
    fn validator_allows_extra_fractional_digits(
        #[case] actual: &str,
        #[case] expected: &str,
        #[case] matches: bool,
    ) {
        let actual = vec![vec![actual.to_string()]];
        assert_eq!(
            duckdb_validator(identity, &actual, &[expected.to_string()]),
            matches
        );
    }

    #[test]
    fn test_null() {
        assert_eq!(display(Value::sql_null()), "NULL");
    }

    #[rstest]
    #[case(true, "true")]
    #[case(false, "false")]
    fn test_bool(#[case] input: bool, #[case] expected: &str) {
        assert_eq!(display(Value::from(input)), expected);
    }

    #[rstest]
    #[case(0i32, "0")]
    #[case(42i32, "42")]
    #[case(-1i32, "-1")]
    fn test_integer(#[case] input: i32, #[case] expected: &str) {
        assert_eq!(display(Value::from(input)), expected);
    }

    #[rstest]
    #[case(0i64, "0")]
    #[case(i64::MAX, "9223372036854775807")]
    #[case(i64::MIN, "-9223372036854775808")]
    fn test_bigint(#[case] input: i64, #[case] expected: &str) {
        assert_eq!(display(Value::from(input)), expected);
    }

    #[rstest]
    #[case(0.0f64, "0")]
    #[case(0.1, "0.1")]
    #[case(1.0 / 3.0, "0.333333333333")]
    #[case(f64::NAN, "NaN")]
    #[case(f64::INFINITY, "Infinity")]
    #[case(f64::NEG_INFINITY, "-Infinity")]
    #[case(-0.5, "-0.5")]
    fn test_double(#[case] input: f64, #[case] expected: &str) {
        assert_eq!(display(Value::from(input)), expected);
    }

    #[rstest]
    #[case(0.0f32, "0")]
    #[case(0.1f32, "0.1")]
    #[case(f32::NAN, "NaN")]
    #[case(f32::INFINITY, "Infinity")]
    #[case(f32::NEG_INFINITY, "-Infinity")]
    fn test_float(#[case] input: f32, #[case] expected: &str) {
        assert_eq!(display(Value::from(input)), expected);
    }

    #[rstest]
    #[case("hello", "hello")]
    #[case("", "(empty)")]
    #[case("trailing\n", "trailing")]
    fn test_varchar(#[case] input: &str, #[case] expected: &str) {
        assert_eq!(display(Value::from(input)), expected);
    }

    #[rstest]
    #[case(12345, 2, "123.45")]
    #[case(100, 0, "100")]
    #[case(1, 1, "0.1")]
    #[case(-12345, 2, "-123.45")]
    fn test_decimal(#[case] value: i128, #[case] scale: i8, #[case] expected: &str) {
        assert_eq!(display(Value::new_decimal(18, scale, value)), expected);
    }
}
