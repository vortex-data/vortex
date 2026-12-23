// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

package dev.vortex.spark.read;

import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertTrue;

import dev.vortex.api.Expression;
import java.math.BigDecimal;
import java.sql.Date;
import java.sql.Timestamp;
import java.util.stream.IntStream;
import org.apache.spark.sql.sources.AlwaysFalse;
import org.apache.spark.sql.sources.AlwaysTrue;
import org.apache.spark.sql.sources.And;
import org.apache.spark.sql.sources.EqualNullSafe;
import org.apache.spark.sql.sources.EqualTo;
import org.apache.spark.sql.sources.Filter;
import org.apache.spark.sql.sources.GreaterThan;
import org.apache.spark.sql.sources.GreaterThanOrEqual;
import org.apache.spark.sql.sources.In;
import org.apache.spark.sql.sources.IsNotNull;
import org.apache.spark.sql.sources.IsNull;
import org.apache.spark.sql.sources.LessThan;
import org.apache.spark.sql.sources.LessThanOrEqual;
import org.apache.spark.sql.sources.Not;
import org.apache.spark.sql.sources.Or;
import org.apache.spark.sql.sources.StringContains;
import org.apache.spark.sql.sources.StringEndsWith;
import org.apache.spark.sql.sources.StringStartsWith;
import org.apache.spark.sql.types.DataTypes;
import org.apache.spark.sql.types.StructType;
import org.apache.spark.unsafe.types.UTF8String;
import org.junit.jupiter.api.Test;

final class SparkFilterToVortexExpressionTest {
    private static final StructType SCHEMA = new StructType()
            .add("id", DataTypes.IntegerType)
            .add("float", DataTypes.FloatType)
            .add("double", DataTypes.DoubleType)
            .add("date", DataTypes.DateType)
            .add("timestamp", DataTypes.TimestampType)
            .add("decimal", DataTypes.createDecimalType(10, 2))
            .add("binary", DataTypes.BinaryType)
            .add("name", DataTypes.StringType)
            .add("nested", new StructType().add("value", DataTypes.LongType));

    @Test
    void convertsExternalTemporalDecimalAndBinaryLiterals() {
        assertPushable(new EqualTo("date", Date.valueOf("2024-01-02")));
        assertPushable(new GreaterThan("timestamp", Timestamp.valueOf("2024-01-02 03:04:05.123456")));
        assertPushable(new EqualTo("decimal", new BigDecimal("123.45")));
        assertPushable(new EqualTo("binary", new byte[] {1, 2, 3}));
    }

    @Test
    void convertsNestedLogicalAndStringFilters() {
        assertPushable(new EqualTo("nested.value", 42L));
        assertPushable(new And(new GreaterThan("id", 1), new StringContains("name", "%literal_")));
        assertPushable(new In("id", new Object[] {1, 2, null}));
    }

    @Test
    void convertsNullSafeEqualityAndNegation() {
        assertPushable(new EqualNullSafe("id", null));
        assertPushable(new EqualNullSafe("id", 7));
        assertPushable(new Not(new EqualTo("id", 7)));
        assertPushable(new IsNull("name"));
        assertPushable(new IsNotNull("name"));
    }

    @Test
    void convertsInListsHoldingNulls() {
        // The nulls stay in the native set, so a non-match is null under NOT as well, as in SQL.
        assertPushable(new In("id", new Object[] {1, null}));
        assertPushable(new Not(new In("id", new Object[] {1, null})));
        assertPushable(new In("id", new Object[] {null}));
        assertPushable(new In("name", new Object[] {"a", "b", "c"}));
    }

    @Test
    void convertsLongStringInListsOfEveryStringType() {
        Object[] values = IntStream.range(0, 1000).mapToObj(n -> "key-" + n).toArray();
        values[1] = UTF8String.fromString("key-1");
        values[2] = null;
        assertPushable(new In("name", values));
        values[3] = 3;
        assertFalse(SparkFilterToVortexExpression.isPushable(new In("name", values), SCHEMA));
    }

    @Test
    void leavesTheConvertedFilterOpen() {
        Object[] names = IntStream.range(0, 1000).mapToObj(n -> "key-" + n).toArray();
        Filter[] filters = {
            new AlwaysTrue(),
            new AlwaysFalse(),
            new And(new GreaterThan("id", 1), new LessThan("nested.value", 9L)),
            new Or(new GreaterThanOrEqual("double", 1.0), new LessThanOrEqual("float", 2.0f)),
            new Not(new In("name", names)),
            new IsNull("name"),
            new IsNotNull("name"),
            new EqualNullSafe("id", null),
            new EqualNullSafe("id", 7),
            new In("name", names),
            new In("name", new Object[] {"a", "b", null}),
            new In("name", new Object[] {"a", "b"}),
            new In("id", IntStream.range(0, 100).boxed().toArray()),
            new In("id", new Object[] {7}),
            new In("id", new Object[0]),
            new In("name", new Object[0]),
            new StringStartsWith("name", "a"),
            new StringEndsWith("name", "a"),
            new StringContains("name", "a"),
        };
        for (Filter filter : filters) {
            try (Expression converted = SparkFilterToVortexExpression.convert(new Filter[] {filter}, SCHEMA)
                    .orElseThrow()) {
                // Throws if converted is closed.
                Expression.not(converted).close();
            }
        }
    }

    @Test
    void convertsTheSupportedFiltersOfAConjunction() {
        Filter supported = new EqualTo("id", 7);
        Filter unsupported = new EqualTo("missing", 7);
        assertTrue(SparkFilterToVortexExpression.convert(new Filter[] {unsupported}, SCHEMA)
                .isEmpty());
        try (Expression converted = SparkFilterToVortexExpression.convert(
                        new Filter[] {supported, unsupported, new IsNotNull("name")}, SCHEMA)
                .orElseThrow()) {
            Expression.not(converted).close();
        }
    }

    @Test
    void rejectsDecimalLiteralsThatCannotHoldTheirScale() {
        // The column keeps two decimal places, so a third would be lost in the conversion.
        assertFalse(SparkFilterToVortexExpression.isPushable(new EqualTo("decimal", new BigDecimal("1.005")), SCHEMA));
        assertPushable(new EqualTo("decimal", new BigDecimal("1.00")));
    }

    @Test
    void convertsFloatingPointComparisonsWithSparkSemantics() {
        // Float comparisons push down in Spark's compare mode, where -0.0 equals 0.0 and all NaN values are equal.
        assertPushable(new EqualTo("float", 0.0f));
        assertPushable(new GreaterThan("double", 0.0));
        assertPushable(new EqualNullSafe("double", Double.NaN));
        assertPushable(new In("double", new Object[] {0.0, 1.0}));
        assertPushable(new In("float", new Object[] {0.0f, null}));
        assertPushable(new IsNull("double"));
    }

    @Test
    void rejectsAPartlyConvertibleConjunctionAndDisjunction() {
        assertFalse(SparkFilterToVortexExpression.isPushable(
                new And(new GreaterThan("id", 1), new EqualTo("missing", 2)), SCHEMA));
        assertFalse(SparkFilterToVortexExpression.isPushable(
                new Or(new GreaterThan("id", 1), new EqualTo("missing", 2)), SCHEMA));
    }

    @Test
    void rejectsStringMatchesOnNonStringColumns() {
        assertFalse(SparkFilterToVortexExpression.isPushable(new StringContains("id", "1"), SCHEMA));
        assertFalse(SparkFilterToVortexExpression.isPushable(new StringStartsWith("id", "1"), SCHEMA));
    }

    @Test
    void rejectsMissingColumnsAndMismatchedLiteralTypes() {
        assertFalse(SparkFilterToVortexExpression.isPushable(new EqualTo("missing", 1), SCHEMA));
        assertFalse(SparkFilterToVortexExpression.isPushable(new EqualTo("id", "one"), SCHEMA));
        assertFalse(SparkFilterToVortexExpression.isPushable(new EqualTo("id", null), SCHEMA));
    }

    private static void assertPushable(Filter filter) {
        assertTrue(SparkFilterToVortexExpression.isPushable(filter, SCHEMA));
    }
}
