// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

package dev.vortex.spark;

import dev.vortex.relocated.org.apache.arrow.vector.VarBinaryVector;
import dev.vortex.relocated.org.apache.arrow.vector.complex.StructVector;
import dev.vortex.relocated.org.apache.arrow.vector.types.pojo.ArrowType;
import dev.vortex.relocated.org.apache.arrow.vector.types.pojo.Field;
import dev.vortex.relocated.org.apache.arrow.vector.types.pojo.FieldType;
import java.util.List;
import java.util.Map;
import java.util.Optional;
import org.apache.spark.sql.catalyst.expressions.SpecializedGetters;
import org.apache.spark.sql.catalyst.expressions.variant.VariantGet$;
import org.apache.spark.sql.execution.datasources.VariantMetadata$;
import org.apache.spark.sql.types.DataType;
import org.apache.spark.sql.types.VariantType$;
import org.apache.spark.sql.types.VariantType;
import org.apache.spark.unsafe.types.VariantVal;

/**
 * Spark's {@code VARIANT} type, which Spark 4 introduced, as Vortex stores it: Arrow's {@code arrow.parquet.variant}
 * extension, a struct of the binary {@code metadata} and {@code value} of each variant.
 *
 * <p>Spark 3.5 has no {@code VARIANT}, and its build carries a class of this name that supports none.
 */
public final class SparkVariants {
    /** The Arrow extension name Vortex reads as its variant type. */
    public static final String EXTENSION = "arrow.parquet.variant";

    private static final String EXTENSION_KEY = "ARROW:extension:name";

    private SparkVariants() {}

    /** Whether {@code dataType} is Spark's variant type. */
    public static boolean isVariant(DataType dataType) {
        return dataType instanceof VariantType;
    }

    /** Spark's variant type, when this Spark has one. */
    public static Optional<DataType> variantType() {
        return Optional.of(VariantType$.MODULE$);
    }

    /** Whether {@code field} is Arrow's variant extension. */
    public static boolean isVariant(Field field) {
        return EXTENSION.equals(field.getMetadata().get(EXTENSION_KEY));
    }

    /** The Arrow field holding a variant column named {@code name}. */
    public static Field arrowField(String name, boolean nullable) {
        // A null variant keeps empty parts, so the parts themselves are never null.
        List<Field> children = List.of(
                new Field("metadata", FieldType.notNullable(new ArrowType.Binary()), null),
                new Field("value", FieldType.notNullable(new ArrowType.Binary()), null));
        return new Field(
                name, new FieldType(nullable, new ArrowType.Struct(), null, Map.of(EXTENSION_KEY, EXTENSION)), children);
    }

    /** Writes the variant at {@code ordinal} of {@code row} into row {@code index} of {@code vector}. */
    public static void write(StructVector vector, SpecializedGetters row, int ordinal, int index) {
        VariantVal variant = row.getVariant(ordinal);
        ((VarBinaryVector) vector.getChild("metadata")).setSafe(index, variant.getMetadata());
        ((VarBinaryVector) vector.getChild("value")).setSafe(index, variant.getValue());
        vector.setIndexDefined(index);
    }

    /** Marks row {@code index} of {@code vector} null, with empty, non-null parts. */
    public static void writeNull(StructVector vector, int index) {
        ((VarBinaryVector) vector.getChild("metadata")).setSafe(index, new byte[0]);
        ((VarBinaryVector) vector.getChild("value")).setSafe(index, new byte[0]);
        vector.setNull(index);
    }
}
