// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

package dev.vortex.jni;

/** JNI boundary for {@link dev.vortex.api.Expression}. */
public final class NativeExpression {
    static {
        NativeLoader.loadJni();
    }

    private NativeExpression() {}

    public static native long root();

    public static native long rowIdx();

    public static native long getItem(String fieldName, long childPointer);

    public static native long select(String[] fieldNames, long childPointer);

    public static native long pack(String[] fieldNames, long[] expressions, boolean nullable);

    public static native long merge(long[] expressions, byte duplicateHandling);

    public static native long and(long[] operandPointers);

    public static native long or(long[] operandPointers);

    public static native long binary(byte operator, long lhs, long rhs);

    public static native long compare(byte operator, byte floatOrder, long lhs, long rhs);

    public static native long spatial(byte function, long[] operands);

    public static native long not(long childPointer);

    public static native long isNull(long childPointer);

    public static native long isNotNull(long childPointer);

    public static native long mask(long childPointer, long maskPointer);

    public static native long like(long childPointer, long patternPointer, boolean negated, boolean caseInsensitive);

    public static native long dynamic(
            byte operator, byte floatOrder, long lhsPointer, long dynamicValuePointer, boolean defaultResult);

    public static native long dynamicValueCreate(long prototypePointer);

    public static native long variantGet(long childPointer, String[] fields, long[] indexes);

    public static native void dynamicValueSet(long dynamicValuePointer, long literalPointer);

    public static native void dynamicValueFree(long dynamicValuePointer);

    public static native long between(
            long valuePointer, long lowerPointer, long upperPointer, boolean lowerStrict, boolean upperStrict);

    public static native long listContains(long listPointer, long needlePointer, byte floatOrder);

    public static native long inList(long valuePointer, long listPointer, byte floatOrder);

    public static native long literalBool(boolean value, boolean isNull);

    public static native long literalI8(byte value, boolean isNull);

    public static native long literalI16(short value, boolean isNull);

    public static native long literalI32(int value, boolean isNull);

    public static native long literalI64(long value, boolean isNull);

    public static native long literalU8(byte bits, boolean isNull);

    public static native long literalU16(short bits, boolean isNull);

    public static native long literalU32(int bits, boolean isNull);

    public static native long literalU64(long bits, boolean isNull);

    public static native long literalF16(float value, boolean isNull);

    public static native long literalF32(float value, boolean isNull);

    public static native long literalF64(double value, boolean isNull);

    public static native long literalString(String value);

    public static native long literalBinary(byte[] value);

    public static native long literalDecimal(byte[] unscaledBigEndian, int precision, int scale, boolean isNull);

    public static native long literalDate(long value, byte timeUnitTag, boolean isNull);

    public static native long literalTimestamp(long value, byte timeUnitTag, String timezone, boolean isNull);

    public static native long literalTime(long value, byte timeUnitTag, boolean isNull);

    public static native long literalUuid(byte[] bigEndianBytes, boolean isNull);

    public static native long literalGeometry(byte[] wkb);

    public static native long literalGeometryWithCrs(byte[] wkb, String crs);

    public static native long literalNull(byte dtypeTag);

    public static native long literalList(
            long[] elementPointers, long elementTypePointer, boolean elementsNullable, boolean isNull);

    public static native long literalListBool(
            boolean[] values, long elementTypePointer, boolean elementsNullable, boolean withNull);

    public static native long literalListI8(
            byte[] values, long elementTypePointer, boolean elementsNullable, boolean withNull);

    public static native long literalListI16(
            short[] values, long elementTypePointer, boolean elementsNullable, boolean withNull);

    public static native long literalListI32(
            int[] values, long elementTypePointer, boolean elementsNullable, boolean withNull);

    public static native long literalListI64(
            long[] values, long elementTypePointer, boolean elementsNullable, boolean withNull);

    public static native long literalListF32(
            float[] values, long elementTypePointer, boolean elementsNullable, boolean withNull);

    public static native long literalListF64(
            double[] values, long elementTypePointer, boolean elementsNullable, boolean withNull);

    public static native long literalListUtf8(
            String[] values, long elementTypePointer, boolean elementsNullable, boolean withNull);

    public static native long literalFixedSizeList(
            long[] elementPointers, long elementTypePointer, boolean elementsNullable, int size, boolean isNull);

    public static native long literalStruct(String[] fieldNames, long[] fieldPointers, boolean isNull);

    public static native long literalMap(
            long[] keyPointers,
            long[] valuePointers,
            long keyTypePointer,
            long valueTypePointer,
            boolean valuesNullable,
            boolean isNull);

    public static native void free(long pointer);
}
