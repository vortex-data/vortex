// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

package dev.vortex.api;

import dev.vortex.VortexCleaner;
import dev.vortex.jni.NativeExpression;
import java.lang.ref.Reference;
import java.math.BigInteger;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.util.Arrays;
import java.util.Objects;
import java.util.UUID;

/**
 * A Vortex expression node backed by a native pointer.
 *
 * <p>Expressions are composed via the static factories ({@link #root()}, {@link #getItem(String, Expression)}, etc.).
 * Each returned {@code Expression} owns its native pointer; the pointer is released automatically when the
 * {@code Expression} is no longer reachable. Passing an expression as an input to a builder does <em>not</em> transfer
 * ownership — the resulting expression is an independent copy on the native side.
 */
public final class Expression {
    /** Number of bytes in a UUID's big-endian representation. */
    private static final int UUID_BYTE_LEN = 16;

    private final long pointer;

    private Expression(long pointer) {
        if (pointer == 0 || pointer == -1) {
            throw new IllegalArgumentException("invalid expression pointer");
        }
        this.pointer = pointer;
        VortexCleaner.register(this, () -> NativeExpression.free(pointer));
    }

    long nativePointer() {
        return pointer;
    }

    /** The root expression: applying it to an array yields the array itself. */
    public static Expression root() {
        return new Expression(NativeExpression.root());
    }

    /**
     * The row-index expression. When evaluated as part of a Vortex scan it yields, as a non-nullable {@code u64}, each
     * row's index in the file <em>before</em> filtering: the index is assigned to the unfiltered rows, so filtered-out
     * rows leave gaps and the surviving rows keep their original positions rather than being renumbered. It cannot be
     * evaluated outside of a scan.
     */
    public static Expression rowIdx() {
        return new Expression(NativeExpression.rowIdx());
    }

    /** Access a named field from a struct expression. */
    public static Expression getItem(String fieldName, Expression child) {
        try {
            return new Expression(NativeExpression.getItem(fieldName, child.nativePointer()));
        } finally {
            Reference.reachabilityFence(child);
        }
    }

    /** Shortcut for {@code getItem(fieldName, root())}. */
    public static Expression column(String fieldName) {
        return getItem(fieldName, root());
    }

    /**
     * Access a nested field by walking {@code fieldNames} starting from the root of the array. With a single name this
     * is equivalent to {@link #column(String)}.
     */
    public static Expression column(String[] fieldNames) {
        if (fieldNames.length <= 0) {
            throw new IllegalArgumentException("column requires at least one field name");
        }
        Expression expr = root();
        for (String name : fieldNames) {
            expr = getItem(name, expr);
        }
        return expr;
    }

    /** Project a subset of fields out of a struct expression. */
    public static Expression select(String[] fieldNames, Expression child) {
        try {
            return new Expression(NativeExpression.select(fieldNames, child.nativePointer()));
        } finally {
            Reference.reachabilityFence(child);
        }
    }

    /** Creates an expression that packs values into a struct with named fields. */
    public static Expression pack(String[] fieldNames, Expression[] expressions, boolean nullable) {
        try {
            return new Expression(NativeExpression.pack(fieldNames, nativePointers(expressions), nullable));
        } finally {
            Reference.reachabilityFence(expressions);
        }
    }

    /**
     * Merge struct expressions into a single struct, combining their fields in order.
     *
     * <p>Every input must evaluate to a non-nullable struct. When the same field name appears in more than one input,
     * {@code duplicateHandling} decides the result. Fields are <em>not</em> merged recursively — a later field replaces
     * an earlier one with the same name. Merging zero expressions yields an empty struct.
     */
    public static Expression merge(DuplicateHandling duplicateHandling, Expression... expressions) {
        try {
            return new Expression(NativeExpression.merge(nativePointers(expressions), duplicateHandling.tag()));
        } finally {
            Reference.reachabilityFence(expressions);
        }
    }

    /**
     * Merge struct expressions, failing if any field name is duplicated. Equivalent to {@link #merge(DuplicateHandling,
     * Expression...)} with {@link DuplicateHandling#ERROR}.
     */
    public static Expression merge(Expression... expressions) {
        return merge(DuplicateHandling.ERROR, expressions);
    }

    /** Logical AND. Requires at least one operand. */
    public static Expression and(Expression... operands) {
        if (operands.length <= 0) {
            throw new IllegalArgumentException("and requires at least one operand");
        }
        try {
            return new Expression(NativeExpression.and(nativePointers(operands)));
        } finally {
            Reference.reachabilityFence(operands);
        }
    }

    /** Logical OR. Requires at least one operand. */
    public static Expression or(Expression... operands) {
        if (operands.length <= 0) {
            throw new IllegalArgumentException("or requires at least one operand");
        }
        try {
            return new Expression(NativeExpression.or(nativePointers(operands)));
        } finally {
            Reference.reachabilityFence(operands);
        }
    }

    public static Expression binary(BinaryOp op, Expression lhs, Expression rhs) {
        try {
            return new Expression(NativeExpression.binary(op.code(), lhs.nativePointer(), rhs.nativePointer()));
        } finally {
            Reference.reachabilityFence(lhs);
            Reference.reachabilityFence(rhs);
        }
    }

    /**
     * Compare {@code lhs} with {@code rhs}, ordering floats in {@code order}.
     *
     * <p>{@link #binary(BinaryOp, Expression, Expression)} orders floats in {@link FloatOrder#TOTAL_ORDER}. A query
     * engine that pushes a float comparison down must use its own semantics, for example {@link FloatOrder#CANONICAL}
     * for Spark; otherwise the scan can drop rows.
     */
    public static Expression compare(BinaryOp op, FloatOrder order, Expression lhs, Expression rhs) {
        if (!op.isComparison()) {
            throw new IllegalArgumentException(String.format("%s is not a comparison operator", op));
        }
        Objects.requireNonNull(order, "order");
        try {
            return new Expression(
                    NativeExpression.compare(op.code(), order.code(), lhs.nativePointer(), rhs.nativePointer()));
        } finally {
            Reference.reachabilityFence(lhs);
            Reference.reachabilityFence(rhs);
        }
    }

    /**
     * Apply a spatial function to native geometry operands, each a column or a geometry literal (see
     * {@link #literalGeometry(byte[])}). The number of operands must match the function's arity.
     */
    public static Expression spatial(SpatialFunction function, Expression... operands) {
        if (operands.length != function.arity()) {
            throw new IllegalArgumentException(
                    String.format("%s takes %s operands, got %s", function, function.arity(), operands.length));
        }
        try {
            return new Expression(NativeExpression.spatial(function.code(), nativePointers(operands)));
        } finally {
            Reference.reachabilityFence(operands);
        }
    }

    public static Expression not(Expression child) {
        try {
            return new Expression(NativeExpression.not(child.nativePointer()));
        } finally {
            Reference.reachabilityFence(child);
        }
    }

    public static Expression isNull(Expression child) {
        try {
            return new Expression(NativeExpression.isNull(child.nativePointer()));
        } finally {
            Reference.reachabilityFence(child);
        }
    }

    public static Expression isNotNull(Expression child) {
        try {
            return new Expression(NativeExpression.isNotNull(child.nativePointer()));
        } finally {
            Reference.reachabilityFence(child);
        }
    }

    /**
     * Null out {@code child} wherever {@code mask} is false, keeping its value where {@code mask} is true. The mask
     * must be a non-nullable boolean.
     */
    public static Expression mask(Expression child, Expression mask) {
        try {
            return new Expression(NativeExpression.mask(child.nativePointer(), mask.nativePointer()));
        } finally {
            Reference.reachabilityFence(child);
            Reference.reachabilityFence(mask);
        }
    }

    /**
     * SQL {@code LIKE} pattern match.
     *
     * @param negated whether to invert the result (i.e. {@code NOT LIKE})
     * @param caseInsensitive whether to perform case-insensitive matching ({@code ILIKE})
     */
    public static Expression like(Expression child, Expression pattern, boolean negated, boolean caseInsensitive) {
        try {
            return new Expression(
                    NativeExpression.like(child.nativePointer(), pattern.nativePointer(), negated, caseInsensitive));
        } finally {
            Reference.reachabilityFence(child);
            Reference.reachabilityFence(pattern);
        }
    }

    /**
     * {@code value BETWEEN lower AND upper}.
     *
     * @param lowerStrict {@code true} for {@code lower < value}; {@code false} for {@code lower <= value}.
     * @param upperStrict {@code true} for {@code value < upper}; {@code false} for {@code value <= upper}.
     */
    public static Expression between(
            Expression value, Expression lower, Expression upper, boolean lowerStrict, boolean upperStrict) {
        try {
            return new Expression(NativeExpression.between(
                    value.nativePointer(), lower.nativePointer(), upper.nativePointer(), lowerStrict, upperStrict));
        } finally {
            Reference.reachabilityFence(value);
            Reference.reachabilityFence(lower);
            Reference.reachabilityFence(upper);
        }
    }

    /**
     * Whether the list {@code list} evaluates to contains {@code needle}, with Vortex's null rules: a null element
     * never matches anything, so a needle that matches no element is {@code false}. A null {@code needle} is null,
     * except against an empty list, where the result is {@code false}.
     *
     * <p>{@code list} must evaluate to a Vortex list whose element type matches {@code needle}'s type, ignoring
     * nullability. With a {@link #literalList(Expression, boolean, Expression...) list literal} on the left and a
     * column on the right this is a set-membership test that a constant-set kernel answers in one pass over the column,
     * however large the set.
     *
     * @see #listContains(Expression, Expression, boolean)
     * @see #in(Expression, Expression)
     */
    public static Expression listContains(Expression list, Expression needle) {
        return listContains(list, needle, /* sqlNullSemantics= */ false);
    }

    /**
     * {@link #listContains(Expression, Expression)} with a choice of null rules.
     *
     * @param sqlNullSemantics {@code false} for Vortex's rules, where a null element never matches; {@code true} for
     *     SQL's three-valued {@code IN}, where a null element is an unknown value, so a needle that matches no element
     *     is {@code null} rather than {@code false} whenever the list holds a null. A null needle is null, except
     *     against an empty list with Vortex's default rules, where the result is {@code false}.
     */
    public static Expression listContains(Expression list, Expression needle, boolean sqlNullSemantics) {
        return listContains(list, needle, sqlNullSemantics, FloatOrder.TOTAL_ORDER);
    }

    /**
     * {@link #listContains(Expression, Expression, boolean)} where the needle and the elements compare floats in
     * {@code order}. The lookup stays one pass over the needles, however large the list.
     */
    public static Expression listContains(
            Expression list, Expression needle, boolean sqlNullSemantics, FloatOrder order) {
        Objects.requireNonNull(order, "order");
        try {
            return new Expression(NativeExpression.listContains(
                    list.nativePointer(), needle.nativePointer(), sqlNullSemantics, order.code()));
        } finally {
            Reference.reachabilityFence(list);
            Reference.reachabilityFence(needle);
        }
    }

    /**
     * SQL {@code value IN (list)}: {@link #listContains(Expression, Expression, boolean)} with SQL null semantics and
     * the operands in SQL order. A null {@code value} is null, and so is a non-match against a list that holds a null;
     * both filter the row out of a scan.
     */
    public static Expression in(Expression value, Expression list) {
        return in(value, list, FloatOrder.TOTAL_ORDER);
    }

    /**
     * {@link #in(Expression, Expression)} where {@code value} and the elements compare floats in {@code order}, for
     * example {@link FloatOrder#CANONICAL}.
     */
    public static Expression in(Expression value, Expression list, FloatOrder order) {
        return listContains(list, value, /* sqlNullSemantics= */ true, order);
    }

    /**
     * SQL {@code value NOT IN (list)}: the negation of {@link #in(Expression, Expression)}. Under SQL's rules a null
     * {@code value}, or a list that holds a null, makes a non-match null rather than true, so such a row is never
     * admitted.
     */
    public static Expression notIn(Expression value, Expression list) {
        return not(in(value, list));
    }

    /**
     * {@code lhs <op> value}, a comparison against the current contents of {@code value}, which a running scan reads
     * every time it evaluates the comparison. Zone statistics prune against it as well, so tightening {@code value}
     * while a scan runs skips more of what is left to read, as a pushed-down {@code ORDER BY ... LIMIT} does.
     *
     * @param op a comparison: {@link BinaryOp#EQ}, {@link BinaryOp#NOT_EQ}, {@link BinaryOp#GT}, {@link BinaryOp#GTE},
     *     {@link BinaryOp#LT}, or {@link BinaryOp#LTE}
     * @param order the floating-point ordering of the query engine
     * @param defaultResult the result while {@code value} is unset
     */
    public static Expression dynamic(
            BinaryOp op, FloatOrder order, Expression lhs, DynamicValue value, boolean defaultResult) {
        try {
            return new Expression(NativeExpression.dynamic(
                    op.code(), order.code(), lhs.nativePointer(), value.nativePointer(), defaultResult));
        } finally {
            Reference.reachabilityFence(lhs);
            Reference.reachabilityFence(value);
        }
    }

    /**
     * The variant value at a path within each variant of {@code child}, or null where the path does not resolve. The
     * result stays a variant, so a caller casts it by its own rules.
     *
     * <p>The path is given element by element: {@code fields[i]} names an object field, or is null for the array
     * element at {@code indexes[i]}.
     */
    public static Expression variantGet(Expression child, String[] fields, long[] indexes) {
        if (fields.length != indexes.length) {
            throw new IllegalArgumentException("variant path fields and indexes must have equal length");
        }
        try {
            return new Expression(NativeExpression.variantGet(child.nativePointer(), fields, indexes));
        } finally {
            Reference.reachabilityFence(child);
        }
    }

    public static Expression literal(boolean value) {
        return new Expression(NativeExpression.literalBool(value, false));
    }

    public static Expression nullLiteralBool() {
        return new Expression(NativeExpression.literalBool(false, true));
    }

    public static Expression literal(byte value) {
        return new Expression(NativeExpression.literalI8(value, false));
    }

    public static Expression literal(short value) {
        return new Expression(NativeExpression.literalI16(value, false));
    }

    public static Expression literal(int value) {
        return new Expression(NativeExpression.literalI32(value, false));
    }

    public static Expression literal(long value) {
        return new Expression(NativeExpression.literalI64(value, false));
    }

    /** Create an unsigned 8-bit integer literal. {@code value} must be in {@code [0, 255]}. */
    public static Expression literalU8(int value) {
        if (value < 0 || value > 0xFF) {
            throw new IllegalArgumentException(String.format("u8 literal out of range: %s", value));
        }
        return new Expression(NativeExpression.literalU8((byte) value, false));
    }

    /** Create an unsigned 16-bit integer literal. {@code value} must be in {@code [0, 65535]}. */
    public static Expression literalU16(int value) {
        if (value < 0 || value > 0xFFFF) {
            throw new IllegalArgumentException(String.format("u16 literal out of range: %s", value));
        }
        return new Expression(NativeExpression.literalU16((short) value, false));
    }

    /** Create an unsigned 32-bit integer literal. {@code value} must be in {@code [0, 2^32 - 1]}. */
    public static Expression literalU32(long value) {
        if (value < 0 || value > 0xFFFF_FFFFL) {
            throw new IllegalArgumentException(String.format("u32 literal out of range: %s", value));
        }
        return new Expression(NativeExpression.literalU32((int) value, false));
    }

    /**
     * Create an unsigned 64-bit integer literal from its bit pattern, so values above {@link Long#MAX_VALUE} are passed
     * as negative longs (for example via {@link Long#parseUnsignedLong(String)}).
     */
    public static Expression literalU64(long bits) {
        return new Expression(NativeExpression.literalU64(bits, false));
    }

    /** Create an unsigned 64-bit integer literal. {@code value} must be in {@code [0, 2^64 - 1]}. */
    public static Expression literalU64(BigInteger value) {
        if (value == null) {
            throw new IllegalArgumentException("use nullLiteral(DType.U64) for a null u64 literal");
        }
        if (value.signum() < 0 || value.bitLength() > Long.SIZE) {
            throw new IllegalArgumentException(String.format("u64 literal out of range: %s", value));
        }
        return literalU64(value.longValue());
    }

    /** Create a half-precision float literal, rounding {@code value} to the nearest representable half. */
    public static Expression literalF16(float value) {
        return new Expression(NativeExpression.literalF16(value, false));
    }

    public static Expression literal(float value) {
        return new Expression(NativeExpression.literalF32(value, false));
    }

    public static Expression literal(double value) {
        return new Expression(NativeExpression.literalF64(value, false));
    }

    public static Expression literal(String value) {
        return new Expression(NativeExpression.literalString(value));
    }

    public static Expression literal(byte[] value) {
        if (value == null) {
            throw new IllegalArgumentException("use nullLiteral(DType.BINARY) for a null binary literal");
        }
        return new Expression(NativeExpression.literalBinary(value));
    }

    /**
     * Create a decimal literal from its unscaled two's-complement big-endian byte representation (i.e. the value
     * returned by {@link BigInteger#toByteArray()}).
     */
    public static Expression literalDecimal(BigInteger unscaledValue, int precision, int scale) {
        if (unscaledValue == null) {
            throw new IllegalArgumentException("unscaledValue must not be null");
        }
        return new Expression(NativeExpression.literalDecimal(unscaledValue.toByteArray(), precision, scale, false));
    }

    /** Create a null decimal literal with the specified precision and scale. */
    public static Expression nullLiteralDecimal(int precision, int scale) {
        return new Expression(NativeExpression.literalDecimal(new byte[] {0}, precision, scale, true));
    }

    /**
     * Create a Date literal. The {@code value} is the number of {@code unit} units since the Unix epoch.
     *
     * @param unit only {@link TimeUnit#DAYS} and {@link TimeUnit#MILLISECONDS} are valid for Date.
     */
    public static Expression literalDate(long value, TimeUnit unit) {
        return new Expression(NativeExpression.literalDate(value, unit.tag(), false));
    }

    /** Null Date literal. See {@link #literalDate(long, TimeUnit)} for the {@code unit} constraints. */
    public static Expression nullLiteralDate(TimeUnit unit) {
        return new Expression(NativeExpression.literalDate(0L, unit.tag(), true));
    }

    /**
     * Create a Timestamp literal. The {@code value} is the number of {@code unit} units since the Unix epoch.
     *
     * @param timezone optional IANA timezone identifier (e.g. {@code "UTC"}, {@code "America/Los_Angeles"}). Pass
     *     {@code null} for a local (zone-naive) timestamp.
     */
    public static Expression literalTimestamp(long value, TimeUnit unit, String timezone) {
        return new Expression(NativeExpression.literalTimestamp(value, unit.tag(), timezone, false));
    }

    /** Null Timestamp literal. See {@link #literalTimestamp(long, TimeUnit, String)} for parameter semantics. */
    public static Expression nullLiteralTimestamp(TimeUnit unit, String timezone) {
        return new Expression(NativeExpression.literalTimestamp(0L, unit.tag(), timezone, true));
    }

    /**
     * Create a Time (time-of-day) literal. The {@code value} is the number of {@code unit} units since midnight.
     *
     * @param unit any unit except {@link TimeUnit#DAYS}. {@link TimeUnit#SECONDS} and {@link TimeUnit#MILLISECONDS}
     *     values must fit in an {@code int}.
     */
    public static Expression literalTime(long value, TimeUnit unit) {
        return new Expression(NativeExpression.literalTime(value, unit.tag(), false));
    }

    /** Null Time literal. See {@link #literalTime(long, TimeUnit)} for the {@code unit} constraints. */
    public static Expression nullLiteralTime(TimeUnit unit) {
        return new Expression(NativeExpression.literalTime(0L, unit.tag(), true));
    }

    /**
     * Create a geometry literal from its OGC Well-Known Binary (WKB) encoding, for use with Vortex's spatial functions
     * and predicate pushdown over geometry columns.
     *
     * <p>The value is decoded into the native Vortex geometry type matching its kind: Point, LineString, Polygon,
     * MultiPoint, MultiLineString or MultiPolygon, in XY with no coordinate reference system. Geometry collections and
     * malformed WKB are rejected.
     */
    public static Expression literalGeometry(byte[] wkb) {
        if (wkb == null) {
            throw new IllegalArgumentException("geometry literal WKB must not be null");
        }
        return new Expression(NativeExpression.literalGeometry(wkb));
    }

    /**
     * Create a UUID literal, enabling predicate pushdown over UUID columns. The value is stored as its 16-byte
     * big-endian (network order) representation, matching Vortex's UUID extension type and Arrow's canonical UUID type.
     */
    public static Expression literal(UUID value) {
        if (value == null) {
            throw new IllegalArgumentException("use nullLiteralUuid() for a null UUID literal");
        }
        return literalUuid(uuidToBigEndianBytes(value));
    }

    /**
     * Create a UUID literal from its 16-byte big-endian (network order) representation, for example the bytes of
     * Arrow's canonical UUID type or a {@link UUID} serialized most-significant-bits first.
     *
     * @param bigEndianBytes exactly 16 bytes; use {@link #nullLiteralUuid()} for a null literal
     */
    public static Expression literalUuid(byte[] bigEndianBytes) {
        if (bigEndianBytes == null) {
            throw new IllegalArgumentException("use nullLiteralUuid() for a null UUID literal");
        }
        if (bigEndianBytes.length != UUID_BYTE_LEN) {
            throw new IllegalArgumentException(String.format(
                    "UUID literal must be exactly %s bytes, got %s", UUID_BYTE_LEN, bigEndianBytes.length));
        }
        return new Expression(NativeExpression.literalUuid(bigEndianBytes, false));
    }

    /** Create a null UUID literal. */
    public static Expression nullLiteralUuid() {
        return new Expression(NativeExpression.literalUuid(new byte[UUID_BYTE_LEN], true));
    }

    private static byte[] uuidToBigEndianBytes(UUID value) {
        return ByteBuffer.allocate(UUID_BYTE_LEN)
                .order(ByteOrder.BIG_ENDIAN)
                .putLong(value.getMostSignificantBits())
                .putLong(value.getLeastSignificantBits())
                .array();
    }

    /** Create a typed null literal of the given primitive {@link DType}. */
    public static Expression nullLiteral(DType dtype) {
        return new Expression(NativeExpression.literalNull(dtype.tag()));
    }

    /**
     * Create a list literal.
     *
     * <p>Composite literals are assembled from other literal expressions. The element dtype is the dtype of the
     * {@code elementType} literal (typically a typed null such as {@code nullLiteral(DType.I32)}) with nullability
     * {@code elementsNullable}, and every element, which must itself be a literal, is cast to it.
     */
    public static Expression literalList(Expression elementType, boolean elementsNullable, Expression... elements) {
        try {
            return new Expression(NativeExpression.literalList(
                    nativePointers(elements), elementType.nativePointer(), elementsNullable, false));
        } finally {
            Reference.reachabilityFence(elementType);
            Reference.reachabilityFence(elements);
        }
    }

    /**
     * List literal of 64-bit integers, each cast to the dtype of {@code elementType}, with a null element when
     * {@code withNull} is set. One native call builds the whole list, so a list of thousands of values, such as the
     * keys of a runtime join filter, costs no Java object per value.
     *
     * <p>The elements are nullable only when {@code withNull} is set. For a date, time or timestamp element type, each
     * value is a count of that type's unit, as in {@link #literalTimestamp(long, TimeUnit, String)}.
     */
    public static Expression literalLongList(Expression elementType, boolean withNull, long[] values) {
        try {
            return new Expression(
                    NativeExpression.literalListI64(values, elementType.nativePointer(), withNull, withNull));
        } finally {
            Reference.reachabilityFence(elementType);
        }
    }

    /** {@link #literalLongList(Expression, boolean, long[])} for booleans. */
    public static Expression literalBooleanList(Expression elementType, boolean withNull, boolean[] values) {
        try {
            return new Expression(
                    NativeExpression.literalListBool(values, elementType.nativePointer(), withNull, withNull));
        } finally {
            Reference.reachabilityFence(elementType);
        }
    }

    /** {@link #literalLongList(Expression, boolean, long[])} for 8-bit integers. */
    public static Expression literalByteList(Expression elementType, boolean withNull, byte[] values) {
        try {
            return new Expression(
                    NativeExpression.literalListI8(values, elementType.nativePointer(), withNull, withNull));
        } finally {
            Reference.reachabilityFence(elementType);
        }
    }

    /** {@link #literalLongList(Expression, boolean, long[])} for 16-bit integers. */
    public static Expression literalShortList(Expression elementType, boolean withNull, short[] values) {
        try {
            return new Expression(
                    NativeExpression.literalListI16(values, elementType.nativePointer(), withNull, withNull));
        } finally {
            Reference.reachabilityFence(elementType);
        }
    }

    /** {@link #literalLongList(Expression, boolean, long[])} for 32-bit integers. */
    public static Expression literalIntList(Expression elementType, boolean withNull, int[] values) {
        try {
            return new Expression(
                    NativeExpression.literalListI32(values, elementType.nativePointer(), withNull, withNull));
        } finally {
            Reference.reachabilityFence(elementType);
        }
    }

    /** {@link #literalLongList(Expression, boolean, long[])} for 32-bit floats. */
    public static Expression literalFloatList(Expression elementType, boolean withNull, float[] values) {
        try {
            return new Expression(
                    NativeExpression.literalListF32(values, elementType.nativePointer(), withNull, withNull));
        } finally {
            Reference.reachabilityFence(elementType);
        }
    }

    /** {@link #literalLongList(Expression, boolean, long[])} for 64-bit floats. */
    public static Expression literalDoubleList(Expression elementType, boolean withNull, double[] values) {
        try {
            return new Expression(
                    NativeExpression.literalListF64(values, elementType.nativePointer(), withNull, withNull));
        } finally {
            Reference.reachabilityFence(elementType);
        }
    }

    /** {@link #literalLongList(Expression, boolean, long[])} for strings. */
    public static Expression literalStringList(Expression elementType, boolean withNull, String[] values) {
        try {
            return new Expression(
                    NativeExpression.literalListUtf8(values, elementType.nativePointer(), withNull, withNull));
        } finally {
            Reference.reachabilityFence(elementType);
        }
    }

    /** Null list literal. See {@link #literalList(Expression, boolean, Expression...)} for the element dtype. */
    public static Expression nullLiteralList(Expression elementType, boolean elementsNullable) {
        try {
            return new Expression(
                    NativeExpression.literalList(new long[0], elementType.nativePointer(), elementsNullable, true));
        } finally {
            Reference.reachabilityFence(elementType);
        }
    }

    /**
     * Create a fixed-size list literal whose size is the number of {@code elements}. The element dtype follows
     * {@link #literalList(Expression, boolean, Expression...)}.
     */
    public static Expression literalFixedSizeList(
            Expression elementType, boolean elementsNullable, Expression... elements) {
        try {
            return new Expression(NativeExpression.literalFixedSizeList(
                    nativePointers(elements), elementType.nativePointer(), elementsNullable, elements.length, false));
        } finally {
            Reference.reachabilityFence(elementType);
            Reference.reachabilityFence(elements);
        }
    }

    /** Null fixed-size list literal of {@code size} elements. */
    public static Expression nullLiteralFixedSizeList(Expression elementType, boolean elementsNullable, int size) {
        if (size < 0) {
            throw new IllegalArgumentException(String.format("fixed-size list size must not be negative: %s", size));
        }
        try {
            return new Expression(NativeExpression.literalFixedSizeList(
                    new long[0], elementType.nativePointer(), elementsNullable, size, true));
        } finally {
            Reference.reachabilityFence(elementType);
        }
    }

    /** Create a struct literal. Each field must be a literal expression; its dtype becomes the field's dtype. */
    public static Expression literalStruct(String[] fieldNames, Expression[] fields) {
        if (fieldNames.length != fields.length) {
            throw new IllegalArgumentException(
                    String.format("struct literal has %s field names but %s fields", fieldNames.length, fields.length));
        }
        try {
            return new Expression(NativeExpression.literalStruct(fieldNames, nativePointers(fields), false));
        } finally {
            Reference.reachabilityFence(fields);
        }
    }

    /**
     * Create a null struct literal. {@code fieldTypes} are literals (typically typed nulls) whose dtypes become the
     * struct's field dtypes.
     */
    public static Expression nullLiteralStruct(String[] fieldNames, Expression[] fieldTypes) {
        if (fieldNames.length != fieldTypes.length) {
            throw new IllegalArgumentException(String.format(
                    "struct literal has %s field names but %s field types", fieldNames.length, fieldTypes.length));
        }
        try {
            return new Expression(NativeExpression.literalStruct(fieldNames, nativePointers(fieldTypes), true));
        } finally {
            Reference.reachabilityFence(fieldTypes);
        }
    }

    /**
     * Create a map literal from parallel arrays of literal keys and values.
     *
     * <p>Keys are cast to the non-nullable dtype of the {@code keyType} literal, and values to the dtype of the
     * {@code valueType} literal with nullability {@code valuesNullable}. Keys are not asserted to be sorted.
     */
    public static Expression literalMap(
            Expression keyType, Expression valueType, boolean valuesNullable, Expression[] keys, Expression[] values) {
        if (keys.length != values.length) {
            throw new IllegalArgumentException(
                    String.format("map literal has %s keys but %s values", keys.length, values.length));
        }
        try {
            return new Expression(NativeExpression.literalMap(
                    nativePointers(keys),
                    nativePointers(values),
                    keyType.nativePointer(),
                    valueType.nativePointer(),
                    valuesNullable,
                    false));
        } finally {
            Reference.reachabilityFence(keyType);
            Reference.reachabilityFence(valueType);
            Reference.reachabilityFence(keys);
            Reference.reachabilityFence(values);
        }
    }

    /** Null map literal. See {@link #literalMap} for how the key and value dtypes are derived. */
    public static Expression nullLiteralMap(Expression keyType, Expression valueType, boolean valuesNullable) {
        try {
            return new Expression(NativeExpression.literalMap(
                    new long[0],
                    new long[0],
                    keyType.nativePointer(),
                    valueType.nativePointer(),
                    valuesNullable,
                    true));
        } finally {
            Reference.reachabilityFence(keyType);
            Reference.reachabilityFence(valueType);
        }
    }

    private static long[] nativePointers(Expression[] exprs) {
        return Arrays.stream(exprs).mapToLong(Expression::nativePointer).toArray();
    }

    /** Binary operator codes; must match the Rust {@code parse_op} table. */
    public enum BinaryOp {
        EQ((byte) 0),
        NOT_EQ((byte) 1),
        GT((byte) 2),
        GTE((byte) 3),
        LT((byte) 4),
        LTE((byte) 5),
        AND((byte) 6),
        OR((byte) 7),
        ADD((byte) 8),
        SUB((byte) 9),
        MUL((byte) 10),
        DIV((byte) 11);

        private final byte code;

        BinaryOp(byte code) {
            this.code = code;
        }

        public byte code() {
            return code;
        }

        /** Whether this operator compares its operands. */
        public boolean isComparison() {
            return code <= LTE.code;
        }
    }

    /**
     * How a comparison orders floats; codes must match the Rust JNI table. Integer, decimal, boolean, and string
     * comparisons give the same result in each order.
     */
    public enum FloatOrder {
        /**
         * {@code -0.0 = +0.0}, and {@code NaN} values are ordered by sign and payload, as in Rust's
         * {@code f64::total_cmp}.
         */
        ZEROS_EQUAL((byte) 0),
        /**
         * {@code -0.0 = +0.0}, and all {@code NaN} values are equal and greater than all other values. Spark SQL uses
         * this order.
         */
        CANONICAL((byte) 1),
        /**
         * {@code -0.0 = +0.0}, and {@code NaN} is unordered, as in IEEE 754: each comparison is false, except
         * {@code !=}.
         */
        IEEE754((byte) 2),
        /**
         * The Vortex default: the total order over the bit patterns, as in Rust's {@code f64::total_cmp}, so
         * {@code -0.0 < +0.0}.
         */
        TOTAL_ORDER((byte) 3);

        private final byte code;

        FloatOrder(byte code) {
            this.code = code;
        }

        public byte code() {
            return code;
        }
    }

    /** Spatial functions over native geometries; codes must match the Rust {@code spatial} table. */
    public enum SpatialFunction {
        /** Planar area of each geometry; zero for points and line strings. */
        AREA((byte) 0, 1),
        /** Collect each list of homogeneous geometries into the matching multi-geometry. */
        COLLECT((byte) 1, 1),
        /** Whether the second geometry lies completely inside the first. */
        CONTAINS((byte) 2, 2),
        /** Convex hull of each multipoint, as a polygon. */
        CONVEX_HULL((byte) 3, 1),
        /** Planar (Euclidean) distance between two geometries. */
        DISTANCE((byte) 4, 2),
        /** Axis-aligned bounding box of each geometry. */
        ENVELOPE((byte) 5, 1),
        /** Whether two geometries intersect; boundary contact counts. */
        INTERSECTS((byte) 6, 2),
        /** Planar length of each lineal geometry. */
        LENGTH((byte) 7, 1),
        /** Line string from two points. */
        MAKE_LINE((byte) 8, 2);

        private final byte code;
        private final int arity;

        SpatialFunction(byte code, int arity) {
            this.code = code;
            this.arity = arity;
        }

        public byte code() {
            return code;
        }

        public int arity() {
            return arity;
        }
    }

    /**
     * Strategy for resolving duplicate field names in {@link #merge(DuplicateHandling, Expression...)}. Tag values must
     * match the Rust {@code parse_duplicate_handling} table.
     */
    public enum DuplicateHandling {
        /** When two structs share a field name, keep the value from the right-most (later) struct. */
        RIGHT_MOST((byte) 0),
        /** When two structs share a field name, fail with an error. */
        ERROR((byte) 1);

        private final byte tag;

        DuplicateHandling(byte tag) {
            this.tag = tag;
        }

        public byte tag() {
            return tag;
        }
    }

    /** Time units for Date/Time/Timestamp literals. Tag values must match the Rust {@code parse_time_unit} table. */
    public enum TimeUnit {
        NANOSECONDS((byte) 0),
        MICROSECONDS((byte) 1),
        MILLISECONDS((byte) 2),
        SECONDS((byte) 3),
        DAYS((byte) 4);

        private final byte tag;

        TimeUnit(byte tag) {
            this.tag = tag;
        }

        public byte tag() {
            return tag;
        }
    }

    /** Primitive {@link DType}s that can be used to construct typed null literals via {@link #nullLiteral(DType)}. */
    public enum DType {
        BOOL((byte) 0),
        I8((byte) 1),
        I16((byte) 2),
        I32((byte) 3),
        I64((byte) 4),
        F32((byte) 5),
        F64((byte) 6),
        UTF8((byte) 7),
        BINARY((byte) 8),
        U8((byte) 9),
        U16((byte) 10),
        U32((byte) 11),
        U64((byte) 12),
        F16((byte) 13);

        private final byte tag;

        DType(byte tag) {
            this.tag = tag;
        }

        public byte tag() {
            return tag;
        }
    }
}
