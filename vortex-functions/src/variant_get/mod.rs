// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

mod decimal;
mod lazy;
mod variant;

use std::fmt;
use std::fmt::Display;
use std::fmt::Formatter;
use std::sync::Arc;

use prost::Message;
use vortex_array::ArrayRef;
use vortex_array::ExecutionCtx;
use vortex_array::IntoArray;
use vortex_array::arrays::ScalarFnArray;
use vortex_array::arrays::Variant;
use vortex_array::arrays::VariantArray;
use vortex_array::arrays::variant::VariantArraySlotsExt;
use vortex_array::arrays::variant::decode_unshredded_storage;
use vortex_array::builders::VariantBuilder;
use vortex_array::builders::builder_with_capacity_in;
use vortex_array::dtype::DType;
use vortex_array::dtype::DecimalType;
use vortex_array::dtype::FieldName;
use vortex_array::dtype::Nullability;
use vortex_array::expr::BoundExpression;
use vortex_array::kernel::SupportsFn;
use vortex_array::proto::expr as pb;
use vortex_array::proto::expr::variant_path_element;
use vortex_array::scalar::DecimalValue;
use vortex_array::scalar::Scalar;
use vortex_array::scalar_fn::Arity;
use vortex_array::scalar_fn::ChildName;
use vortex_array::scalar_fn::EmptyOptions;
use vortex_array::scalar_fn::ExecutionArgs;
use vortex_array::scalar_fn::ReduceNode;
use vortex_array::scalar_fn::ScalarFnId;
use vortex_array::scalar_fn::ScalarFnVTable;
use vortex_array::scalar_fn::ScalarFnVTableExt;
use vortex_array::scalar_fn::builtin::cast::Cast;
use vortex_array::scalar_fn::builtin::get_item::GetItem;
use vortex_array::scalar_fn::builtin::mask::Mask;
use vortex_array::scalar_fn::display::ExprDisplay;
use vortex_array::scalar_fn::is_not_null_node;
use vortex_array::session::SessionRegisterExt;
use vortex_error::VortexResult;
use vortex_error::vortex_ensure;
use vortex_error::vortex_err;
use vortex_session::VortexSession;
use vortex_session::registry::CachedId;
use vortex_utils::aliases::StringEscape;

use self::decimal::parse_decimal;
use crate::variant_pack::VariantPack;

/// Registers [`VariantGet`] and its kernels.
pub(crate) fn initialize(session: &VortexSession) {
    session.register_scalar_fn(VariantGet);
    lazy::initialize(session);
    variant::initialize(session);
}

/// Extracts a field/index path from Variant values.
///
/// Missing paths, type mismatches while traversing, and failed casts produce nulls. Without a
/// requested dtype, results are returned as nullable Variant values; with one, results are cast to
/// that dtype with nullable nullability. Encodings may serve perfectly shredded paths directly,
/// but must fall back to the core Variant value for paths not represented by shredded storage.
#[derive(Clone)]
pub struct VariantGet;

/// Decodes the storage of an unshredded Variant `array` if `expr` extracts from it more than once,
/// as each `variant_get` would otherwise decode it again.
pub fn decode_for_repeated_extraction(
    array: ArrayRef,
    expr: &BoundExpression,
    ctx: &mut ExecutionCtx,
) -> VortexResult<ArrayRef> {
    if array.dtype().is_variant() && count_variant_gets(expr) > 1 {
        decode_unshredded_storage(array, ctx)
    } else {
        Ok(array)
    }
}

/// The number of `variant_get` calls in `expr`.
fn count_variant_gets(expr: &BoundExpression) -> usize {
    usize::from(expr.is::<VariantGet>())
        + expr
            .children()
            .iter()
            .map(count_variant_gets)
            .sum::<usize>()
}

impl VariantGet {
    /// Creates a lazy extraction from Variant `input`.
    ///
    /// # Errors
    ///
    /// Returns an error if `input` is not Variant data.
    pub fn try_new(input: ArrayRef, options: VariantGetOptions) -> VortexResult<ScalarFnArray> {
        ScalarFnArray::try_new(VariantGet.bind(options), [input])
    }
}

impl ScalarFnVTable for VariantGet {
    type Options = VariantGetOptions;

    fn id(&self) -> ScalarFnId {
        static ID: CachedId = CachedId::new("vortex.variant_get");
        *ID
    }

    fn serialize(&self, options: &Self::Options) -> VortexResult<Option<Vec<u8>>> {
        let path = options
            .path()
            .elements()
            .iter()
            .map(VariantPathElement::to_proto)
            .collect();
        let dtype = options.dtype().map(TryInto::try_into).transpose()?;

        Ok(Some(pb::VariantGetOpts { path, dtype }.encode_to_vec()))
    }

    fn deserialize(&self, metadata: &[u8], session: &VortexSession) -> VortexResult<Self::Options> {
        let opts = pb::VariantGetOpts::decode(metadata)?;
        let path = opts
            .path
            .into_iter()
            .map(VariantPathElement::from_proto)
            .collect::<VortexResult<_>>()?;
        let dtype = opts
            .dtype
            .as_ref()
            .map(|dtype| DType::from_proto(dtype, session))
            .transpose()?;

        Ok(VariantGetOptions::new(path, dtype))
    }

    fn arity(&self, _options: &Self::Options) -> Arity {
        Arity::Exact(1)
    }

    fn child_name(&self, _options: &Self::Options, child_idx: usize) -> ChildName {
        match child_idx {
            0 => ChildName::from("input"),
            _ => unreachable!("Invalid child index {child_idx} for VariantGet expression"),
        }
    }

    fn fmt_sql(
        &self,
        options: &Self::Options,
        expr: &dyn ExprDisplay,
        f: &mut Formatter<'_>,
    ) -> fmt::Result {
        write!(f, "variant_get(")?;
        Display::fmt(expr.display_child(0), f)?;
        let path = options.path().to_string();
        write!(f, ", \"{}\"", StringEscape(&path))?;
        if let Some(dtype) = options.dtype() {
            write!(f, ", {dtype}")?;
        }
        write!(f, ")")
    }

    fn return_dtype(&self, options: &Self::Options, arg_dtypes: &[DType]) -> VortexResult<DType> {
        let input_dtype = &arg_dtypes[0];
        vortex_ensure!(
            matches!(input_dtype, DType::Variant(_)),
            "VariantGet input must be Variant, found {input_dtype}"
        );

        // Missing paths, traversal mismatches, and cast failures all produce nulls.
        Ok(options
            .dtype()
            .map_or(DType::Variant(Nullability::Nullable), DType::as_nullable))
    }

    fn supports(&self, _supports: SupportsFn<'_>, options: &Self::Options, args: &[DType]) -> bool {
        matches!(args, [DType::Variant(_)]) && options.dtype().is_none_or(has_row_builder)
    }

    fn execute(
        &self,
        options: &Self::Options,
        args: &dyn ExecutionArgs,
        ctx: &mut ExecutionCtx,
    ) -> VortexResult<ArrayRef> {
        let input = args.get(0)?;
        // Missing paths, traversal mismatches, and cast failures all produce nulls.
        let dtype = options
            .dtype()
            .map_or(DType::Variant(Nullability::Nullable), DType::as_nullable);

        // Canonicalize other lazy inputs, such as a filter over a slice, one layer at a time until
        // a kernel applies.
        if !input.is::<Variant>() {
            let canonical = input.clone().execute::<VariantArray>(ctx)?;
            if !wraps_input(&canonical, &input) {
                return VariantGet::try_new(canonical.into_array(), options.clone())?
                    .into_array()
                    .execute::<ArrayRef>(ctx);
            }
        }

        if !dtype.is_variant() {
            let mut builder = builder_with_capacity_in(&dtype, input.len(), ctx.allocator());
            for idx in 0..input.len() {
                let scalar = input.execute_scalar(idx, ctx)?;
                let output = variant_get_scalar(&scalar, options, &dtype)?;
                builder.append_scalar(&output)?;
            }

            return Ok(builder.finish());
        }

        let mut builder = VariantBuilder::new(dtype.nullability());
        for idx in 0..input.len() {
            let scalar = input.execute_scalar(idx, ctx)?;
            builder.append_n_scalars(&variant_get_scalar(&scalar, options, &dtype)?, 1)?;
        }
        builder.finish_into_variant().map(IntoArray::into_array)
    }

    /// Reads a shredded path from the shredded child of a [`VariantPack`] input, leaving its
    /// core storage unread.
    fn reduce<T: ReduceNode>(&self, options: &Self::Options, node: &T) -> VortexResult<Option<T>> {
        let input = node.child(0);
        // A nullable parent masks the whole Variant. Push an infallible extraction below
        // the mask so the next reduction can use the shredded field and its zone maps.
        // For a complete pack with a non-nullable core and a nullable i32 field "a":
        //
        //   get_i32(mask(pack(core, fields), valid), "a")
        //   → mask(get_i32(pack(core, fields), "a"), valid)
        //   → mask(fields.a, valid)
        //
        // If "a" is absent from the schema, the inner get reads core instead. A fallible
        // extraction must stay above the mask to avoid errors on hidden rows.
        if input.scalar_fn().is_some_and(|f| f.is::<Mask>()) && self.is_infallible(options) {
            let value = node.new_node(VariantGet.bind(options.clone()), &[input.child(0)])?;
            return node
                .new_node(Mask.bind(EmptyOptions), &[value, input.child(1)])
                .map(Some);
        }
        let Some(pack) = input
            .scalar_fn()
            .and_then(|scalar_fn| scalar_fn.as_opt::<VariantPack>())
        else {
            return Ok(None);
        };
        let core = input.child(0);
        let mut current = input.child(1);
        if core.node_dtype()?.is_nullable() && !pack.shredded_is_masked() {
            current = node.new_node(
                Mask.bind(EmptyOptions),
                &[current, is_not_null_node(&core)?],
            )?;
        }
        let mut path = options.path().elements();
        // Whether `current` is below the shredded child itself. Only the shredded child can
        // have left values in the core storage, so only reading it needs it to be complete.
        let mut descended = false;

        loop {
            let dtype = current.node_dtype()?;
            match (&dtype, path.split_first()) {
                // A shredded Variant holds the rest of the path itself.
                (DType::Variant(_), _) if descended => {
                    let rest = VariantGetOptions::new(
                        VariantPath::new(path.iter().cloned()),
                        options.dtype().cloned(),
                    );
                    return node.new_node(VariantGet.bind(rest), &[current]).map(Some);
                }
                (DType::Struct(fields, _), Some((VariantPathElement::Field(name), rest))) => {
                    if fields.find(name.as_ref()).is_none() {
                        // A field that was not shredded is only in the core storage.
                        return if descended {
                            Ok(None)
                        } else {
                            node.new_node(VariantGet.bind(options.clone()), &[core])
                                .map(Some)
                        };
                    }
                    if !descended && !pack.complete() {
                        return Ok(None);
                    }
                    current = current.new_node(GetItem.bind(name.clone()), &[current.clone()])?;
                    path = rest;
                    descended = true;
                }
                // The end of the path at a typed value of the requested dtype. Only the top-level
                // nullability can be different. A nested field or element that the requested
                // dtype makes non-nullable turns a null value into a null row in `variant_get`,
                // but makes a cast fail.
                (dtype, None)
                    if options.dtype().is_some_and(|requested| {
                        !requested.is_variant() && dtype.as_nullable() == requested.as_nullable()
                    }) && (descended || pack.complete()) =>
                {
                    return node
                        .new_node(Cast.bind(node.node_dtype()?), &[current])
                        .map(Some);
                }
                _ => return Ok(None),
            }
        }
    }

    fn is_strict(&self, _options: &Self::Options) -> bool {
        true
    }

    fn is_infallible(&self, options: &Self::Options) -> bool {
        options.dtype().is_none_or(has_row_builder)
    }
}

/// Returns whether canonical only wraps input again, as constant canonicalizes
/// to a Variant array over itself
fn wraps_input(canonical: &VariantArray, input: &ArrayRef) -> bool {
    canonical.shredded().is_none() && canonical.core_storage().encoding_id() == input.encoding_id()
}

fn variant_get_scalar(
    scalar: &Scalar,
    options: &VariantGetOptions,
    output_dtype: &DType,
) -> VortexResult<Scalar> {
    let Some(value) = variant_path_scalar(scalar, options.path().elements())? else {
        return Ok(Scalar::null(output_dtype.clone()));
    };

    if options.dtype().is_none_or(DType::is_variant) {
        return Scalar::variant(value).cast(output_dtype);
    }

    if value.is_null() {
        return Ok(Scalar::null(output_dtype.clone()));
    }

    Ok(cast_variant_scalar(value, output_dtype)?
        .unwrap_or_else(|| Scalar::null(output_dtype.clone())))
}

fn cast_variant_scalar(value: Scalar, output_dtype: &DType) -> VortexResult<Option<Scalar>> {
    if value.is_null() {
        return Ok(None);
    }

    if output_dtype.is_variant() {
        let variant = if value.dtype().is_variant() {
            value
        } else {
            Scalar::variant(value)
        };
        return variant.cast(output_dtype).map(Some);
    }

    let Some(value) = variant_payload(value) else {
        return Ok(None);
    };

    if value.is_null() {
        return Ok(None);
    }

    if let DType::Struct(target_fields, _) = output_dtype {
        let Some(struct_scalar) = value.as_struct_opt() else {
            return Ok(None);
        };
        if struct_scalar.is_null() {
            return Ok(None);
        }
        let mut fields = Vec::with_capacity(target_fields.nfields());
        for (name, field_dtype) in target_fields.names().iter().zip(target_fields.fields()) {
            let field = match struct_scalar.field(name.as_ref()) {
                Some(field) => match cast_variant_scalar(field, &field_dtype)? {
                    Some(cast_field) => cast_field,
                    None if field_dtype.is_nullable() => Scalar::null(field_dtype),
                    None => return Ok(None),
                },
                None if field_dtype.is_nullable() => Scalar::null(field_dtype),
                None => return Ok(None),
            };
            fields.push(field);
        }
        return Ok(Some(Scalar::struct_(output_dtype.clone(), fields)));
    }

    if let DType::List(elem_dtype, _) = output_dtype {
        let Some(list_scalar) = value.as_list_opt() else {
            return Ok(None);
        };
        let Some(elements) = list_scalar.elements() else {
            return Ok(None);
        };
        let mut cast_elements = Vec::with_capacity(elements.len());
        for element in elements {
            let cast_element = match cast_variant_scalar(element, elem_dtype)? {
                Some(cast_element) => cast_element,
                None if elem_dtype.is_nullable() => Scalar::null(elem_dtype.as_ref().clone()),
                None => return Ok(None),
            };
            cast_elements.push(cast_element);
        }
        return Ok(Some(Scalar::list(
            Arc::clone(elem_dtype),
            cast_elements,
            output_dtype.nullability(),
        )));
    }

    if let DType::FixedSizeList(elem_dtype, size, _) = output_dtype {
        let Some(list_scalar) = value.as_list_opt() else {
            return Ok(None);
        };
        let Some(elements) = list_scalar.elements() else {
            return Ok(None);
        };
        if elements.len() != *size as usize {
            return Ok(None);
        }
        let mut cast_elements = Vec::with_capacity(elements.len());
        for element in elements {
            let cast_element = match cast_variant_scalar(element, elem_dtype)? {
                Some(cast_element) => cast_element,
                None if elem_dtype.is_nullable() => Scalar::null(elem_dtype.as_ref().clone()),
                None => return Ok(None),
            };
            cast_elements.push(cast_element);
        }
        return Ok(Some(Scalar::fixed_size_list(
            Arc::clone(elem_dtype),
            cast_elements,
            output_dtype.nullability(),
        )));
    }

    Ok(value
        .cast(output_dtype)
        .ok()
        .or_else(|| convert_to_bool(&value, output_dtype))
        .or_else(|| convert_to_decimal(&value, output_dtype)))
}

/// Converts a number or a string to a Boolean as Arrow's Variant conversion does: zero is false,
/// and a string converts as [`string_as_bool`] reads it.
pub(super) fn convert_to_bool(scalar: &Scalar, dtype: &DType) -> Option<Scalar> {
    if !dtype.is_boolean() {
        return None;
    }

    let value = if scalar.dtype().is_variant() {
        scalar.as_variant().value()?
    } else {
        scalar
    };

    let boolean = match value.dtype() {
        DType::Primitive(..) => !value.is_zero()?,
        DType::Utf8(_) => string_as_bool(value.as_utf8().value()?.as_str())?,
        _ => return None,
    };
    Some(Scalar::bool(boolean, dtype.nullability()))
}

/// Converts a number or a string to a decimal as Arrow's Variant conversion does, rounding half
/// away from zero. Returns `None` if the result does not fit.
pub(super) fn convert_to_decimal(scalar: &Scalar, dtype: &DType) -> Option<Scalar> {
    let DType::Decimal(target, nullability) = dtype else {
        return None;
    };

    let value = if scalar.dtype().is_variant() {
        scalar.as_variant().value()?
    } else {
        scalar
    };

    let unscaled = match value.dtype() {
        DType::Primitive(ptype, _) if ptype.is_float() => {
            let float = value.as_primitive().as_::<f64>()?;
            let scaled = (10f64.powi(i32::from(target.scale())) * float).round();
            if target.canonical_values_type() == DecimalType::I256 {
                let wide = arrow_buffer::i256::from_f64(scaled)?;
                return Scalar::try_decimal(DecimalValue::I256(wide.into()), *target, *nullability)
                    .ok();
            }
            i128_from_f64(scaled)?
        }
        DType::Primitive(..) => {
            let primitive = value.as_primitive();
            let integer = primitive
                .as_::<i64>()
                .map(i128::from)
                .or_else(|| primitive.as_::<u64>().map(i128::from))?;
            round_to_scale(integer, 0, target.scale())?
        }
        DType::Decimal(source, _) => round_to_scale(
            value.as_decimal().decimal_value()?.cast::<i128>()?,
            source.scale(),
            target.scale(),
        )?,
        DType::Utf8(_) => parse_decimal(
            value.as_utf8().value()?.as_str(),
            target.precision(),
            target.scale(),
        )?,
        _ => return None,
    };

    Scalar::try_decimal(DecimalValue::I128(unscaled), *target, *nullability).ok()
}

/// Rounds the unscaled value `unscaled` of `scale` half away from zero to the smaller scale
/// `target`. Returns `None` if `target` is not smaller.
fn round_to_scale(unscaled: i128, scale: i8, target: i8) -> Option<i128> {
    let dropped_digits = u32::try_from(i16::from(scale) - i16::from(target)).ok()?;

    // Dropping more digits than an `i128` holds rounds every value to zero.
    let Some(divisor) = 10i128.checked_pow(dropped_digits) else {
        return Some(0);
    };

    let mut rounded = unscaled / divisor;
    if (unscaled % divisor).unsigned_abs() * 2 >= divisor.unsigned_abs() {
        rounded += unscaled.signum();
    }
    Some(rounded)
}

#[expect(
    clippy::cast_possible_truncation,
    reason = "the value is checked to be in range"
)]
fn i128_from_f64(float: f64) -> Option<i128> {
    // `i128::MAX as f64` rounds up to 2^127, so the upper bound is exclusive.
    (float >= i128::MIN as f64 && float < i128::MAX as f64).then_some(float as i128)
}

/// Reads a string as a Boolean with the spellings that Arrow's string cast accepts, ignoring case
/// and the whitespace around the string. Returns `None` for any other string.
fn string_as_bool(string: &str) -> Option<bool> {
    match string.trim().to_ascii_lowercase().as_str() {
        // spellchecker:off
        "t" | "tr" | "tru" | "true" | "y" | "ye" | "yes" | "on" | "1" => Some(true),
        "f" | "fa" | "fal" | "fals" | "false" | "n" | "no" | "of" | "off" | "0" => Some(false),
        // spellchecker:on
        _ => None,
    }
}

fn variant_path_scalar(
    scalar: &Scalar,
    path: &[VariantPathElement],
) -> VortexResult<Option<Scalar>> {
    let mut current = match variant_payload(scalar.clone()) {
        Some(value) => value,
        None => return Ok(None),
    };

    for element in path {
        current = match variant_payload(current) {
            Some(value) => value,
            None => return Ok(None),
        };

        if current.is_null() {
            return Ok(None);
        }

        current = match element {
            VariantPathElement::Field(name) => {
                let Some(struct_scalar) = current.as_struct_opt() else {
                    return Ok(None);
                };
                if struct_scalar.is_null() {
                    return Ok(None);
                }
                let Some(field) = struct_scalar.field(name.as_ref()) else {
                    return Ok(None);
                };
                field
            }
            VariantPathElement::Index(index) => {
                let Ok(index) = usize::try_from(*index) else {
                    return Ok(None);
                };
                let Some(list_scalar) = current.as_list_opt() else {
                    return Ok(None);
                };
                let Some(element) = list_scalar.element(index) else {
                    return Ok(None);
                };
                element
            }
        };
    }

    Ok(variant_payload(current))
}

// Whether `builder_with_capacity_in` can build `dtype`, which `execute` appends requested values
// to: it panics on FixedSizeBinary and Union, at any depth.
fn has_row_builder(dtype: &DType) -> bool {
    match dtype {
        DType::FixedSizeBinary(..) | DType::Union(..) => false,
        DType::List(element, _) | DType::FixedSizeList(element, ..) => has_row_builder(element),
        DType::Map(map, _) => has_row_builder(&map.entries_dtype()),
        DType::Struct(fields, _) => fields.fields().all(|field| has_row_builder(&field)),
        DType::Extension(ext) => has_row_builder(ext.storage_dtype()),
        DType::Null
        | DType::Bool(_)
        | DType::Primitive(..)
        | DType::Decimal(..)
        | DType::Utf8(_)
        | DType::Binary(_)
        | DType::Variant(_) => true,
    }
}

fn variant_payload(scalar: Scalar) -> Option<Scalar> {
    if scalar.dtype().is_variant() {
        scalar.as_variant().value().cloned()
    } else {
        Some(scalar)
    }
}

/// Options for [`VariantGet`].
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct VariantGetOptions {
    path: VariantPath,
    dtype: Option<DType>,
}

impl VariantGetOptions {
    /// Creates options for extracting `path`, returning Variant values when `dtype` is `None`.
    pub fn new(path: VariantPath, dtype: Option<DType>) -> Self {
        Self { path, dtype }
    }

    /// Returns the path to extract.
    pub fn path(&self) -> &VariantPath {
        &self.path
    }

    /// Returns the requested output dtype, if any.
    pub fn dtype(&self) -> Option<&DType> {
        self.dtype.as_ref()
    }
}

impl Display for VariantGetOptions {
    fn fmt(&self, f: &mut Formatter<'_>) -> fmt::Result {
        write!(f, "{}", self.path)?;
        if let Some(dtype) = &self.dtype {
            write!(f, " as {dtype}")?;
        }
        Ok(())
    }
}

/// A strict Variant path made from object fields and list indexes.
#[derive(Clone, Debug, Default, PartialEq, Eq, Hash)]
pub struct VariantPath(Vec<VariantPathElement>);

impl VariantPath {
    /// Creates a path from explicit elements.
    pub fn new(elements: impl IntoIterator<Item = VariantPathElement>) -> Self {
        Self(elements.into_iter().collect())
    }

    /// Creates the root path.
    pub fn root() -> Self {
        Self::default()
    }

    /// Creates a path containing one object field.
    pub fn field(field: impl Into<FieldName>) -> Self {
        Self(vec![VariantPathElement::field(field)])
    }

    /// Returns the path elements.
    pub fn elements(&self) -> &[VariantPathElement] {
        &self.0
    }

    /// Returns whether this path references the root Variant value.
    pub fn is_root(&self) -> bool {
        self.0.is_empty()
    }
}

impl FromIterator<VariantPathElement> for VariantPath {
    fn from_iter<T: IntoIterator<Item = VariantPathElement>>(iter: T) -> Self {
        Self(iter.into_iter().collect())
    }
}

impl From<VariantPathElement> for VariantPath {
    fn from(value: VariantPathElement) -> Self {
        Self(vec![value])
    }
}

impl Display for VariantPath {
    fn fmt(&self, f: &mut Formatter<'_>) -> fmt::Result {
        write!(f, "$")?;
        for element in self.elements() {
            match element {
                VariantPathElement::Field(name) => write!(f, ".{name}")?,
                VariantPathElement::Index(index) => write!(f, "[{index}]")?,
            }
        }
        Ok(())
    }
}

/// A single field or index step in a [`VariantPath`].
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub enum VariantPathElement {
    /// Select an object field by name.
    Field(FieldName),
    /// Select a list element by zero-based index.
    Index(u64),
}

impl VariantPathElement {
    /// Creates an object-field path element.
    pub fn field(field: impl Into<FieldName>) -> Self {
        Self::Field(field.into())
    }

    /// Creates a list-index path element.
    pub fn index(index: u64) -> Self {
        Self::Index(index)
    }

    /// Decodes a path element from its protobuf representation.
    pub fn from_proto(value: pb::VariantPathElement) -> VortexResult<Self> {
        match value
            .element
            .ok_or_else(|| vortex_err!("Variant path element missing value"))?
        {
            variant_path_element::Element::Field(field) => Ok(Self::field(field)),
            variant_path_element::Element::Index(index) => Ok(Self::index(index)),
        }
    }

    /// Encodes this path element into its protobuf representation.
    pub fn to_proto(&self) -> pb::VariantPathElement {
        match self {
            VariantPathElement::Field(name) => pb::VariantPathElement {
                element: Some(variant_path_element::Element::Field(
                    name.as_ref().to_string(),
                )),
            },
            VariantPathElement::Index(index) => pb::VariantPathElement {
                element: Some(variant_path_element::Element::Index(*index)),
            },
        }
    }
}

impl From<FieldName> for VariantPathElement {
    fn from(value: FieldName) -> Self {
        Self::field(value)
    }
}

impl From<&str> for VariantPathElement {
    fn from(value: &str) -> Self {
        Self::field(value)
    }
}

impl From<u64> for VariantPathElement {
    fn from(value: u64) -> Self {
        Self::index(value)
    }
}

#[cfg(test)]
mod tests;
