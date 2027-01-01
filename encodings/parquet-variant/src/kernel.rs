// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

use std::borrow::Cow;
use std::ops::Range;
use std::sync::Arc;

use arrow_array::ArrayRef as ArrowArrayRef;
use arrow_array::cast::AsArray;
use arrow_array::types::Decimal32Type;
use arrow_array::types::Decimal64Type;
use arrow_array::types::Decimal128Type;
use arrow_array::types::Decimal256Type;
use arrow_schema::DataType;
use arrow_schema::FieldRef;
use parquet_variant::EMPTY_VARIANT_METADATA_BYTES;
use parquet_variant::VariantPath as PqVariantPath;
use parquet_variant::VariantPathElement as PqVariantPathElement;
use parquet_variant_compute::GetOptions;
use parquet_variant_compute::ShreddedSchemaBuilder;
use parquet_variant_compute::VariantArray as ArrowVariantArray;
use parquet_variant_compute::shred_variant;
use parquet_variant_compute::variant_get as arrow_variant_get;
use vortex_aggregates::variant_keys::KeyFilter;
use vortex_aggregates::variant_keys::VariantKeys;
use vortex_array::ArrayDataRef;
use vortex_array::ArrayRef;
use vortex_array::ArrayVTable;
use vortex_array::ArrayView;
use vortex_array::ExecutionCtx;
use vortex_array::IntoArray;
use vortex_array::aggregate_fn::AggregateFnVTable;
use vortex_array::aggregate_fn::DynAccumulator;
use vortex_array::aggregate_fn::fns::all_non_distinct::AllNonDistinct;
use vortex_array::aggregate_fn::kernels::DynAggregateKernel;
use vortex_array::aggregate_fn::session::AggregateFnSessionExt;
use vortex_array::arrays::ConstantArray;
use vortex_array::arrays::Dict;
use vortex_array::arrays::Extension;
use vortex_array::arrays::Filter;
use vortex_array::arrays::ScalarFn;
use vortex_array::arrays::Slice;
use vortex_array::arrays::Struct;
use vortex_array::arrays::VarBinViewArray;
use vortex_array::arrays::dict::TakeReduce;
use vortex_array::arrays::dict::TakeReduceAdaptor;
use vortex_array::arrays::extension::ExtensionArrayExt;
use vortex_array::arrays::filter::FilterReduce;
use vortex_array::arrays::filter::FilterReduceAdaptor;
use vortex_array::arrays::scalar_fn::ExactScalarFn;
use vortex_array::arrays::scalar_fn::ScalarFnArrayView;
use vortex_array::arrays::slice::SliceReduce;
use vortex_array::arrays::slice::SliceReduceAdaptor;
use vortex_array::builtins::ArrayBuiltins;
use vortex_array::dtype::DType;
use vortex_array::dtype::Nullability;
use vortex_array::kernel::ExecuteParentKernel;
use vortex_array::kernel::SupportsFn;
use vortex_array::optimizer::kernels::ArrayKernelsExt;
use vortex_array::scalar::Scalar;
use vortex_array::scalar_fn::ScalarFnVTable;
use vortex_array::scalar_fn::builtin::mask::Mask as MaskFn;
use vortex_array::scalar_fn::builtin::mask::MaskExecuteAdaptor;
use vortex_array::scalar_fn::builtin::mask::MaskKernel;
use vortex_array::scalar_fn::builtin::mask::MaskReduce;
use vortex_array::scalar_fn::builtin::mask::MaskReduceAdaptor;
use vortex_array::validity::Validity;
use vortex_arrow::ArrowExportOptions;
use vortex_arrow::ArrowSession;
use vortex_arrow::ArrowSessionExt;
use vortex_arrow::ExecuteArrowExt;
use vortex_error::VortexResult;
use vortex_error::vortex_ensure_eq;
use vortex_error::vortex_err;
use vortex_functions::variant_get::VariantGet;
use vortex_functions::variant_get::VariantPath;
use vortex_functions::variant_get::VariantPathElement;
use vortex_functions::variant_shred::VariantShred;
use vortex_json::Json;
use vortex_json::JsonToVariant;
use vortex_mask::Mask;
use vortex_session::VortexSession;
use vortex_temporal::datetime::AnyTemporal;
use vortex_temporal::datetime::TemporalMetadata;
use vortex_temporal::datetime::TimeUnit;

use crate::ParquetVariant;
use crate::ParquetVariantArrayExt;
use crate::ParquetVariantArraySlotsExt;
use crate::compute::AllNonDistinctParquetVariant;
use crate::extract::covers;
use crate::extract::extract;
use crate::extract::visit_object_keys;
use crate::shred::shred;

/// A missing or incomplete key filter cannot rule out any lookups.
#[derive(Debug)]
struct ParquetVariantKeys;

impl DynAggregateKernel for ParquetVariantKeys {
    fn try_accumulate(
        &self,
        accumulator: &mut dyn DynAccumulator,
        batch: &ArrayRef,
        ctx: &mut ExecutionCtx,
    ) -> VortexResult<bool> {
        let Some(acc) = accumulator.downcast_mut::<VariantKeys>() else {
            return Ok(false);
        };
        let storage = batch.as_::<ParquetVariant>();
        let Some(value) = storage.value().filter(|_| storage.typed_value().is_none()) else {
            acc.fold_partial(None)?;
            return Ok(true);
        };
        let valid = storage
            .parquet_variant_validity()
            .execute_mask(batch.len(), ctx)?;
        let present = value.validity()?.execute_mask(batch.len(), ctx)?;
        let metadata = storage.metadata().clone().execute::<VarBinViewArray>(ctx)?;
        let values = value.clone().execute::<VarBinViewArray>(ctx)?;
        let metadata = metadata.resolved_views();
        let values = values.resolved_views();
        let mut keys = KeyFilter::default();
        for (row, (valid, present)) in valid.iter().zip(present.iter()).enumerate() {
            if valid
                && present
                && visit_object_keys(metadata.bytes(row), values.bytes(row), |name| {
                    keys.insert(name)
                })
                .is_none()
            {
                acc.fold_partial(None)?;
                return Ok(true);
            }
        }
        acc.fold_partial(Some(keys))?;
        Ok(true)
    }
}

pub(crate) fn initialize(session: &VortexSession) {
    let kernels = session.kernels();
    kernels.register_reduce_parent_rule(
        Filter,
        ParquetVariant,
        const { &FilterReduceAdaptor(ParquetVariant) },
    );
    kernels.register_reduce_parent_rule(
        Slice,
        ParquetVariant,
        const { &SliceReduceAdaptor(ParquetVariant) },
    );
    kernels.register_reduce_parent_rule(
        Dict,
        ParquetVariant,
        const { &TakeReduceAdaptor(ParquetVariant) },
    );
    kernels.register_execute_parent_kernel(
        Dict.id(),
        ParquetVariant,
        TakeReduceAdaptor(ParquetVariant),
    );
    kernels.register_execute_parent_kernel(
        MaskFn.id(),
        ParquetVariant,
        MaskExecuteAdaptor(ParquetVariant),
    );
    kernels.register_reduce_parent_rule(
        MaskFn,
        ParquetVariant,
        const { &MaskReduceAdaptor(ParquetVariant) },
    );
    kernels.register_execute_parent_kernel(VariantGet.id(), ParquetVariant, VariantGetKernel);
    kernels.register_execute_parent_kernel(VariantShred.id(), ParquetVariant, VariantShredKernel);
    kernels.register_execute_parent_kernel(
        JsonToVariant.id(),
        Extension,
        JsonExtensionToVariantKernel,
    );
    let aggregates = session.aggregate_fns();
    aggregates.register_aggregate_kernel(
        ParquetVariant.id(),
        Some(VariantKeys.id()),
        &ParquetVariantKeys,
    );
    aggregates.register_aggregate_kernel(
        Struct.id(),
        Some(AllNonDistinct.id()),
        &AllNonDistinctParquetVariant,
    );
}

/// Shreds unshredded storage. Storage that is shredded already is left to
/// [`VariantShred`] itself, which rejects it.
#[derive(Default, Debug)]
struct VariantShredKernel;

impl ExecuteParentKernel<ParquetVariant> for VariantShredKernel {
    type Parent = ExactScalarFn<VariantShred>;

    fn supports(
        &self,
        _supports: SupportsFn<'_>,
        parent: &ArrayDataRef,
        children: &[DType],
    ) -> bool {
        matches!(children, [input] if input.is_variant())
            && parent
                .as_opt::<ScalarFn>()
                .and_then(|array| array.scalar_fn().as_opt::<VariantShred>())
                .is_some_and(|options| crate::shred::shredding_type(options.schema()).is_ok())
    }

    fn execute_parent(
        &self,
        array: ArrayView<'_, ParquetVariant>,
        parent: ScalarFnArrayView<'_, VariantShred>,
        child_idx: usize,
        ctx: &mut ExecutionCtx,
    ) -> VortexResult<Option<ArrayRef>> {
        if child_idx != 0 || array.typed_value().is_some() {
            return Ok(None);
        }

        shred(
            &array,
            parent.options.schema(),
            parent.dtype().is_nullable(),
            ctx,
        )
        .map(Some)
    }
}

#[derive(Default, Debug)]
struct VariantGetKernel;

impl ExecuteParentKernel<ParquetVariant> for VariantGetKernel {
    type Parent = ExactScalarFn<VariantGet>;

    fn execute_parent(
        &self,
        array: ArrayView<'_, ParquetVariant>,
        parent: ScalarFnArrayView<'_, VariantGet>,
        child_idx: usize,
        ctx: &mut ExecutionCtx,
    ) -> VortexResult<Option<ArrayRef>> {
        if child_idx != 0 {
            return Ok(None);
        }

        // Residual storage without a value in any row holds no path, as for the rows of a
        // shredded field that the typed column does not cover. Answer from the validity of the
        // value alone, without decoding the metadata. This holds for any requested dtype,
        // Variant included: a missing path is a null of it.
        //
        // The root path is never missing. A valid row without a value reads as a Variant null,
        // so a Variant read of the root path is a null only in the rows that are not valid.
        let reads_root_variant = parent.options.path().elements().is_empty()
            && parent.options.dtype().is_none_or(DType::is_variant);
        if array.typed_value().is_none()
            && let Some(value) = array.value()
            && value
                .validity()?
                .execute_mask(value.len(), ctx)?
                .all_false()
            && (!reads_root_variant
                || array
                    .parquet_variant_validity()
                    .execute_mask(array.len(), ctx)?
                    .all_false())
        {
            return Ok(Some(
                ConstantArray::new(Scalar::null(parent.dtype().clone()), array.len()).into_array(),
            ));
        }

        // A string or number under object fields of unshredded storage is read from the
        // encoded bytes in place. Whatever that does not cover falls through to the kernel.
        if let Some(extracted) = extract_in_place(&array, &parent, ctx)? {
            return Ok(Some(extracted));
        }

        if let Some(dtype) = parent.options.dtype()
            && !arrow_supports_target(dtype)
        {
            return Ok(None);
        }

        let session = ctx.session().clone();
        let arrow = session.arrow();
        let as_type = to_arrow_as_type(parent.options.dtype(), &arrow)?;

        let arrow_variant = array.to_arrow(&ArrowExportOptions::default(), ctx)?;
        let arrow_input: ArrowArrayRef = Arc::new(arrow_variant.into_inner());
        let get_options =
            GetOptions::new_with_path(to_parquet_variant_path(parent.options.path())?)
                .with_as_type(as_type.clone());

        let arrow_output = null_if_decimal_overflows(arrow_variant_get(&arrow_input, get_options)?);
        let output = if parent.options.dtype().is_none_or(DType::is_variant) {
            let arrow_variant_output = ArrowVariantArray::try_new(arrow_output.as_ref())?;
            ParquetVariant::from_arrow_variant_nullable(&arrow_variant_output, &arrow)?
        } else {
            // Import through the same `as_type` field the cast targeted, so an extension target
            // dtype comes back as that extension rather than as its bare storage type.
            let as_type = as_type.ok_or_else(|| {
                vortex_err!("a non-variant target dtype must produce an as_type field")
            })?;
            arrow.from_arrow_array(arrow_output, &as_type)?
        };

        vortex_ensure_eq!(
            output.dtype(),
            parent.dtype(),
            "VariantGet output dtype must match parent dtype"
        );
        Ok(Some(output))
    }
}

/// Whether Arrow's `variant_get` can extract `dtype` with Vortex's `VariantGet` semantics.
///
/// Any target dtype this declines falls back to Vortex's scalar `VariantGet` path.
fn arrow_supports_target(dtype: &DType) -> bool {
    arrow_supports_target_inner(dtype, true)
}

fn arrow_supports_target_inner(dtype: &DType, is_root: bool) -> bool {
    // Arrow builders append nulls for missing or unconvertible nested values and only enforce
    // field/element nullability when finishing the parent container, turning them into errors
    // instead of nulling the parent row as scalar `VariantGet` does.
    if !is_root && !dtype.is_nullable() {
        return false;
    }

    match dtype {
        DType::Null | DType::Bool(_) | DType::Primitive(..) | DType::Utf8(_) | DType::Binary(_) => {
            true
        }
        // Only the root decimal target goes through `to_arrow_as_type`'s Decimal256 widening and
        // `null_if_decimal_overflows`.
        DType::Decimal(..) => is_root,
        // `parquet-variant-compute` only honors the Variant extension at the top level; nested
        // container builders dispatch on the bare `DataType` and strip extension metadata.
        DType::Variant(_) => is_root,
        DType::Struct(fields, _) => {
            fields.nfields() > 0
                && fields
                    .fields()
                    .all(|field| arrow_supports_target_inner(&field, false))
        }
        DType::List(elem, _) => arrow_supports_target_inner(elem, false),
        DType::FixedSizeList(elem, size, _) => {
            i32::try_from(*size).is_ok_and(|size| size > 0)
                && arrow_supports_target_inner(elem, false)
        }
        // Arrow converts by `DataType` and ignores extension metadata (except top-level Variant
        // and `FixedSizeBinary(16)` as UUID). Accept only the exact temporal dtypes produced by
        // `ParquetVariant::execute_scalar` so conversions match scalar `VariantGet`.
        DType::Extension(ext) => match ext.metadata_opt::<AnyTemporal>() {
            Some(TemporalMetadata::Date(TimeUnit::Days))
            | Some(TemporalMetadata::Time(TimeUnit::Microseconds)) => true,
            Some(TemporalMetadata::Timestamp(
                TimeUnit::Microseconds | TimeUnit::Nanoseconds,
                tz,
            )) => tz.as_deref().is_none_or(|tz| tz == "UTC"),
            _ => false,
        },
        DType::Map(..) | DType::FixedSizeBinary(..) | DType::Union(..) => false,
    }
}

/// Nulls the decimals that do not fit their precision. Arrow rescales an integer as if it fits the
/// precision of its Variant decimal type, so an `Int32` such as `2147483647` can come back as a
/// `Decimal(9, 0)` value. Such a value does not convert, which a null represents.
fn null_if_decimal_overflows(array: ArrowArrayRef) -> ArrowArrayRef {
    match array.data_type() {
        DataType::Decimal32(precision, _) => Arc::new(
            array
                .as_primitive::<Decimal32Type>()
                .null_if_overflow_precision(*precision),
        ),
        DataType::Decimal64(precision, _) => Arc::new(
            array
                .as_primitive::<Decimal64Type>()
                .null_if_overflow_precision(*precision),
        ),
        DataType::Decimal128(precision, _) => Arc::new(
            array
                .as_primitive::<Decimal128Type>()
                .null_if_overflow_precision(*precision),
        ),
        DataType::Decimal256(precision, _) => Arc::new(
            array
                .as_primitive::<Decimal256Type>()
                .null_if_overflow_precision(*precision),
        ),
        _ => array,
    }
}

/// Extracts with [`extract`], if it covers the extraction that `parent` asks of `array`.
fn extract_in_place(
    array: &ArrayView<'_, ParquetVariant>,
    parent: &ScalarFnArrayView<'_, VariantGet>,
    ctx: &mut ExecutionCtx,
) -> VortexResult<Option<ArrayRef>> {
    let (Some(dtype), Some(value), None) =
        (parent.options.dtype(), array.value(), array.typed_value())
    else {
        return Ok(None);
    };
    if !covers(dtype) {
        return Ok(None);
    }
    let Some(path) = parent
        .options
        .path()
        .elements()
        .iter()
        .map(|element| match element {
            VariantPathElement::Field(name) => Some(name.as_ref()),
            VariantPathElement::Index(_) => None,
        })
        .collect::<Option<Vec<&str>>>()
    else {
        return Ok(None);
    };

    let len = array.len();
    let valid = &array.parquet_variant_validity().execute_mask(len, ctx)?
        & &value.validity()?.execute_mask(len, ctx)?;
    let metadata = array.metadata().clone().execute::<VarBinViewArray>(ctx)?;
    let value = value.clone().execute::<VarBinViewArray>(ctx)?;
    let Some(extracted) = extract(&metadata, &value, &valid, &path, dtype) else {
        return Ok(None);
    };
    extracted.cast(parent.dtype().clone()).map(Some)
}

/// Performs the [`JsonToVariant`] conversion (and optional shredding) over JSON string storage.
///
/// `JsonToVariant`'s definition lives in `vortex-json`; the registered `execute_parent` kernels
/// delegate here to do the actual JSON parsing and optional shredding using
/// `parquet_variant_compute`, producing a [`ParquetVariant`] array. `strings` is the JSON
/// extension's storage array; it is executed to Arrow and parsed. Nullability of the result follows
/// `parent.dtype()`, which equals the input's nullability.
fn json_strings_to_variant(
    strings: ArrayRef,
    parent: ScalarFnArrayView<'_, JsonToVariant>,
    ctx: &mut ExecutionCtx,
) -> VortexResult<ArrayRef> {
    let nullable = parent.dtype().is_nullable();
    let session = ctx.session().clone();
    let arrow_strings = strings.execute_arrow(None, ctx)?;
    // Any row that fails to parse as JSON fails the whole conversion.
    let arrow_variant = parquet_variant_compute::json_to_variant(&arrow_strings)?;

    let arrow_variant = if parent.options.shredding().is_empty() {
        arrow_variant
    } else {
        let mut builder = ShreddedSchemaBuilder::new();
        for (path, dtype) in parent.options.shredding().fields() {
            let field: FieldRef = Arc::new(session.arrow().to_arrow_field("shredded", dtype)?);
            builder = builder.with_path(to_parquet_variant_path(path)?, field)?;
        }
        shred_variant(&arrow_variant, &builder.build())?
    };

    if nullable {
        ParquetVariant::from_arrow_variant_nullable(&arrow_variant, &session.arrow())
    } else {
        ParquetVariant::from_arrow_variant(&arrow_variant, &session.arrow())
    }
}

/// Builds Parquet Variant arrays for [`JsonToVariant`] over a [`Json`] extension input.
///
/// This kernel unwraps the extension's string storage and runs the JSON conversion. It is keyed on
/// the shared extension encoding, so it declines any non-`Json` extension.
#[derive(Default, Debug)]
struct JsonExtensionToVariantKernel;

impl ExecuteParentKernel<Extension> for JsonExtensionToVariantKernel {
    type Parent = ExactScalarFn<JsonToVariant>;

    fn execute_parent(
        &self,
        array: ArrayView<'_, Extension>,
        parent: ScalarFnArrayView<'_, JsonToVariant>,
        child_idx: usize,
        ctx: &mut ExecutionCtx,
    ) -> VortexResult<Option<ArrayRef>> {
        if child_idx != 0 || !array.ext_dtype().is::<Json>() {
            return Ok(None);
        }
        json_strings_to_variant(array.storage_array().clone(), parent, ctx).map(Some)
    }

    fn supports(
        &self,
        _supports: SupportsFn<'_>,
        _parent: &ArrayDataRef,
        children: &[DType],
    ) -> bool {
        match children {
            [input] => input.as_extension_opt().is_some_and(|ext| ext.is::<Json>()),
            _ => false,
        }
    }
}

pub(crate) fn to_parquet_variant_path(path: &VariantPath) -> VortexResult<PqVariantPath<'static>> {
    path.elements()
        .iter()
        .map(|element| match element {
            VariantPathElement::Field(name) => Ok(PqVariantPathElement::field(Cow::Owned(
                name.as_ref().to_owned(),
            ))),
            VariantPathElement::Index(index) => {
                let index = usize::try_from(*index)
                    .map_err(|_| vortex_err!("VariantGet path index {index} is too large"))?;
                Ok(PqVariantPathElement::index(index))
            }
        })
        .collect::<VortexResult<Vec<_>>>()
        .map(PqVariantPath::new)
}

/// The Arrow field `variant_get` should cast to for a requested Vortex `dtype`.
///
/// Built as a [`Field`](arrow_schema::Field) rather than a bare `DataType` so an extension target
/// keeps its `ARROW:extension:name`; the result is nullable because an absent path yields null.
fn to_arrow_as_type(
    dtype: Option<&DType>,
    session: &ArrowSession,
) -> VortexResult<Option<FieldRef>> {
    match dtype {
        Some(dtype) if !dtype.is_variant() => {
            let mut field = session.to_arrow_field("variant_get", dtype)?;
            // Arrow assumes Int64 and Int32 have at most 18 and 9 digits. At precision 38
            // it can therefore multiply by 10^20 or 10^29 unchecked. Use a wider buffer
            // so the product cannot wrap before null_if_decimal_overflows checks it.
            // Remove this workaround once we pick up the fix for
            // https://github.com/apache/arrow-rs/issues/11309.
            if let DataType::Decimal128(38, scale @ (20 | 29)) = *field.data_type() {
                field = field.with_data_type(DataType::Decimal256(38, scale));
            }
            Ok(Some(Arc::new(field.with_nullable(true))))
        }
        Some(_) | None => Ok(None),
    }
}

impl SliceReduce for ParquetVariant {
    fn slice(array: ArrayView<'_, Self>, range: Range<usize>) -> VortexResult<Option<ArrayRef>> {
        let validity = array.validity()?.slice(range.clone())?;
        let metadata = array.metadata().slice(range.clone())?;
        let value = array.value().map(|v| v.slice(range.clone())).transpose()?;
        let typed_value = array.typed_value().map(|tv| tv.slice(range)).transpose()?;
        Ok(Some(
            ParquetVariant::try_new(validity, metadata, value, typed_value)?.into_array(),
        ))
    }
}

impl FilterReduce for ParquetVariant {
    fn filter(array: ArrayView<'_, Self>, mask: &Mask) -> VortexResult<Option<ArrayRef>> {
        let validity = array.validity()?.filter(mask)?;
        let metadata = array.metadata().filter(mask.clone())?;
        let value = array.value().map(|v| v.filter(mask.clone())).transpose()?;
        let typed_value = array
            .typed_value()
            .map(|tv| tv.filter(mask.clone()))
            .transpose()?;
        Ok(Some(
            ParquetVariant::try_new(validity, metadata, value, typed_value)?.into_array(),
        ))
    }
}

impl TakeReduce for ParquetVariant {
    fn take(array: ArrayView<'_, Self>, indices: &ArrayRef) -> VortexResult<Option<ArrayRef>> {
        let validity = array.validity()?.take(indices)?;
        let mut metadata = array.metadata().take(indices.clone())?;
        // Parquet Variant requires `metadata` to be non-nullable binary. Taking with nullable
        // indices turns `metadata` nullable; fill null rows (which `validity` already masks out)
        // with minimal valid empty metadata (`[1, 0, 0]`) so the storage contract holds.
        if metadata.dtype().is_nullable() {
            metadata = metadata.fill_null(Scalar::binary(
                EMPTY_VARIANT_METADATA_BYTES.to_vec(),
                Nullability::NonNullable,
            ))?;
        }
        let value = array.value().map(|v| v.take(indices.clone())).transpose()?;
        let typed_value = array
            .typed_value()
            .map(|tv| tv.take(indices.clone()))
            .transpose()?;
        Ok(Some(
            ParquetVariant::try_new(validity, metadata, value, typed_value)?.into_array(),
        ))
    }
}

impl MaskReduce for ParquetVariant {
    const VALIDITY_IS_METADATA_ONLY: bool = true;

    fn mask(array: ArrayView<'_, Self>, mask: &ArrayRef) -> VortexResult<Option<ArrayRef>> {
        Ok(Some(
            ParquetVariant::try_new(
                array
                    .parquet_variant_validity()
                    .and(Validity::Array(mask.clone()))?,
                array.metadata().clone(),
                array.value().cloned(),
                array.typed_value().cloned(),
            )?
            .into_array(),
        ))
    }
}

impl MaskKernel for ParquetVariant {
    fn mask(
        array: ArrayView<'_, Self>,
        mask: &ArrayRef,
        _ctx: &mut ExecutionCtx,
    ) -> VortexResult<Option<ArrayRef>> {
        <Self as MaskReduce>::mask(array, mask)
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;
    use std::sync::LazyLock;

    use arrow_array::Array as ArrowArray;
    use arrow_array::ArrayRef as ArrowArrayRef;
    use arrow_array::Int32Array;
    use arrow_array::StringArray;
    use arrow_array::StructArray;
    use arrow_array::builder::BinaryViewBuilder;
    use arrow_buffer::NullBuffer;
    use arrow_schema::DataType;
    use arrow_schema::Field;
    use chrono::NaiveDate;
    use hegel::TestCase;
    use hegel::generators as gs;
    use parquet_variant::EMPTY_VARIANT_METADATA_BYTES;
    use parquet_variant::Variant as PqVariant;
    use parquet_variant::VariantBuilder;
    use parquet_variant::VariantMetadata;
    use parquet_variant_compute::ShreddedSchemaBuilder;
    use parquet_variant_compute::VariantArray as ArrowVariantArray;
    use parquet_variant_compute::VariantArrayBuilder;
    use parquet_variant_compute::json_to_variant;
    use parquet_variant_compute::shred_variant;
    use rstest::rstest;
    use vortex_array::ArrayRef;
    use vortex_array::Canonical;
    use vortex_array::EmptyMetadata;
    use vortex_array::IntoArray;
    use vortex_array::VortexSessionExecute;
    use vortex_array::arrays::BoolArray;
    use vortex_array::arrays::ChunkedArray;
    use vortex_array::arrays::Constant;
    use vortex_array::arrays::ConstantArray;
    use vortex_array::arrays::DecimalArray;
    use vortex_array::arrays::ExtensionArray;
    use vortex_array::arrays::FixedSizeListArray;
    use vortex_array::arrays::ListArray;
    use vortex_array::arrays::PrimitiveArray;
    use vortex_array::arrays::StructArray as VortexStructArray;
    use vortex_array::arrays::VarBinArray;
    use vortex_array::arrays::VarBinViewArray;
    use vortex_array::arrays::Variant;
    use vortex_array::arrays::VariantArray;
    use vortex_array::arrays::struct_::StructArrayExt;
    use vortex_array::arrays::variant::VariantArraySlotsExt;
    use vortex_array::arrays::variant::decode_unshredded_storage;
    use vortex_array::assert_arrays_eq;
    use vortex_array::assert_nth_scalar_is_null;
    use vortex_array::builders::VariantBuilder as VortexVariantBuilder;
    use vortex_array::builtins::ArrayBuiltins;
    use vortex_array::compute::conformance::filter::test_filter_conformance;
    use vortex_array::compute::conformance::take::test_take_conformance;
    use vortex_array::dtype::DType as VortexDType;
    use vortex_array::dtype::DecimalDType;
    use vortex_array::dtype::FieldNames;
    use vortex_array::dtype::MapDType;
    use vortex_array::dtype::Nullability;
    use vortex_array::dtype::PType;
    use vortex_array::dtype::StructFields;
    use vortex_array::dtype::extension::ExtDType;
    use vortex_array::expr::BoundExpression;
    use vortex_array::optimizer::ArrayOptimizer;
    use vortex_array::scalar::Scalar;
    use vortex_array::validity::Validity;
    use vortex_arrow::ArrowSessionExt;
    use vortex_arrow::ExecuteArrowExt;
    use vortex_enum::Enum;
    use vortex_enum::EnumMetadata;
    use vortex_error::VortexExpect;
    use vortex_error::VortexResult;
    use vortex_error::vortex_bail;
    use vortex_error::vortex_ensure;
    use vortex_error::vortex_err;
    use vortex_expr::ArrayExprExt;
    use vortex_expr::get_item;
    use vortex_expr::root;
    use vortex_functions::expr::variant_get;
    use vortex_functions::expr::variant_pack;
    use vortex_functions::variant_get::VariantPath;
    use vortex_functions::variant_get::VariantPathElement;
    use vortex_json::Json;
    use vortex_mask::Mask;
    use vortex_session::VortexSession;
    use vortex_temporal::datetime::Date;
    use vortex_temporal::datetime::Duration;
    use vortex_temporal::datetime::TimeUnit;

    use super::TakeReduce;
    use super::to_arrow_as_type;
    use crate::ParquetVariant;
    use crate::ParquetVariantArraySlotsExt;

    static SESSION: LazyLock<VortexSession> = LazyLock::new(|| {
        let session = VortexSession::empty();
        vortex_functions::initialize(&session);
        crate::initialize(&session);
        vortex_uuid::initialize(&session);
        vortex_enum::initialize(&session);
        session
    });

    /// `variant_get`'s cast target must be a `Field` carrying `ARROW:extension:name`, so an
    /// extension target dtype survives both the cast and the import back into Vortex. A bare
    /// `DataType` would silently degrade the target to its storage type.
    #[test]
    fn to_arrow_as_type_keeps_extension_metadata() -> VortexResult<()> {
        use arrow_schema::extension::ExtensionType;
        use arrow_schema::extension::Uuid as ArrowUuid;
        use vortex_uuid::Uuid;
        use vortex_uuid::UuidMetadata;

        let uuid = VortexDType::Extension(
            ExtDType::try_with_vtable(Uuid, UuidMetadata::default(), Nullability::NonNullable)?
                .erased(),
        );

        let arrow = SESSION.arrow();
        let as_type = to_arrow_as_type(Some(&uuid), &arrow)?
            .ok_or_else(|| vortex_err!("expected an as_type field"))?;

        assert_eq!(as_type.data_type(), &DataType::FixedSizeBinary(16));
        assert_eq!(as_type.extension_type_name(), Some(ArrowUuid::NAME));
        // An absent path yields null, so the cast target must stay nullable.
        assert!(as_type.is_nullable());

        // And the field round-trips back to the extension dtype the caller asked for.
        assert_eq!(arrow.from_arrow_field(&as_type)?, uuid.as_nullable());
        Ok(())
    }

    /// A non-extension target stays a plain nullable field.
    #[test]
    fn to_arrow_as_type_plain_dtype() -> VortexResult<()> {
        let arrow = SESSION.arrow();
        let as_type = to_arrow_as_type(
            Some(&VortexDType::Primitive(
                PType::I32,
                Nullability::NonNullable,
            )),
            &arrow,
        )?
        .ok_or_else(|| vortex_err!("expected an as_type field"))?;
        assert_eq!(as_type.data_type(), &DataType::Int32);
        assert_eq!(as_type.extension_type_name(), None);
        assert!(as_type.is_nullable());
        Ok(())
    }

    /// Variant (and absent) targets ask for no cast at all.
    #[test]
    fn to_arrow_as_type_variant_targets_are_none() -> VortexResult<()> {
        let arrow = SESSION.arrow();
        assert!(
            to_arrow_as_type(Some(&VortexDType::Variant(Nullability::Nullable)), &arrow)?.is_none()
        );
        assert!(to_arrow_as_type(None, &arrow)?.is_none());
        Ok(())
    }

    fn make_unshredded_array() -> VortexResult<ArrayRef> {
        let mut builder = VariantArrayBuilder::new(4);
        builder.append_variant(PqVariant::from(42i32));
        builder.append_variant(PqVariant::from("hello"));
        builder.append_variant(PqVariant::from(true));
        builder.append_variant(PqVariant::from(99i64));
        ParquetVariant::from_arrow_variant(&builder.build(), &SESSION.arrow())
    }

    fn make_nullable_array() -> VortexResult<ArrayRef> {
        let mut builder = VariantArrayBuilder::new(4);
        builder.append_variant(PqVariant::from(42i32));
        builder.append_variant(PqVariant::from("hello"));
        builder.append_variant(PqVariant::from(true));
        builder.append_variant(PqVariant::from(99i64));
        let inner = builder.build().into_inner();

        let null_struct = StructArray::try_new(
            inner.fields().clone(),
            inner.columns().to_vec(),
            Some(NullBuffer::from(vec![true, false, true, false])),
        )?;
        let arrow_variant = ArrowVariantArray::try_new(&null_struct)?;
        ParquetVariant::from_arrow_variant(&arrow_variant, &SESSION.arrow())
    }

    fn make_unshredded_json_array(values: Vec<Option<&str>>) -> VortexResult<ArrayRef> {
        let json: ArrowArrayRef = Arc::new(StringArray::from(values));
        let arrow_variant = json_to_variant(&json)?;
        ParquetVariant::from_arrow_variant(&arrow_variant, &SESSION.arrow())
    }

    fn parse_path(path: &str) -> VortexResult<VariantPath> {
        if path.is_empty() || path == "$" {
            return Ok(VariantPath::root());
        }

        let mut elements = Vec::new();
        let mut pos = usize::from(path.as_bytes().first() == Some(&b'$'));
        if pos == 1
            && path
                .as_bytes()
                .get(pos)
                .is_some_and(|byte| !matches!(byte, b'.' | b'['))
        {
            vortex_bail!("Invalid Variant path {path:?}: expected '.' or '[' after '$'");
        }

        while pos < path.len() {
            match path.as_bytes()[pos] {
                b'.' => {
                    pos += 1;
                    let (field, next_pos) = parse_field(path, pos)?;
                    elements.push(VariantPathElement::field(field));
                    pos = next_pos;
                }
                b'[' => {
                    let (index, next_pos) = parse_index(path, pos + 1)?;
                    elements.push(VariantPathElement::index(index));
                    pos = next_pos;
                }
                _ if pos == 0 => {
                    let (field, next_pos) = parse_field(path, pos)?;
                    elements.push(VariantPathElement::field(field));
                    pos = next_pos;
                }
                _ => {
                    vortex_bail!("Invalid Variant path {path:?}: expected '.', '[', or end of path")
                }
            }
        }

        Ok(VariantPath::new(elements))
    }

    fn parse_field(path: &str, start: usize) -> VortexResult<(&str, usize)> {
        let mut pos = start;
        while path
            .as_bytes()
            .get(pos)
            .is_some_and(|byte| byte.is_ascii_alphanumeric() || *byte == b'_')
        {
            pos += 1;
        }
        vortex_ensure!(
            pos > start,
            "Invalid Variant path {path:?}: expected field name"
        );
        Ok((&path[start..pos], pos))
    }

    fn parse_index(path: &str, start: usize) -> VortexResult<(u64, usize)> {
        let mut pos = start;
        while path
            .as_bytes()
            .get(pos)
            .is_some_and(|byte| byte.is_ascii_digit())
        {
            pos += 1;
        }
        vortex_ensure!(
            pos > start,
            "Invalid Variant path {path:?}: expected list index"
        );
        vortex_ensure!(
            path.as_bytes().get(pos) == Some(&b']'),
            "Invalid Variant path {path:?}: expected closing ']'"
        );
        let index = path[start..pos]
            .parse()
            .map_err(|_| vortex_err!("Invalid Variant path {path:?}: list index is too large"))?;
        Ok((index, pos + 1))
    }

    fn execute_variant_get(
        array: ArrayRef,
        path: &str,
        dtype: Option<VortexDType>,
    ) -> VortexResult<ArrayRef> {
        let expr = variant_get(root(), parse_path(path)?, dtype);
        array
            .apply(&expr)?
            .execute::<ArrayRef>(&mut SESSION.create_execution_ctx())
    }

    macro_rules! assert_rows_eq {
        ($actual:expr, $expected:expr, [$($expected_idx:expr),* $(,)?]) => {{
            let actual = $actual;
            let expected = $expected;
            let expected_rows = [$($expected_idx),*];
            assert_eq!(actual.len(), expected_rows.len());
            assert_eq!(actual.dtype(), expected.dtype());

            let mut ctx = SESSION.create_execution_ctx();
            for (actual_idx, expected_idx) in expected_rows.into_iter().enumerate() {
                assert_eq!(
                    actual.execute_scalar(actual_idx, &mut ctx)?,
                    expected.execute_scalar(expected_idx, &mut ctx)?,
                    "row {actual_idx} should match source row {expected_idx}",
                );
            }
        }};
    }

    macro_rules! assert_nulls {
        ($array:expr, [$($is_null:expr),* $(,)?]) => {{
            let array = $array;
            let expected = [$($is_null),*];
            assert_eq!(array.len(), expected.len());

            let mut ctx = SESSION.create_execution_ctx();
            for (idx, is_null) in expected.into_iter().enumerate() {
                assert_eq!(
                    array.execute_scalar(idx, &mut ctx)?.is_null(),
                    is_null,
                    "row {idx} nullness mismatch",
                );
            }
        }};
    }

    #[test]
    fn test_slice_basic() -> VortexResult<()> {
        let arr = make_unshredded_array()?;
        let sliced = arr.slice(1..3)?;

        assert_rows_eq!(&sliced, &arr, [1, 2]);
        Ok(())
    }

    #[test]
    fn test_slice_preserves_validity() -> VortexResult<()> {
        let arr = make_nullable_array()?;
        let sliced = arr.slice(0..3)?;

        assert_nulls!(&sliced, [false, true, false]);
        assert_rows_eq!(&sliced, &arr, [0, 1, 2]);
        Ok(())
    }

    #[test]
    fn test_filter_basic() -> VortexResult<()> {
        let arr = make_unshredded_array()?;
        let mask = Mask::from_iter([true, false, true, false]);
        let filtered = arr.filter(mask)?;

        assert_rows_eq!(&filtered, &arr, [0, 2]);
        Ok(())
    }

    #[test]
    fn test_filter_preserves_validity() -> VortexResult<()> {
        let arr = make_nullable_array()?;
        // Keep rows 0 (valid), 1 (null), 3 (null)
        let mask = Mask::from_iter([true, true, false, true]);
        let filtered = arr.filter(mask)?;

        assert_nulls!(&filtered, [false, true, true]);
        assert_rows_eq!(&filtered, &arr, [0, 1, 3]);
        Ok(())
    }

    #[test]
    fn test_take_basic() -> VortexResult<()> {
        let arr = make_unshredded_array()?;
        let indices = PrimitiveArray::from_iter([2u64, 0, 3]);
        let taken = arr.take(indices.into_array())?;

        assert_rows_eq!(&taken, &arr, [2, 0, 3]);
        Ok(())
    }

    #[test]
    fn test_take_preserves_validity() -> VortexResult<()> {
        let arr = make_nullable_array()?;
        // Take: valid (0), null (1), null (3), valid (2)
        let indices = PrimitiveArray::from_iter([0u64, 1, 3, 2]);
        let taken = arr.take(indices.into_array())?;

        assert_nulls!(&taken, [false, true, true, false]);
        assert_rows_eq!(&taken, &arr, [0, 1, 3, 2]);
        Ok(())
    }

    #[rstest]
    #[case::field(
        "$.a",
        vec![
            Some(r#"{"a": 1}"#),
            None,
            Some(r#"{"a": null}"#),
            Some(r#"{"a": "wrong"}"#),
            Some(r#"{"b": 2}"#),
        ],
        vec![Some(1), None, None, None, None],
    )]
    #[case::list_index(
        "$.items[1]",
        vec![
            Some(r#"{"items": [10, 20]}"#),
            Some(r#"{"items": []}"#),
            Some(r#"{"items": ["x", 7]}"#),
        ],
        vec![Some(20), None, Some(7)],
    )]
    fn test_variant_get_unshredded_as_i32(
        #[case] path: &str,
        #[case] rows: Vec<Option<&str>>,
        #[case] expected: Vec<Option<i32>>,
    ) -> VortexResult<()> {
        let arr = make_unshredded_json_array(rows)?;
        let result = execute_variant_get(
            arr,
            path,
            Some(VortexDType::Primitive(PType::I32, Nullability::NonNullable)),
        )?;

        assert_eq!(
            result.dtype(),
            &VortexDType::Primitive(PType::I32, Nullability::Nullable)
        );
        let mut ctx = SESSION.create_execution_ctx();
        assert_arrays_eq!(result, PrimitiveArray::from_option_iter(expected), &mut ctx);
        Ok(())
    }

    #[test]
    fn test_variant_get_preserves_enum_variants() -> VortexResult<()> {
        let array = make_unshredded_json_array(vec![
            Some(r#"{"kind":"b"}"#), // The second variant appears first.
            Some(r#"{"kind":"a"}"#), // The third variant never appears.
        ])?;

        let metadata = EnumMetadata::try_new(["a", "b", "c"])?;
        let dtype = ExtDType::<Enum>::try_new(metadata, Nullability::Nullable)?;
        let requested = VortexDType::Extension(dtype.erased());

        // Casting a string to an enum fails even when the string names a variant.
        let result = execute_variant_get(array, "$.kind", Some(requested.clone()))?;
        let expected = ConstantArray::new(Scalar::null(requested), 2);
        assert_arrays_eq!(result, expected, &mut SESSION.create_execution_ctx());

        Ok(())
    }

    #[test]
    fn test_variant_get_missing_struct_with_required_enum_field() -> VortexResult<()> {
        let array = make_unshredded_json_array(vec![Some(r#"{"other":1}"#)])?;

        let metadata = EnumMetadata::try_new(["a"])?;
        let dtype = ExtDType::<Enum>::try_new(metadata, Nullability::NonNullable)?;
        let requested = VortexDType::struct_(
            [("kind", VortexDType::Extension(dtype.erased()))],
            Nullability::Nullable,
        );

        let result = execute_variant_get(array, "$.missing", Some(requested.clone()))?;
        let expected = ConstantArray::new(Scalar::null(requested), 1);
        assert_arrays_eq!(result, expected, &mut SESSION.create_execution_ctx());

        Ok(())
    }

    #[test]
    fn test_variant_get_unshredded_as_fieldless_struct() -> VortexResult<()> {
        let array =
            make_unshredded_json_array(vec![Some(r#"{"a": {}}"#), Some(r#"{"a": 1}"#), Some("5")])?;
        let fieldless =
            VortexDType::struct_(Vec::<(&str, VortexDType)>::new(), Nullability::Nullable);
        let requested = VortexDType::struct_([("a", fieldless)], Nullability::NonNullable);

        let result = execute_variant_get(array, "$", Some(requested))?;

        let expected = VortexStructArray::try_from_iter_with_validity(
            [(
                "a",
                VortexStructArray::try_new(
                    FieldNames::default(),
                    Vec::<ArrayRef>::new(),
                    3,
                    Validity::from_iter([true, false, false]),
                )?
                .into_array(),
            )],
            Validity::from_iter([true, true, false]),
        )?;
        assert_arrays_eq!(result, expected, &mut SESSION.create_execution_ctx());
        Ok(())
    }

    #[test]
    fn test_variant_get_unshredded_field_as_variant() -> VortexResult<()> {
        let arr = make_unshredded_json_array(vec![
            Some(r#"{"a": "ok"}"#),
            None,
            Some(r#"{"a": null}"#),
            Some(r#"{"b": 2}"#),
        ])?;

        let result = execute_variant_get(arr, "$.a", None)?;

        assert_eq!(result.dtype(), &VortexDType::Variant(Nullability::Nullable));
        let mut ctx = SESSION.create_execution_ctx();
        let row0 = result.execute_scalar(0, &mut ctx)?;
        assert_eq!(
            row0.as_variant()
                .value()
                .and_then(|value| value.as_utf8().value())
                .map(|value| value.as_str()),
            Some("ok")
        );
        assert_nth_scalar_is_null!(result, 1, &mut ctx);
        assert_eq!(
            result
                .execute_scalar(2, &mut ctx)?
                .as_variant()
                .is_variant_null(),
            Some(true)
        );
        assert_nth_scalar_is_null!(result, 3, &mut ctx);

        Ok(())
    }

    /// A string does not cast to an enum, so an enum target, alone or in a struct, reads as null.
    #[rstest]
    #[case::enum_target(false)]
    #[case::struct_of_enum_target(true)]
    fn test_variant_get_unshredded_as_enum(#[case] in_struct: bool) -> VortexResult<()> {
        let metadata = EnumMetadata::try_new(["enum_0"])?;
        let enum_dtype = VortexDType::Extension(
            ExtDType::<Enum>::try_new(metadata, Nullability::NonNullable)?.erased(),
        );
        let dtype = if in_struct {
            VortexDType::Struct(
                StructFields::new(FieldNames::from([""]), vec![enum_dtype]),
                Nullability::Nullable,
            )
        } else {
            enum_dtype
        };
        let arr = make_unshredded_json_array(vec![
            Some(r#""enum_0""#),
            Some(r#""other""#),
            Some("1"),
            None,
        ])?;

        let result = execute_variant_get(arr, "$", Some(dtype.clone()))?;

        let expected = ConstantArray::new(Scalar::null(dtype.as_nullable()), 4).into_array();
        assert_arrays_eq!(result, expected, &mut SESSION.create_execution_ctx());
        Ok(())
    }

    /// A string does not cast to JSON, so a JSON target, alone or in a struct or list, reads as
    /// null rather than as a document made of the string's text.
    #[test]
    fn test_variant_get_unshredded_as_json() -> VortexResult<()> {
        let json = VortexDType::Extension(
            ExtDType::<Json>::try_new(EmptyMetadata, Nullability::Nullable)?.erased(),
        );
        let arr = make_unshredded_json_array(vec![
            Some(r#""""#),
            Some(r#""text""#),
            Some(r#"{"a": ""}"#),
            None,
        ])?;
        let mut ctx = SESSION.create_execution_ctx();

        let result = execute_variant_get(arr.clone(), "$", Some(json.clone()))?;
        let expected = ConstantArray::new(Scalar::null(json.clone()), 4).into_array();
        assert_arrays_eq!(result, expected, &mut ctx);

        let in_struct = VortexDType::struct_([("a", json.clone())], Nullability::Nullable);
        let result = execute_variant_get(arr, "$", Some(in_struct))?;
        let expected = VortexStructArray::try_new(
            FieldNames::from(["a"]),
            vec![ConstantArray::new(Scalar::null(json.clone()), 4).into_array()],
            4,
            Validity::from_iter([false, false, true, false]),
        )?;
        assert_arrays_eq!(result, expected, &mut ctx);

        let list_arr =
            make_unshredded_json_array(vec![Some(r#"[""]"#), Some(r#""text""#), Some("[]"), None])?;
        let in_list = VortexDType::List(Arc::new(json.clone()), Nullability::Nullable);
        let result = execute_variant_get(list_arr, "$", Some(in_list))?;
        let expected = ListArray::try_new(
            ConstantArray::new(Scalar::null(json), 1).into_array(),
            PrimitiveArray::from_iter([0u32, 1, 1, 1, 1]).into_array(),
            Validity::from_iter([true, false, true, false]),
            &mut ctx,
        )?;
        assert_arrays_eq!(result, expected, &mut ctx);
        Ok(())
    }

    #[test]
    fn test_variant_get_unshredded_as_duration() -> VortexResult<()> {
        let duration = VortexDType::Extension(
            Duration::new(TimeUnit::Microseconds, Nullability::Nullable).erased(),
        );
        let arr = make_unshredded_json_array(vec![Some("1"), Some(r#""1s""#), None])?;
        let mut ctx = SESSION.create_execution_ctx();

        let result = execute_variant_get(arr, "$", Some(duration.clone()))?;
        let expected = ConstantArray::new(Scalar::null(duration), 3).into_array();
        assert_arrays_eq!(result, expected, &mut ctx);
        Ok(())
    }

    #[test]
    fn test_variant_get_unshredded_as_map() -> VortexResult<()> {
        let map = VortexDType::Map(
            MapDType::try_new(
                VortexDType::Primitive(PType::I32, Nullability::NonNullable),
                VortexDType::Primitive(PType::I32, Nullability::Nullable),
                false,
            )?,
            Nullability::Nullable,
        );
        let arr = make_unshredded_json_array(vec![
            Some(r#"{"not_an_int": 1}"#),
            Some(r#"{"1": 2}"#),
            Some("3"),
            None,
        ])?;
        let mut ctx = SESSION.create_execution_ctx();

        let result = execute_variant_get(arr, "$", Some(map.clone()))?;
        let expected = ConstantArray::new(Scalar::null(map), 4).into_array();
        assert_arrays_eq!(result, expected, &mut ctx);
        Ok(())
    }

    #[test]
    fn test_variant_get_nested_variant() -> VortexResult<()> {
        let variant_dtype = VortexDType::Variant(Nullability::Nullable);
        let mut ctx = SESSION.create_execution_ctx();

        let struct_arr = make_unshredded_json_array(vec![
            Some(r#"{"a": 1}"#),
            Some(r#"{"b": 2}"#),
            Some("5"),
            None,
        ])?;
        let in_struct = VortexDType::struct_([("a", variant_dtype.clone())], Nullability::Nullable);
        let result = execute_variant_get(struct_arr, "$", Some(in_struct))?;

        let mut field_builder = VortexVariantBuilder::new(Nullability::Nullable);
        field_builder.append_n_scalars(&Scalar::variant(Scalar::from(1i8)), 1)?;
        field_builder.append_n_scalars(&Scalar::null(variant_dtype.clone()), 3)?;
        let expected = VortexStructArray::try_new(
            FieldNames::from(["a"]),
            vec![field_builder.finish_into_variant()?.into_array()],
            4,
            Validity::from_iter([true, true, false, false]),
        )?;
        assert_arrays_eq!(result, expected, &mut ctx);

        let list_arr = make_unshredded_json_array(vec![Some(r#"[1, "x"]"#), Some("5"), None])?;
        let in_list = VortexDType::List(Arc::new(variant_dtype), Nullability::Nullable);
        let result = execute_variant_get(list_arr, "$", Some(in_list))?;

        let mut elem_builder = VortexVariantBuilder::new(Nullability::Nullable);
        elem_builder.append_n_scalars(&Scalar::variant(Scalar::from(1i8)), 1)?;
        elem_builder.append_n_scalars(&Scalar::variant(Scalar::from("x")), 1)?;
        let expected = ListArray::try_new(
            elem_builder.finish_into_variant()?.into_array(),
            PrimitiveArray::from_iter([0u32, 2, 2, 2]).into_array(),
            Validity::from_iter([true, false, false]),
            &mut ctx,
        )?;
        assert_arrays_eq!(result, expected, &mut ctx);
        Ok(())
    }

    #[test]
    fn test_variant_get_non_nullable_nested_nulls_parent() -> VortexResult<()> {
        let nn_i32 = VortexDType::Primitive(PType::I32, Nullability::NonNullable);
        let mut ctx = SESSION.create_execution_ctx();

        let struct_arr = make_unshredded_json_array(vec![
            Some(r#"{"a": 1}"#),
            Some(r#"{"a": "bad"}"#),
            Some(r#"{"b": 2}"#),
            None,
        ])?;
        let in_struct = VortexDType::struct_([("a", nn_i32.clone())], Nullability::Nullable);
        let result = execute_variant_get(struct_arr, "$", Some(in_struct))?;
        let expected = VortexStructArray::try_new(
            FieldNames::from(["a"]),
            vec![PrimitiveArray::from_iter([1i32, 0, 0, 0]).into_array()],
            4,
            Validity::from_iter([true, false, false, false]),
        )?;
        assert_arrays_eq!(result, expected, &mut ctx);

        let list_arr = make_unshredded_json_array(vec![
            Some("[1, 2]"),
            Some(r#"[1, "bad"]"#),
            Some("[null]"),
            None,
        ])?;
        let in_list = VortexDType::List(Arc::new(nn_i32), Nullability::Nullable);
        let result = execute_variant_get(list_arr, "$", Some(in_list))?;
        let expected = ListArray::try_new(
            PrimitiveArray::from_iter([1i32, 2]).into_array(),
            PrimitiveArray::from_iter([0u32, 2, 2, 2, 2]).into_array(),
            Validity::from_iter([true, false, false, false]),
            &mut ctx,
        )?;
        assert_arrays_eq!(result, expected, &mut ctx);

        let empty_fsl_arr = make_unshredded_json_array(vec![Some("[]"), Some("[1]")])?;
        let empty_fsl = VortexDType::FixedSizeList(
            Arc::new(VortexDType::Primitive(PType::I32, Nullability::Nullable)),
            0,
            Nullability::Nullable,
        );
        let result = execute_variant_get(empty_fsl_arr, "$", Some(empty_fsl))?;
        let expected = FixedSizeListArray::try_new(
            PrimitiveArray::from_option_iter(Vec::<Option<i32>>::new()).into_array(),
            0,
            Validity::from_iter([true, false]),
            2,
        )?;
        assert_arrays_eq!(result, expected, &mut ctx);
        Ok(())
    }

    #[test]
    fn test_variant_get_temporal_matches_scalar_semantics() -> VortexResult<()> {
        let date = NaiveDate::from_ymd_opt(2024, 1, 2).vortex_expect("valid date");
        let mut builder = VariantArrayBuilder::new(3);
        builder.append_variant(PqVariant::Date(date));
        builder.append_variant(PqVariant::from("2024-01-02"));
        builder.append_variant(PqVariant::Null);
        let arr = ParquetVariant::from_arrow_variant(&builder.build(), &SESSION.arrow())?;
        let mut ctx = SESSION.create_execution_ctx();

        let date_days = Date::new(TimeUnit::Days, Nullability::Nullable).erased();
        let result = execute_variant_get(
            arr.clone(),
            "$",
            Some(VortexDType::Extension(date_days.clone())),
        )?;
        let expected = ExtensionArray::new(
            date_days,
            PrimitiveArray::from_option_iter([Some(date.to_epoch_days()), None, None]).into_array(),
        )
        .into_array();
        assert_arrays_eq!(result, expected, &mut ctx);

        let date_ms = VortexDType::Extension(
            Date::new(TimeUnit::Milliseconds, Nullability::Nullable).erased(),
        );
        let result = execute_variant_get(arr, "$", Some(date_ms.clone()))?;
        let expected = ConstantArray::new(Scalar::null(date_ms), 3).into_array();
        assert_arrays_eq!(result, expected, &mut ctx);
        Ok(())
    }

    /// Storage without a value in any row reads the root path of a valid row as a Variant null,
    /// as the scalar of that row does, and the root path of a row that is not valid as a null.
    #[test]
    fn test_variant_get_root_of_rows_without_value() -> VortexResult<()> {
        let metadata = VarBinViewArray::from_iter_bin([b"\x01\x00", b"\x01\x00"]).into_array();
        let value = VarBinViewArray::from_iter_nullable_bin([None::<&[u8]>, None]).into_array();
        let array = ParquetVariant::try_new(
            Validity::from_iter([true, false]),
            metadata,
            Some(value),
            None,
        )?
        .into_array();

        let result = execute_variant_get(array.clone(), "$", None)?;

        let mut ctx = SESSION.create_execution_ctx();
        let row0 = result.execute_scalar(0, &mut ctx)?;
        assert_eq!(row0.as_variant().is_variant_null(), Some(true));
        assert_eq!(
            row0,
            array
                .execute_scalar(0, &mut ctx)?
                .cast(&VortexDType::Variant(Nullability::Nullable))?
        );
        assert_nth_scalar_is_null!(result, 1, &mut ctx);
        Ok(())
    }

    fn binary_view_array(values: &[&[u8]]) -> ArrowArrayRef {
        let mut builder = BinaryViewBuilder::new();
        for value in values {
            builder.append_value(*value);
        }
        Arc::new(builder.finish())
    }

    fn nullable_binary_view_array(values: &[Option<&[u8]>]) -> ArrowArrayRef {
        let mut builder = BinaryViewBuilder::new();
        for value in values {
            match value {
                Some(value) => builder.append_value(*value),
                None => builder.append_null(),
            }
        }
        Arc::new(builder.finish())
    }

    fn i32_variant_value(value: i32) -> Vec<u8> {
        let mut builder = VariantBuilder::new();
        builder.append_value(value);
        builder.finish().1
    }

    fn string_variant_value(value: &str) -> Vec<u8> {
        let mut builder = VariantBuilder::new();
        builder.append_value(value);
        builder.finish().1
    }

    fn object_with_b_value(value: &str) -> (Vec<u8>, Vec<u8>) {
        let mut builder = VariantBuilder::new();
        builder.new_object().with_field("b", value).finish();
        builder.finish()
    }

    fn object_with_a_and_b_value(a: i32, b: &str) -> (Vec<u8>, Vec<u8>) {
        let mut builder = VariantBuilder::new();
        builder
            .new_object()
            .with_field("a", a)
            .with_field("b", b)
            .finish();
        builder.finish()
    }

    fn make_partially_shredded_arrow_variant() -> VortexResult<ArrowVariantArray> {
        let (metadata0, root_value0) = object_with_a_and_b_value(99, "left");
        let (metadata1, root_value1) = object_with_b_value("right");
        let (metadata2, root_value2) = object_with_b_value("missing_a");

        let metadata = nullable_binary_view_array(&[
            Some(metadata0.as_slice()),
            Some(metadata1.as_slice()),
            Some(metadata2.as_slice()),
        ]);
        let value = nullable_binary_view_array(&[
            Some(root_value0.as_slice()),
            Some(root_value1.as_slice()),
            Some(root_value2.as_slice()),
        ]);

        let a_value1 = i32_variant_value(30);
        let a_value = nullable_binary_view_array(&[None, Some(a_value1.as_slice()), None]);
        let a_typed_value: ArrowArrayRef = Arc::new(Int32Array::from(vec![Some(10), None, None]));
        let a_shredded: ArrowArrayRef = Arc::new(StructArray::try_new(
            vec![
                Arc::new(Field::new("value", DataType::BinaryView, true)),
                Arc::new(Field::new("typed_value", DataType::Int32, true)),
            ]
            .into(),
            vec![a_value, a_typed_value],
            None,
        )?);

        let b_value0 = string_variant_value("left");
        let b_value1 = string_variant_value("right");
        let b_value2 = string_variant_value("missing_a");
        let b_value = nullable_binary_view_array(&[
            Some(b_value0.as_slice()),
            Some(b_value1.as_slice()),
            Some(b_value2.as_slice()),
        ]);
        let b_shredded: ArrowArrayRef = Arc::new(StructArray::try_new(
            vec![Arc::new(Field::new("value", DataType::BinaryView, true))].into(),
            vec![b_value],
            None,
        )?);

        let typed_value: ArrowArrayRef = Arc::new(StructArray::try_new(
            vec![
                Arc::new(Field::new("a", a_shredded.data_type().clone(), true)),
                Arc::new(Field::new("b", b_shredded.data_type().clone(), true)),
            ]
            .into(),
            vec![a_shredded, b_shredded],
            None,
        )?);

        let struct_array = StructArray::try_new(
            vec![
                Arc::new(Field::new("metadata", DataType::BinaryView, false)),
                Arc::new(Field::new("value", DataType::BinaryView, true)),
                Arc::new(Field::new(
                    "typed_value",
                    typed_value.data_type().clone(),
                    true,
                )),
            ]
            .into(),
            vec![metadata, value, typed_value],
            None,
        )?;
        Ok(ArrowVariantArray::try_new(&struct_array)?)
    }

    fn make_partially_shredded_parquet_array() -> VortexResult<ArrayRef> {
        let arrow_variant = make_partially_shredded_arrow_variant()?;
        let storage = arrow_variant.inner();
        let value_nullable = storage
            .fields()
            .iter()
            .find(|field| field.name() == "value")
            .map(|field| field.is_nullable())
            .unwrap_or(false);
        let typed_value_nullable = storage
            .fields()
            .iter()
            .find(|field| field.name() == "typed_value")
            .map(|field| field.is_nullable())
            .unwrap_or(false);

        let metadata = SESSION
            .arrow()
            .from_arrow_array(ArrowArrayRef::clone(arrow_variant.metadata_column()), false)?;
        let value = Some(SESSION.arrow().from_arrow_array(
            ArrowArrayRef::clone(arrow_variant.value_column()),
            value_nullable,
        )?);
        let typed_value = arrow_variant
            .typed_value_column()
            .map(|typed_value| {
                SESSION
                    .arrow()
                    .from_arrow_array(ArrowArrayRef::clone(typed_value), typed_value_nullable)
            })
            .transpose()?;

        Ok(
            ParquetVariant::try_new(Validity::NonNullable, metadata, value, typed_value)?
                .into_array(),
        )
    }

    fn make_partially_shredded_object_array() -> VortexResult<ArrayRef> {
        let arrow_variant = make_partially_shredded_arrow_variant()?;
        let parquet_array = ParquetVariant::from_arrow_variant(&arrow_variant, &SESSION.arrow())?;
        let mut ctx = SESSION.create_execution_ctx();
        let Canonical::Variant(canonical) = parquet_array.execute::<Canonical>(&mut ctx)? else {
            return Err(vortex_err!("expected canonical variant array"));
        };
        Ok(canonical.into_array())
    }

    fn make_canonical_raw_core_with_shredded_child() -> VortexResult<ArrayRef> {
        let raw_core = make_unshredded_json_array(vec![
            Some(r#"{"a": 99, "b": "left"}"#),
            Some(r#"{"a": 30, "b": "right"}"#),
            Some(r#"{"b": "missing_a"}"#),
        ])?;
        let shredded = VortexStructArray::try_from_iter([(
            "a",
            PrimitiveArray::from_option_iter([Some(10i32), None, None]).into_array(),
        )])?;

        Ok(VariantArray::try_new(raw_core, Some(shredded.into_array()))?.into_array())
    }

    fn make_canonical_raw_core_with_nested_nullable_shredded_child() -> VortexResult<ArrayRef> {
        let raw_core = make_unshredded_json_array(vec![
            Some(r#"{"a": {"b": 100}}"#),
            Some(r#"{"a": {"b": 200}}"#),
            Some(r#"{"a": {"b": 300}}"#),
        ])?;
        let nested = VortexStructArray::try_from_iter_with_validity(
            [("b", PrimitiveArray::from_iter([10i32, 20, 30]).into_array())],
            Validity::from_iter([false, true, true]),
        )?;
        let shredded = VortexStructArray::try_from_iter([("a", nested.into_array())])?.into_array();

        Ok(VariantArray::try_new(raw_core, Some(shredded))?.into_array())
    }

    fn assert_variant_i32_scalars(array: &ArrayRef, expected: &[Option<i32>]) -> VortexResult<()> {
        assert_eq!(array.len(), expected.len());
        let mut ctx = SESSION.create_execution_ctx();
        for (idx, expected) in expected.iter().enumerate() {
            let scalar = array.execute_scalar(idx, &mut ctx)?;
            let variant = scalar.as_variant();
            match expected {
                Some(expected) => {
                    let value = variant
                        .value()
                        .ok_or_else(|| vortex_err!("expected non-null variant scalar"))?;
                    let value =
                        value.cast(&VortexDType::Primitive(PType::I32, Nullability::Nullable))?;
                    assert_eq!(value.as_primitive().typed_value::<i32>(), Some(*expected));
                }
                None => assert!(variant.is_null()),
            }
        }
        Ok(())
    }

    fn assert_variant_object_a_b(
        array: &ArrayRef,
        expected_a: &[Option<i32>],
        expected_b: &[&str],
    ) -> VortexResult<()> {
        assert_eq!(array.len(), expected_a.len());
        assert_eq!(array.len(), expected_b.len());
        let mut ctx = SESSION.create_execution_ctx();
        for idx in 0..array.len() {
            let scalar = array.execute_scalar(idx, &mut ctx)?;
            let object = scalar
                .as_variant()
                .value()
                .ok_or_else(|| vortex_err!("expected non-null variant object"))?
                .as_struct();

            match expected_a[idx] {
                Some(expected) => {
                    let value = object
                        .field("a")
                        .ok_or_else(|| vortex_err!("expected field a"))?
                        .as_variant()
                        .value()
                        .ok_or_else(|| vortex_err!("expected non-null field a"))?
                        .cast(&VortexDType::Primitive(PType::I32, Nullability::Nullable))?;
                    assert_eq!(value.as_primitive().typed_value::<i32>(), Some(expected));
                }
                None => assert!(object.field("a").is_none()),
            }

            let field_b = object
                .field("b")
                .ok_or_else(|| vortex_err!("expected field b"))?;
            let value = field_b
                .as_variant()
                .value()
                .ok_or_else(|| vortex_err!("expected non-null field b"))?;
            assert_eq!(
                value.as_utf8().value().map(|value| value.as_str()),
                Some(expected_b[idx])
            );
        }
        Ok(())
    }

    fn make_shredded_typed_array() -> VortexResult<ArrayRef> {
        let metadata = binary_view_array(&[
            EMPTY_VARIANT_METADATA_BYTES,
            EMPTY_VARIANT_METADATA_BYTES,
            EMPTY_VARIANT_METADATA_BYTES,
        ]);
        let typed_value: ArrowArrayRef = Arc::new(Int32Array::from(vec![Some(10), None, Some(30)]));

        let struct_array = StructArray::try_new(
            vec![
                Arc::new(Field::new("metadata", DataType::BinaryView, false)),
                Arc::new(Field::new("typed_value", DataType::Int32, true)),
            ]
            .into(),
            vec![metadata, typed_value],
            None,
        )?;
        let arrow_variant = ArrowVariantArray::try_new(&struct_array)?;
        ParquetVariant::from_arrow_variant(&arrow_variant, &SESSION.arrow())
    }

    fn assert_typed_value_i32(
        array: &ArrayRef,
        expected: impl IntoIterator<Item = Option<i32>>,
    ) -> VortexResult<()> {
        let mut ctx = SESSION.create_execution_ctx();
        let reduced = array.optimize_ctx(&SESSION)?;
        let reduced_variant = reduced.as_::<ParquetVariant>();
        let typed_value = reduced_variant
            .typed_value()
            .ok_or_else(|| vortex_err!("expected typed_value child"))?;

        assert_arrays_eq!(
            typed_value,
            PrimitiveArray::from_option_iter(expected),
            &mut ctx
        );
        Ok(())
    }

    #[test]
    fn test_slice_shredded_typed_value() -> VortexResult<()> {
        let arr = make_shredded_typed_array()?;

        let sliced = arr.slice(1..3)?;
        assert_typed_value_i32(&sliced, [None, Some(30)])
    }

    #[test]
    fn test_filter_shredded_typed_value() -> VortexResult<()> {
        let arr = make_shredded_typed_array()?;
        let filtered = arr.filter(Mask::from_iter([true, true, false]))?;

        assert_typed_value_i32(&filtered, [Some(10), None])
    }

    #[test]
    fn test_take_shredded_typed_value() -> VortexResult<()> {
        let arr = make_shredded_typed_array()?;
        let taken = arr.take(PrimitiveArray::from_iter([2u64, 1, 0]).into_array())?;

        assert_typed_value_i32(&taken, [Some(30), None, Some(10)])
    }

    #[test]
    fn test_variant_get_direct_parquet_uses_shredded_and_raw_fallback() -> VortexResult<()> {
        let parquet = make_partially_shredded_parquet_array()?;

        let result = execute_variant_get(
            parquet,
            "$.a",
            Some(VortexDType::Primitive(PType::I32, Nullability::NonNullable)),
        )?;

        assert_arrays_eq!(
            result,
            PrimitiveArray::from_option_iter([Some(10), Some(30), None]),
            &mut SESSION.create_execution_ctx()
        );
        Ok(())
    }

    #[test]
    fn test_variant_get_direct_parquet_uses_raw_storage_for_unshredded_path() -> VortexResult<()> {
        let parquet = make_partially_shredded_parquet_array()?;

        let result = execute_variant_get(
            parquet,
            "$.b",
            Some(VortexDType::Utf8(Nullability::NonNullable)),
        )?;

        assert_arrays_eq!(
            result,
            VarBinArray::from(vec![Some("left"), Some("right"), Some("missing_a")]),
            &mut SESSION.create_execution_ctx()
        );
        Ok(())
    }

    #[test]
    fn test_variant_get_canonicalized_parquet_uses_top_level_shredded() -> VortexResult<()> {
        let canonical = make_partially_shredded_object_array()?;
        let canonical_variant = canonical.as_::<Variant>();

        let core_storage = canonical_variant
            .core_storage()
            .as_opt::<ParquetVariant>()
            .ok_or_else(|| vortex_err!("expected parquet variant core storage"))?;
        assert!(core_storage.typed_value().is_none());
        assert!(core_storage.value().is_some());

        let shredded = canonical_variant
            .shredded()
            .ok_or_else(|| vortex_err!("expected canonical shredded child"))?
            .clone()
            .execute::<VortexStructArray>(&mut SESSION.create_execution_ctx())?;
        assert_eq!(
            shredded.unmasked_field_by_name("a")?.dtype(),
            &VortexDType::Variant(Nullability::Nullable)
        );
        // `b` has only a `value` column, which holds its value, so it stays as a Variant field.
        assert_eq!(
            shredded.unmasked_field_by_name("b")?.dtype(),
            &VortexDType::Variant(Nullability::Nullable)
        );

        let result = execute_variant_get(
            canonical.clone(),
            "$.a",
            Some(VortexDType::Primitive(PType::I32, Nullability::NonNullable)),
        )?;

        assert_arrays_eq!(
            result,
            PrimitiveArray::from_option_iter([Some(10), Some(30), None]),
            &mut SESSION.create_execution_ctx()
        );

        let result = execute_variant_get(
            canonical,
            "$.b",
            Some(VortexDType::Utf8(Nullability::NonNullable)),
        )?;

        assert_arrays_eq!(
            result,
            VarBinArray::from(vec![Some("left"), Some("right"), Some("missing_a")]),
            &mut SESSION.create_execution_ctx()
        );
        Ok(())
    }

    #[test]
    fn test_variant_get_filtered_shredded_list() -> VortexResult<()> {
        let json: ArrowArrayRef = Arc::new(StringArray::from(vec![
            r#"{"a":1,"tags":[10,"x"]}"#,
            r#"{"a":2,"tags":[30]}"#,
            r#"{"a":3,"tags":[40,50]}"#,
        ]));
        let list_type = DataType::List(Arc::new(Field::new("item", DataType::Int32, true)));
        let shredding = ShreddedSchemaBuilder::new()
            .with_path("a", &DataType::Int32)?
            .with_path("tags", &list_type)?
            .build();
        let shredded = shred_variant(&json_to_variant(&json)?, &shredding)?;
        let parquet_array = ParquetVariant::from_arrow_variant(&shredded, &SESSION.arrow())?;
        let filtered = parquet_array.filter(Mask::from_iter([true, false, true]))?;
        let mut ctx = SESSION.create_execution_ctx();

        assert_arrays_eq!(
            execute_variant_get(
                filtered.clone(),
                "$.a",
                Some(VortexDType::Primitive(PType::I64, Nullability::Nullable)),
            )?,
            PrimitiveArray::from_option_iter([Some(1i64), Some(3)]),
            &mut ctx
        );
        assert_arrays_eq!(
            execute_variant_get(
                filtered.clone(),
                "$.tags[0]",
                Some(VortexDType::Primitive(PType::I64, Nullability::Nullable)),
            )?,
            PrimitiveArray::from_option_iter([Some(10i64), Some(40)]),
            &mut ctx
        );
        assert_arrays_eq!(
            execute_variant_get(
                filtered,
                "$.tags[1]",
                Some(VortexDType::Utf8(Nullability::Nullable)),
            )?,
            VarBinViewArray::from_iter_nullable_str([Some("x"), None]),
            &mut ctx
        );
        Ok(())
    }

    /// A chunk whose field `b` is shredded with only a `value` column, and an unshredded chunk,
    /// canonicalize to one Variant whose shredded child is null in the rows of the unshredded
    /// chunk. Those rows must read `b` from the core storage.
    #[test]
    fn test_variant_get_reads_core_for_rows_padded_by_canonicalization() -> VortexResult<()> {
        // Metadata with the dictionary `["b"]`, and the short string "left".
        let metadata = binary_view_array(&[b"\x01\x01\x00\x01b".as_slice()]);
        let b_value = binary_view_array(&[b"\x11left".as_slice()]);
        let b_shell: ArrowArrayRef = Arc::new(StructArray::try_new(
            vec![Arc::new(Field::new("value", DataType::BinaryView, true))].into(),
            vec![b_value],
            None,
        )?);
        let typed_value: ArrowArrayRef = Arc::new(StructArray::try_new(
            vec![Arc::new(Field::new(
                "b",
                b_shell.data_type().clone(),
                false,
            ))]
            .into(),
            vec![b_shell],
            None,
        )?);
        let storage = StructArray::try_new(
            vec![
                Arc::new(Field::new("metadata", DataType::BinaryView, false)),
                Arc::new(Field::new("value", DataType::BinaryView, true)),
                Arc::new(Field::new(
                    "typed_value",
                    typed_value.data_type().clone(),
                    true,
                )),
            ]
            .into(),
            vec![metadata, nullable_binary_view_array(&[None]), typed_value],
            None,
        )?;
        let shredded = ParquetVariant::from_arrow_variant(
            &ArrowVariantArray::try_new(&storage)?,
            &SESSION.arrow(),
        )?;
        let unshredded = make_unshredded_json_array(vec![Some(r#"{"b":"right"}"#)])?;

        let dtype = shredded.dtype().clone();
        let chunked = ChunkedArray::try_new([shredded, unshredded], dtype)?.into_array();
        let mut ctx = SESSION.create_execution_ctx();
        let Canonical::Variant(canonical) = chunked.execute::<Canonical>(&mut ctx)? else {
            return Err(vortex_err!("expected canonical variant array"));
        };

        assert_arrays_eq!(
            execute_variant_get(
                canonical.into_array(),
                "$.b",
                Some(VortexDType::Utf8(Nullability::Nullable)),
            )?,
            VarBinViewArray::from_iter_nullable_str([Some("left"), Some("right")]),
            &mut ctx
        );
        Ok(())
    }

    #[test]
    fn test_variant_get_canonical_shredded_child_overrides_raw_core() -> VortexResult<()> {
        let canonical = make_canonical_raw_core_with_shredded_child()?;

        let result = execute_variant_get(
            canonical,
            "$.a",
            Some(VortexDType::Primitive(PType::I32, Nullability::NonNullable)),
        )?;

        assert_arrays_eq!(
            result,
            PrimitiveArray::from_option_iter([Some(10), Some(30), None]),
            &mut SESSION.create_execution_ctx()
        );
        Ok(())
    }

    #[test]
    fn test_variant_get_canonical_shredded_respects_nested_validity() -> VortexResult<()> {
        let canonical = make_canonical_raw_core_with_nested_nullable_shredded_child()?;

        let result = execute_variant_get(
            canonical,
            "$.a.b",
            Some(VortexDType::Primitive(PType::I32, Nullability::NonNullable)),
        )?;

        assert_arrays_eq!(
            result,
            PrimitiveArray::from_option_iter([Some(100), Some(20), Some(30)]),
            &mut SESSION.create_execution_ctx()
        );
        Ok(())
    }

    #[test]
    fn test_variant_get_canonical_shredded_untyped_uses_typed_rows() -> VortexResult<()> {
        let canonical = make_canonical_raw_core_with_nested_nullable_shredded_child()?;

        let result = execute_variant_get(canonical, "$.a.b", None)?;

        assert_variant_i32_scalars(&result, &[Some(100), Some(20), Some(30)])
    }

    #[test]
    fn test_variant_get_untyped_partial_object_preserves_raw_fields() -> VortexResult<()> {
        let canonical = make_partially_shredded_object_array()?;

        let direct_result =
            execute_variant_get(make_partially_shredded_parquet_array()?, "$", None)?;
        assert_variant_object_a_b(
            &direct_result,
            &[Some(10), Some(30), None],
            &["left", "right", "missing_a"],
        )?;

        let canonical_result = execute_variant_get(canonical, "$", None)?;
        assert_variant_object_a_b(
            &canonical_result,
            &[Some(10), Some(30), None],
            &["left", "right", "missing_a"],
        )
    }

    #[test]
    fn test_canonicalization_moves_shredded_child_out_of_core_storage() -> VortexResult<()> {
        let parquet_array = make_partially_shredded_parquet_array()?;
        assert!(
            parquet_array
                .as_::<ParquetVariant>()
                .typed_value()
                .is_some()
        );

        let mut ctx = SESSION.create_execution_ctx();
        let Canonical::Variant(canonical) = parquet_array.execute::<Canonical>(&mut ctx)? else {
            return Err(vortex_err!("expected canonical variant array"));
        };

        assert!(canonical.shredded().is_some());
        let core_storage = canonical
            .core_storage()
            .as_opt::<ParquetVariant>()
            .ok_or_else(|| vortex_err!("expected parquet variant core storage"))?;
        assert!(core_storage.typed_value().is_none());
        assert!(core_storage.value().is_some());

        Ok(())
    }

    fn make_large_unshredded_array() -> VortexResult<ArrayRef> {
        let mut builder = VariantArrayBuilder::new(16);
        for i in 0..16i32 {
            match i % 4 {
                0 => builder.append_variant(PqVariant::from(i)),
                1 => builder.append_variant(PqVariant::from(format!("row_{i}").as_str())),
                2 => builder.append_variant(PqVariant::from(i % 2 == 0)),
                _ => builder.append_variant(PqVariant::from(i64::from(i) * 100)),
            }
        }
        ParquetVariant::from_arrow_variant(&builder.build(), &SESSION.arrow())
    }

    #[test]
    fn test_take_with_nullable_indices_fills_valid_metadata() -> VortexResult<()> {
        let arr = make_unshredded_array()?;
        let indices = PrimitiveArray::from_option_iter([Some(0u64), None, Some(2)]).into_array();
        let mut ctx = SESSION.create_execution_ctx();
        let taken = <ParquetVariant as TakeReduce>::take(arr.as_::<ParquetVariant>(), &indices)?
            .ok_or_else(|| vortex_err!("ParquetVariant take must return Some"))?;

        let pv = taken.as_::<ParquetVariant>();
        assert_eq!(
            pv.metadata().dtype(),
            &VortexDType::Binary(Nullability::NonNullable)
        );
        for row in 0..pv.len() {
            let meta_scalar = pv.metadata().execute_scalar(row, &mut ctx)?;
            let meta_bytes = meta_scalar
                .as_binary()
                .value()
                .ok_or_else(|| vortex_err!("metadata row {row} must be non-null"))?;
            VariantMetadata::try_new(meta_bytes.as_slice())?;
        }
        assert_nulls!(&taken, [false, true, false]);
        assert_eq!(
            taken.execute_scalar(0, &mut ctx)?,
            arr.execute_scalar(0, &mut ctx)?.into_nullable()
        );
        assert_eq!(
            taken.execute_scalar(2, &mut ctx)?,
            arr.execute_scalar(2, &mut ctx)?.into_nullable()
        );
        Ok(())
    }

    #[rstest]
    #[case::unshredded(make_unshredded_array()?)]
    #[case::nullable(make_nullable_array()?)]
    #[case::unshredded_json(make_unshredded_json_array(vec![
        Some(r#"{"a": 1}"#),
        None,
        Some(r#"{"a": null}"#),
        Some(r#"{"b": "two"}"#),
        Some("42"),
    ])?)]
    #[case::partially_shredded(make_partially_shredded_parquet_array()?)]
    #[case::shredded_typed(make_shredded_typed_array()?)]
    #[case::large_unshredded(make_large_unshredded_array()?)]
    fn test_parquet_variant_filter_and_take_conformance(
        #[case] array: ArrayRef,
    ) -> VortexResult<()> {
        let mut ctx = SESSION.create_execution_ctx();
        test_filter_conformance(&array, &mut ctx);
        test_take_conformance(&array, &mut ctx);
        Ok(())
    }

    /// Decoding the storage once leaves a storage array whose children need no more decoding,
    /// whether or not the Variant was filtered first, and extracts the same values.
    #[rstest]
    #[case::whole(false)]
    #[case::filtered(true)]
    fn test_decode_unshredded_storage(#[case] filtered: bool) -> VortexResult<()> {
        let rows = vec![Some(r#"{"a":1}"#), Some(r#"{"a":2}"#), Some(r#"{"a":3}"#)];
        let array = make_unshredded_json_array(rows)?;
        let (array, expected) = if filtered {
            (
                array.filter(Mask::from_iter([true, false, true]))?,
                [Some(1i64), Some(3)].as_slice(),
            )
        } else {
            (array, [Some(1i64), Some(2), Some(3)].as_slice())
        };
        let mut ctx = SESSION.create_execution_ctx();

        let decoded = decode_unshredded_storage(array, &mut ctx)?;

        let variant = decoded.as_::<Variant>();
        let storage = variant
            .core_storage()
            .as_opt::<ParquetVariant>()
            .ok_or_else(|| vortex_err!("expected parquet variant core storage"))?;
        assert!(storage.metadata().is_canonical());
        assert!(storage.value().is_some_and(|value| value.is_canonical()));
        assert_arrays_eq!(
            execute_variant_get(
                decoded,
                "$.a",
                Some(VortexDType::Primitive(PType::I64, Nullability::Nullable)),
            )?,
            PrimitiveArray::from_option_iter(expected.iter().copied()),
            &mut ctx
        );
        Ok(())
    }

    /// A shredded Variant is left alone: its extractions read the shredded children.
    #[test]
    fn test_decode_unshredded_storage_keeps_shredded() -> VortexResult<()> {
        let events = make_nested_shredded_events()?;
        let mut ctx = SESSION.create_execution_ctx();

        let decoded = decode_unshredded_storage(events.clone(), &mut ctx)?;

        assert!(decoded.as_::<Variant>().shredded().is_some());
        assert_arrays_eq!(
            execute_variant_get(
                decoded,
                "$.kind",
                Some(VortexDType::Utf8(Nullability::Nullable)),
            )?,
            execute_variant_get(
                events,
                "$.kind",
                Some(VortexDType::Utf8(Nullability::Nullable)),
            )?,
            &mut ctx
        );
        Ok(())
    }

    /// Events shredded as `kind` and `commit.collection`, canonicalized. Only some events have a
    /// `commit`, and `commit.rev` stays in the residual value of `commit`.
    fn make_nested_shredded_events() -> VortexResult<ArrayRef> {
        let json: ArrowArrayRef = Arc::new(StringArray::from(vec![
            r#"{"kind":"commit","commit":{"collection":"post","rev":1}}"#,
            r#"{"kind":"identity"}"#,
            r#"{"kind":"commit","commit":{"collection":"like","rev":2}}"#,
        ]));
        let shredding = ShreddedSchemaBuilder::new()
            .with_path("kind", &DataType::Utf8)?
            .with_path("commit.collection", &DataType::Utf8)?
            .build();
        let shredded = shred_variant(&json_to_variant(&json)?, &shredding)?;
        let parquet_array = ParquetVariant::from_arrow_variant(&shredded, &SESSION.arrow())?;
        let mut ctx = SESSION.create_execution_ctx();
        let Canonical::Variant(canonical) = parquet_array.execute::<Canonical>(&mut ctx)? else {
            return Err(vortex_err!("expected canonical variant array"));
        };
        Ok(canonical.into_array())
    }

    /// The shapes in which a scan hands a Variant column to `variant_get`.
    #[derive(Clone, Copy, Debug)]
    enum Input {
        Canonical,
        Chunked,
        Filtered,
    }

    #[rstest]
    #[case::canonical(Input::Canonical, &[0, 1, 2])]
    #[case::chunked(Input::Chunked, &[0, 1, 2])]
    #[case::filtered(Input::Filtered, &[0, 2])]
    fn test_variant_get_nested_shredded_path(
        #[case] input: Input,
        #[case] rows: &[usize],
    ) -> VortexResult<()> {
        let events = make_nested_shredded_events()?;
        let array = match input {
            Input::Canonical => events,
            Input::Chunked => ChunkedArray::try_new(
                [events.slice(0..2)?, events.slice(2..3)?],
                events.dtype().clone(),
            )?
            .into_array(),
            Input::Filtered => events.filter(Mask::from_iter([true, false, true]))?,
        };
        let mut ctx = SESSION.create_execution_ctx();

        let collection = [Some("post"), None, Some("like")];
        assert_arrays_eq!(
            execute_variant_get(
                array.clone(),
                "$.commit.collection",
                Some(VortexDType::Utf8(Nullability::Nullable)),
            )?,
            VarBinViewArray::from_iter_nullable_str(rows.iter().map(|&row| collection[row])),
            &mut ctx
        );

        let rev = [Some(1i64), None, Some(2)];
        assert_arrays_eq!(
            execute_variant_get(
                array,
                "$.commit.rev",
                Some(VortexDType::Primitive(PType::I64, Nullability::Nullable)),
            )?,
            PrimitiveArray::from_option_iter(rows.iter().map(|&row| rev[row])),
            &mut ctx
        );
        Ok(())
    }

    #[test]
    fn test_variant_get_partially_shredded_struct_keeps_residual_fields() -> VortexResult<()> {
        let events = make_nested_shredded_events()?;
        let mut ctx = SESSION.create_execution_ctx();

        let requested = VortexDType::Struct(
            StructFields::new(
                FieldNames::from(["collection", "rev"]),
                vec![
                    VortexDType::Utf8(Nullability::Nullable),
                    VortexDType::Primitive(PType::I64, Nullability::Nullable),
                ],
            ),
            Nullability::Nullable,
        );
        let expected = VortexStructArray::try_from_iter_with_validity(
            [
                (
                    "collection",
                    VarBinViewArray::from_iter_nullable_str([Some("post"), None, Some("like")])
                        .into_array(),
                ),
                (
                    "rev",
                    PrimitiveArray::from_option_iter([Some(1i64), None, Some(2)]).into_array(),
                ),
            ],
            Validity::from_iter([true, false, true]),
        )?
        .into_array();

        assert_arrays_eq!(
            execute_variant_get(events, "$.commit", Some(requested))?,
            expected,
            &mut ctx
        );
        Ok(())
    }

    /// Rows whose value does not fit the shredded type stay in the residual value, and are
    /// extracted from there into the positions the typed column leaves null.
    #[rstest]
    #[case::as_string(DataType::Utf8, VortexDType::Utf8(Nullability::Nullable))]
    #[case::as_integer(
        DataType::Int64,
        VortexDType::Primitive(PType::I64, Nullability::Nullable)
    )]
    // Arrow reads "y" as true.
    #[case::strings_as_boolean(DataType::Utf8, VortexDType::Bool(Nullability::Nullable))]
    // Arrow rounds 12.345 to 12.35.
    #[case::decimal_to_smaller_scale(
        DataType::Decimal128(12, 3),
        VortexDType::Decimal(DecimalDType::new(12, 2), Nullability::Nullable)
    )]
    // Arrow parses "-2.345e1" as -23.45.
    #[case::strings_as_decimal(
        DataType::Utf8,
        VortexDType::Decimal(DecimalDType::new(12, 2), Nullability::Nullable)
    )]
    fn test_variant_get_fills_rows_the_shredded_column_lacks(
        #[case] shredded_type: DataType,
        #[case] requested: VortexDType,
    ) -> VortexResult<()> {
        let rows = vec![
            Some(r#"{"a":"x"}"#),
            Some(r#"{"a":7}"#),
            Some(r#"{"b":1}"#),
            Some(r#"{"a":"y"}"#),
            Some(r#"{"a":8}"#),
            Some(r#"{"a":true}"#),
            Some(r#"{"a":12.345}"#),
            Some(r#"{"a":" 1.005 "}"#),
            Some(r#"{"a":"-2.345e1"}"#),
        ];
        let unshredded = make_unshredded_json_array(rows.clone())?;

        let json: ArrowArrayRef = Arc::new(StringArray::from(rows));
        let shredding = ShreddedSchemaBuilder::new()
            .with_path("a", &shredded_type)?
            .build();
        let shredded = shred_variant(&json_to_variant(&json)?, &shredding)?;
        let shredded = ParquetVariant::from_arrow_variant(&shredded, &SESSION.arrow())?;
        let mut ctx = SESSION.create_execution_ctx();
        let Canonical::Variant(shredded) = shredded.execute::<Canonical>(&mut ctx)? else {
            return Err(vortex_err!("expected canonical variant array"));
        };

        let expected = execute_variant_get(unshredded, "$.a", Some(requested.clone()))?;
        assert!(
            !expected
                .validity()?
                .execute_mask(expected.len(), &mut ctx)?
                .all_false(),
            "the fixture must extract some values"
        );
        assert_arrays_eq!(
            execute_variant_get(shredded.into_array(), "$.a", Some(requested))?,
            expected,
            &mut ctx
        );
        Ok(())
    }

    /// Arrow shreds each object field to a nested Variant. A struct of such fields reads as the
    /// unshredded value does.
    #[rstest]
    #[case::complete(vec![Some(r#"{"a":1,"b":"x"}"#), Some(r#"{"a":2,"b":"y"}"#)])]
    #[case::mixed(vec![
        Some(r#"{"a":1,"b":"x"}"#),
        Some(r#"{"a":"2","b":"y"}"#),
        Some(r#"{"a":7.0,"b":"v"}"#),
        Some(r#"{"a":4.5,"b":"u"}"#),
        Some(r#"{"b":"z"}"#),
        None,
        Some(r#"{"a":3,"b":"w","c":true}"#),
    ])]
    fn test_variant_get_struct_of_arrow_shredded_fields(
        #[case] rows: Vec<Option<&str>>,
    ) -> VortexResult<()> {
        let unshredded = make_unshredded_json_array(rows.clone())?;

        let json: ArrowArrayRef = Arc::new(StringArray::from(rows));
        let shredding = ShreddedSchemaBuilder::new()
            .with_path("a", &DataType::Int64)?
            .with_path("b", &DataType::Utf8)?
            .build();
        let shredded = shred_variant(&json_to_variant(&json)?, &shredding)?;
        let shredded = ParquetVariant::from_arrow_variant(&shredded, &SESSION.arrow())?;
        let mut ctx = SESSION.create_execution_ctx();
        let Canonical::Variant(shredded) = shredded.execute::<Canonical>(&mut ctx)? else {
            return Err(vortex_err!("expected canonical variant array"));
        };

        let requested = VortexDType::Struct(
            StructFields::new(
                FieldNames::from(["a", "b"]),
                vec![
                    VortexDType::Primitive(PType::I64, Nullability::Nullable),
                    VortexDType::Utf8(Nullability::Nullable),
                ],
            ),
            Nullability::Nullable,
        );

        assert_arrays_eq!(
            execute_variant_get(shredded.into_array(), "$", Some(requested.clone()))?,
            execute_variant_get(unshredded, "$", Some(requested))?,
            &mut ctx
        );
        Ok(())
    }

    /// Draws a string that is often a number in the syntax that Arrow's decimal parser reads.
    fn draw_number_string(tc: &TestCase) -> String {
        if tc.draw(gs::booleans()) {
            let tokens = ["0", "1", "5", "9", ".", "-", "+", "e", "E", " "];
            return tc
                .draw(gs::vecs(gs::sampled_from(&tokens)).max_size(10))
                .concat();
        }

        let digits = |max_size| {
            tc.draw(gs::vecs(gs::sampled_from(&["0", "1", "4", "5", "9"])).max_size(max_size))
                .concat()
        };
        let sign = tc.draw(gs::sampled_from(&["", "-", "+"]));
        let integer = digits(20);
        let fraction = if tc.draw(gs::booleans()) {
            format!(".{}", digits(20))
        } else {
            String::new()
        };
        let exponent = if tc.draw(gs::booleans()) {
            let exponent_sign = tc.draw(gs::sampled_from(&["", "-", "+"]));
            format!(
                "e{exponent_sign}{}",
                tc.draw(gs::integers::<u8>().max_value(45))
            )
        } else {
            String::new()
        };
        format!("{sign}{integer}{fraction}{exponent}")
    }

    fn check_strings_convert_to_decimals_as_arrow_does(tc: &TestCase) -> VortexResult<()> {
        let precision = tc.draw(gs::integers::<u8>().min_value(1).max_value(38));
        let max_scale = i8::try_from(precision)?;
        let scale = tc.draw(gs::integers::<i8>().min_value(-10).max_value(max_scale));
        let requested =
            VortexDType::Decimal(DecimalDType::new(precision, scale), Nullability::Nullable);

        let len = tc.draw(gs::integers::<usize>().min_value(1).max_value(8));
        let rows = (0..len)
            .map(|_| format!(r#"{{"a":"{}"}}"#, draw_number_string(tc)))
            .collect::<Vec<_>>();
        let rows = rows
            .iter()
            .map(|row| Some(row.as_str()))
            .collect::<Vec<_>>();
        let unshredded = make_unshredded_json_array(rows.clone())?;

        let json: ArrowArrayRef = Arc::new(StringArray::from(rows));
        let shredding = ShreddedSchemaBuilder::new()
            .with_path("a", &DataType::Utf8)?
            .build();
        let shredded = shred_variant(&json_to_variant(&json)?, &shredding)?;
        let shredded = ParquetVariant::from_arrow_variant(&shredded, &SESSION.arrow())?;
        let mut ctx = SESSION.create_execution_ctx();
        let Canonical::Variant(shredded) = shredded.execute::<Canonical>(&mut ctx)? else {
            return Err(vortex_err!("expected canonical variant array"));
        };

        // The unshredded strings convert through Arrow, the shredded ones through Vortex.
        assert_arrays_eq!(
            execute_variant_get(shredded.into_array(), "$.a", Some(requested.clone()))?,
            execute_variant_get(unshredded, "$.a", Some(requested))?,
            &mut ctx
        );
        Ok(())
    }

    #[vortex_hegel::test(test_cases = 300)]
    fn shredded_strings_convert_to_decimals_as_arrow_does(tc: TestCase) {
        check_strings_convert_to_decimals_as_arrow_does(&tc)
            .vortex_expect("shredded strings must convert to decimals as Arrow converts them");
    }

    #[test]
    fn test_variant_get_nulls_integers_that_overflow_when_scaled() -> VortexResult<()> {
        let array = make_unshredded_json_array(vec![
            Some(r#"{"a":-9223372036854775808}"#),
            Some(r#"{"a":9223372036854775807}"#),
            Some(r#"{"a":999999999999999999}"#),
        ])?;
        let decimal = DecimalDType::new(38, 20);
        let requested = VortexDType::Decimal(decimal, Nullability::Nullable);
        let largest_scaled_integer = (10i128.pow(18) - 1) * 10i128.pow(20);
        let mut ctx = SESSION.create_execution_ctx();
        assert_arrays_eq!(
            execute_variant_get(array, "$.a", Some(requested))?,
            DecimalArray::from_option_iter([None, None, Some(largest_scaled_integer)], decimal),
            &mut ctx
        );
        Ok(())
    }

    fn check_values_convert_to_decimals_as_arrow_does(tc: &TestCase) -> VortexResult<()> {
        let shredded_types = [
            DataType::Int8,
            DataType::Int32,
            DataType::Int64,
            DataType::Float64,
            DataType::Boolean,
            DataType::Utf8,
            DataType::Decimal64(18, 4),
        ];
        let shredded_type = tc.draw(gs::sampled_from(&shredded_types));
        let precision = tc.draw(gs::integers::<u8>().min_value(1).max_value(38));
        let max_scale = i8::try_from(precision)?;
        let scale = tc.draw(gs::integers::<i8>().min_value(-10).max_value(max_scale));
        let requested =
            VortexDType::Decimal(DecimalDType::new(precision, scale), Nullability::Nullable);

        let values = [
            "0",
            "-1",
            "127",
            "2147483647",
            "-9223372036854775808",
            "2.5",
            "-0.125",
            "1e20",
            "true",
            r#""1.25""#,
            "12.3456",
        ];
        let len = tc.draw(gs::integers::<usize>().min_value(1).max_value(8));
        let rows = (0..len)
            .map(|_| format!(r#"{{"a":{}}}"#, tc.draw(gs::sampled_from(&values))))
            .collect::<Vec<_>>();
        let rows = rows
            .iter()
            .map(|row| Some(row.as_str()))
            .collect::<Vec<_>>();
        let unshredded = make_unshredded_json_array(rows.clone())?;

        let json: ArrowArrayRef = Arc::new(StringArray::from(rows));
        let shredding = ShreddedSchemaBuilder::new()
            .with_path("a", &shredded_type)?
            .build();
        let shredded = shred_variant(&json_to_variant(&json)?, &shredding)?;
        let shredded = ParquetVariant::from_arrow_variant(&shredded, &SESSION.arrow())?;
        let mut ctx = SESSION.create_execution_ctx();
        let Canonical::Variant(shredded) = shredded.execute::<Canonical>(&mut ctx)? else {
            return Err(vortex_err!("expected canonical variant array"));
        };

        assert_arrays_eq!(
            execute_variant_get(shredded.into_array(), "$.a", Some(requested.clone()))?,
            execute_variant_get(unshredded, "$.a", Some(requested))?,
            &mut ctx
        );
        Ok(())
    }

    /// The typed values of each shredded type convert through Vortex, the unshredded values
    /// through Arrow.
    #[vortex_hegel::test(test_cases = 300)]
    fn shredded_values_convert_to_decimals_as_arrow_does(tc: TestCase) {
        check_values_convert_to_decimals_as_arrow_does(&tc)
            .vortex_expect("shredded values must convert to decimals as Arrow converts them");
    }

    /// A chunked Variant builds one storage array, so that it compresses and deserializes as a
    /// single array.
    #[test]
    fn test_chunked_storage_executes_to_one_storage_array() -> VortexResult<()> {
        let first = make_unshredded_json_array(vec![Some(r#"{"a":1}"#), Some(r#"{"a":2}"#)])?;
        let second = make_unshredded_json_array(vec![Some(r#"{"a":3}"#)])?;
        let dtype = first.dtype().clone();
        let chunked = ChunkedArray::try_new([first, second], dtype)?.into_array();
        let mut ctx = SESSION.create_execution_ctx();

        let Canonical::Variant(canonical) = chunked.clone().execute::<Canonical>(&mut ctx)? else {
            return Err(vortex_err!("expected canonical variant array"));
        };
        assert!(canonical.core_storage().is::<ParquetVariant>());

        let requested = VortexDType::Primitive(PType::I64, Nullability::Nullable);
        assert_arrays_eq!(
            execute_variant_get(chunked, "$.a", Some(requested))?,
            PrimitiveArray::from_option_iter([Some(1i64), Some(2), Some(3)]),
            &mut ctx
        );
        Ok(())
    }

    /// Chunks of shredded storage build one storage array beside one shredded child, and keep
    /// every value.
    #[test]
    fn test_chunked_shredded_storage_builds_one_storage_array() -> VortexResult<()> {
        let json: ArrowArrayRef = Arc::new(StringArray::from(vec![
            r#"{"kind":"commit","n":1}"#,
            r#"{"kind":"identity","n":2}"#,
            r#"{"kind":"commit","n":3}"#,
        ]));
        let shredding = ShreddedSchemaBuilder::new()
            .with_path("kind", &DataType::Utf8)?
            .build();
        let shredded = shred_variant(&json_to_variant(&json)?, &shredding)?;
        let storage = ParquetVariant::from_arrow_variant(&shredded, &SESSION.arrow())?;
        let dtype = storage.dtype().clone();
        let chunked = ChunkedArray::try_new([storage.slice(0..2)?, storage.slice(2..3)?], dtype)?
            .into_array();
        let mut ctx = SESSION.create_execution_ctx();

        let Canonical::Variant(canonical) = chunked.clone().execute::<Canonical>(&mut ctx)? else {
            return Err(vortex_err!("expected canonical variant array"));
        };
        assert!(canonical.core_storage().is::<ParquetVariant>());
        assert!(canonical.shredded().is_some());

        assert_arrays_eq!(
            execute_variant_get(
                chunked.clone(),
                "$.kind",
                Some(VortexDType::Utf8(Nullability::Nullable))
            )?,
            VarBinViewArray::from_iter_nullable_str([
                Some("commit"),
                Some("identity"),
                Some("commit")
            ]),
            &mut ctx
        );
        let requested = VortexDType::Primitive(PType::I64, Nullability::Nullable);
        assert_arrays_eq!(
            execute_variant_get(chunked, "$.n", Some(requested))?,
            PrimitiveArray::from_option_iter([Some(1i64), Some(2), Some(3)]),
            &mut ctx
        );
        Ok(())
    }

    /// The struct that the Variant layout stores for [`make_nested_shredded_events`]: the core
    /// storage and the shredded child as fields, and an extraction of `path` as `dtype` from
    /// the Variant packed back from them, optimized.
    fn extraction_over_pack(
        path: &str,
        dtype: VortexDType,
        complete: bool,
    ) -> VortexResult<(ArrayRef, BoundExpression)> {
        let events = make_nested_shredded_events()?;
        let events = events.as_::<Variant>();
        let shredded = events
            .shredded()
            .ok_or_else(|| vortex_err!("expected a shredded child"))?
            .clone();
        let storage = VortexStructArray::try_new(
            FieldNames::from(["core", "shredded"]),
            vec![events.core_storage().clone(), shredded],
            events.len(),
            Validity::NonNullable,
        )?
        .into_array();

        let packed = variant_pack(
            get_item("core", root()),
            get_item("shredded", root()),
            complete,
        );
        let expr = variant_get(packed, parse_path(path)?, Some(dtype))
            .bind(storage.dtype())?
            .optimize_recursive()?;
        Ok((storage, expr))
    }

    /// An extraction from a packed Variant reads the shredded child alone when it holds the
    /// path, and the core storage alone when it does not.
    #[rstest]
    // A shredded leaf.
    #[case::shredded("$.kind", &[Some("commit"), Some("identity"), Some("commit")], "shredded")]
    // A leaf of a shredded object, which is a Variant of its own.
    #[case::nested("$.commit.collection", &[Some("post"), None, Some("like")], "shredded")]
    // A field that was not shredded is only in the core storage.
    #[case::unshredded("$.other", &[None, None, None], "core")]
    fn test_variant_get_over_complete_pack_reads_one_child(
        #[case] path: &str,
        #[case] expected: &[Option<&str>],
        #[case] child: &str,
    ) -> VortexResult<()> {
        let utf8 = VortexDType::Utf8(Nullability::Nullable);
        let (storage, expr) = extraction_over_pack(path, utf8, true)?;

        let read = expr.to_string();
        let other = if child == "core" { "shredded" } else { "core" };
        assert!(read.contains(child), "{read} must read {child}");
        assert!(!read.contains(other), "{read} must not read {other}");
        assert_arrays_eq!(
            storage.apply_bound(&expr)?,
            VarBinViewArray::from_iter_nullable_str(expected.iter().copied()),
            &mut SESSION.create_execution_ctx()
        );
        Ok(())
    }

    /// A shredded child that is not complete can have left a value in the core storage, so
    /// the extraction keeps both.
    #[test]
    fn test_variant_get_over_partial_pack_reads_both_children() -> VortexResult<()> {
        let utf8 = VortexDType::Utf8(Nullability::Nullable);
        let (storage, expr) = extraction_over_pack("$.kind", utf8, false)?;

        let read = expr.to_string();
        assert!(read.contains("core") && read.contains("shredded"), "{read}");
        assert_arrays_eq!(
            storage.apply_bound(&expr)?,
            VarBinViewArray::from_iter_nullable_str([
                Some("commit"),
                Some("identity"),
                Some("commit")
            ]),
            &mut SESSION.create_execution_ctx()
        );
        Ok(())
    }

    #[test]
    fn test_variant_get_untyped_shredded_list_index() -> VortexResult<()> {
        let json: ArrowArrayRef = Arc::new(StringArray::from(vec![
            r#"{"tags":[10,"x"]}"#,
            r#"{"tags":[30]}"#,
            r#"{"tags":[40,50]}"#,
        ]));
        let list_type = DataType::List(Arc::new(Field::new("item", DataType::Int32, true)));
        let shredding = ShreddedSchemaBuilder::new()
            .with_path("tags", &list_type)?
            .build();
        let shredded = shred_variant(&json_to_variant(&json)?, &shredding)?;
        let parquet_array = ParquetVariant::from_arrow_variant(&shredded, &SESSION.arrow())?;
        let mut ctx = SESSION.create_execution_ctx();
        let canonical = parquet_array.execute::<Canonical>(&mut ctx)?.into_array();

        let extracted = execute_variant_get(canonical, "$.tags[0]", None)?;
        assert_eq!(extracted.len(), 3);
        for (row, expected) in [10i32, 30, 40].into_iter().enumerate() {
            let value = extracted.execute_scalar(row, &mut ctx)?;
            assert_eq!(
                value
                    .as_variant()
                    .value()
                    .and_then(|value| value.as_primitive().typed_value::<i32>()),
                Some(expected)
            );
        }
        Ok(())
    }

    #[test]
    fn test_masked_nullable_parquet_variant_exports_and_extracts() -> VortexResult<()> {
        let storage = make_unshredded_json_array(vec![
            Some(r#"{"a":1}"#),
            None,
            Some(r#"{"a":3}"#),
            Some(r#"{"a":4}"#),
        ])?;
        let masked = storage.mask(BoolArray::from_iter([true, true, false, true]).into_array())?;
        let mut ctx = SESSION.create_execution_ctx();

        let arrow = masked.clone().execute_arrow(None, &mut ctx)?;
        assert_eq!(arrow.null_count(), 2);

        let requested = VortexDType::Primitive(PType::I64, Nullability::Nullable);
        assert_arrays_eq!(
            execute_variant_get(masked, "$.a", Some(requested))?,
            PrimitiveArray::from_option_iter([Some(1i64), None, None, Some(4)]),
            &mut ctx
        );
        Ok(())
    }

    #[test]
    fn test_complete_shredded_field_uses_constant_metadata() -> VortexResult<()> {
        let events = make_nested_shredded_events()?;
        let mut ctx = SESSION.create_execution_ctx();
        let variant = events.as_::<Variant>();
        let shredded = variant
            .shredded()
            .vortex_expect("shredded struct")
            .clone()
            .execute::<VortexStructArray>(&mut ctx)?;

        let kind = shredded
            .unmasked_field_by_name("kind")?
            .as_::<Variant>()
            .core_storage()
            .as_::<ParquetVariant>();
        assert!(kind.metadata().is::<Constant>());
        assert!(kind.value().vortex_expect("kind value").is::<Constant>());

        let commit = shredded
            .unmasked_field_by_name("commit")?
            .as_::<Variant>()
            .core_storage()
            .as_::<ParquetVariant>();
        assert!(!commit.metadata().is::<Constant>());

        let arrow = events.clone().execute_arrow(None, &mut ctx)?;
        assert_eq!(arrow.len(), 3);
        Ok(())
    }
}
