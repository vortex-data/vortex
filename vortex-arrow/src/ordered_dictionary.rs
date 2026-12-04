// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! Plugin dispatch for Arrow ordered dictionaries.
//!
//! An ordered dictionary does not need an Arrow extension name. The [`ArrowSession`] routes it
//! here using the field's ordered flag, but only the array data holds the dictionary values.

use std::fmt::Debug;
use std::sync::Arc;

use arc_swap::ArcSwap;
use arrow_array::ArrayRef as ArrowArrayRef;
use arrow_schema::Field;
use vortex_array::ArrayRef;
use vortex_array::ExecutionCtx;
use vortex_array::dtype::DType;
use vortex_error::VortexResult;
use vortex_error::vortex_ensure;
use vortex_error::vortex_ensure_eq;

use crate::ArrowExport;
use crate::ArrowExportOptions;
use crate::ArrowImport;
use crate::ArrowSession;
use crate::ArrowSessionExt;

/// Converts between an Arrow ordered dictionary and a Vortex extension type.
///
/// An ordered dictionary is a dictionary [`Field`] with [`Field::dict_is_ordered`] set to true.
/// Its values sort by dictionary position rather than by value, as in a Polars `Enum` or an ordered
/// pandas `Categorical`. An unclaimed ordered dictionary fails to import rather than lose that
/// order.
///
/// The [`ArrowSession`] tries plugins in registration order. A plugin **must** defer inputs that it
/// does not own and fail for inputs that it owns but cannot convert.
///
/// Only the array data holds the dictionary values, so importing the field from
/// [`Self::to_arrow_field`] can fail. Importing the exported array **must** recover the original
/// dtype and values. Arrow comparison kernels ignore the ordered flag and compare the dictionary
/// values, so the [comparison rule](crate::ArrowExportVTable::execute_arrow) does not apply, but
/// the null rule does.
///
/// Register through [`ArrowSession::register_ordered_dictionary`]. Use the session's conversion
/// APIs or [`crate::ExecuteArrowExt`] rather than calling these methods directly.
pub trait ArrowOrderedDictionaryVTable: 'static + Send + Sync + Debug {
    /// Infer the Vortex dtype from the field, or return `None` to defer.
    #[allow(clippy::wrong_self_convention)]
    fn from_arrow_field(
        &self,
        field: &Field,
        session: &ArrowSession,
    ) -> VortexResult<Option<DType>>;

    /// Import the ordered dictionary, or defer with [`ArrowImport::Unsupported`].
    ///
    /// To defer, return ownership of the array. An import must follow the
    /// [import nullability rules](ArrowSession::from_arrow_array).
    #[allow(clippy::wrong_self_convention)]
    fn from_arrow_array(
        &self,
        array: ArrowArrayRef,
        field: &Field,
        session: &ArrowSession,
    ) -> VortexResult<ArrowImport>;

    /// Infer the ordered dictionary field for the dtype, or return `None` to defer.
    fn to_arrow_field(
        &self,
        name: &str,
        dtype: &DType,
        session: &ArrowSession,
    ) -> VortexResult<Option<Field>>;

    /// Export the extension array to the ordered dictionary, or defer with
    /// [`ArrowExport::Unsupported`].
    ///
    /// To defer, return ownership of the array. Pass the same [`ArrowExportOptions`] to storage
    /// exports.
    fn execute_arrow(
        &self,
        array: ArrayRef,
        target: &Field,
        options: &ArrowExportOptions,
        ctx: &mut ExecutionCtx,
    ) -> VortexResult<ArrowExport>;
}

/// Shared handle to an ordered dictionary plugin.
pub type ArrowOrderedDictionaryVTableRef = Arc<dyn ArrowOrderedDictionaryVTable>;

/// Session clones share the registry and read its plugins in registration order.
#[derive(Clone, Debug, Default)]
pub(crate) struct OrderedDictionaryRegistry {
    plugins: Arc<ArcSwap<Vec<ArrowOrderedDictionaryVTableRef>>>,
}

impl OrderedDictionaryRegistry {
    pub(crate) fn register(&self, plugin: ArrowOrderedDictionaryVTableRef) {
        self.plugins.rcu(|plugins| {
            let mut plugins = Vec::clone(plugins);
            plugins.push(ArrowOrderedDictionaryVTableRef::clone(&plugin));
            plugins
        });
    }

    pub(crate) fn is_empty(&self) -> bool {
        self.plugins.load().is_empty()
    }

    pub(crate) fn infer_field(
        &self,
        name: &str,
        dtype: &DType,
        session: &ArrowSession,
    ) -> VortexResult<Option<Field>> {
        // A field alone may not contain enough information to recover the dtype.
        for plugin in self.plugins.load_full().iter() {
            if let Some(field) = plugin.to_arrow_field(name, dtype, session)? {
                vortex_ensure!(
                    field.dict_is_ordered() == Some(true),
                    "Arrow ordered dictionary plugin {plugin:?} must build an ordered dictionary \
                     field for {dtype}, got {}",
                    field.data_type()
                );

                return Ok(Some(field));
            }
        }

        Ok(None)
    }

    pub(crate) fn infer_dtype(
        &self,
        field: &Field,
        session: &ArrowSession,
    ) -> VortexResult<Option<DType>> {
        if field.dict_is_ordered() != Some(true) {
            return Ok(None);
        }

        for plugin in self.plugins.load_full().iter() {
            if let Some(dtype) = plugin.from_arrow_field(field, session)? {
                return Ok(Some(dtype));
            }
        }

        Ok(None)
    }

    pub(crate) fn import_array(
        &self,
        mut array: ArrowArrayRef,
        field: &Field,
        session: &ArrowSession,
    ) -> VortexResult<ArrowImport> {
        if field.dict_is_ordered() != Some(true) {
            return Ok(ArrowImport::Unsupported(array));
        }

        // Parents reuse Arrow offsets into this array, even when a plugin declines the import.
        let len = array.len();
        for plugin in self.plugins.load_full().iter() {
            match plugin.from_arrow_array(array, field, session)? {
                ArrowImport::Imported(imported) => {
                    vortex_ensure_eq!(
                        imported.len(),
                        len,
                        "Arrow ordered dictionary plugin {plugin:?} must preserve import length"
                    );

                    return Ok(ArrowImport::Imported(imported));
                }
                ArrowImport::Unsupported(declined) => {
                    vortex_ensure_eq!(
                        declined.len(),
                        len,
                        "Arrow ordered dictionary plugin {plugin:?} must preserve declined import length"
                    );
                    array = declined;
                }
            }
        }

        Ok(ArrowImport::Unsupported(array))
    }
}

/// Offers an extension array to the ordered dictionary plugins when the target is ordered.
pub(crate) fn export_ordered_dictionary(
    mut array: ArrayRef,
    target: &Field,
    options: &ArrowExportOptions,
    ctx: &mut ExecutionCtx,
) -> VortexResult<ArrowExport> {
    if target.dict_is_ordered() != Some(true) || !array.dtype().is_extension() {
        return Ok(ArrowExport::Unsupported(array));
    }

    let plugins = ctx
        .session()
        .arrow()
        .ordered_dictionaries()
        .plugins
        .load_full();
    let len = array.len();

    for plugin in plugins.iter() {
        match plugin.execute_arrow(array, target, options, ctx)? {
            ArrowExport::Exported(arrow) => {
                vortex_ensure_eq!(
                    arrow.len(),
                    len,
                    "Arrow ordered dictionary plugin {plugin:?} must preserve export length"
                );

                return Ok(ArrowExport::Exported(arrow));
            }
            ArrowExport::Unsupported(declined) => array = declined,
        }
    }

    Ok(ArrowExport::Unsupported(array))
}
