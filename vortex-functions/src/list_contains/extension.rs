// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

use vortex_array::ArrayRef;
use vortex_array::ArrayView;
use vortex_array::IntoArray;
use vortex_array::arrays::Extension;
use vortex_array::arrays::extension::ExtensionArrayExt;
use vortex_error::VortexResult;

use crate::list_contains::ListContainsElementReduce;
use crate::list_contains::MembershipOptions;
use crate::list_contains::PreparedSet;

/// Pushes `list_contains` of a prepared set into the storage of extension needles, so that the rules
/// and kernels of the storage encoding apply.
impl ListContainsElementReduce for Extension {
    fn list_contains(
        list: &ArrayRef,
        needles: ArrayView<'_, Extension>,
        options: &MembershipOptions,
    ) -> VortexResult<Option<ArrayRef>> {
        let Some(set) = PreparedSet::set_of(list) else {
            return Ok(None);
        };
        // The storage dtypes can match where the extension dtypes do not, as for two time units.
        if !set.element_dtype().eq_ignore_nullability(needles.dtype()) {
            return Ok(None);
        }
        let Some(set) = set.storage_set() else {
            return Ok(None);
        };

        let set = PreparedSet::new_array(set.clone(), needles.len());
        Ok(Some(
            options
                .try_new_array(set, needles.storage_array().clone())?
                .into_array(),
        ))
    }
}
