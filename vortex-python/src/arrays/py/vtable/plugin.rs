// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! [`ArrayPlugin`] implementation for [`PythonVTable`].

use vortex::array::ArrayDeserialization;
use vortex::array::ArrayId;
use vortex::array::ArrayPlugin;
use vortex::array::ArrayRef;
use vortex::array::ArraySerialization;
use vortex::array::VTable;
use vortex::error::VortexResult;
use vortex::error::vortex_bail;
use vortex::session::VortexSession;

use super::PythonVTable;

impl ArrayPlugin for PythonVTable {
    fn id(&self) -> ArrayId {
        VTable::id(self)
    }

    fn serialized_id(
        &self,
        _array: &ArrayRef,
        _session: &VortexSession,
    ) -> VortexResult<Option<ArrayId>> {
        Ok(None)
    }

    fn serialize(
        &self,
        _array: &ArrayRef,
        _session: &VortexSession,
    ) -> VortexResult<Option<ArraySerialization>> {
        Ok(None)
    }

    fn deserialize(
        &self,
        _parts: ArrayDeserialization<'_>,
        _session: &VortexSession,
    ) -> VortexResult<ArrayRef> {
        vortex_bail!("PythonArray deserialization is not supported");
    }
}
