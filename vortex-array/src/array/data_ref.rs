// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

use std::any::Any;
use std::fmt::Debug;
use std::fmt::Display;
use std::fmt::Formatter;
use std::sync::Arc;

use crate::ArrayRef;
use crate::array::ArrayData;
use crate::array::ArrayId;
use crate::array::VTable;

/// A type-erased [`ArrayData`]: an encoding's vtable and its data, without children.
///
/// This is the array counterpart of [`ScalarFnRef`](crate::scalar_fn::ScalarFnRef). Build one
/// with [`ArrayData::erased`], or take an existing array's with [`ArrayRef::array_data`].
///
/// [`ArrayRef::array_data`]: crate::ArrayRef::array_data
#[derive(Clone)]
pub struct ArrayDataRef(Arc<dyn DynArrayDataRef>);

impl ArrayDataRef {
    pub(crate) fn new<V: VTable>(data: ArrayData<V>) -> Self {
        Self(Arc::new(data))
    }

    /// Returns the id of the encoding.
    pub fn id(&self) -> ArrayId {
        self.0.id()
    }

    /// Returns whether the encoding is `V`.
    pub fn is<V: VTable>(&self) -> bool {
        self.0.as_any().is::<ArrayData<V>>()
    }

    /// Returns the encoding's data if the encoding is `V`.
    pub fn as_opt<V: VTable>(&self) -> Option<&V::TypedArrayData> {
        self.downcast_ref::<V>().map(ArrayData::data)
    }

    /// Returns the typed [`ArrayData`] if the encoding is `V`.
    pub fn downcast_ref<V: VTable>(&self) -> Option<&ArrayData<V>> {
        self.0.as_any().downcast_ref::<ArrayData<V>>()
    }

    /// Returns the encoding's data, erased.
    pub fn data_any(&self) -> &dyn Any {
        self.0.data_any()
    }
}

/// An array's own vtable and data. See [`ArrayRef::array_data`](crate::ArrayRef::array_data).
impl From<&ArrayRef> for ArrayDataRef {
    fn from(array: &ArrayRef) -> Self {
        array.array_data()
    }
}

impl<V: VTable> From<ArrayData<V>> for ArrayDataRef {
    fn from(data: ArrayData<V>) -> Self {
        data.erased()
    }
}

impl Debug for ArrayDataRef {
    fn fmt(&self, f: &mut Formatter<'_>) -> std::fmt::Result {
        Debug::fmt(&*self.0, f)
    }
}

impl Display for ArrayDataRef {
    fn fmt(&self, f: &mut Formatter<'_>) -> std::fmt::Result {
        self.0.fmt_display(f)
    }
}

/// The object-safe trait behind [`ArrayDataRef`], implemented only by [`ArrayData`].
trait DynArrayDataRef: 'static + Send + Sync + Debug {
    fn as_any(&self) -> &dyn Any;
    fn id(&self) -> ArrayId;
    fn data_any(&self) -> &dyn Any;
    fn fmt_display(&self, f: &mut Formatter<'_>) -> std::fmt::Result;
}

impl<V: VTable> DynArrayDataRef for ArrayData<V> {
    fn as_any(&self) -> &dyn Any {
        self
    }

    fn id(&self) -> ArrayId {
        self.vtable.id()
    }

    fn data_any(&self) -> &dyn Any {
        &self.data
    }

    fn fmt_display(&self, f: &mut Formatter<'_>) -> std::fmt::Result {
        write!(f, "{}({})", self.vtable.id(), self.data)
    }
}

#[cfg(test)]
mod tests {
    use vortex_buffer::buffer;
    use vortex_error::VortexResult;
    use vortex_error::vortex_err;

    use crate::IntoArray;
    use crate::arrays::Bool;
    use crate::arrays::Primitive;
    use crate::arrays::PrimitiveArray;
    use crate::validity::Validity;

    #[test]
    fn array_data_of_an_array() {
        let array = PrimitiveArray::from_iter([1i32, 2, 3]).into_array();
        let data = array.array_data();

        assert_eq!(data.id(), array.encoding_id());
        assert!(data.is::<Primitive>());
        assert!(!data.is::<Bool>());
        assert!(data.as_opt::<Primitive>().is_some());
        assert!(data.as_opt::<Bool>().is_none());
        assert!(data.downcast_ref::<Primitive>().is_some());
    }

    #[test]
    fn erased_array_data_keeps_its_encoding() -> VortexResult<()> {
        let array = PrimitiveArray::new(buffer![1u8, 2], Validity::NonNullable).into_array();
        let data = array.array_data();
        let typed = data
            .downcast_ref::<Primitive>()
            .ok_or_else(|| vortex_err!("array data of a primitive array"))?;

        assert_eq!(typed.clone().erased().id(), data.id());
        Ok(())
    }
}
