// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! Typed and inner representations of extension dtypes.
//!
//! - [`ExtDType<V>`]: The public typed wrapper, parameterized by a concrete [`ExtVTable`].
//! - [`DynExtDType`]: The private sealed trait for type-erased dispatch.

use std::any::Any;
use std::fmt;
use std::hash::Hash;
use std::hash::Hasher;
use std::sync::Arc;

use vortex_error::VortexResult;
use vortex_error::vortex_bail;
use vortex_error::vortex_ensure;
use vortex_error::vortex_panic;

use crate::dtype::Claims;
use crate::dtype::DType;
use crate::dtype::Nullability;
use crate::dtype::extension::ExtDTypeRef;
use crate::dtype::extension::ExtId;
use crate::dtype::extension::ExtVTable;
use crate::dtype::extension::LegacyExtStorage;
use crate::dtype::extension::foreign::ForeignExtDType;
use crate::dtype::extension::foreign::ForeignExtMetadata;
use crate::scalar::ScalarValue;

/// A typed extension data type, parameterized by a concrete [`ExtVTable`].
///
/// [`try_new()`] and [`try_with_vtable()`] construct a dtype from complete metadata.
/// [`try_from_storage`](Self::try_from_storage) reconstructs metadata from its stored metadata and storage.
/// [`erased()`] returns an [`ExtDTypeRef`] for type-erased dispatch.
///
/// [`try_new()`]: ExtDType::try_new
/// [`try_with_vtable()`]: ExtDType::try_with_vtable
/// [`erased()`]: ExtDType::erased
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct ExtDType<V: ExtVTable> {
    /// The extension dtype vtable.
    vtable: V,
    /// The extension dtype metadata.
    metadata: V::Metadata,
    /// The declared storage dtype with this dtype's top-level nullability.
    ///
    /// Cached so that [`storage_dtype`](Self::storage_dtype) can return a reference.
    storage_dtype: DType,
}

/// Convenience implementation for zero-sized VTables (or VTables that implement `Default`).
impl<V: ExtVTable + Default> ExtDType<V> {
    /// Reconstructs a dtype from stored metadata and its complete storage dtype.
    ///
    /// See [`try_from_storage_with_vtable`](Self::try_from_storage_with_vtable) for the checks.
    pub fn try_from_storage(
        stored_metadata: V::StoredMetadata,
        storage_dtype: DType,
    ) -> VortexResult<Self> {
        Self::try_from_storage_with_vtable(V::default(), stored_metadata, storage_dtype)
    }

    /// Creates a new extension dtype with the given metadata and nullability, as
    /// [`try_with_vtable`](Self::try_with_vtable) does.
    pub fn try_new(metadata: V::Metadata, nullability: Nullability) -> VortexResult<Self> {
        Self::try_with_vtable(V::default(), metadata, nullability)
    }
}

#[expect(clippy::same_name_method)]
impl<V: ExtVTable> ExtDType<V> {
    /// Reconstructs a dtype whose declaration exactly matches the supplied storage.
    ///
    /// The storage's top-level nullability belongs to the resulting dtype. Reconstruction sees
    /// a nullable outer level, so that level cannot affect the metadata.
    ///
    /// # Errors
    ///
    /// Returns an error if metadata cannot be reconstructed or validated, or if the supplied
    /// storage dtype differs from the declaration or has disallowed nullability. The declared
    /// storage must also hold every claim of the extension dtype.
    pub fn try_from_storage_with_vtable(
        vtable: V,
        stored_metadata: V::StoredMetadata,
        storage_dtype: DType,
    ) -> VortexResult<Self> {
        let normalized = storage_dtype.as_nullable();
        let metadata = vtable.metadata_from_storage(stored_metadata, &normalized)?;
        V::validate_metadata(&metadata)?;

        let declared = V::storage_dtype(&metadata).as_nullable();

        // Array reads decode storage children with the declaration. A different stored form,
        // including different nested nullability, would be misread instead of rejected.
        if declared != normalized {
            // Report a mismatch without trying to make nullable-only storage non-nullable.
            let expected = if declared.has_non_nullable_form() {
                declared.with_nullability(storage_dtype.nullability())
            } else {
                declared
            };
            vortex_bail!(
                "{} storage must be {expected}, got {storage_dtype}",
                vtable.id()
            );
        }

        Self::try_from_validated_metadata(vtable, metadata, storage_dtype)
    }

    /// Creates a new extension dtype with the given metadata and nullability.
    ///
    /// The storage dtype is the one that [`ExtVTable::storage_dtype`] declares for `metadata`, with
    /// `nullability` at the top level.
    ///
    /// # Errors
    ///
    /// Returns an error if [`ExtVTable::validate_metadata`] rejects `metadata`, or if a
    /// non-nullable result is requested but either the metadata or storage only permits nullable
    /// dtypes. The declared storage must also hold every claim of the extension dtype.
    pub fn try_with_vtable(
        vtable: V,
        metadata: V::Metadata,
        nullability: Nullability,
    ) -> VortexResult<Self> {
        V::validate_metadata(&metadata)?;
        let storage_dtype = V::storage_dtype(&metadata);

        if nullability == Nullability::NonNullable && !storage_dtype.has_non_nullable_form() {
            vortex_bail!(
                "{} storage must have a non-nullable form, got {storage_dtype}",
                vtable.id()
            );
        }

        Self::try_from_validated_metadata(
            vtable,
            metadata,
            storage_dtype.with_nullability(nullability),
        )
    }

    /// Checks nullability and claims once metadata is valid and storage matches the declaration.
    fn try_from_validated_metadata(
        vtable: V,
        metadata: V::Metadata,
        storage_dtype: DType,
    ) -> VortexResult<Self> {
        vortex_ensure!(
            storage_dtype.is_nullable() || V::allows_non_nullable(&metadata),
            "{} must be nullable with metadata [{metadata}], got {:#}",
            vtable.id(),
            storage_dtype.nullability()
        );
        for claim in V::claims(&metadata).iter() {
            vortex_ensure!(
                storage_dtype.holds(claim),
                "{} claims {claim}, but its storage dtype {storage_dtype} does not hold it",
                vtable.id()
            );
        }

        Ok(Self {
            vtable,
            metadata,
            storage_dtype,
        })
    }

    /// Returns the identifier of the extension type.
    pub fn id(&self) -> ExtId {
        self.vtable.id()
    }

    /// Returns the vtable of the extension type.
    pub fn vtable(&self) -> &V {
        &self.vtable
    }

    /// Returns the metadata of the extension type.
    pub fn metadata(&self) -> &V::Metadata {
        &self.metadata
    }

    /// Returns the storage dtype of the extension type.
    pub fn storage_dtype(&self) -> &DType {
        &self.storage_dtype
    }

    /// Returns a new [`ExtDTypeRef`] with the given nullability.
    ///
    /// Changes only the outer level of the storage dtype. Metadata and claims are independent
    /// of top-level nullability, so validation runs only during initial construction.
    ///
    /// # Panics
    ///
    /// Panics if a non-nullable result is requested but either the metadata or storage only
    /// permits nullable dtypes.
    pub fn with_nullability(&self, nullability: Nullability) -> ExtDTypeRef {
        if nullability == Nullability::NonNullable
            && self.storage_dtype.is_nullable()
            && !V::allows_non_nullable(&self.metadata)
        {
            vortex_panic!(
                "{} must be nullable with metadata [{}], got {nullability:#}",
                self.id(),
                self.metadata
            );
        }

        Self {
            vtable: self.vtable.clone(),
            metadata: self.metadata.clone(),
            storage_dtype: self.storage_dtype.with_nullability(nullability),
        }
        .erased()
    }

    /// Serializes the metadata into a byte vector.
    pub fn serialize_metadata(&self) -> VortexResult<Vec<u8>> {
        V::serialize_metadata(&self.vtable, &self.metadata)
    }

    /// Validates that the given storage scalar value is valid for this dtype.
    pub fn validate_scalar_value(&self, storage_value: &ScalarValue) -> VortexResult<()> {
        V::validate_scalar_value(self, storage_value)
    }

    /// Erase the concrete type information, returning a type-erased extension dtype.
    pub fn erased(self) -> ExtDTypeRef {
        ExtDTypeRef(Arc::new(self))
    }
}

impl ExtDType<ForeignExtDType> {
    /// Keeps storage from the wire, even if it is already non-nullable. Only the owning
    /// plugin can decide whether to accept that storage.
    pub(super) fn from_foreign_storage(
        vtable: ForeignExtDType,
        metadata: ForeignExtMetadata,
        storage_dtype: DType,
    ) -> Self {
        Self {
            vtable,
            metadata,
            storage_dtype,
        }
    }
}

/// An object-safe, sealed trait for type-erased extension dtype dispatch.
///
/// Methods that have a corresponding inherent method on [`ExtDType<V>`] are thin forwarders
/// (e.g. `id`, `storage_dtype`). Methods that exist only for erased dispatch have no
/// inherent counterpart (e.g. `as_any`, `metadata_any`, `metadata_eq`).
pub(super) trait DynExtDType: 'static + Send + Sync + super::sealed::Sealed {
    fn as_any(&self) -> &dyn Any;
    fn id(&self) -> ExtId;
    fn storage_dtype(&self) -> &DType;
    fn legacy_storage(&self) -> Option<LegacyExtStorage>;
    fn claims(&self) -> Claims;
    fn has_non_nullable_form(&self) -> bool;
    fn metadata_any(&self) -> &dyn Any;
    fn metadata_debug(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result;
    fn metadata_display(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result;
    fn metadata_eq(&self, other: &dyn Any) -> bool;
    fn metadata_hash(&self, state: &mut dyn Hasher);
    fn serialize_metadata(&self) -> VortexResult<Vec<u8>>;
    fn with_nullability(&self, nullability: Nullability) -> ExtDTypeRef;
    fn validate_scalar_value(&self, storage_value: &ScalarValue) -> VortexResult<()>;
    fn value_display(&self, f: &mut fmt::Formatter<'_>, storage_value: &ScalarValue)
    -> fmt::Result;
}

/// Blanket impl: thin forwarder to `ExtDType<V>` inherent methods.
///
/// Rust's method resolution picks inherent methods over trait methods, so `self.id()` etc.
/// call the inherent impl, not this trait impl (no infinite recursion).
impl<V: ExtVTable> DynExtDType for ExtDType<V> {
    fn as_any(&self) -> &dyn Any {
        self
    }

    fn id(&self) -> ExtId {
        self.id()
    }

    fn storage_dtype(&self) -> &DType {
        self.storage_dtype()
    }

    fn legacy_storage(&self) -> Option<LegacyExtStorage> {
        V::legacy_storage(self.storage_dtype().nullability())
    }

    fn claims(&self) -> Claims {
        V::claims(&self.metadata)
    }

    fn has_non_nullable_form(&self) -> bool {
        !self.storage_dtype.is_nullable()
            || (V::allows_non_nullable(&self.metadata)
                && self.storage_dtype.has_non_nullable_form())
    }

    fn metadata_any(&self) -> &dyn Any {
        &self.metadata
    }

    fn metadata_debug(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        <V::Metadata as fmt::Debug>::fmt(&self.metadata, f)
    }

    fn metadata_display(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        <V::Metadata as fmt::Display>::fmt(&self.metadata, f)
    }

    fn metadata_eq(&self, other: &dyn Any) -> bool {
        let Some(other) = other.downcast_ref::<V::Metadata>() else {
            return false;
        };
        <V::Metadata as PartialEq>::eq(&self.metadata, other)
    }

    fn metadata_hash(&self, mut state: &mut dyn Hasher) {
        <V::Metadata as Hash>::hash(&self.metadata, &mut state);
    }

    fn serialize_metadata(&self) -> VortexResult<Vec<u8>> {
        self.serialize_metadata()
    }

    fn with_nullability(&self, nullability: Nullability) -> ExtDTypeRef {
        self.with_nullability(nullability)
    }

    fn validate_scalar_value(&self, storage_value: &ScalarValue) -> VortexResult<()> {
        self.validate_scalar_value(storage_value)
    }

    fn value_display(
        &self,
        f: &mut fmt::Formatter<'_>,
        storage_value: &ScalarValue,
    ) -> fmt::Result {
        match V::unpack_native(self, storage_value) {
            Ok(native) => fmt::Display::fmt(&native, f),
            Err(_) => write!(
                f,
                "<error unpacking native storage value {} for extension type {}>",
                storage_value,
                self.id()
            ),
        }
    }
}
