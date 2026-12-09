// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! Built-in array encodings.
//!
//! Canonical arrays are the default uncompressed representation for a logical dtype:
//! [`NullArray`], [`BoolArray`], [`PrimitiveArray`], [`DecimalArray`], [`VarBinViewArray`],
//! [`FixedSizeBinaryArray`], [`ListViewArray`], [`MapArray`], [`FixedSizeListArray`],
//! [`StructArray`], [`UnionArray`], [`ExtensionArray`], and [`VariantArray`].
//!
//! Utility and lazy arrays represent common transformations without immediately materializing
//! their result. Examples include [`ChunkedArray`] for concatenation, [`ConstantArray`] for repeated
//! values, [`DictArray`] for dictionary encoding, [`FilterArray`] for masked rows, [`SliceArray`]
//! for views, [`RepeatedArray`] for an array repeated end to end, and [`ScalarFnArray`] for
//! deferred scalar-function execution.
//!
//! Some public arrays are primarily internal building blocks. Their constructors and extension
//! traits document the stable contract; avoid depending on undocumented slot order or metadata
//! details.

use std::sync::LazyLock;

use vortex_session::VortexSession;

use crate::optimizer::kernels::ArrayKernels;
use crate::optimizer::kernels::ArrayKernelsExt;

#[cfg(any(test, feature = "_test-harness"))]
mod assertions;

#[cfg(any(test, feature = "_test-harness"))]
pub use assertions::assert_arrays_eq_impl;

#[cfg(test)]
mod validation_tests;

#[cfg(any(test, feature = "_test-harness"))]
pub mod dict_test;

pub mod bool;
pub use bool::Bool;
pub use bool::BoolArray;

pub mod chunked;
pub use chunked::Chunked;
pub use chunked::ChunkedArray;

pub mod constant;
pub use constant::Constant;
pub use constant::ConstantArray;

pub mod decimal;
pub use decimal::Decimal;
pub use decimal::DecimalArray;

pub mod dict;
pub use dict::Dict;
pub use dict::DictArray;

pub mod extension;
pub use extension::Extension;
pub use extension::ExtensionArray;

pub mod filter;
pub use filter::Filter;
pub use filter::FilterArray;

pub(crate) mod fixed_width;

pub mod fixed_size_binary;
pub use fixed_size_binary::FixedSizeBinary;
pub use fixed_size_binary::FixedSizeBinaryArray;

pub mod fixed_size_list;
pub use fixed_size_list::FixedSizeList;
pub use fixed_size_list::FixedSizeListArray;

pub mod interleave;
pub use interleave::Interleave;
pub use interleave::InterleaveArray;

pub mod list;
pub use list::List;
pub use list::ListArray;

pub mod listview;
pub use listview::ListView;
pub use listview::ListViewArray;

pub mod map;
pub use map::Map;
pub use map::MapArray;

pub mod masked;
pub use masked::Masked;
pub use masked::MaskedArray;

pub mod null;
pub use null::Null;
pub use null::NullArray;

pub mod patched;
pub use patched::Patched;
pub use patched::PatchedArray;

pub mod piecewise_sequence;
pub use piecewise_sequence::PiecewiseSequence;
pub use piecewise_sequence::PiecewiseSequenceArray;

pub mod primitive;
pub use primitive::Primitive;
pub use primitive::PrimitiveArray;

pub mod repeated;
pub use repeated::Repeated;
pub use repeated::RepeatedArray;

pub mod runend;
pub use runend::RunEnd;
pub use runend::RunEndArray;

pub mod scalar_fn;
pub use scalar_fn::ScalarFn;
pub use scalar_fn::ScalarFnArray;

pub mod slice;
pub use slice::Slice;
pub use slice::SliceArray;

pub mod struct_;
pub use struct_::Struct;
pub use struct_::StructArray;

pub mod union;
pub use union::Union;
pub use union::UnionArray;

pub mod varbin;
pub use varbin::VarBin;
pub use varbin::VarBinArray;

pub mod varbin_adaptor;
pub use varbin_adaptor::VarBinAdaptor;
pub use varbin_adaptor::VarBinAdaptorArray;

pub mod varbinview;
pub use varbinview::VarBinView;
pub use varbinview::VarBinViewArray;

pub mod variant;
pub use variant::Variant;
pub use variant::VariantArray;

pub mod widen;
pub use widen::Widen;
pub use widen::WidenArray;

pub(crate) fn initialize(session: &VortexSession) {
    bool::initialize(session);
    chunked::initialize(session);
    constant::initialize(session);
    decimal::initialize(session);
    dict::initialize(session);
    extension::initialize(session);
    filter::initialize(session);
    fixed_size_binary::initialize(session);
    fixed_size_list::initialize(session);
    list::initialize(session);
    listview::initialize(session);
    map::initialize(session);
    masked::initialize(session);
    null::initialize(session);
    patched::initialize(session);
    primitive::initialize(session);
    repeated::initialize(session);
    runend::initialize(session);
    scalar_fn::initialize(session);
    slice::initialize(session);
    struct_::initialize(session);
    union::initialize(session);
    varbin::initialize(session);
    varbin_adaptor::initialize(session);
    varbinview::initialize(session);
    variant::initialize(session);
    widen::initialize(session);
    register_executes(session);
}

/// Registers the `execute` of every encoding in this crate with the session, so that the executor
/// runs them from the session's registry. `ScalarFn` arrays are registered per function, in
/// [`scalar_fn::initialize`].
fn register_executes(session: &VortexSession) {
    let kernels = session.kernels();
    kernels.register_execute(Bool);
    kernels.register_execute(Chunked);
    kernels.register_execute(Constant);
    kernels.register_execute(Decimal);
    kernels.register_execute(Dict);
    kernels.register_execute(Extension);
    kernels.register_execute(Filter);
    kernels.register_execute(FixedSizeBinary);
    kernels.register_execute(FixedSizeList);
    kernels.register_execute(Interleave);
    kernels.register_execute(List);
    kernels.register_execute(ListView);
    kernels.register_execute(Map);
    kernels.register_execute(Masked);
    kernels.register_execute(Null);
    kernels.register_execute(Patched);
    kernels.register_execute(PiecewiseSequence);
    kernels.register_execute(Primitive);
    kernels.register_execute(Repeated);
    kernels.register_execute(RunEnd);
    kernels.register_execute(Slice);
    kernels.register_execute(Struct);
    kernels.register_execute(Union);
    kernels.register_execute(VarBin);
    kernels.register_execute(VarBinAdaptor);
    kernels.register_execute(VarBinView);
    kernels.register_execute(Variant);
    kernels.register_execute(Widen);
}

/// Write-time parent reductions tried before executing a disallowed wrapper encoding.
pub(crate) fn write_parent_reductions() -> &'static ArrayKernels {
    static KERNELS: LazyLock<ArrayKernels> = LazyLock::new(|| {
        let kernels = ArrayKernels::default();
        widen::compute::rules::register_write_parent_rules(&kernels);
        kernels
    });
    &KERNELS
}

#[cfg(feature = "arbitrary")]
pub mod arbitrary;
