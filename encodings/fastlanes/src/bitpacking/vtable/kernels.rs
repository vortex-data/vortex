// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

use vortex_array::arrays::Dict;
use vortex_array::arrays::Filter;
use vortex_array::arrays::Slice;
use vortex_array::arrays::dict::TakeExecuteAdaptor;
use vortex_array::arrays::filter::FilterExecuteAdaptor;
use vortex_array::arrays::slice::SliceExecuteAdaptor;
use vortex_array::registration::EncodingRegistration;
use vortex_array::scalar_fn::builtin::cast::Cast;
use vortex_array::scalar_fn::builtin::cast::CastExecuteAdaptor;
use vortex_array::scalar_fn::builtin::compare::Compare;
use vortex_array::scalar_fn::builtin::compare::CompareExecuteAdaptor;
use vortex_functions::between::Between;
use vortex_functions::between::BetweenExecuteAdaptor;
use vortex_functions::list_contains::ListContains;
use vortex_functions::list_contains::ListContainsElementExecuteAdaptor;

use crate::BitPacked;

/// Adds the kernels that execute a parent of a [`BitPacked`] child.
pub(crate) fn register(encoding: &EncodingRegistration<BitPacked>) {
    encoding
        .execute_parent(Between, BetweenExecuteAdaptor(BitPacked))
        .execute_parent(ListContains, ListContainsElementExecuteAdaptor(BitPacked))
        .execute_parent(Cast, CastExecuteAdaptor(BitPacked))
        .execute_parent(Compare, CompareExecuteAdaptor(BitPacked))
        .execute_parent(Filter, FilterExecuteAdaptor(BitPacked))
        .execute_parent(Slice, SliceExecuteAdaptor(BitPacked))
        .execute_parent(Dict, TakeExecuteAdaptor(BitPacked));
}
