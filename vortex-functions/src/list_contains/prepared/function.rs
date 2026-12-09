// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

use std::fmt::Formatter;

use prost::Message;
use vortex_array::ArrayRef;
use vortex_array::ExecutionCtx;
use vortex_array::IntoArray;
use vortex_array::arrays::ConstantArray;
use vortex_array::arrays::ScalarFn;
use vortex_array::arrays::ScalarFnArray;
use vortex_array::dtype::DType;
use vortex_array::kernel::SupportsFn;
use vortex_array::proto::scalar as pb;
use vortex_array::scalar::Scalar;
use vortex_array::scalar_fn::Arity;
use vortex_array::scalar_fn::ChildName;
use vortex_array::scalar_fn::ExecutionArgs;
use vortex_array::scalar_fn::ReduceNode;
use vortex_array::scalar_fn::ReduceNodeValidity;
use vortex_array::scalar_fn::ScalarFnId;
use vortex_array::scalar_fn::ScalarFnVTable;
use vortex_array::scalar_fn::ScalarFnVTableExt;
use vortex_array::scalar_fn::display::ExprDisplay;
use vortex_error::VortexExpect;
use vortex_error::VortexResult;
use vortex_session::VortexSession;
use vortex_session::registry::CachedId;

use super::PreparedSetData;

/// A constant, non-null list whose elements are prepared as a set for membership lookups.
///
/// [`ListContains`] and [`InList`] put this in place of a literal list when an expression is
/// optimized, so that every batch the expression is applied to looks up its needles in one shared
/// [`PreparedSetData`]: the list is materialized, sorted and hashed once per expression rather
/// than once per batch. In an array tree, the constant list of a membership node becomes this
/// function with no children.
///
/// Every row of such an array holds the list. A slice or a filter of it keeps the options, so it
/// looks up in the same set. A [`ListContainsElementReduce`] rule of the needle encoding can push
/// the function into the needle's parts with slices of the array, so that the chunks of a chunked
/// needle or the values of a dictionary all look up in one set, and a
/// [`ListContainsElementKernel`] of the needle encoding gets the set through
/// [`PreparedSet::set_of`].
///
/// It serializes as the list, and deserializes into a set prepared again.
///
/// [`InList`]: crate::list_contains::InList
/// [`ListContains`]: crate::list_contains::ListContains
/// [`ListContainsElementKernel`]: crate::list_contains::ListContainsElementKernel
/// [`ListContainsElementReduce`]: crate::list_contains::ListContainsElementReduce
#[derive(Clone, Debug)]
pub struct PreparedSet;

impl PreparedSet {
    /// Prepares the non-null list scalar `list` as a set repeated `len` times.
    ///
    /// [`ListContains`] and [`InList`] prepare a constant list themselves. A kernel crate can use
    /// this to test its [`ListContainsElementKernel`] against a prepared set.
    ///
    /// [`InList`]: crate::list_contains::InList
    /// [`ListContains`]: crate::list_contains::ListContains
    /// [`ListContainsElementKernel`]: crate::list_contains::ListContainsElementKernel
    ///
    /// # Errors
    ///
    /// Fails when `list` is not a list, or is null.
    pub fn try_new_array(list: Scalar, len: usize) -> VortexResult<ArrayRef> {
        Ok(Self::new_array(PreparedSetData::try_new(list)?, len))
    }

    /// An array of `len` rows that share the prepared set `set`.
    pub(crate) fn new_array(set: PreparedSetData, len: usize) -> ArrayRef {
        ScalarFnArray::try_new_with_len(Self.bind(set), [], len)
            .vortex_expect("A prepared set has no children, and its dtype is the list dtype")
            .into_array()
    }

    /// The prepared set that every row of `array` holds, when `array` is a [`PreparedSet`].
    pub fn set_of(array: &ArrayRef) -> Option<&PreparedSetData> {
        array
            .as_opt::<ScalarFn>()?
            .data()
            .scalar_fn()
            .as_opt::<Self>()
    }
}

impl ScalarFnVTable for PreparedSet {
    type Options = PreparedSetData;

    fn id(&self) -> ScalarFnId {
        static ID: CachedId = CachedId::new("vortex.list.prepared_set");
        *ID
    }

    fn serialize(&self, set: &Self::Options) -> VortexResult<Option<Vec<u8>>> {
        Ok(Some(set.list().to_proto()?.encode_to_vec()))
    }

    fn deserialize(&self, metadata: &[u8], session: &VortexSession) -> VortexResult<Self::Options> {
        let list = Scalar::from_proto(&pb::Scalar::decode(metadata)?, session)?;
        PreparedSetData::try_new(list)
    }

    fn arity(&self, _options: &Self::Options) -> Arity {
        Arity::Exact(0)
    }

    fn child_name(&self, _options: &Self::Options, _child_idx: usize) -> ChildName {
        unreachable!()
    }

    fn fmt_sql(
        &self,
        set: &Self::Options,
        _expr: &dyn ExprDisplay,
        f: &mut Formatter<'_>,
    ) -> std::fmt::Result {
        write!(f, "{}", set.list())
    }

    fn return_dtype(&self, set: &Self::Options, _arg_dtypes: &[DType]) -> VortexResult<DType> {
        Ok(set.list().dtype().clone())
    }

    fn supports(
        &self,
        _supports: SupportsFn<'_>,
        _options: &Self::Options,
        args: &[DType],
    ) -> bool {
        args.is_empty()
    }

    fn execute(
        &self,
        set: &Self::Options,
        args: &dyn ExecutionArgs,
        _ctx: &mut ExecutionCtx,
    ) -> VortexResult<ArrayRef> {
        // The rows hold the list only. The haystack is of no use to the canonical form.
        Ok(ConstantArray::new(set.list().clone(), args.row_count()).into_array())
    }

    fn validity<T: ReduceNode>(
        &self,
        _set: &Self::Options,
        node: &T,
    ) -> VortexResult<ReduceNodeValidity<T>> {
        // The list is never null.
        Ok(ReduceNodeValidity::Reduced(node.new_constant(true.into())))
    }

    fn is_strict(&self, _options: &Self::Options) -> bool {
        true
    }

    fn is_infallible(&self, _options: &Self::Options) -> bool {
        true
    }
}
