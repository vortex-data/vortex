// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! Arrow output for scans.

use std::sync::Arc;

use arrow_array::RecordBatch;
use arrow_array::cast::AsArray;
use arrow_schema::Field;
use arrow_schema::SchemaRef;
use vortex_array::ArrayRef;
use vortex_array::VortexSessionExecute;
use vortex_array::dtype::DType;
use vortex_error::VortexResult;
use vortex_session::VortexSession;

use crate::ArrowSessionExt;
use crate::ExecuteArrowExt;

/// A function executing each batch of a scan of `dtype` to an Arrow [`RecordBatch`] of `schema`,
/// for a host to apply where the batch is produced.
///
/// When `schema` is `None`, the session derives it from `dtype`.
pub fn record_batch_fn(
    session: &VortexSession,
    dtype: &DType,
    schema: Option<SchemaRef>,
) -> VortexResult<impl Fn(ArrayRef) -> VortexResult<RecordBatch> + Send + Sync + 'static> {
    let schema = match schema {
        Some(schema) => schema,
        None => Arc::new(session.arrow().to_arrow_schema(dtype)?),
    };
    let field = Field::new_struct("", schema.fields().clone(), false);
    let session = session.clone();
    Ok(move |batch: ArrayRef| {
        let mut ctx = session.create_execution_ctx();
        let arrow = batch.execute_arrow(Some(&field), &mut ctx)?;
        Ok(RecordBatch::from(arrow.as_struct().clone()))
    })
}
