// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

use std::num::NonZeroUsize;
use std::ops::Range;
use std::sync::Arc;

use pyo3::exceptions::PyIndexError;
use pyo3::prelude::*;
use vortex::array::ArrayRef;
use vortex::array::VortexSessionExecute;
use vortex::error::VortexResult;
use vortex::expr::BoundExpression;
use vortex::layout::LayoutReaderRef;
use vortex::layout::scan::scan_builder::ScanBuilder;
use vortex::layout::scan::split_by::SplitBy;
use vortex::scalar::Scalar;
use vortex::scan::strict_sorted_buffer::StrictSortedBuffer;
use vortex::session::VortexSession;

use crate::current_runtime;
use crate::error::PyVortexResult;
use crate::file::validate_row_range;
use crate::install_module;
use crate::iter::PyArrayIterator;
use crate::scalar::PyScalar;
use crate::session::session;

pub(crate) fn init(py: Python, parent: &Bound<PyModule>) -> PyResult<()> {
    let m = PyModule::new(py, "scan")?;
    parent.add_submodule(&m)?;
    install_module("vortex._lib.scan", &m)?;

    m.add_class::<PyRepeatedScan>()?;

    Ok(())
}

#[pyclass(name = "RepeatedScan", module = "vortex", frozen)]
pub struct PyRepeatedScan {
    pub session: VortexSession,
    pub layout_reader: LayoutReaderRef,
    pub projection: BoundExpression,
    pub filter: Option<BoundExpression>,
    pub limit: Option<u64>,
    pub indices: Option<StrictSortedBuffer<u64>>,
    pub batch_size: Option<usize>,
    pub concurrency: Option<usize>,
    pub natural_splits: Option<Arc<[u64]>>,
    pub row_count: u64,
}

impl PyRepeatedScan {
    fn scan_builder(&self, row_range: Option<Range<u64>>) -> VortexResult<ScanBuilder<ArrayRef>> {
        let row_range = validate_row_range(row_range, self.row_count)?;

        let mut builder = ScanBuilder::new(self.session.clone(), Arc::clone(&self.layout_reader))
            .with_projection(self.projection.clone())
            .with_some_filter(self.filter.clone())
            .with_some_limit(self.limit)
            .with_some_row_range(row_range);

        if let Some(indices) = &self.indices {
            builder = builder.with_row_indices(indices.clone());
        }

        if let Some(batch_size) = self.batch_size {
            builder = builder.with_split_by(SplitBy::RowCount(batch_size));
        }

        if let Some(splits) = &self.natural_splits {
            builder = builder.with_natural_splits(Arc::clone(splits));
        }

        if let Some(concurrency) = self.concurrency {
            builder = builder
                .with_concurrency(concurrency)
                .with_some_max_splits_in_flight(NonZeroUsize::new(concurrency));
        }

        Ok(builder)
    }
}

#[pymethods]
impl PyRepeatedScan {
    #[pyo3(signature = (*, start = None, stop = None))]
    fn execute(
        slf: Bound<Self>,
        start: Option<u64>,
        stop: Option<u64>,
    ) -> PyVortexResult<PyArrayIterator> {
        let this = slf.get();
        let row_range = match (start, stop) {
            (Some(start), Some(stop)) => Some(start..stop),
            (Some(start), None) => Some(start..this.row_count),
            (None, Some(stop)) => Some(0..stop),
            (None, None) => None,
        };
        let builder = this.scan_builder(row_range)?;

        slf.py().detach(move || {
            let runtime = current_runtime();
            Ok(PyArrayIterator::new(Box::new(
                builder.into_array_iter(&runtime)?,
            )))
        })
    }

    fn scalar_at(slf: Bound<Self>, index: u64) -> PyVortexResult<Bound<PyScalar>> {
        let this = slf.get();
        if index >= this.row_count {
            return Err(PyIndexError::new_err(format!(
                "Index out of bounds: {} >= {}",
                index, this.row_count
            ))
            .into());
        }

        let builder = this.scan_builder(Some(index..index + 1))?;
        let scalar = slf.py().detach(move || -> VortexResult<Option<Scalar>> {
            let session = session();
            let runtime = current_runtime();
            for batch in builder.into_array_iter(&runtime)? {
                let array = batch?;
                if array.is_empty() {
                    continue;
                }
                let scalar = array.execute_scalar(0, &mut session.create_execution_ctx())?;
                return Ok(Some(scalar));
            }

            Ok(None)
        })?;

        match scalar {
            Some(scalar) => Ok(PyScalar::init(slf.py(), scalar)?),
            None => {
                Err(PyIndexError::new_err(format!("Index {} not found in the scan", index)).into())
            }
        }
    }
}
