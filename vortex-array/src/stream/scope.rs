// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! Execution state shared by the partitions of one logical scan.

use std::any::Any;
use std::sync::Arc;

use parking_lot::Mutex;

/// A fresh scope is created for each data-source scan, independently of reader/plan caches.
/// Specialized readers can retain typed state here until the last partition stream is dropped.
#[derive(Default)]
pub struct ScanScope {
    states: Mutex<Vec<Arc<dyn Any + Send + Sync>>>,
}

impl ScanScope {
    /// Return this scan's shared state of type `T`, creating it on first use.
    pub fn state<T: Any + Send + Sync + Default>(&self) -> Arc<T> {
        let mut states = self.states.lock();
        for state in states.iter() {
            if let Ok(state) = Arc::clone(state).downcast::<T>() {
                return state;
            }
        }
        let state = Arc::new(T::default());
        states.push(Arc::<T>::clone(&state));
        state
    }
}
