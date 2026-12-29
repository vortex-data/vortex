// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

use crate::runtime::Handle;

/// Drives a future on the current thread, parking while no task is runnable.
pub(crate) fn block_on<F: Future>(future: F) -> F::Output {
    // Inside a Tokio task, Tokio futures draw on a budget that is refilled only when the task
    // returns to Tokio's scheduler. A task blocked here cannot return, so once the budget was spent
    // those futures would stay pending forever.
    let future = tokio::task::unconstrained(future);
    #[cfg(feature = "smol")]
    {
        smol::block_on(future)
    }
    #[cfg(not(feature = "smol"))]
    {
        futures::executor::block_on(future)
    }
}

/// There is no ambient runtime to discover: callers install a handle themselves.
pub(crate) fn default_handle() -> Option<Handle> {
    None
}
