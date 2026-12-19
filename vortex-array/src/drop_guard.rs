// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! A depth guard for the drop of deep trees.
//!
//! Dropping a tree node by node recurses once per level, which a tree deeper than the thread's
//! stack allows cannot afford. A shallow tree drops recursively, which is the cheapest way, and
//! past [`MAX_DROP_DEPTH`] nested drops a node switches to an iterative drop of its subtree.

use std::cell::Cell;

/// Nested recursive drops before a node switches to iterative cleanup.
///
/// Kept low: each level of recursive drop holds several frames, and a deeper recursion costs more
/// per node than the iterative drop. On Apple silicon, a chain of 16 nested nodes dropped 1.7
/// times slower with a limit of 32 than with a limit of 8.
const MAX_DROP_DEPTH: u32 = 8;

thread_local! {
    static DROP_DEPTH: Cell<u32> = const { Cell::new(0) };
}

/// Holds a level of the thread's drop depth until it is dropped.
pub(crate) struct DropDepthGuard;

impl DropDepthGuard {
    /// Enter a level of recursive drop, or `None` when the thread is already [`MAX_DROP_DEPTH`]
    /// levels deep and the caller must drop iteratively.
    pub(crate) fn enter() -> Option<Self> {
        DROP_DEPTH.with(|depth| {
            let current = depth.get();
            (current < MAX_DROP_DEPTH).then(|| {
                depth.set(current + 1);
                Self
            })
        })
    }
}

impl Drop for DropDepthGuard {
    fn drop(&mut self) {
        DROP_DEPTH.with(|depth| depth.set(depth.get() - 1));
    }
}

#[cfg(test)]
mod tests {
    use std::thread;

    use vortex_error::VortexResult;

    use crate::ArrayRef;
    use crate::IntoArray;
    use crate::arrays::BoolArray;
    use crate::builtins::ArrayBuiltins;

    /// Deeper than a recursive drop fits in the stack of a Tokio worker.
    const DEEP: usize = 100_000;

    /// The 2 MiB stack of a Tokio worker.
    const SMALL_STACK: usize = 2 << 20;

    fn deep_not_chain() -> VortexResult<ArrayRef> {
        let mut array = BoolArray::from_iter([true, false]).into_array();
        for _ in 0..DEEP {
            array = array.not()?;
        }
        Ok(array)
    }

    #[test]
    fn deep_array_drops_within_a_small_stack() -> VortexResult<()> {
        // Build on a large stack, so that only the drop is tested on the small one.
        let array = thread::Builder::new()
            .stack_size(64 * SMALL_STACK)
            .spawn(deep_not_chain)?
            .join()
            .map_err(|_| vortex_error::vortex_err!("the build of the deep chain panicked"))??;

        let dropped = thread::Builder::new()
            .stack_size(SMALL_STACK)
            .spawn(move || drop(array))?
            .join();
        assert!(
            dropped.is_ok(),
            "the drop of a chain {DEEP} deep exhausted a {SMALL_STACK} byte stack"
        );
        Ok(())
    }
}
