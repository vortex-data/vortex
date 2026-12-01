// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! Handoff between stages: the `Next` constructor.

use std::sync::Arc;

use vortex_error::VortexResult;

use crate::planning::step::Step;

/// A reusable constructor for a stage's successor.
///
/// A stage calls it from its own `compute()` and emits the step it returns, so a constructor
/// failure fails that compute. Constructors only store their input: substantial planning belongs
/// in the successor's `compute()`.
pub type Next<Input> = Arc<dyn Fn(Input) -> VortexResult<Box<dyn Step>> + Send + Sync>;

/// Builds a `Next` from a closure that returns a concrete step.
pub fn next_fn<Input, F, P>(f: F) -> Next<Input>
where
    F: Fn(Input) -> VortexResult<P> + Send + Sync + 'static,
    P: Step + 'static,
{
    Arc::new(move |input: Input| f(input).map(|step| Box::new(step) as Box<dyn Step>))
}

#[cfg(test)]
mod tests {
    use vortex_array::buffer::BufferHandle;
    use vortex_error::vortex_bail;
    use vortex_io::request::IoConsumer;
    use vortex_io::request::IoRequestId;

    use super::*;
    use crate::planning::step::State;
    use crate::planning::step::StepOutput;

    struct Finished;

    impl IoConsumer for Finished {
        fn set_io_result(&mut self, _request: IoRequestId, _result: BufferHandle) {}
    }

    impl Step for Finished {
        fn state(&self) -> State {
            State::Done
        }

        fn compute(&mut self) -> VortexResult<StepOutput> {
            Ok(StepOutput::Done)
        }
    }

    #[test]
    fn next_fn_boxes_the_step() -> VortexResult<()> {
        let next: Next<u32> = next_fn(|_input: u32| Ok(Finished));
        assert_eq!(next(7)?.state(), State::Done);
        Ok(())
    }

    #[test]
    fn next_fn_reports_constructor_errors() {
        let next: Next<u32> = next_fn(|input: u32| -> VortexResult<Finished> {
            vortex_bail!("constructor rejected {input}")
        });
        let err = next(7).err().map(|e| e.to_string());
        assert!(
            err.as_deref()
                .is_some_and(|m| m.contains("constructor rejected 7")),
            "{err:?}"
        );
    }
}
