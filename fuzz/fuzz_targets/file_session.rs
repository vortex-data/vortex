// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

#![no_main]
#![allow(clippy::use_debug)]

use std::cell::Cell;
use std::fmt::Debug;
use std::sync::LazyLock;

use arbitrary::Arbitrary;
use arbitrary::Unstructured;
use libfuzzer_sys::Corpus;
use libfuzzer_sys::fuzz_target;
use vortex::VortexSessionDefault;
use vortex::encodings::enums::Enum;
use vortex::expr::Expression;
use vortex::expr::root;
use vortex_array::ArrayEq;
use vortex_array::ArrayRef;
use vortex_array::EqMode;
use vortex_array::ExecutionConfig;
use vortex_array::IntoArray;
use vortex_array::RecursiveCanonical;
use vortex_array::VortexSessionExecute;
use vortex_array::aggregate_fn::fns::all_non_distinct::all_non_distinct;
use vortex_array::aggregate_fn::session::AggregateFnSessionExt;
use vortex_array::arrays::ChunkedArray;
use vortex_array::assert_arrays_eq;
use vortex_array::optimizer::kernels::ArrayKernelsExt;
use vortex_buffer::ByteBuffer;
use vortex_error::VortexExpect;
use vortex_error::VortexResult;
use vortex_error::vortex_bail;
use vortex_error::vortex_panic;
use vortex_file::OpenOptionsSessionExt;
use vortex_fuzz::RUNTIME;
use vortex_fuzz::SESSION;
use vortex_fuzz::enable_fuzz_editions;
use vortex_fuzz::file::FuzzFileAction;
use vortex_fuzz::file::has_duplicate_field_names;
use vortex_fuzz::file::report_on_panic;
use vortex_io::runtime::BlockingRuntime;
use vortex_io::session::RuntimeSessionExt;
use vortex_session::VortexSession;

const MASK_BYTES: usize = 40;
const VARIANTS: usize = MASK_BYTES * 8; // fits 320 rules
const MAX_ITERATIONS: usize = 1 << 16;

type Mask = [u8; MASK_BYTES];

static REDUCED_SESSION: LazyLock<VortexSession> = LazyLock::new(|| {
    let session = VortexSession::default().with_handle(RUNTIME.handle());
    enable_fuzz_editions(&session);
    session.register(ExecutionConfig {
        max_iterations: MAX_ITERATIONS,
    });
    session
});

struct Kernels {
    names: Vec<String>,
    order: Vec<usize>,
}

// This is quite ugly, but kernels don't have a stable id
static KERNELS: LazyLock<Kernels> = LazyLock::new(|| {
    let mut visited = Vec::new();
    let mut visit = |kernel: &dyn Debug| {
        let name = format!("{kernel:?}");
        let short = name.rsplit_once(": ").map_or(&*name, |(_, kernel)| kernel);
        visited.push(short.trim_end_matches(" }").to_string());
        true
    };
    SESSION.kernels().retain(&mut visit);
    SESSION.aggregate_fns().retain_kernels(&mut visit);
    visited.push("expression optimizer".to_string());
    let mut names = visited.clone();
    names.sort_unstable();
    names.dedup();
    let order = visited
        .iter()
        .map(|name| names.partition_point(|other| other < name))
        .collect();
    Kernels { names, order }
});

thread_local! {
    static CURRENT: Cell<Option<Mask>> = const { Cell::new(None) };
}

#[derive(Debug)]
struct FuzzFileSession {
    action: FuzzFileAction,
    variants: Vec<Mask>,
}

impl<'a> Arbitrary<'a> for FuzzFileSession {
    fn arbitrary(u: &mut Unstructured<'a>) -> arbitrary::Result<Self> {
        let action = u.arbitrary()?;
        let mut variants = Vec::with_capacity(VARIANTS);
        for index in 0..VARIANTS {
            let mut only = [0; MASK_BYTES];
            only[index / 8] = 1 << (index % 8);
            variants.push(if u.is_empty() { only } else { u.arbitrary()? });
        }
        Ok(Self { action, variants })
    }
}

fn drops(mask: &Mask, index: usize) -> bool {
    mask[index % VARIANTS / 8] >> (index % 8) & 1 != 0
}

fn run_file_session(fuzz: FuzzFileSession) -> VortexResult<bool> {
    let FuzzFileSession { action, variants } = fuzz;
    if has_duplicate_field_names(action.array.dtype()) {
        return Ok(false);
    }

    let mut file = Vec::new();
    action
        .write_settings
        .write_options()
        .blocking(&*RUNTIME)
        .write(&mut file, action.array.to_array_iterator())?;
    let file = ByteBuffer::from(file);
    let expected = read(&SESSION, file.clone(), &action, true)?;

    if action
        .array
        .dtype()
        .as_extension_opt()
        .is_some_and(|ext| ext.is::<Enum>())
    {
        let decoded = ChunkedArray::try_new(expected.clone(), action.array.dtype().clone())?;
        assert_arrays_eq!(decoded, action.array, &mut SESSION.create_execution_ctx());
    }

    report_on_panic(|| {
        let names = KERNELS.names.iter().enumerate();
        for (_, name) in names.filter(|(index, _)| CURRENT.get().is_some_and(|m| drops(&m, *index)))
        {
            eprintln!("disabled {name}");
        }
    });

    for mask in variants {
        CURRENT.set(Some(mask));
        let mut order = KERNELS.order.iter();
        let mut keep = || {
            !drops(
                &mask,
                *order.next().vortex_expect("kernel registry changed"),
            )
        };
        REDUCED_SESSION.register(SESSION.kernels().retain(|_| keep()));
        REDUCED_SESSION.register(SESSION.aggregate_fns().retain_kernels(|_| keep()));
        let actual = read(&REDUCED_SESSION, file.clone(), &action, keep())?;
        if expected.len() != actual.len() {
            vortex_bail!("expected {} chunks, got {}", expected.len(), actual.len());
        }
        let mut ctx = SESSION.create_execution_ctx();
        for (expected, actual) in expected.iter().zip(&actual) {
            if !actual.array_eq(expected, EqMode::Value)
                && !all_non_distinct(actual, expected, &mut ctx)?
            {
                vortex_bail!(
                    "expected\n{}\ngot\n{}",
                    expected.display_values(&ctx),
                    actual.display_values(&ctx)
                );
            }
        }
    }
    CURRENT.set(None);
    Ok(true)
}

fn read(
    session: &VortexSession,
    file: ByteBuffer,
    action: &FuzzFileAction,
    optimize: bool,
) -> VortexResult<Vec<ArrayRef>> {
    let file = session.open_options().open_buffer(file)?;
    let bind = |expr: &Expression| -> VortexResult<_> {
        let bound = expr.bind(file.dtype())?;
        if optimize {
            bound.optimize_recursive()
        } else {
            Ok(bound)
        }
    };
    let projection = bind(&action.projection_expr.clone().unwrap_or_else(root))?;
    let filter = action.filter_expr.as_ref().map(bind).transpose()?;
    let mut ctx = session.create_execution_ctx();
    file.scan()?
        .with_projection(projection)
        .with_some_filter(filter)
        .into_array_iter(&*RUNTIME)?
        .map(|batch| -> VortexResult<ArrayRef> {
            let batch = batch?;
            let canonical = batch
                .clone()
                .execute::<RecursiveCanonical>(&mut ctx)
                .map_err(|error| error.with_context(batch.display_tree().to_string()))?;
            Ok(canonical.0.into_array())
        })
        .collect()
}

fuzz_target!(|input: FuzzFileSession| -> Corpus {
    match run_file_session(input) {
        Ok(true) => Corpus::Keep,
        Ok(false) => Corpus::Reject,
        Err(e) => vortex_panic!("{e}"),
    }
});
