// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! Fuzzer which checks scans with a projection and an optional filter.
//! Checks optimized and non-optimized scans agree on dtypes and outputs.

use arbitrary::Result as AResult;
use arbitrary::Unstructured;
use libfuzzer_sys::Corpus;
use rand::RngExt;
use rand::SeedableRng;
use rand::rngs::Xoshiro256PlusPlus;
use vortex::expr::BoundExpression;
use vortex_array::ArrayRef;
use vortex_array::ExecutionCtx;
use vortex_array::IntoArray;
use vortex_array::RecursiveCanonical;
use vortex_array::VortexSessionExecute;
use vortex_array::arrays::ChunkedArray;
use vortex_array::builtins::ArrayBuiltins;
use vortex_array::dtype::DType;
use vortex_array::dtype::Nullability;
use vortex_array::scalar_fn::builtin::literal::Literal;
use vortex_error::VortexResult;
use vortex_error::vortex_bail;
use vortex_error::vortex_panic;
use vortex_expr::ArrayExprExt;
use vortex_file::OpenOptionsSessionExt;
use vortex_file::VortexFile;
use vortex_file::VortexWriteOptions;
use vortex_file::WriteOptionsSessionExt;
use vortex_mask::Mask;

use crate::RUNTIME;
use crate::SESSION;
use crate::array::assert_array_eq;
use crate::file::file_input;
use crate::file::has_duplicate_field_names;
use crate::tree::MAX_DEPTH;
use crate::tree::Node;
use crate::tree::SLOT_BYTES;
use crate::tree::Table;
use crate::tree::Tree;
use crate::tree::build;
use crate::tree::leaves;
use crate::variant::VariantRow;

pub fn run_file_scan_expr<I: Iterator<Item = VortexResult<ArrayRef>>>(
    data: &[u8],
    scan: impl Fn(&VortexFile, BoundExpression, Option<BoundExpression>) -> VortexResult<I>,
) -> Corpus {
    match run(Unstructured::new(data), scan) {
        Ok(true) => Corpus::Keep,
        Ok(false) => Corpus::Reject,
        Err(e) => vortex_panic!("{e}"),
    }
}

fn run<I: Iterator<Item = VortexResult<ArrayRef>>>(
    mut u: Unstructured<'_>,
    scan: impl Fn(&VortexFile, BoundExpression, Option<BoundExpression>) -> VortexResult<I>,
) -> VortexResult<bool> {
    let slots = u.bytes(usize::min(u.len() / 2, 4096)).unwrap_or_default();
    let Ok((array, write_options)) = input(&mut u) else {
        return Ok(false);
    };
    let dtype = array.dtype();
    if has_duplicate_field_names(dtype) {
        return Ok(false);
    }

    let mut buffer = Vec::new();
    write_options
        .blocking(&*RUNTIME)
        .write(&mut buffer, array.to_array_iterator())?;
    let file = SESSION.open_options().open_buffer(buffer)?;

    let leaves = leaves(dtype);
    let mut entropy = [0u8; 256];
    let seed = slots
        .first_chunk::<8>()
        .map_or(0, |seed| u64::from_le_bytes(*seed));
    Xoshiro256PlusPlus::seed_from_u64(seed).fill(&mut entropy);
    let table = Table::new(&leaves, &mut Unstructured::new(&entropy));
    let tree = Tree {
        table: &table,
        leaves: &leaves,
        data: &array,
        slots,
    };
    let mut seeds = Node::new(&tree, 0, 0, 0);
    let chunk_len = usize::max(slots.len() / SCANS / SLOT_BYTES, 1) * SLOT_BYTES;
    let mut chunks = slots.chunks(chunk_len);
    let mut ctx = SESSION.create_execution_ctx();

    for _ in 0..SCANS {
        let chunk = chunks.next().unwrap_or_default();
        let seed = seeds.rng.random();
        let tree = Tree {
            slots: chunk,
            ..tree
        };
        let root = Node::new(&tree, MAX_DEPTH, 0, seed);
        let Ok((projection, filter)) = get_projection_filter(root) else {
            continue;
        };
        let mut once = |optimize: bool| -> VortexResult<ArrayRef> {
            let (projection, filter) = if optimize {
                let filter = filter.as_ref().map(BoundExpression::optimize_recursive);
                (projection.optimize_recursive()?, filter.transpose()?)
            } else {
                (projection.clone(), filter.clone())
            };
            let dtype = projection.dtype().clone();
            let chunks = scan(&file, projection, filter)?
                .map(|batch| {
                    Ok(batch?
                        .execute::<RecursiveCanonical>(&mut ctx)?
                        .0
                        .into_array())
                })
                .collect::<VortexResult<Vec<_>>>()?;
            let dtype = chunks.first().map_or(dtype, |chunk| chunk.dtype().clone());
            Ok(ChunkedArray::try_new(chunks, dtype)?.into_array())
        };
        let plain = once(false);
        let optimized = once(true);
        let expected = memory(&array, &projection, filter.as_ref(), &mut ctx);
        let mut differs = |name: &str, expected: &ArrayRef, actual: &ArrayRef| {
            let result = assert_array_eq(expected, actual, 0, &mut ctx);
            result.err().map(|error| format!("{name}: {error}"))
        };
        let against = match (&expected, &plain) {
            (Ok(expected), Ok(plain)) => differs("array against scan", expected, plain),
            _ => None,
        };
        let difference = match (&plain, &optimized) {
            (Err(_), Err(_)) => None,
            (Ok(_), Err(error)) => Some(format!("only optimized scan failed: {error}")),
            (Err(error), Ok(_)) => Some(format!("only plain scan failed: {error}")),
            (Ok(plain), Ok(optimized)) => differs("scan against optimized scan", plain, optimized),
        };
        if let Some(difference) = against.or(difference) {
            let filter = filter.map(|filter| filter.to_string()).unwrap_or_default();
            vortex_bail!("{difference}\nprojection {projection}\nfilter {filter}");
        }
    }
    Ok(true)
}

fn memory(
    array: &ArrayRef,
    projection: &BoundExpression,
    filter: Option<&BoundExpression>,
    ctx: &mut ExecutionCtx,
) -> VortexResult<ArrayRef> {
    let rows = match filter {
        Some(filter) => {
            let kept = array.clone().apply_bound(filter)?.fill_null(false)?;
            array.filter(kept.execute::<Mask>(ctx)?)?
        }
        None => array.clone(),
    };
    let projected = rows.apply_bound(projection)?;
    Ok(projected.execute::<RecursiveCanonical>(ctx)?.0.into_array())
}

fn input(u: &mut Unstructured<'_>) -> AResult<(ArrayRef, VortexWriteOptions)> {
    if u.peek_bytes(1) == Some(&[0xff]) {
        u.bytes(1)?;
        return Ok((VariantRow::file_array(u)?, SESSION.write_options()));
    }
    let (array, write_settings) = file_input(u)?;
    Ok((array, write_settings.write_options()))
}

fn get_projection_filter(
    mut root: Node<'_>,
) -> AResult<(BoundExpression, Option<BoundExpression>)> {
    let goal = root.goal();
    let projection = build(root.child(), &goal)?;
    let filter = (root.below(10) != 0).then(|| filter(&mut root));
    Ok((projection, filter.transpose()?))
}

fn filter(root: &mut Node<'_>) -> AResult<BoundExpression> {
    let mut filter = build(root.child(), &BOOL)?;
    for _ in 0..3 {
        let optimized = filter.optimize_recursive();
        if !optimized.is_ok_and(|optimized| optimized.is::<Literal>()) {
            break;
        }
        filter = build(root.child(), &BOOL)?;
    }
    Ok(filter)
}

const SCANS: usize = 16;
const BOOL: DType = DType::Bool(Nullability::Nullable);
