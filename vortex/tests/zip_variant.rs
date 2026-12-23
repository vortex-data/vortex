// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! Zipping Variants decodes the encoded storage of each branch once, however fragmented the mask.
//!
//! Variant has no zip kernel, so a zip of Variants goes through an array builder. A Variant is
//! canonical even when its core storage holds encoded children, and decoding any rows of a Zstd
//! child decompresses the whole frame holding them.

#![cfg(all(feature = "zstd", feature = "parquet-variant"))]
#![allow(clippy::tests_outside_test_module)]

use vortex::VortexSessionDefault;
use vortex::array::ArrayRef;
use vortex::array::IntoArray;
use vortex::array::RecursiveCanonical;
use vortex::array::VortexSessionExecute;
use vortex::array::arrays::VarBinViewArray;
use vortex::array::arrays::VariantArray;
use vortex::array::assert_arrays_eq;
use vortex::array::test_harness::trace::TraceOptions;
use vortex::array::test_harness::trace::TraceResolution;
use vortex::array::test_harness::trace::trace_op_with;
use vortex::array::validity::Validity;
use vortex::encodings::parquet_variant::ParquetVariant;
use vortex::encodings::zstd::Zstd;
use vortex::error::VortexResult;
use vortex::functions::builtins::ArrayFunctions;
use vortex::mask::Mask;
use vortex_session::VortexSession;

const ROWS: usize = 1024;

/// Unshredded Variants holding the low byte of `value(row)` as an `i8` in each row, with their
/// `value` child encoded by `encode`.
fn variants(
    value: impl Fn(usize) -> usize,
    encode: impl FnOnce(VarBinViewArray) -> VortexResult<ArrayRef>,
) -> VortexResult<ArrayRef> {
    // Version 1 metadata with an empty dictionary, and an `int8` primitive value per row.
    let metadata = VarBinViewArray::from_iter_bin((0..ROWS).map(|_| [1u8, 0, 0]));
    let values =
        VarBinViewArray::from_iter_bin((0..ROWS).map(|row| [0x0c, value(row).to_le_bytes()[0]]));
    let core = ParquetVariant::try_new(
        Validity::NonNullable,
        metadata.into_array(),
        Some(encode(values)?),
        None,
    )?;
    Ok(VariantArray::try_new(core.into_array(), None)?.into_array())
}

#[test]
fn zip_decodes_each_variant_branch_once() -> VortexResult<()> {
    let session = VortexSession::default();
    let mut ctx = session.create_execution_ctx();
    let selected = |row: usize| row.is_multiple_of(2);
    let mut zstd = |value: fn(usize) -> usize| {
        variants(value, |values| {
            Ok(Zstd::from_var_bin_view(&values, 3, ROWS, &mut ctx)?.into_array())
        })
    };
    let (if_true, if_false) = (zstd(|row| row)?, zstd(|row| row + 100)?);
    let mask = Mask::from_iter((0..ROWS).map(selected)).into_array();

    let traced = trace_op_with(
        TraceOptions {
            resolution: TraceResolution::Attempts,
        },
        || {
            mask.zip(if_true.clone(), if_false.clone())?
                .execute::<RecursiveCanonical>(&mut session.create_execution_ctx())
        },
    )?;

    let expected = variants(
        |row| if selected(row) { row } else { row + 100 },
        |values| Ok(values.into_array()),
    )?;
    assert_arrays_eq!(traced.output.0.into_array(), expected, &mut ctx);

    // A Zstd array decodes its frames whether it executes or appends itself to a builder.
    let trace = traced.trace.to_string();
    let decodes = trace
        .lines()
        .map(str::trim_start)
        .filter(|line| {
            line.starts_with("execute encoding=vortex.zstd")
                || line.starts_with("builder append child=vortex.zstd")
        })
        .count();
    assert_eq!(decodes, 2, "{trace}");
    Ok(())
}
