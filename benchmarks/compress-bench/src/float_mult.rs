// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! Paired measurements for #13177 on the public compression suite's top-level float columns.

use std::fs::OpenOptions;
use std::hint::black_box;
use std::io::Write;
use std::path::Path;
use std::time::Instant;

use anyhow::ensure;
use arrow_array::Array;
use arrow_array::cast::AsArray;
use arrow_array::types::Float32Type;
use arrow_array::types::Float64Type;
use arrow_schema::DataType;
use parquet::arrow::ProjectionMask;
use vortex::array::ExecutionCtx;
use vortex::array::VortexSessionExecute;
use vortex::array::arrays::PrimitiveArray;
use vortex::array::dtype::NativePType;
use vortex::compressor::BtrBlocksCompressor;
use vortex::compressor::BtrBlocksCompressorBuilder;
use vortex::encodings::alp::ALP;
use vortex::encodings::alp::ALPArrayExt;
use vortex::encodings::alp::ALPScale;
use vortex_bench::SESSION;
use vortex_bench::utils::parquet::plain_arrow_reader;

const ROWS: usize = 65_536;
const REPEATS: usize = 3;

#[derive(Default)]
struct Totals {
    chunks: usize,
    values: usize,
    hits: usize,
    bytes: [u64; 2],
    selected_bytes: [u64; 2],
    enc_ns: [u128; 2],
    dec_ns: [u128; 2],
}

impl Totals {
    fn measure<T: NativePType>(
        &mut self,
        input: PrimitiveArray,
        compressors: &[BtrBlocksCompressor; 2],
        ctx: &mut ExecutionCtx,
    ) -> anyhow::Result<()> {
        let mut enc = [[0; REPEATS]; 2];
        let mut dec = [[0; REPEATS]; 2];
        let mut bytes = [0; 2];
        let mut hit = false;
        for rep in 0..REPEATS {
            let first = (self.chunks + rep) % 2;
            for k in [first, 1 - first] {
                // Give each compression its own statistics cache.
                let source = PrimitiveArray::new(input.to_buffer::<T>(), input.validity()?);
                let start = Instant::now();
                let encoded = black_box(compressors[k].compress(source.as_array(), ctx)?);
                enc[k][rep] = start.elapsed().as_nanos();
                if rep == 0 {
                    bytes[k] = encoded.nbytes();
                    let selected = encoded.depth_first_traversal().any(|a| {
                        a.as_opt::<ALP>()
                            .is_some_and(|alp| matches!(alp.scale(), ALPScale::Multiplier(_)))
                    });
                    ensure!(k != 0 || !selected, "FloatMult selected in the control");
                    hit |= selected;
                }
                let start = Instant::now();
                let decoded = black_box(encoded.execute::<PrimitiveArray>(ctx)?);
                dec[k][rep] = start.elapsed().as_nanos();
                if rep == 0 {
                    ensure!(decoded.dtype() == input.dtype() && decoded.len() == input.len());
                    let valid = input.validity()?.execute_mask(input.len(), ctx)?;
                    let actual = decoded.validity()?.execute_mask(decoded.len(), ctx)?;
                    let before = input.as_slice::<T>();
                    let after = decoded.as_slice::<T>();
                    for (i, present) in valid.iter().enumerate() {
                        ensure!(present == actual.value(i), "validity mismatch at {i}");
                        ensure!(!present || after[i].is_eq(before[i]), "bit mismatch at {i}");
                    }
                }
            }
        }
        self.chunks += 1;
        self.values += input.len();
        self.hits += usize::from(hit);
        for k in 0..2 {
            self.bytes[k] += bytes[k];
            if hit {
                self.selected_bytes[k] += bytes[k];
            }
            enc[k].sort_unstable();
            dec[k].sort_unstable();
            self.enc_ns[k] += enc[k][REPEATS / 2];
            self.dec_ns[k] += dec[k][REPEATS / 2];
        }
        Ok(())
    }

    fn report(&self, name: &str) -> anyhow::Result<()> {
        let line = format!(
            "| {name} | {} | {} | {} | {} | {} | {} | {} | {:.3} | {:.3} | {:.3} | {:.3} |",
            self.values, self.chunks, self.hits, self.bytes[0], self.bytes[1],
            self.selected_bytes[0], self.selected_bytes[1],
            self.enc_ns[0] as f64 / 1e6, self.enc_ns[1] as f64 / 1e6,
            self.dec_ns[0] as f64 / 1e6, self.dec_ns[1] as f64 / 1e6,
        );
        eprintln!("FloatMult {line}");
        if let Some(path) = std::env::var_os("GITHUB_STEP_SUMMARY") {
            let mut summary = OpenOptions::new().create(true).append(true).open(path)?;
            if summary.metadata()?.len() == 0 {
                writeln!(summary, "## FloatMult on public compression fixtures")?;
                writeln!(summary, "Top-level f32/f64 columns. Unrestricted BtrBlocks, toggling only FloatMult. Alternating order, sum of three-run medians per 65,536-row chunk. First decode checked bitwise for both variants. Sizes exclude serialization. Hit bytes cover chunks where FloatMult won. Series rows restart chunks for each server and metric, so their boundaries differ from the whole value column.\n")?;
                writeln!(summary, "| Dataset | Values | Chunks | Hits | Bytes off | Bytes on | Hit bytes off | Hit bytes on | Encode off ms | Encode on ms | Decode off ms | Decode on ms |")?;
                writeln!(summary, "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")?;
            }
            writeln!(summary, "{line}")?;
        }
        Ok(())
    }
}

pub fn run(path: &Path, name: &str) -> anyhow::Result<()> {
    let builder = || BtrBlocksCompressorBuilder::from_session(&SESSION).unrestricted();
    let compressors = [builder().without_float_mult().build(), builder().build()];
    let mut ctx = SESSION.create_execution_ctx();
    if name == "taxi" {
        let mut control = Totals::default();
        let scale = 1.0_f64 / 53.0;
        for n in 0..16 {
            let input = PrimitiveArray::from_iter((0..ROWS).map(|i| {
                let value = (i * 7919 + n * 37) % 10007;
                value as f64 * scale
            }));
            control.measure::<f64>(input, &compressors, &mut ctx)?;
        }
        control.report("Synthetic 1/53")?;
        ensure!(control.hits > 0, "positive control never selected FloatMult");
    }

    let reader = plain_arrow_reader(path)?;
    let roots: Vec<_> = reader.schema().fields().iter().enumerate()
        .filter(|(_, field)| matches!(field.data_type(), DataType::Float32 | DataType::Float64))
        .map(|(i, _)| i)
        .collect();
    let mut totals = Totals::default();
    if !roots.is_empty() {
        let projection = ProjectionMask::roots(reader.parquet_schema(), roots);
        for batch in reader.with_projection(projection).with_batch_size(ROWS).build()? {
            for col in batch?.columns() {
                match col.data_type() {
                    DataType::Float32 => {
                        let a = col.as_primitive::<Float32Type>();
                        let input = if a.null_count() == 0 {
                            PrimitiveArray::from_iter(a.values().iter().copied())
                        } else {
                            PrimitiveArray::from_option_iter(a.iter())
                        };
                        totals.measure::<f32>(input, &compressors, &mut ctx)?;
                    }
                    DataType::Float64 => {
                        let a = col.as_primitive::<Float64Type>();
                        let input = if a.null_count() == 0 {
                            PrimitiveArray::from_iter(a.values().iter().copied())
                        } else {
                            PrimitiveArray::from_option_iter(a.iter())
                        };
                        totals.measure::<f64>(input, &compressors, &mut ctx)?;
                    }
                    other => anyhow::bail!("unexpected projected type {other}"),
                }
            }
        }
    }
    totals.report(name)?;
    if name == "westermo" {
        let mut metrics = std::collections::BTreeMap::<String, Totals>::new();
        vortex_bench::westermo::visit_series(|metric, values| {
            let stats = metrics.entry(metric.to_owned()).or_default();
            for chunk in values.chunks(ROWS) {
                let input = PrimitiveArray::from_iter(chunk.iter().copied());
                stats.measure::<f64>(input, &compressors, &mut ctx)?;
            }
            Ok(())
        })?;
        ensure!(metrics.values().map(|m| m.values).sum::<usize>() == totals.values);
        for (metric, stats) in metrics {
            stats.report(&format!("Series {metric}"))?;
        }
    }
    Ok(())
}

