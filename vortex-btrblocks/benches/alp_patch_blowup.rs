// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! Benchmarks float compression on synthetic columns where ALP sampling can underpredict
//! full-array exception rates (e.g. clustered or periodic high-scale / sentinel `f64` runs).

#[cfg(not(codspeed))]
mod benchmarks {
    use std::sync::LazyLock;

    use divan::Bencher;
    use divan::counter::BytesCount;
    use divan::counter::ItemsCount;
    use vortex_array::ArrayRef;
    use vortex_array::IntoArray;
    use vortex_array::VortexSessionExecute;
    use vortex_array::aggregate_fn::session::AggregateFnSession;
    use vortex_array::arrays::PrimitiveArray;
    use vortex_array::memory::MemorySession;
    use vortex_array::optimizer::kernels::KernelSession;
    use vortex_array::session::ArraySession;
    use vortex_array::validity::Validity;
    use vortex_btrblocks::BtrBlocksCompressorBuilder;
    use vortex_btrblocks::CompressionSession;
    use vortex_buffer::Buffer;
    use vortex_error::VortexExpect;
    use vortex_session::VortexSession;

    static SESSION: LazyLock<VortexSession> = LazyLock::new(|| {
        let session = VortexSession::empty()
            .with::<ArraySession>()
            .with::<KernelSession>()
            .with::<AggregateFnSession>()
            .with::<MemorySession>()
            .with::<CompressionSession>();
        vortex_aggregates::initialize(&session);
        vortex_alp::initialize(&session);
        vortex_fastlanes::initialize(&session);
        vortex_pco::initialize(&session);
        vortex_zstd::initialize(&session);
        session
    });

    #[derive(Clone, Copy)]
    enum Pattern {
        /// Mostly small repeating integer-valued floats with a contiguous 28% block of
        /// large-scale sentinel floats that overflow ALP's 53-bit integer range.
        ClusteredSentinels,
        /// Clean 2-decimal floats with periodic dense bursts of unrepresentable high-exponent
        /// floats that trigger heavy ALP patching.
        PeriodicOverflowBursts,
        /// Clean 2-decimal floats with zero ALP exceptions (control case).
        CleanDecimals,
    }

    #[derive(Clone, Copy)]
    struct Case {
        name: &'static str,
        rows: usize,
        pattern: Pattern,
    }

    impl std::fmt::Debug for Case {
        fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
            f.write_str(self.name)
        }
    }

    impl Case {
        fn make_array(self) -> ArrayRef {
            let mut values = Vec::with_capacity(self.rows);
            match self.pattern {
                Pattern::ClusteredSentinels => {
                    let clean_end = self.rows * 72 / 100;
                    for i in 0..self.rows {
                        if i < clean_end {
                            values.push(((i / 128) % 64) as f64);
                        } else {
                            // Values outside ALP's 53-bit scaled integer range, in short runs.
                            let run = ((i - clean_end) / 64) as u64;
                            let base = 9_223_372_036_854_775_808.0_f64;
                            values.push(base + (run as f64) * 1.0e12 + ((i % 7) as f64) * 1.0e9);
                        }
                    }
                }
                Pattern::PeriodicOverflowBursts => {
                    for i in 0..self.rows {
                        // Dense bursts every 8192 elements (25% total) that do not fit a single
                        // ALP (e, f) pair alongside 2-decimal values.
                        if (i % 8192) >= 6144 {
                            let step = (i % 2048) as f64;
                            values.push(1.0e17 + step * 1.234_567_89e11);
                        } else {
                            values.push(((i / 16) % 1000) as f64 * 0.01);
                        }
                    }
                }
                Pattern::CleanDecimals => {
                    for i in 0..self.rows {
                        values.push(((i / 16) % 1000) as f64 * 0.01);
                    }
                }
            }

            PrimitiveArray::new(Buffer::from(values), Validity::NonNullable).into_array()
        }
    }

    const CASES: [Case; 3] = [
        Case {
            name: "ClusteredSentinels",
            rows: 131_072,
            pattern: Pattern::ClusteredSentinels,
        },
        Case {
            name: "PeriodicOverflowBursts",
            rows: 131_072,
            pattern: Pattern::PeriodicOverflowBursts,
        },
        Case {
            name: "CleanDecimals",
            rows: 131_072,
            pattern: Pattern::CleanDecimals,
        },
    ];

    #[divan::bench(args = CASES)]
    fn compress_compact(bencher: Bencher, case: Case) {
        let array = case.make_array();
        let compressor = BtrBlocksCompressorBuilder::from_session(&SESSION)
            .with_compact()
            .unrestricted()
            .build();
        bencher
            .with_inputs(|| (&array, SESSION.create_execution_ctx()))
            .input_counter(|(array, _)| ItemsCount::new(array.len()))
            .input_counter(|(array, _)| BytesCount::of_many::<f64>(array.len()))
            .bench_refs(|(array, ctx)| {
                compressor
                    .compress(array, ctx)
                    .vortex_expect("benchmark input must compress")
            });
    }
}

fn main() {
    divan::main();
}
