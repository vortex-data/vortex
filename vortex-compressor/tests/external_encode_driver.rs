// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! Integration tests verifying that external drivers can orchestrate multi-level
//! [`Scheme::encode`](vortex_compressor::scheme::Scheme::encode) cascades using the public
//! helpers on [`CascadingCompressor`](vortex_compressor::CascadingCompressor),
//! [`CompressorContext`](vortex_compressor::scheme::CompressorContext),
//! [`Encoded`](vortex_compressor::scheme::Encoded), and
//! [`EncodedChildren`](vortex_compressor::scheme::EncodedChildren).

#[cfg(test)]
mod tests {
    use vortex_array::ArrayId;
    use vortex_array::ArrayRef;
    use vortex_array::Canonical;
    use vortex_array::ExecutionCtx;
    use vortex_array::IntoArray;
    use vortex_array::VortexSessionExecute;
    use vortex_array::arrays::PrimitiveArray;
    use vortex_array::arrays::VarBinViewArray;
    use vortex_array::assert_arrays_eq;
    use vortex_array::validity::Validity;
    use vortex_buffer::buffer;
    use vortex_compressor::CascadingCompressor;
    use vortex_compressor::builtins::IntDictScheme;
    use vortex_compressor::builtins::StringDictScheme;
    use vortex_compressor::scheme::Child;
    use vortex_compressor::scheme::ChildKind;
    use vortex_compressor::scheme::CompressionEstimate;
    use vortex_compressor::scheme::CompressorContext;
    use vortex_compressor::scheme::Encoded;
    use vortex_compressor::scheme::EncodedChildren;
    use vortex_compressor::scheme::EstimateVerdict;
    use vortex_compressor::scheme::MAX_CASCADE;
    use vortex_compressor::scheme::Scheme;
    use vortex_compressor::scheme::SchemeExt;
    use vortex_compressor::stats::ArrayAndStats;
    use vortex_compressor::stats::GenerateStatsOptions;
    use vortex_error::VortexResult;
    use vortex_session::VortexSession;

    /// A legacy scheme that intentionally does not override `Scheme::encode`, so `encode` returns
    /// an `Encoded` placeholder with `is_uses_compress() == true`.
    #[derive(Debug)]
    struct LegacyCompressOnlyScheme;

    impl Scheme for LegacyCompressOnlyScheme {
        fn scheme_name(&self) -> &'static str {
            "test.legacy.compress_only"
        }

        fn matches(&self, canonical: &Canonical) -> bool {
            matches!(canonical, Canonical::Primitive(_))
        }

        fn produced_encodings(&self) -> Vec<ArrayId> {
            Vec::new()
        }

        fn expected_compression_ratio(
            &self,
            _data: &ArrayAndStats,
            _compress_ctx: CompressorContext,
            _exec_ctx: &mut ExecutionCtx,
        ) -> CompressionEstimate {
            CompressionEstimate::Verdict(EstimateVerdict::Skip)
        }
    }

    /// A simple cascading scheme that forwards its input as child 0 so an external driver can
    /// exercise a multi-level `Scheme::encode` cascade into [`IntDictScheme`].
    #[derive(Debug)]
    struct OuterCascadeScheme;

    impl Scheme for OuterCascadeScheme {
        fn scheme_name(&self) -> &'static str {
            "test.outer.cascade"
        }

        fn matches(&self, canonical: &Canonical) -> bool {
            matches!(canonical, Canonical::Primitive(_))
        }

        fn produced_encodings(&self) -> Vec<ArrayId> {
            Vec::new()
        }

        fn num_children(&self) -> usize {
            1
        }

        fn expected_compression_ratio(
            &self,
            _data: &ArrayAndStats,
            _compress_ctx: CompressorContext,
            _exec_ctx: &mut ExecutionCtx,
        ) -> CompressionEstimate {
            CompressionEstimate::Verdict(EstimateVerdict::AlwaysUse)
        }

        fn encode(
            &self,
            data: &ArrayAndStats,
            _compress_ctx: &CompressorContext,
            _exec_ctx: &mut ExecutionCtx,
        ) -> VortexResult<Encoded> {
            Ok(Encoded::new(
                vec![Child::new(self, 0, data.array().clone())],
                Vec::new(),
                |children, _| {
                    let [child] = children.compressed()?;
                    Ok(child)
                },
            ))
        }
    }

    /// Minimal external cascade driver that walks `Scheme::encode` trees without using
    /// `CascadingCompressor::compress`.
    fn drive_encode(
        compressor: &CascadingCompressor,
        array: &ArrayRef,
        ctx: &CompressorContext,
        exec_ctx: &mut ExecutionCtx,
        levels_encoded: &mut usize,
    ) -> VortexResult<ArrayRef> {
        if ctx.finished_cascading() {
            return Ok(array.clone());
        }

        let canonical = array.clone().execute::<Canonical>(exec_ctx)?;
        let eligible: Vec<&'static dyn Scheme> = compressor
            .schemes()
            .iter()
            .copied()
            .filter(|scheme| scheme.matches(&canonical) && !compressor.is_excluded(*scheme, ctx))
            .collect();

        let Some(&scheme) = eligible.first() else {
            return Ok(array.clone());
        };

        let merged_opts = eligible
            .iter()
            .fold(GenerateStatsOptions::default(), |acc, s| {
                acc.merge(s.stats_options())
            });
        let site_ctx = ctx.clone().with_merged_stats_options(merged_opts);
        let data = ArrayAndStats::new(canonical.into_array(), site_ctx.merged_stats_options());

        let encoded = scheme.encode(&data, &site_ctx, exec_ctx)?;
        if encoded.is_uses_compress() {
            return Ok(array.clone());
        }
        *levels_encoded += 1;

        let mut compressed = Vec::with_capacity(encoded.compress.len());
        for child in encoded.compress {
            let child_ctx = match child.kind {
                ChildKind::Cascade {
                    scheme: parent,
                    index,
                } => {
                    if site_ctx.finished_cascading() {
                        compressed.push(child.array);
                        continue;
                    }
                    site_ctx.clone().descend_with_scheme(parent, index)
                }
                ChildKind::Validity => site_ctx.fresh_root(),
            };
            compressed.push(drive_encode(
                compressor,
                &child.array,
                &child_ctx,
                exec_ctx,
                levels_encoded,
            )?);
        }

        let kept: Vec<ArrayRef> = encoded.keep.into_iter().map(|c| c.array).collect();
        let validity = encoded.validity;

        // SAFETY: `compressed`, `kept`, and `validity` preserve the exact count, order, dtype,
        // length, and logical values of `encoded`'s registered children, with `kept` unmodified.
        let mut children = unsafe { EncodedChildren::from_parts(compressed, kept, validity) };
        let built = (encoded.ctor)(&mut children, exec_ctx)?;
        children.ensure_used(scheme.id())?;

        Ok(built)
    }

    #[test]
    fn test_uses_compress_and_cascade_budget() -> VortexResult<()> {
        let session = VortexSession::empty();
        let mut exec_ctx = session.create_execution_ctx();

        let input =
            PrimitiveArray::new(buffer![10i32, 20, 10, 20, 10], Validity::NonNullable).into_array();
        let data = ArrayAndStats::new(
            input,
            GenerateStatsOptions {
                count_distinct_values: true,
            },
        );

        let mut ctx = CompressorContext::default();
        assert!(!ctx.finished_cascading());

        let legacy_encoded = LegacyCompressOnlyScheme.encode(&data, &ctx, &mut exec_ctx)?;
        assert!(legacy_encoded.is_uses_compress());

        let dict_encoded = IntDictScheme.encode(&data, &ctx, &mut exec_ctx)?;
        assert!(!dict_encoded.is_uses_compress());

        for depth in 0..MAX_CASCADE {
            assert!(!ctx.finished_cascading());
            ctx = ctx.descend_with_scheme(OuterCascadeScheme.id(), depth);
        }
        assert!(ctx.finished_cascading());

        let sampled = ctx.with_sampling();
        let root = sampled.fresh_root();
        assert!(!root.finished_cascading());
        assert!(root.cascade_history().is_empty());
        assert!(root.is_sample());

        Ok(())
    }

    #[test]
    fn test_external_multi_level_encode_cascade_and_exclusions() -> VortexResult<()> {
        let session = VortexSession::empty();
        let mut exec_ctx = session.create_execution_ctx();

        let compressor =
            CascadingCompressor::new(vec![&OuterCascadeScheme, &IntDictScheme, &StringDictScheme]);
        assert_eq!(compressor.schemes().len(), 3);

        // Multi-level cascade: OuterCascadeScheme (level 1) -> IntDictScheme (level 2).
        let ints = PrimitiveArray::new(
            buffer![7i32, 42, 7, 42, 7, 42, 7, 42],
            Validity::NonNullable,
        )
        .into_array();

        let root_ctx = CompressorContext::default();
        let mut levels_encoded = 0;
        let encoded_ints = drive_encode(
            &compressor,
            &ints,
            &root_ctx,
            &mut exec_ctx,
            &mut levels_encoded,
        )?;
        assert_eq!(levels_encoded, 2);
        assert_arrays_eq!(encoded_ints, ints, &mut exec_ctx);

        // Verify exclusion rules via `CascadingCompressor::is_excluded`:
        // `StringDictScheme` (level 1) excludes `IntDictScheme` on its codes child (child 1) —
        // even transitively beneath `OuterCascadeScheme` (level 2) — while allowing
        // `IntDictScheme` on child 0 and excluding itself on both.
        let strings =
            VarBinViewArray::from_iter_str(["alpha", "beta", "alpha", "beta"]).into_array();
        let mut string_levels = 0;
        let encoded_strings = drive_encode(
            &compressor,
            &strings,
            &root_ctx,
            &mut exec_ctx,
            &mut string_levels,
        )?;
        assert_eq!(string_levels, 2);
        assert_arrays_eq!(encoded_strings, strings, &mut exec_ctx);

        let values_ctx = root_ctx
            .clone()
            .descend_with_scheme(StringDictScheme.id(), 0);
        let codes_ctx = root_ctx.descend_with_scheme(StringDictScheme.id(), 1);
        assert!(compressor.is_excluded(&StringDictScheme, &values_ctx));
        assert!(!compressor.is_excluded(&IntDictScheme, &values_ctx));
        assert!(compressor.is_excluded(&IntDictScheme, &codes_ctx));

        Ok(())
    }

    #[test]
    fn test_ensure_used_errors_on_unconsumed_children() -> VortexResult<()> {
        let arr = PrimitiveArray::new(buffer![1i32, 2, 3], Validity::NonNullable).into_array();

        // SAFETY: Test-only children; no `Encoded::ctor` is invoked on them.
        let unconsumed_compressed =
            unsafe { EncodedChildren::from_parts(vec![arr.clone()], Vec::new(), None) };
        assert!(
            unconsumed_compressed
                .ensure_used(IntDictScheme.id())
                .is_err()
        );

        // SAFETY: Test-only children; no `Encoded::ctor` is invoked on them.
        let unconsumed_kept = unsafe { EncodedChildren::from_parts(Vec::new(), vec![arr], None) };
        assert!(unconsumed_kept.ensure_used(IntDictScheme.id()).is_err());

        // SAFETY: Test-only children; no `Encoded::ctor` is invoked on them.
        let unconsumed_validity = unsafe {
            EncodedChildren::from_parts(Vec::new(), Vec::new(), Some(Validity::AllValid))
        };
        assert!(unconsumed_validity.ensure_used(IntDictScheme.id()).is_err());

        // SAFETY: Empty children; no `Encoded::ctor` is invoked on them.
        let empty = unsafe { EncodedChildren::from_parts(Vec::new(), Vec::new(), None) };
        empty.ensure_used(IntDictScheme.id())?;

        Ok(())
    }
}
