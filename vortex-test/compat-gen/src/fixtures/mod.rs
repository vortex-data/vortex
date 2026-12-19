// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

mod arrays;

use std::path::Path;
use std::sync::Arc;

use vortex::array::ArrayId;
use vortex::array::ArrayRef;
use vortex::compressor::BtrBlocksCompressorBuilder;
use vortex::dtype::extension::ExtId;
use vortex::file::WriteStrategyBuilder;
use vortex::session::VortexSession;
use vortex_array::ExecutionCtx;
use vortex_arrow::ArrowSession;
use vortex_arrow::ArrowSessionExt;
use vortex_error::VortexResult;
use vortex_error::vortex_bail;

use crate::adapter;
use crate::adapter::compute_all_stats;
use crate::manifest::FixtureEntry;

/// Top-level trait that the runner (compat-gen / compat-validate) interacts with.
pub trait Fixture {
    /// Filename for this fixture, e.g. "primitives.vortex" or "tpch_lineitem.regular.vortex".
    fn name(&self) -> &str;

    /// A short human-readable description of what this fixture tests.
    fn description(&self) -> &str;

    /// Generate the fixture file(s) into `dir`, returning manifest entries.
    fn write(&self, dir: &Path, ctx: &mut ExecutionCtx) -> VortexResult<Vec<FixtureEntry>>;

    /// Build the in-memory expected array directly without serializing through Vortex.
    fn build_expected(&self, ctx: &mut ExecutionCtx) -> VortexResult<ArrayRef>;

    /// Write the file that `check` compares with a published file. Defaults to [`Self::write`].
    fn write_expected(
        &self,
        dir: &Path,
        ctx: &mut ExecutionCtx,
    ) -> VortexResult<Vec<FixtureEntry>> {
        self.write(dir, ctx)
    }

    /// Array encoding IDs required to serialize this fixture.
    ///
    /// When generating fixtures for a specific edition, fixtures requiring an encoding not
    /// present in that edition are skipped rather than failing generation.
    fn required_encodings(&self) -> Vec<ArrayId> {
        vec![]
    }

    /// Extension dtype IDs required to serialize this fixture.
    ///
    /// When generating fixtures for a specific edition, fixtures requiring an extension dtype not
    /// present in that edition are skipped rather than failing generation.
    fn required_dtypes(&self) -> Vec<ExtId> {
        vec![]
    }
}

/// A deterministic fixture that produces a single array written via flat layout (no compression).
pub trait FlatLayoutFixture {
    /// The filename for this fixture, e.g. "primitives.vortex".
    fn name(&self) -> &str;

    /// A short human-readable description of what this fixture tests.
    fn description(&self) -> &str;

    /// Build the expected arrays. Must be deterministic under all versions of vortex.
    fn build(&self, ctx: &mut ExecutionCtx) -> VortexResult<ArrayRef>;

    /// Build the arrays that `generate` writes. Defaults to [`Self::build`].
    ///
    /// Override this only to write an old physical form that [`Self::build`] cannot return. The
    /// result has the dtype and the logical values of [`Self::build`].
    fn build_written(&self, ctx: &mut ExecutionCtx) -> VortexResult<ArrayRef> {
        self.build(ctx)
    }

    /// Encoding IDs that must appear somewhere in the array tree produced by
    /// [`Self::build_written`].
    ///
    /// Only include encodings that the fixture is specifically testing, not incidental ones
    /// (e.g. a primitives fixture should not list struct even if it wraps values in one).
    ///
    /// An empty slice (the default) disables the check.
    fn expected_encodings(&self) -> Vec<ArrayId> {
        vec![]
    }

    /// Extension dtype IDs required to serialize this fixture.
    fn required_dtypes(&self) -> Vec<ExtId> {
        vec![]
    }
}

/// A fixture backed by a real-world dataset that produces multiple chunks.
///
/// Each dataset fixture is written twice: once with the default (BtrBlocks) compressor
/// and once with compact encodings (Pco + Zstd).
pub trait DatasetFixture {
    /// Base name without strategy suffix, e.g. "tpch_lineitem".
    fn name(&self) -> &str;

    /// A short human-readable description of what this fixture tests.
    fn description(&self) -> &str;

    /// Build the dataset as a chunked array. Must be deterministic.
    fn build(&self, arrow: &ArrowSession) -> VortexResult<ArrayRef>;
}

// ---------------------------------------------------------------------------
// Adapters
// ---------------------------------------------------------------------------

/// Adapts a [`FlatLayoutFixture`] into a [`Fixture`] by writing through the flat layout strategy.
///
/// [`Fixture::write`] writes [`FlatLayoutFixture::build_written`], and
/// [`Fixture::write_expected`] writes [`FlatLayoutFixture::build`].
pub struct FlatLayoutAdapter(pub Box<dyn FlatLayoutFixture>);

impl FlatLayoutAdapter {
    fn write_array(
        &self,
        session: &VortexSession,
        dir: &Path,
        array: ArrayRef,
    ) -> VortexResult<Vec<FixtureEntry>> {
        let path = dir.join(self.name());
        adapter::write_file_with_session(session, &path, array)?;
        Ok(vec![FixtureEntry {
            name: self.name().to_string(),
            description: self.description().to_string(),
        }])
    }
}

impl Fixture for FlatLayoutAdapter {
    fn name(&self) -> &str {
        self.0.name()
    }

    fn description(&self) -> &str {
        self.0.description()
    }

    fn write(&self, dir: &Path, ctx: &mut ExecutionCtx) -> VortexResult<Vec<FixtureEntry>> {
        let array = self.0.build_written(ctx)?;
        check_expected_encodings(&array, self.0.as_ref())?;
        compute_all_stats(&array, ctx)?;
        self.write_array(ctx.session(), dir, array)
    }

    fn build_expected(&self, ctx: &mut ExecutionCtx) -> VortexResult<ArrayRef> {
        self.0.build(ctx)
    }

    fn write_expected(
        &self,
        dir: &Path,
        ctx: &mut ExecutionCtx,
    ) -> VortexResult<Vec<FixtureEntry>> {
        let array = self.0.build(ctx)?;
        compute_all_stats(&array, ctx)?;
        self.write_array(ctx.session(), dir, array)
    }

    fn required_encodings(&self) -> Vec<ArrayId> {
        self.0.expected_encodings()
    }

    fn required_dtypes(&self) -> Vec<ExtId> {
        self.0.required_dtypes()
    }
}

/// Adapts a [`DatasetFixture`] into a [`Fixture`] by writing through the compressor pipeline.
pub struct DatasetFixtureAdapter {
    inner: Arc<dyn DatasetFixture>,
    compact: bool,
    file_name: String,
}

impl DatasetFixtureAdapter {
    /// Create a pair of fixtures: one with the default strategy and one with compact encodings.
    pub fn pair(fixture: Box<dyn DatasetFixture>) -> [Box<dyn Fixture>; 2] {
        let inner: Arc<dyn DatasetFixture> = Arc::from(fixture);
        let base = inner.name().to_string();
        [
            Box::new(DatasetFixtureAdapter {
                inner: Arc::clone(&inner),
                compact: false,
                file_name: format!("{base}.regular.vortex"),
            }),
            Box::new(DatasetFixtureAdapter {
                inner,
                compact: true,
                file_name: format!("{base}.compact.vortex"),
            }),
        ]
    }
}

impl Fixture for DatasetFixtureAdapter {
    fn name(&self) -> &str {
        &self.file_name
    }

    fn description(&self) -> &str {
        self.inner.description()
    }

    fn build_expected(&self, ctx: &mut ExecutionCtx) -> VortexResult<ArrayRef> {
        self.inner.build(&ctx.session().arrow())
    }

    fn write(&self, dir: &Path, ctx: &mut ExecutionCtx) -> VortexResult<Vec<FixtureEntry>> {
        let session = ctx.session();
        let array = self.inner.build(&session.arrow())?;
        let path = dir.join(self.name());
        // Build the compressor from the session the fixture is written with, so it only chooses
        // schemes whose encodings that session's enabled editions accept.
        let mut compressor = BtrBlocksCompressorBuilder::from_session(session);
        if self.compact {
            compressor = compressor.with_compact();
        }
        let strategy = WriteStrategyBuilder::from_session(session)
            .with_btrblocks_builder(compressor)
            .build();
        adapter::write_compressed_with_session(session, &path, array, strategy)?;
        Ok(vec![FixtureEntry {
            name: self.name().to_string(),
            description: self.description().to_string(),
        }])
    }
}

// ---------------------------------------------------------------------------
// Helpers
// ---------------------------------------------------------------------------

/// Walk the array tree, collect encoding IDs, and assert that all expected encodings
/// are present. This is a no-op when [`FlatLayoutFixture::expected_encodings`] returns an empty vec.
pub fn check_expected_encodings(
    array: &ArrayRef,
    fixture: &dyn FlatLayoutFixture,
) -> VortexResult<()> {
    let expected = fixture.expected_encodings();
    if expected.is_empty() {
        return Ok(());
    }

    let mut found: Vec<ArrayId> = Vec::new();
    for node in array.depth_first_traversal() {
        let id = node.encoding_id();
        if !found.contains(&id) {
            found.push(id);
        }
    }

    let missing: Vec<&ArrayId> = expected.iter().filter(|id| !found.contains(id)).collect();

    if !missing.is_empty() {
        vortex_bail!(
            "fixture '{}' is missing expected encodings: {:?} (found: {:?})",
            fixture.name(),
            missing,
            found,
        );
    }

    Ok(())
}

/// All registered fixtures.
pub fn all_fixtures() -> Vec<Box<dyn Fixture>> {
    let mut out: Vec<Box<dyn Fixture>> = Vec::new();
    for f in arrays::synthetic_fixtures() {
        out.push(Box::new(FlatLayoutAdapter(f)));
    }
    for f in arrays::dataset_fixtures() {
        out.extend(DatasetFixtureAdapter::pair(f));
    }
    out
}
