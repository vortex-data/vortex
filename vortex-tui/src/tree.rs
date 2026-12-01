// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! Print tree views of Vortex files.

use std::path::Path;
use std::path::PathBuf;
use std::sync::Arc;

use serde::Serialize;
use vortex::array::ArrayRef;
use vortex::array::stream::ArrayStreamExt;
use vortex::dtype::DType;
use vortex::dtype::Nullability;
use vortex::error::VortexResult;
use vortex::expr::lit;
use vortex::file::OpenOptionsSessionExt;
use vortex::file::VortexFile;
use vortex::layout::LayoutRef;
use vortex::layout::session::LayoutSessionExt;
use vortex::scan::ScanRequest;
use vortex::session::VortexSession;

/// Command-line arguments for the tree command.
#[derive(Debug, clap::Parser)]
pub struct TreeArgs {
    /// Which kind of tree to display.
    #[clap(subcommand)]
    pub mode: TreeMode,
}

/// What kind of tree to display.
#[derive(Debug, clap::Subcommand)]
pub enum TreeMode {
    /// Display the array encoding tree (loads and materializes arrays)
    Array {
        /// Path to the Vortex file
        file: PathBuf,
    },
    /// Display the layout tree structure (metadata only, no array loading)
    Layout {
        /// Path to the Vortex file
        file: PathBuf,
        /// Show additional metadata information including buffer sizes (requires fetching segments)
        #[arg(short, long)]
        verbose: bool,
        /// Output as JSON
        #[arg(long)]
        json: bool,
    },
}

/// Layout tree node for JSON output.
#[derive(Serialize)]
pub struct LayoutTreeNode {
    /// Encoding name.
    pub encoding: String,
    /// Data type.
    pub dtype: String,
    /// Number of rows.
    pub row_count: u64,
    /// Metadata size in bytes.
    pub metadata_bytes: usize,
    /// Segment IDs referenced by this layout.
    pub segment_ids: Vec<u32>,
    /// Child layouts.
    pub children: Vec<LayoutTreeNodeWithName>,
}

/// Layout tree node with name for JSON output.
#[derive(Serialize)]
pub struct LayoutTreeNodeWithName {
    /// Child name.
    pub name: String,
    /// Child node data.
    #[serde(flatten)]
    pub node: LayoutTreeNode,
}

/// Print tree views of a Vortex file (layout tree or array tree).
///
/// # Errors
///
/// Returns an error if the file cannot be opened or read.
pub async fn exec_tree(session: &VortexSession, args: TreeArgs) -> VortexResult<()> {
    match args.mode {
        TreeMode::Array { file } => exec_array_tree(session, &file).await?,
        TreeMode::Layout {
            file,
            verbose,
            json,
        } => exec_layout_tree(session, &file, verbose, json).await?,
    }

    Ok(())
}

async fn exec_array_tree(session: &VortexSession, file: &Path) -> VortexResult<()> {
    let file = session.open_options().open_path(file).await?;
    let full = read_array_tree(&file).await?;

    println!("{}", full.display_tree());

    Ok(())
}

async fn read_array_tree(file: &VortexFile) -> VortexResult<ArrayRef> {
    // The tree displays physical encodings, so avoid the count-only scan for zero-column structs.
    let filter = matches!(file.dtype(), DType::Struct(fields, Nullability::NonNullable) if fields.nfields() == 0)
        .then(|| lit(true));
    let scan = file
        .data_source()?
        .scan(ScanRequest {
            filter,
            ordered: true,
            ..Default::default()
        })
        .await?;
    scan.into_array_stream().read_all().await
}

async fn exec_layout_tree(
    session: &VortexSession,
    file: &Path,
    verbose: bool,
    json: bool,
) -> VortexResult<()> {
    let vxf = session.open_options().open_path(file).await?;
    let footer = vxf.footer();

    if json {
        let tree = layout_to_json(session, Arc::clone(footer.layout()))?;
        let json_output = serde_json::to_string_pretty(&tree)
            .map_err(|e| vortex::error::vortex_err!("Failed to serialize JSON: {e}"))?;
        println!("{json_output}");
    } else if verbose {
        // In verbose mode, fetch segments to display buffer sizes.
        let output = footer
            .layout()
            .display_tree_with_segments(vxf.segment_source())
            .await?;
        println!("{output}");
    } else {
        // In non-verbose mode, just display layout tree without fetching segments.
        println!("{}", footer.layout().display_tree());
    }

    Ok(())
}

fn layout_to_json(session: &VortexSession, layout: LayoutRef) -> VortexResult<LayoutTreeNode> {
    let children = layout.children()?;
    let child_names: Vec<_> = layout.child_names().collect();

    let children_json: Vec<LayoutTreeNodeWithName> = children
        .into_iter()
        .zip(child_names)
        .map(|(child, name)| {
            let node = layout_to_json(session, child)?;
            Ok(LayoutTreeNodeWithName {
                name: name.to_string(),
                node,
            })
        })
        .collect::<VortexResult<Vec<_>>>()?;

    Ok(LayoutTreeNode {
        encoding: layout.encoding_id().to_string(),
        dtype: layout.dtype().to_string(),
        row_count: layout.row_count(),
        // A layout that the session cannot write has no metadata to measure.
        metadata_bytes: session
            .layout_serialize(layout.as_ref())
            .map(|serialized| serialized.metadata.len())
            .unwrap_or_default(),
        segment_ids: layout.segment_ids().iter().map(|s| **s).collect(),
        children: children_json,
    })
}

#[cfg(test)]
mod tests {
    use vortex::VortexSessionDefault;
    use vortex::array::IntoArray;
    use vortex::array::arrays::StructArray;
    use vortex::array::validity::Validity;
    use vortex::buffer::ByteBufferMut;
    use vortex::error::VortexResult;
    use vortex::file::OpenOptionsSessionExt;
    use vortex::file::WriteOptionsSessionExt;
    use vortex::io::session::RuntimeSessionExt;
    use vortex::session::VortexSession;

    use super::read_array_tree;

    #[tokio::test]
    async fn array_tree_preserves_zero_column_struct_encoding() -> VortexResult<()> {
        let session = VortexSession::default().with_tokio();
        let array =
            StructArray::try_new(Default::default(), [], 3, Validity::NonNullable)?.into_array();
        let mut bytes = ByteBufferMut::empty();
        session
            .write_options()
            .write(&mut bytes, array.clone().to_array_stream())
            .await?;
        let file = session.open_options().open_buffer(bytes)?;

        assert_eq!(
            read_array_tree(&file).await?.display_tree().to_string(),
            array.display_tree().to_string(),
        );
        Ok(())
    }
}
