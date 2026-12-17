// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

use std::sync::Arc;

use ratatui::Terminal;
use ratatui::backend::TestBackend;
use ratatui::widgets::TableState;
use vortex::VortexSessionDefault;
use vortex::buffer::Alignment;
use vortex::dtype::DType;
use vortex::dtype::Nullability;
use vortex::dtype::PType;
use vortex::dtype::StructFields;
use vortex::error::VortexResult;
use vortex::error::vortex_err;
use vortex::file::Footer;
use vortex::file::SegmentSpec;
use vortex::file::VortexFile;
use vortex::layout::Layout;
use vortex::layout::layout_children;
use vortex::layout::layouts::chunked::Chunked;
use vortex::layout::layouts::flat::Flat;
use vortex::layout::layouts::struct_::Struct;
use vortex::layout::segments::SegmentFuture;
use vortex::layout::segments::SegmentId;
use vortex::layout::segments::SegmentSource;
use vortex::session::VortexSession;
use vortex::session::registry::ReadContext;

use super::app::LayoutCursor;
use super::*;

struct UnreadSegments;

impl SegmentSource for UnreadSegments {
    fn request(&self, _id: SegmentId) -> SegmentFuture {
        Box::pin(async { Err(vortex_err!("Browsing metadata should not read segments")) })
    }
}

fn app() -> AppState {
    app_with_data(100, [100, 300])
}

fn app_with_data(row_count: u64, lengths: [u32; 2]) -> AppState {
    let dtype = DType::Primitive(PType::I64, Nullability::NonNullable);
    let root = Layout::<Struct>::new(
        row_count,
        DType::Struct(
            StructFields::from_iter([
                ("small", dtype.clone()),
                ("large", dtype.clone()),
                ("shared", dtype.clone()),
            ]),
            Nullability::NonNullable,
        ),
        [0, 1, 1]
            .into_iter()
            .map(|id| {
                Layout::<Flat>::new(
                    row_count,
                    dtype.clone(),
                    SegmentId::from(id),
                    ReadContext::new([]),
                )
                .into_layout()
            })
            .collect(),
    )
    .into_layout();
    let segments = Arc::from([
        SegmentSpec {
            offset: 0,
            length: lengths[0],
            alignment: Alignment::none(),
        },
        SegmentSpec {
            offset: 200,
            length: lengths[1],
            alignment: Alignment::none(),
        },
    ]);
    app_with_footer(Footer::new(root, segments, None, ReadContext::new([])))
}

fn app_with_footer(footer: Footer) -> AppState {
    let source: Arc<dyn SegmentSource> = Arc::new(UnreadSegments);
    let session = VortexSession::default();
    let vxf = VortexFile::new(footer.clone(), Arc::clone(&source), session.clone());
    AppState {
        session,
        vxf,
        cursor: LayoutCursor::new(footer, source),
        key_mode: KeyMode::Normal,
        search_filter: String::new(),
        current_tab: Tab::Layout,
        layouts_table_state: TableState::default().with_selected(Some(0)),
        segment_state: Default::default(),
        layout_view: LayoutView::default(),
        array_state: Default::default(),
        cached_flat_array: None,
        pending_read: None,
        flat_error: None,
        cached_flatbuffer_size: None,
        #[cfg(feature = "native")]
        query_state: Default::default(),
        #[cfg(feature = "native")]
        file_path: String::new(),
        #[cfg(feature = "native")]
        download: None,
    }
}

fn key(code: InputKeyCode) -> InputEvent {
    InputEvent {
        code,
        ctrl: false,
        alt: false,
        shift: false,
    }
}

#[test]
fn search_without_matches_does_not_navigate() {
    let mut app = app();
    app.key_mode = KeyMode::Search;
    app.search_filter = "missing".to_string();
    handle_search_mode(&mut app, key(InputKeyCode::Enter));
    assert_eq!(app.cursor.layout().nchildren(), 3);
    assert!(app.key_mode == KeyMode::Search);
}

#[test]
fn search_navigation_uses_current_input_before_render() {
    let mut app = app();
    app.key_mode = KeyMode::Search;
    for character in "large".chars() {
        handle_search_mode(&mut app, key(InputKeyCode::Char(character)));
    }
    handle_search_mode(&mut app, key(InputKeyCode::Enter));
    assert_eq!(
        app.cursor.layout().as_::<Flat>().segment_id(),
        SegmentId::from(1)
    );
}

#[test]
fn physical_sizes_count_shared_segments_once() {
    let app = app();
    assert_eq!(app.cursor.total_size(), 400);
    assert_eq!(app.cursor.summary().segments.len(), 2);
    assert_eq!(app.cursor.children()[1].total_size, 300);
}

fn render(app: &mut AppState, width: u16, height: u16) -> VortexResult<String> {
    let mut terminal = Terminal::new(TestBackend::new(width, height))?;
    terminal.draw(|frame| ui::render_app(app, frame))?;
    Ok(terminal
        .backend()
        .buffer()
        .content
        .chunks(usize::from(width).max(1))
        .map(|row| row.iter().map(|cell| cell.symbol()).collect::<String>())
        .collect::<Vec<_>>()
        .join("\n"))
}

#[test]
fn selection_details_follow_keyboard_navigation() -> VortexResult<()> {
    let mut app = app();
    handle_normal_mode(&mut app, key(InputKeyCode::Down));
    let screen = render(&mut app, 120, 28)?;
    assert!(screen.contains("Selection"));
    assert!(screen.contains("75.0%"));
    assert!(screen.contains("3.00 B/row"));
    assert!(screen.contains("Segment byte map"));
    handle_normal_mode(&mut app, key(InputKeyCode::Right));
    assert_eq!(app.cursor.breadcrumb(), "root / large");
    assert_eq!(app.cursor.total_size(), 300);
    handle_normal_mode(&mut app, key(InputKeyCode::Left));
    assert_eq!(app.cursor.breadcrumb(), "root");
    Ok(())
}

#[test]
fn empty_search_can_be_cleared_after_render() -> VortexResult<()> {
    let mut app = app();
    app.key_mode = KeyMode::Search;
    app.search_filter = "missing".to_string();
    assert!(render(&mut app, 80, 24)?.contains("No matching layouts"));
    handle_search_mode(&mut app, key(InputKeyCode::Enter));
    handle_search_mode(&mut app, key(InputKeyCode::Esc));
    handle_normal_mode(&mut app, key(InputKeyCode::Right));
    assert_eq!(app.cursor.breadcrumb(), "root / small");
    Ok(())
}

#[test]
fn end_selects_last_child_before_render() {
    let mut app = app();
    handle_normal_mode(&mut app, key(InputKeyCode::End));
    handle_normal_mode(&mut app, key(InputKeyCode::Enter));
    assert_eq!(app.cursor.breadcrumb(), "root / shared");
}

#[test]
fn layout_adapts_to_small_terminals() -> VortexResult<()> {
    let mut app = app();
    for (width, height) in [
        (140, 32),
        (110, 24),
        (80, 24),
        (48, 12),
        (20, 8),
        (1, 1),
        (0, 0),
    ] {
        let screen = render(&mut app, width, height)?;
        if width >= 48 {
            assert!(screen.contains("Data bytes"));
            assert!(screen.contains("small"));
        }
        if width < 110 {
            assert!(!screen.contains("Selection"));
        }
    }
    Ok(())
}

#[test]
fn empty_arrays_show_zero_sizes_and_unknown_density() -> VortexResult<()> {
    let mut app = app_with_data(0, [0, 0]);
    let screen = render(&mut app, 120, 28)?;
    assert!(screen.contains("0.0%"));
    assert!(screen.contains("Density       —"));
    assert!(!screen.contains("NaN"));
    assert!(!screen.contains("inf"));
    Ok(())
}

#[test]
fn large_row_counts_are_abbreviated_without_losing_the_exact_summary() -> VortexResult<()> {
    let mut app = app_with_data(u64::MAX, [100, 300]);
    let screen = render(&mut app, 120, 28)?;
    assert!(screen.contains("18.4E"));
    assert!(screen.contains("18446744073709551615 rows"));
    Ok(())
}

#[test]
fn segments_use_physical_order_and_preserve_shared_owners() -> VortexResult<()> {
    let base = app();
    let footer = Footer::new(
        Arc::clone(base.vxf.footer().layout()),
        Arc::from([
            SegmentSpec {
                offset: 200,
                length: 100,
                alignment: Alignment::none(),
            },
            SegmentSpec {
                offset: 0,
                length: 50,
                alignment: Alignment::none(),
            },
        ]),
        None,
        ReadContext::new([]),
    );
    let mut app = app_with_footer(footer);
    app.current_tab = Tab::Segments;
    let screen = render(&mut app, 120, 28)?;
    assert!(screen.contains("2 segments · 150 B data"));
    assert!(screen.contains("Segment #1"));
    assert!(!screen.contains("SegmentId("));
    let entries = app.segment_state.entries.as_deref().unwrap_or_default();
    assert_eq!(entries.len(), 2);
    assert_eq!(entries[0].id, SegmentId::from(1));
    assert_eq!(entries[0].owners.len(), 2);
    assert_eq!(entries[1].gap_before, 150);
    handle_normal_mode(&mut app, key(InputKeyCode::Enter));
    assert!(app.current_tab == Tab::Layout);
    assert_eq!(app.cursor.breadcrumb(), "root / large");
    Ok(())
}

#[test]
fn segments_include_flat_roots_and_unreferenced_segments() -> VortexResult<()> {
    let base = app();
    let root = Arc::clone(base.cursor.child(1).layout());
    let footer = Footer::new(
        root,
        Arc::clone(base.vxf.footer().segment_map()),
        None,
        ReadContext::new([]),
    );
    let mut app = app_with_footer(footer);
    app.current_tab = Tab::Segments;
    assert!(render(&mut app, 80, 24)?.contains("Unreferenced"));
    handle_normal_mode(&mut app, key(InputKeyCode::Enter));
    assert!(app.current_tab == Tab::Segments);
    handle_normal_mode(&mut app, key(InputKeyCode::End));
    handle_normal_mode(&mut app, key(InputKeyCode::Enter));
    assert!(app.current_tab == Tab::Layout);
    assert_eq!(app.cursor.breadcrumb(), "root");
    assert_eq!(
        app.cursor.layout().as_::<Flat>().segment_id(),
        SegmentId::from(1)
    );
    Ok(())
}

#[test]
fn segment_row_ranges_follow_chunk_offsets() {
    let base = app();
    let root = Layout::<Chunked>::new(
        200,
        base.cursor.child(0).dtype().clone(),
        layout_children(vec![
            Arc::clone(base.cursor.child(0).layout()),
            Arc::clone(base.cursor.child(1).layout()),
        ]),
    )
    .into_layout();
    let footer = Footer::new(
        root,
        Arc::clone(base.vxf.footer().segment_map()),
        None,
        ReadContext::new([]),
    );
    let mut app = app_with_footer(footer);
    app.segment_state.load(app.vxf.footer());
    let entries = app.segment_state.entries.as_deref().unwrap_or_default();
    assert_eq!(entries[0].owners[0].row_offset, 0);
    assert_eq!(entries[1].owners[0].row_offset, 100);
    assert_eq!(entries[1].owners[0].row_count, 100);
}

#[test]
fn segment_view_handles_small_terminals_and_empty_files() -> VortexResult<()> {
    let root = Layout::<Struct>::new(
        0,
        DType::Struct(StructFields::empty(), Nullability::NonNullable),
        vec![],
    )
    .into_layout();
    let mut empty = app_with_footer(Footer::new(root, Arc::from([]), None, ReadContext::new([])));
    empty.current_tab = Tab::Segments;
    assert!(render(&mut empty, 80, 24)?.contains("no data segments"));
    handle_normal_mode(&mut empty, key(InputKeyCode::End));
    handle_normal_mode(&mut empty, key(InputKeyCode::Enter));
    assert!(empty.current_tab == Tab::Segments);
    let mut app = app();
    app.current_tab = Tab::Segments;
    for (width, height) in [(120, 28), (80, 24), (48, 12), (20, 8), (1, 1), (0, 0)] {
        render(&mut app, width, height)?;
    }
    Ok(())
}

mod arrays;
mod segment_map;
