// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

use super::*;

#[test]
fn treemap_preserves_selection_across_views_and_drill_down() -> VortexResult<()> {
    let mut app = app();
    handle_normal_mode(&mut app, key(InputKeyCode::Down));
    handle_normal_mode(&mut app, key(InputKeyCode::Char('z')));
    let screen = render(&mut app, 100, 30)?;
    assert!(screen.contains("Treemap · data bytes"));
    assert!(screen.contains("› large"));
    assert!(screen.contains("2/3 · large · 300 B · 75.0% of parent"));
    handle_normal_mode(&mut app, key(InputKeyCode::Enter));
    assert_eq!(app.cursor.breadcrumb(), "root / large");
    handle_normal_mode(&mut app, key(InputKeyCode::Left));
    assert!(render(&mut app, 80, 24)?.contains("› large"));
    handle_normal_mode(&mut app, key(InputKeyCode::Char('m')));
    assert!(render(&mut app, 80, 24)?.contains("Layout byte ranges"));
    handle_normal_mode(&mut app, key(InputKeyCode::Esc));
    assert!(render(&mut app, 80, 24)?.contains("Child layouts"));
    assert_eq!(app.layouts_table_state.selected(), Some(1));
    Ok(())
}

#[test]
fn treemap_handles_empty_children_and_filtered_indices() -> VortexResult<()> {
    let mut app = app_with_data(0, [0, 0]);
    handle_normal_mode(&mut app, key(InputKeyCode::Char('z')));
    for (width, height) in [(0, 0), (5, 9), (24, 10), (120, 30)] {
        render(&mut app, width, height)?;
    }
    handle_normal_mode(&mut app, key(InputKeyCode::Char('/')));
    for c in "shared".chars() {
        handle_search_mode(&mut app, key(InputKeyCode::Char(c)));
    }
    assert!(render(&mut app, 80, 24)?.contains("1/1 · shared · 0 B · 0.0% of parent"));
    handle_search_mode(&mut app, key(InputKeyCode::Enter));
    assert_eq!(app.cursor.breadcrumb(), "root / shared");
    Ok(())
}

#[test]
fn map_navigation_and_table_keep_the_same_selected_segment() -> VortexResult<()> {
    let mut app = app();
    app.current_tab = Tab::Segments;
    assert!(render(&mut app, 100, 30)?.contains("Segment map · columns × chunks"));
    handle_normal_mode(&mut app, key(InputKeyCode::Right));
    assert_eq!(
        app.segment_state.selected().map(|entry| entry.id),
        Some(SegmentId::from(1))
    );
    assert!(app.current_tab == Tab::Segments);
    handle_normal_mode(&mut app, key(InputKeyCode::Char('m')));
    assert!(render(&mut app, 100, 30)?.contains("Segments · file order"));
    assert_eq!(
        app.segment_state.selected().map(|entry| entry.id),
        Some(SegmentId::from(1))
    );
    handle_normal_mode(&mut app, key(InputKeyCode::Char('m')));
    handle_normal_mode(&mut app, key(InputKeyCode::Left));
    assert_eq!(
        app.segment_state.selected().map(|entry| entry.id),
        Some(SegmentId::from(0))
    );
    handle_normal_mode(&mut app, key(InputKeyCode::Enter));
    assert_eq!(app.cursor.breadcrumb(), "root / small");
    Ok(())
}

#[test]
fn map_scrolls_to_selected_chunks_and_clamps_at_edges() -> VortexResult<()> {
    let base = app();
    let children = (0..12)
        .map(|id| {
            Layout::<Flat>::new(
                100,
                base.cursor.child(0).dtype().clone(),
                SegmentId::from(id),
                ReadContext::new([]),
            )
            .into_layout()
        })
        .collect();
    let root = Layout::<Chunked>::new(
        1200,
        base.cursor.child(0).dtype().clone(),
        layout_children(children),
    )
    .into_layout();
    let segments = (0..12)
        .map(|index| SegmentSpec {
            offset: index * 100,
            length: 100,
            alignment: Alignment::none(),
        })
        .collect::<Vec<_>>();
    let mut app = app_with_footer(Footer::new(
        root,
        segments.into(),
        None,
        ReadContext::new([]),
    ));
    app.current_tab = Tab::Segments;
    render(&mut app, 80, 28)?;
    handle_normal_mode(&mut app, key(InputKeyCode::Down));
    assert_eq!(app.segment_state.map_position(), Some((0, 1)));
    handle_normal_mode(&mut app, key(InputKeyCode::End));
    let screen = render(&mut app, 80, 28)?;
    assert!(screen.contains("#11"));
    assert!(app.segment_state.row_offset > 0);
    handle_normal_mode(&mut app, key(InputKeyCode::Down));
    assert_eq!(app.segment_state.map_position(), Some((0, 11)));
    handle_normal_mode(&mut app, key(InputKeyCode::Home));
    render(&mut app, 80, 28)?;
    assert_eq!(app.segment_state.row_offset, 0);
    Ok(())
}

#[test]
fn shared_segment_opens_the_chosen_owner_from_a_layout_scope() -> VortexResult<()> {
    let mut app = app();
    handle_normal_mode(&mut app, key(InputKeyCode::End));
    handle_normal_mode(&mut app, key(InputKeyCode::Enter));
    handle_normal_mode(&mut app, key(InputKeyCode::Char('s')));
    let screen = render(&mut app, 100, 30)?;
    assert!(screen.contains("1 segment · 300 B data · root / shared"));
    assert!(screen.contains("owner 1/2"));
    handle_normal_mode(&mut app, key(InputKeyCode::Char(']')));
    assert!(render(&mut app, 100, 30)?.contains("Owner  root / large"));
    handle_normal_mode(&mut app, key(InputKeyCode::Enter));
    assert_eq!(app.cursor.breadcrumb(), "root / large");
    handle_normal_mode(&mut app, key(InputKeyCode::Char('s')));
    handle_normal_mode(&mut app, key(InputKeyCode::Esc));
    assert!(render(&mut app, 100, 30)?.contains("2 segments"));
    assert_eq!(app.segment_state.selected().map(|entry| *entry.id), Some(1));
    Ok(())
}

#[test]
fn byte_lanes_share_a_scale_and_keep_layout_navigation() -> VortexResult<()> {
    let mut app = app();
    handle_normal_mode(&mut app, key(InputKeyCode::Char('m')));
    let screen = render(&mut app, 95, 24)?;
    assert!(screen.contains("Layout byte ranges"));
    let lane = |name: &str| -> VortexResult<&str> {
        let row = screen
            .lines()
            .find(|row| row.contains(name) && row.contains('━'))
            .ok_or_else(|| vortex_err!("Missing lane for {name}"))?;
        Ok(row.trim_end_matches(['│', ' ']))
    };
    let small = lane("small")?;
    let large = lane("large")?;
    let shared = lane("shared")?;
    assert!(small.ends_with('·'));
    assert!(large.ends_with('━'));
    assert_eq!(large.find('━'), shared.find('━'));
    handle_normal_mode(&mut app, key(InputKeyCode::End));
    handle_normal_mode(&mut app, key(InputKeyCode::Enter));
    assert_eq!(app.cursor.breadcrumb(), "root / shared");
    handle_normal_mode(&mut app, key(InputKeyCode::Left));
    assert_eq!(app.layouts_table_state.selected(), Some(2));
    assert!(render(&mut app, 60, 16)?.contains("› shared"));
    Ok(())
}
