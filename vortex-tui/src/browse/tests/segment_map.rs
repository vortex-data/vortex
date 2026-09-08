// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

use super::*;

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
