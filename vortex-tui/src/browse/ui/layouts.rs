// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

use humansize::DECIMAL;
use humansize::make_format;
use ratatui::buffer::Buffer;
use ratatui::layout::Constraint;
use ratatui::layout::Layout;
use ratatui::layout::Rect;
use ratatui::style::Color;
use ratatui::style::Style;
use ratatui::style::Stylize;
use ratatui::text::Line;
use ratatui::text::Span;
use ratatui::widgets::Block;
use ratatui::widgets::BorderType;
use ratatui::widgets::Borders;
use ratatui::widgets::Paragraph;
use ratatui::widgets::Widget;
use vortex::layout::layouts::flat::Flat;
use vortex::layout::layouts::zoned::LegacyStats;
use vortex::layout::layouts::zoned::Zoned;
use vortex::layout::session::LayoutSessionExt;

use super::arrays::render_array;
use super::arrays::render_values;
use super::file_map::render_file_map;
use crate::browse::app::AppState;
use crate::browse::arrays::ArrayView;

mod children;
use children::render_children_list;

use super::dtype::dtype_color;
use super::dtype::dtype_summary;

/// Render the Layouts tab.
pub fn render_layouts(app_state: &mut AppState, area: Rect, buf: &mut Buffer) {
    let has_metadata = app_state.cursor.layout().is::<Flat>()
        || app_state.cursor.layout().is::<Zoned>()
        || app_state.cursor.layout().is::<LegacyStats>();
    let header_height = if area.height >= 16 {
        if has_metadata { 5 } else { 4 }
    } else {
        3
    };
    let map_height = if area.height >= 16 { 3 } else { 0 };
    let [header_area, map_area, _, detail_area] = Layout::vertical([
        Constraint::Length(header_height),
        Constraint::Length(map_height),
        Constraint::Length(u16::from(map_height > 0)),
        Constraint::Min(0),
    ])
    .areas(area);
    render_layout_header(app_state, header_area, buf);
    let visible = app_state.visible_children();
    let selected = app_state
        .layouts_table_state
        .selected()
        .and_then(|index| visible.get(index.min(visible.len().saturating_sub(1))));
    let segments = match selected {
        _ if app_state.array_state.view == ArrayView::Values => {
            &app_state.cursor.summary().segments
        }
        Some(&index) => app_state.cursor.children()[index].segments.as_slice(),
        None if app_state.cursor.children().is_empty() => &app_state.cursor.summary().segments,
        None => &[],
    };
    if map_height > 0 {
        render_file_map(app_state, segments, map_area, buf);
    }

    // Render the list view if the layout has children
    if app_state.cursor.layout().is::<Flat>() {
        render_array(app_state, detail_area, buf);
    } else if app_state.array_state.view == ArrayView::Values {
        render_values(app_state, detail_area, buf);
    } else {
        render_children_list(app_state, detail_area, buf);
    }
}

fn render_layout_header(app: &AppState, area: Rect, buf: &mut Buffer) {
    let cursor = &app.cursor;
    // The ID the file stores for the layout, which is not always its in-memory ID.
    let layout_id = app
        .session
        .layout_serialize(cursor.layout().as_ref())
        .map_or_else(|_| cursor.layout().encoding_id(), |s| s.serialized_id);
    let size_formatter = make_format(DECIMAL);
    let mut summary = format!(
        "{}  ·  {} rows  ·  {} segments  ·  {} data",
        layout_id,
        cursor.layout().row_count(),
        cursor.summary().segments.len(),
        size_formatter(cursor.total_size()),
    );
    if let Some(size) = app.cached_flatbuffer_size {
        summary.push_str(&format!("  ·  {} array metadata", size_formatter(size)));
    }
    let mut lines = vec![
        Line::from(summary),
        Line::from(format!("Type  {}", dtype_summary(cursor.dtype())))
            .style(dtype_color(cursor.dtype())),
    ];
    let aggregates = cursor
        .layout()
        .as_opt::<Zoned>()
        .map(|layout| layout.present_aggregates())
        .or_else(|| {
            cursor
                .layout()
                .as_opt::<LegacyStats>()
                .map(|layout| layout.present_aggregates())
        });
    if let Some(aggregates) = aggregates {
        lines.push(Line::from(format!(
            "Aggregates: {}",
            aggregates
                .as_ref()
                .iter()
                .map(|aggregate| aggregate.as_str())
                .collect::<Vec<_>>()
                .join(", ")
        )));
    } else if cursor.layout().is::<Flat>() {
        lines.push(Line::from(cursor.flat_layout_metadata_info()).dark_gray());
    }
    let container = Block::new()
        .title(Line::from(vec![
            Span::raw(" "),
            Span::styled(cursor.breadcrumb(), Style::new().bold().fg(Color::Cyan)),
            Span::raw(" "),
        ]))
        .borders(Borders::ALL)
        .border_type(BorderType::Rounded)
        .border_style(Color::DarkGray);
    Paragraph::new(lines).block(container).render(area, buf);
}
