// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

use humansize::DECIMAL;
use humansize::make_format;
use itertools::Itertools;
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

use super::arrays::render_array;
use super::arrays::render_values;
use super::file_map::render_file_map;
use crate::browse::app::AppState;
use crate::browse::arrays::ArrayView;

mod children;
mod treemap;
use children::render_children_list;

use super::dtype::dtype_color;
use super::dtype::dtype_summary;

/// Render the Layouts tab.
pub fn render_layouts(app_state: &mut AppState, area: Rect, buf: &mut Buffer) {
    let flat = app_state.cursor.layout().is::<Flat>();
    let has_metadata = flat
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
    let values = app_state.array_state.view == ArrayView::Values;
    let visible = if flat || values {
        Vec::new()
    } else {
        let visible = app_state.visible_children();
        let selection = app_state.layouts_table_state.selected().unwrap_or_default();
        app_state
            .layouts_table_state
            .select(visible.len().checked_sub(1).map(|last| selection.min(last)));
        visible
    };
    let selected = app_state
        .layouts_table_state
        .selected()
        .and_then(|index| visible.get(index))
        .copied();
    render_layout_header(app_state, selected, header_area, buf);
    if map_height > 0 {
        let segments = match selected {
            Some(index) => app_state.cursor.children()[index].segments.as_slice(),
            None if app_state.search_filter.is_empty() => &app_state.cursor.summary().segments,
            None => &[],
        };
        render_file_map(app_state, segments, map_area, buf);
    }

    if flat {
        render_array(app_state, detail_area, buf);
    } else if values {
        render_values(app_state, detail_area, buf);
    } else {
        render_children_list(app_state, &visible, detail_area, buf);
    }
}

fn render_layout_header(app: &AppState, selected: Option<usize>, area: Rect, buf: &mut Buffer) {
    let cursor = &app.cursor;
    let size_formatter = make_format(DECIMAL);
    let mut summary = format!(
        "{}  ·  {} rows  ·  {} segments  ·  {} data",
        cursor.summary().serialized_id(&app.session),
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
    if let Some(layout) = cursor.layout().as_opt::<Zoned>() {
        let maps = layout.zone_maps();
        let selected_map = selected
            .and_then(|index| index.checked_sub(1))
            .and_then(|index| maps.get(index));
        if let Some(map) = selected_map {
            lines.push(Line::from(format!(
                "{} rows/zone  ·  {}",
                map.zone_len(),
                map.aggregate_fns().iter().join(", ")
            )));
        } else {
            lines.push(Line::from(format!(
                "{} zone map{}  ·  {}",
                maps.len(),
                if maps.len() == 1 { "" } else { "s" },
                layout.present_aggregates().iter().unique().join(", ")
            )));
        }
    } else if let Some(layout) = cursor.layout().as_opt::<LegacyStats>() {
        lines.push(Line::from(format!(
            "Aggregates  {}",
            layout.present_aggregates().join(", ")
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
