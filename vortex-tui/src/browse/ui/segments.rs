// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

use humansize::DECIMAL;
use humansize::format_size;
use ratatui::prelude::*;
use ratatui::widgets::Block;
use ratatui::widgets::BorderType;
use ratatui::widgets::Borders;
use ratatui::widgets::Cell;
use ratatui::widgets::Paragraph;
use ratatui::widgets::Row;
use ratatui::widgets::Table;
use ratatui::widgets::Wrap;

use super::dtype::dtype_color;
use super::dtype::dtype_details;
use super::dtype::dtype_label;
use super::dtype::dtype_summary;
use super::file_map::render_file_map;
use super::format::row_count_label;
use crate::browse::app::AppState;
use crate::browse::segments::SegmentEntry;
use crate::browse::segments::SegmentState;
use crate::browse::ui::theme::selection_style;

mod map;

fn container(title: impl Into<Line<'static>>) -> Block<'static> {
    Block::new()
        .title(title)
        .borders(Borders::ALL)
        .border_type(BorderType::Rounded)
        .border_style(Color::DarkGray)
}

pub(super) fn segments_ui(app: &mut AppState, area: Rect, buf: &mut Buffer) {
    app.segment_state.load(app.vxf.footer());
    app.segment_state.clamp_selection();
    let entries = app.segment_state.entries.as_deref().unwrap_or_default();
    let size: u64 = entries
        .iter()
        .map(|entry| u64::from(entry.spec.length))
        .sum();
    let gaps: u64 = entries.iter().map(|entry| entry.gap_before).sum();
    let map_height = if area.height >= 18 { 3 } else { 0 };
    let [summary, map, _, content] = Layout::vertical([
        Constraint::Length(1),
        Constraint::Length(map_height),
        Constraint::Length(u16::from(map_height > 0)),
        Constraint::Min(0),
    ])
    .areas(area);
    let scope = app
        .segment_state
        .scope
        .as_ref()
        .map(|(_, name)| format!(" · {name} · Esc all segments"));
    Line::from(format!(
        " {} {} · {} data{}",
        entries.len(),
        if entries.len() == 1 {
            "segment"
        } else {
            "segments"
        },
        format_size(size, DECIMAL),
        scope.unwrap_or_else(|| format!(
            " · {} between segments · m map/table",
            format_size(gaps, DECIMAL)
        ))
    ))
    .render(summary, buf);
    if map_height > 0 {
        let ids = app
            .segment_state
            .selected()
            .map(|entry| vec![entry.id])
            .unwrap_or_default();
        render_file_map(app, &ids, map, buf);
    }
    let (table, details) = if content.width >= 115 {
        let [table, details] =
            Layout::horizontal([Constraint::Min(0), Constraint::Length(34)]).areas(content);
        (table, details)
    } else {
        let details_height = if content.height >= 12 { 6 } else { 0 };
        let [table, _, details] = Layout::vertical([
            Constraint::Min(0),
            Constraint::Length(u16::from(details_height > 0)),
            Constraint::Length(details_height),
        ])
        .areas(content);
        (table, details)
    };
    if app.segment_state.map_view {
        map::render_map(&mut app.segment_state, table, buf);
    } else {
        render_table(&mut app.segment_state, table, buf);
    }
    if !details.is_empty() {
        render_details(
            app.segment_state.selected(),
            app.segment_state.owner_index(),
            details,
            buf,
        );
    }
}

fn render_table(state: &mut SegmentState, area: Rect, buf: &mut Buffer) {
    let entries = state.entries.as_deref().unwrap_or_default();
    let mut block = container(" Segments · file order ");
    if let Some(entry) = state.selected() {
        let owner = entry
            .owners
            .first()
            .map(|owner| owner.name.as_str())
            .unwrap_or("Unreferenced");
        block = block.title_bottom(format!(
            " {}/{} · {owner} ",
            state.table_state.selected().unwrap_or_default() + 1,
            entries.len()
        ));
    }
    let inner = block.inner(area);
    block.render(area, buf);
    if entries.is_empty() {
        Paragraph::new(if state.scope.is_some() {
            "This layout has no data segments."
        } else {
            "This file has no data segments."
        })
        .wrap(Wrap { trim: false })
        .render(inner, buf);
        return;
    }
    state.visible_rows = usize::from(inner.height.saturating_sub(2)).max(1);
    let medium = inner.width >= 65;
    let show_gap = inner.width >= 90;
    let max_id = entries
        .iter()
        .map(|entry| *entry.id)
        .max()
        .unwrap_or_default();
    let id_width = u16::try_from(max_id.to_string().len().max(2)).unwrap_or(10);
    let mut headings = vec!["ID", "Layout"];
    let mut widths = vec![Constraint::Length(id_width), Constraint::Min(10)];
    if medium {
        headings.extend(["Type", "Rows"]);
        widths.extend([Constraint::Length(10), Constraint::Length(7)]);
    }
    headings.extend(["Data bytes", "Offset"]);
    widths.extend([Constraint::Length(10), Constraint::Length(10)]);
    if show_gap {
        headings.push("Gap");
        widths.push(Constraint::Length(9));
    }
    let rows = entries
        .iter()
        .map(|entry| {
            let owner = entry.owners.first();
            let color = owner
                .map(|owner| dtype_color(&owner.dtype))
                .unwrap_or(Color::Gray);
            let name = owner
                .map(|owner| owner.name.strip_prefix("root / ").unwrap_or(&owner.name))
                .unwrap_or("Unreferenced");
            let name = if entry.owners.len() > 1 {
                format!("{name} (+{})", entry.owners.len() - 1)
            } else {
                name.to_string()
            };
            let mut cells = vec![
                Cell::from((*entry.id).to_string()),
                Cell::from(name).style(color),
            ];
            if medium {
                cells.push(
                    Cell::from(
                        owner
                            .map(|owner| dtype_label(&owner.dtype, 10))
                            .unwrap_or_else(|| "—".to_string()),
                    )
                    .style(color),
                );
                cells.push(Cell::from(
                    owner
                        .map(|owner| row_count_label(owner.row_count))
                        .unwrap_or_else(|| "—".to_string()),
                ));
            }
            cells.push(Cell::from(format_size(entry.spec.length, DECIMAL)));
            cells.push(Cell::from(format_size(entry.spec.offset, DECIMAL)));
            if show_gap {
                cells.push(Cell::from(format_size(entry.gap_before, DECIMAL)));
            }
            Row::new(cells)
        })
        .collect::<Vec<_>>();
    StatefulWidget::render(
        Table::new(rows, widths)
            .header(
                Row::new(headings)
                    .style(Style::new().fg(Color::Gray).bold())
                    .bottom_margin(1),
            )
            .row_highlight_style(selection_style())
            .highlight_symbol("› "),
        inner,
        buf,
        &mut state.table_state,
    );
}

fn render_details(entry: Option<&SegmentEntry>, owner_index: usize, area: Rect, buf: &mut Buffer) {
    let Some(entry) = entry else {
        return;
    };
    let owner = entry.owners.get(owner_index);
    let range = entry.spec.byte_range();
    let mut lines = if area.width >= 60 {
        vec![
            Line::from(format!(
                "#{} · {} · bytes {}..{} · align {}",
                *entry.id,
                format_size(entry.spec.length, DECIMAL),
                range.start,
                range.end,
                entry.spec.alignment
            )),
            Line::from(format!(
                "Owner  {} · {} reference(s)",
                owner
                    .map(|owner| owner.name.as_str())
                    .unwrap_or("Unreferenced"),
                entry.owners.len()
            )),
            Line::from(format!(
                "Rows   {} · gap before {}",
                owner
                    .map(|owner| format!(
                        "{}..{}",
                        owner.row_offset,
                        owner.row_offset.saturating_add(owner.row_count)
                    ))
                    .unwrap_or_else(|| "—".to_string()),
                format_size(entry.gap_before, DECIMAL)
            )),
        ]
    } else {
        vec![
            Line::from(format!("Segment #{}", *entry.id)).cyan().bold(),
            Line::from(format!(
                "Data bytes  {}",
                format_size(entry.spec.length, DECIMAL)
            )),
            Line::from(format!("Offset      {}", range.start)),
            Line::from(format!("End         {}", range.end)),
            Line::from(format!(
                "Gap before  {}",
                format_size(entry.gap_before, DECIMAL)
            )),
            Line::from(format!("Alignment   {}", entry.spec.alignment)),
            Line::from(format!(
                "Rows        {}",
                owner
                    .map(|owner| format!(
                        "{}..{}",
                        owner.row_offset,
                        owner.row_offset.saturating_add(owner.row_count)
                    ))
                    .unwrap_or_else(|| "—".to_string())
            )),
            Line::default(),
        ]
    };
    if let Some(owner) = owner {
        if area.width >= 60 {
            lines.push(
                Line::from(format!("Type   {}", dtype_summary(&owner.dtype)))
                    .fg(dtype_color(&owner.dtype)),
            );
        } else {
            lines.insert(1, Line::from(owner.name.clone()).cyan().bold());
            lines.extend(dtype_details(&owner.dtype));
            lines.push(Line::default());
            lines.push(
                Line::from(format!("{} layout reference(s)", entry.owners.len())).dark_gray(),
            );
            lines.extend(
                entry
                    .owners
                    .iter()
                    .take(3)
                    .map(|owner| Line::from(owner.name.clone())),
            );
            if entry.owners.len() > 3 {
                lines.push(
                    Line::from(format!("… {} more references", entry.owners.len() - 3)).dark_gray(),
                );
            }
        }
    }
    let mut block = container(" Selection ");
    if owner.is_some() {
        block = if entry.owners.len() > 1 {
            block.title_bottom(format!(
                " [ ] owner {}/{} · Enter open ",
                owner_index + 1,
                entry.owners.len()
            ))
        } else {
            block.title_bottom(" Enter to open layout ")
        };
    }
    Paragraph::new(lines)
        .block(block)
        .wrap(Wrap { trim: false })
        .render(area, buf);
}
