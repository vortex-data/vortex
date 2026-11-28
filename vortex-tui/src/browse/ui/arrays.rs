// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

use std::fmt;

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
use vortex::array::ArrayRef;

use super::dtype::dtype_color;
use super::dtype::dtype_label;
use super::dtype::dtype_summary;
use super::format::row_count_label;
use crate::browse::app::AppState;
use crate::browse::arrays::ArrayView;
use crate::browse::ui::theme::selection_style;

pub(super) fn container(title: impl Into<Line<'static>>) -> Block<'static> {
    Block::new()
        .title(title)
        .borders(Borders::ALL)
        .border_type(BorderType::Rounded)
        .border_style(Color::DarkGray)
}

pub(super) fn render_array(app: &mut AppState, area: Rect, buf: &mut Buffer) {
    app.prepare_array_view();
    if app.array_state.nodes.is_empty() {
        match &app.flat_error {
            Some(error) => Paragraph::new(format!("Unable to read array: {error}"))
                .red()
                .wrap(Wrap { trim: false }),
            None => Paragraph::new("Loading array data…").dark_gray(),
        }
        .render(area, buf);
        return;
    }
    let [switcher, _, content] = Layout::vertical([
        Constraint::Length(1),
        Constraint::Length(1),
        Constraint::Min(0),
    ])
    .areas(area);
    let view = app.array_state.view;
    let tabs = [
        (ArrayView::Tree, " [t] Encoding tree "),
        (ArrayView::Values, " [v] Values "),
        (ArrayView::Buffers, " [b] Buffers "),
    ];
    Line::from(
        tabs.into_iter()
            .map(|(tab, label)| {
                Span::styled(
                    label,
                    if tab == view {
                        selection_style()
                    } else {
                        Style::new().dark_gray()
                    },
                )
            })
            .collect::<Vec<_>>(),
    )
    .render(switcher, buf);
    match view {
        ArrayView::Tree => render_tree(app, content, buf),
        ArrayView::Values => render_values(app, content, buf),
        ArrayView::Buffers => super::buffers::render_buffers(&mut app.array_state, content, buf),
    }
}

fn render_tree(app: &mut AppState, area: Rect, buf: &mut Buffer) {
    let (tree, details) = if area.width >= 115 {
        let [tree, details] =
            Layout::horizontal([Constraint::Min(0), Constraint::Length(36)]).areas(area);
        (tree, details)
    } else {
        let [tree, details] = Layout::vertical([
            Constraint::Min(0),
            Constraint::Length(if area.height >= 18 {
                7
            } else if area.height >= 14 {
                5
            } else {
                0
            }),
        ])
        .areas(area);
        (tree, details)
    };
    let state = &mut app.array_state;
    let block =
        container(" Encoding tree ").title_bottom(" Enter/v to inspect selected array values ");
    let inner = block.inner(tree);
    block.render(tree, buf);
    state.viewport_rows = usize::from(inner.height.saturating_sub(2));
    let wide = inner.width >= 65;
    let mut headings = vec!["Array", "Encoding", "Type"];
    let mut widths = vec![
        Constraint::Min(12),
        Constraint::Length(if wide { 17 } else { 12 }),
        Constraint::Length(12),
    ];
    if wide {
        headings.extend(["Rows", "Bytes"]);
        widths.extend([Constraint::Length(7), Constraint::Length(9)]);
    }
    let rows = state
        .nodes
        .iter()
        .map(|node| {
            let color = dtype_color(node.array.dtype());
            let encoding = node.array.encoding_id();
            let encoding = encoding.as_ref();
            let mut cells = vec![
                Cell::from(Line::from(vec![
                    Span::styled(node.prefix.clone(), Color::DarkGray),
                    Span::styled(node.name.clone(), Style::new().fg(color).bold()),
                ])),
                Cell::from(
                    encoding
                        .strip_prefix("vortex.")
                        .unwrap_or(encoding)
                        .to_string(),
                ),
                Cell::from(dtype_label(node.array.dtype(), 12)).style(color),
            ];
            if wide {
                cells.push(Cell::from(row_count_label(node.array.len() as u64)));
                cells.push(Cell::from(format_size(node.nbytes, DECIMAL)));
            }
            Row::new(cells)
        })
        .collect::<Vec<_>>();
    StatefulWidget::render(
        Table::new(rows, widths)
            .header(Row::new(headings).bold().bottom_margin(1))
            .row_highlight_style(selection_style())
            .highlight_symbol("› "),
        inner,
        buf,
        &mut state.tree_state,
    );
    if let Some(node) = state.selected().filter(|_| !details.is_empty()) {
        struct Metadata<'a>(&'a ArrayRef);
        impl fmt::Display for Metadata<'_> {
            fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
                self.0.metadata_fmt(f)
            }
        }
        let mut lines = vec![
            Line::from(node.path.clone()).cyan().bold(),
            Line::from(format!(
                "{} · {} rows · {}",
                dtype_summary(node.array.dtype()),
                node.array.len(),
                format_size(node.nbytes, DECIMAL)
            ))
            .fg(dtype_color(node.array.dtype())),
            Line::from(format!("Metadata  {}", Metadata(&node.array))).dark_gray(),
        ];
        for (name, buffer) in node.array.named_buffers() {
            let alignment = if buffer.is_on_host() {
                format!(" · align {}", buffer.as_host().alignment())
            } else {
                String::new()
            };
            lines.push(
                Line::from(format!(
                    "Buffer {name}  {}{alignment}",
                    format_size(buffer.len(), DECIMAL)
                ))
                .dark_gray(),
            );
        }
        let stats = node.array.statistics().with_iter(|iter| {
            iter.filter_map(|(stat, value)| {
                let dtype = stat.dtype(node.array.dtype())?;
                Some(Line::from(format!(
                    "{stat}  {}",
                    value.clone().into_scalar(dtype)
                )))
            })
            .collect::<Vec<_>>()
        });
        if !stats.is_empty() {
            lines.push(Line::default());
            lines.extend(stats);
        }
        Paragraph::new(lines)
            .block(container(" Selected array "))
            .wrap(Wrap { trim: false })
            .render(details, buf);
    }
}

pub(super) fn render_values(app: &mut AppState, area: Rect, buf: &mut Buffer) {
    app.array_state.load_page(&app.session);
    let state = &mut app.array_state;
    let (length, path) = state.selected().map_or_else(
        || (app.cursor.layout().row_count(), app.cursor.breadcrumb()),
        |node| (node.array.len() as u64, node.path.as_str()),
    );
    let is_stats = app.cursor.is_stats_table() && (state.nodes.is_empty() || path == "root");
    let index_heading = if is_stats { "chunk" } else { "row" };
    let show_preview = area.height >= 12;
    let [table_area, _, preview_area] = Layout::vertical([
        Constraint::Min(0),
        Constraint::Length(u16::from(show_preview)),
        Constraint::Length(if show_preview { 4 } else { 0 }),
    ])
    .areas(area);
    let block = container(format!(" Values · {path} ")).title_bottom(if length == 0 {
        " 0 rows ".to_string()
    } else {
        format!(
            " Row {}/{} · [ ] select column · t tree ",
            state.value_row + 1,
            length
        )
    });
    let inner = block.inner(table_area);
    block.render(table_area, buf);
    state.viewport_rows = usize::from(inner.height.saturating_sub(3));
    let Some(page) = state.page() else {
        Paragraph::new("Loading rows…")
            .dark_gray()
            .render(inner, buf);
        return;
    };
    let page = match page {
        Ok(page) => page,
        Err(error) => {
            Paragraph::new(format!("Unable to display values: {error}"))
                .red()
                .wrap(Wrap { trim: false })
                .render(inner, buf);
            return;
        }
    };
    if page.rows.is_empty() {
        Paragraph::new("This array is empty.")
            .dark_gray()
            .render(inner, buf);
        return;
    }
    let index_width =
        u16::try_from(length.to_string().len().max(index_heading.len())).unwrap_or(20);
    // Reserve the selection marker, index gutter and gaps before deciding how many columns fit.
    let spacing = 2_u16;
    let available = inner.width.saturating_sub(2 + index_width + spacing);
    let count =
        usize::from(((available + spacing) / (20 + spacing)).max(1)).min(page.columns.len());
    let count_u16 = u16::try_from(count).unwrap_or(1);
    let column_space = available.saturating_sub(spacing * count_u16.saturating_sub(1));
    let column_width = column_space / count_u16;
    let column_start = state
        .value_column
        .min(page.columns.len().saturating_sub(count));
    let columns = page
        .columns
        .iter()
        .skip(column_start)
        .take(count)
        .collect::<Vec<_>>();
    let mut header = vec![Cell::from(index_heading)];
    header.extend(columns.iter().enumerate().map(|(index, (name, dtype))| {
        let heading = if is_stats {
            name.strip_prefix("vortex.")
                .and_then(|name| name.strip_suffix("()"))
                .unwrap_or(name)
        } else {
            name
        };
        Cell::from(Text::from(vec![
            Line::from(heading.to_string()).bold(),
            Line::from(dtype_label(dtype, usize::from(column_width))).fg(dtype_color(dtype)),
        ]))
        .style(if column_start + index == state.value_column {
            Style::new().underlined()
        } else {
            Style::new()
        })
    }));
    let rows = page
        .rows
        .iter()
        .enumerate()
        .map(|(index, row)| {
            let mut cells = vec![Cell::from((page.start + index as u64).to_string()).dark_gray()];
            cells.extend(row.iter().skip(column_start).take(count).map(|value| {
                Cell::from(value.clone()).style(if value == "null" {
                    Style::new().dark_gray().italic()
                } else {
                    Style::new()
                })
            }));
            Row::new(cells)
        })
        .collect::<Vec<_>>();
    let selected = usize::try_from(state.value_row.saturating_sub(page.start)).unwrap_or_default();
    let preview = page
        .rows
        .get(selected)
        .and_then(|row| row.get(state.value_column))
        .cloned()
        .unwrap_or_default();
    let name = page
        .columns
        .get(state.value_column)
        .map(|(name, _)| name.clone())
        .unwrap_or_default();
    let mut widths = vec![Constraint::Length(index_width)];
    widths.extend((0..count_u16).map(|index| {
        Constraint::Length(column_width + u16::from(index < column_space % count_u16))
    }));
    state.values_state.select(Some(selected));
    StatefulWidget::render(
        Table::new(rows, widths)
            .column_spacing(spacing)
            .header(Row::new(header).height(2).bottom_margin(1))
            .row_highlight_style(selection_style())
            .highlight_symbol("› "),
        inner,
        buf,
        &mut state.values_state,
    );
    if !preview_area.is_empty() {
        Paragraph::new(preview)
            .block(container(format!(" Row {} · {name} ", state.value_row)))
            .wrap(Wrap { trim: false })
            .render(preview_area, buf);
    }
}
