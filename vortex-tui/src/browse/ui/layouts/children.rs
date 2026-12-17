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
use vortex::layout::LayoutId;

use super::treemap;
use crate::browse::app::AppState;
use crate::browse::app::LayoutSummary;
use crate::browse::app::LayoutView;
use crate::browse::ui::dtype::dtype_color;
use crate::browse::ui::dtype::dtype_details;
use crate::browse::ui::dtype::dtype_label;
use crate::browse::ui::dtype::dtype_summary;
use crate::browse::ui::file_map::cell_range;
use crate::browse::ui::file_map::data_extent;
use crate::browse::ui::format::row_count_label;
use crate::browse::ui::theme::selection_style;

fn container(title: impl Into<Line<'static>>) -> Block<'static> {
    Block::new()
        .title(title)
        .borders(Borders::ALL)
        .border_type(BorderType::Rounded)
        .border_style(Color::DarkGray)
}

fn fraction(size: usize, total: usize) -> f64 {
    if total == 0 {
        0.0
    } else {
        size as f64 / total as f64
    }
}

fn size_bar(size: usize, total: usize) -> String {
    const WIDTH: usize = 8;
    const PARTIAL: [&str; 8] = ["", "▏", "▎", "▍", "▌", "▋", "▊", "▉"];
    let units = if total == 0 {
        0
    } else {
        usize::try_from(
            (size as u128 * (WIDTH * 8) as u128)
                .div_ceil(total as u128)
                .min((WIDTH * 8) as u128),
        )
        .unwrap_or(WIDTH * 8)
    };
    let full = units / 8;
    let remainder = units % 8;
    format!(
        "{}{}{}",
        "█".repeat(full),
        PARTIAL[remainder],
        "░".repeat(WIDTH - full - usize::from(remainder > 0))
    )
}

pub(super) fn render_children_list(
    app: &mut AppState,
    visible: &[usize],
    area: Rect,
    buf: &mut Buffer,
) {
    let count = visible.len();
    let selected = app.layouts_table_state.selected();

    let (list_area, detail_area) = if area.width >= 110 {
        let [list, detail] =
            Layout::horizontal([Constraint::Min(0), Constraint::Length(34)]).areas(area);
        (list, Some(detail))
    } else {
        (area, None)
    };
    if let Some(index) = selected {
        let child = &app.cursor.children()[visible[index]];
        let total = app.cursor.total_size();
        if let Some(detail) = detail_area {
            render_selection(child, child.serialized_id(&app.session), total, detail, buf);
        }
        match app.layout_view {
            LayoutView::Table => {}
            LayoutView::ByteLanes => return render_lanes(app, visible, list_area, buf),
            LayoutView::Treemap => {
                let block = container(" Treemap · data bytes ").title_bottom(format!(
                    " {}/{} · {} · {} · {:.1}% of parent ",
                    index + 1,
                    count,
                    child.name,
                    format_size(child.total_size, DECIMAL),
                    fraction(child.total_size, total) * 100.0,
                ));
                let inner = block.inner(list_area);
                block.render(list_area, buf);
                treemap::render(app.cursor.children(), visible, index, inner, buf);
                return;
            }
        }
    }
    let mut block = container(format!(
        " Child layouts · {count}/{} ",
        app.cursor.children().len()
    ));
    if let Some(selected) = selected {
        block = block.title_bottom(format!(
            " {}/{} · {} · {} ",
            selected + 1,
            count,
            app.cursor.children()[visible[selected]].name,
            dtype_summary(app.cursor.children()[visible[selected]].layout.dtype())
        ));
    }
    let inner = block.inner(list_area);
    block.render(list_area, buf);
    if count == 0 {
        let message = if app.search_filter.is_empty() {
            "This layout has no children."
        } else {
            "No matching layouts. Esc clears the search."
        };
        Paragraph::new(message)
            .wrap(Wrap { trim: false })
            .render(inner, buf);
        return;
    }

    let wide = inner.width >= 70;
    let medium = inner.width >= 50;
    let type_width = if inner.width >= 80 { 12 } else { 10 };
    let mut headings = vec!["Name"];
    let mut widths = vec![Constraint::Min(8)];
    if wide {
        headings.push("Encoding");
        widths.push(Constraint::Length(8));
    }
    if medium {
        headings.extend(["Type", "Rows"]);
        widths.extend([Constraint::Length(type_width), Constraint::Length(7)]);
    }
    headings.extend(["Data bytes", "% parent"]);
    widths.extend([Constraint::Length(10), Constraint::Length(8)]);
    if wide {
        headings.push("Size");
        widths.push(Constraint::Length(8));
    }

    let total = app.cursor.total_size();
    let rows = visible
        .iter()
        .map(|&index| {
            let child = &app.cursor.children()[index];
            let color = dtype_color(child.layout.dtype());
            let mut cells =
                vec![Cell::from(child.name.clone()).style(Style::new().fg(color).bold())];
            if wide {
                cells.push(Cell::from(
                    child
                        .serialized_id(&app.session)
                        .as_ref()
                        .trim_start_matches("vortex.")
                        .to_string(),
                ));
            }
            if medium {
                cells.push(
                    Cell::from(dtype_label(child.layout.dtype(), usize::from(type_width)))
                        .style(color),
                );
                cells.push(Cell::from(row_count_label(child.layout.row_count())));
            }
            cells.push(Cell::from(format_size(child.total_size, DECIMAL)));
            cells.push(Cell::from(format!(
                "{:>6.1}%",
                fraction(child.total_size, total) * 100.0
            )));
            if wide {
                cells.push(Cell::from(size_bar(child.total_size, total)).style(color));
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
        &mut app.layouts_table_state,
    );
}

fn render_lanes(app: &mut AppState, visible: &[usize], area: Rect, buf: &mut Buffer) {
    let segments = app.vxf.footer().segment_map();
    let extent = data_extent(segments);
    let block = container(" Layout byte ranges ")
        .title_bottom(format!(" 0 .. {} bytes · m table ", extent));
    let inner = block.inner(area);
    block.render(area, buf);
    if inner.is_empty() {
        return;
    }

    let height = usize::from(inner.height);
    let selected = app.layouts_table_state.selected().unwrap_or_default();
    let offset = app.layouts_table_state.offset_mut();
    *offset = (*offset)
        .min(selected)
        .max((selected + 1).saturating_sub(height))
        .min(visible.len().saturating_sub(height));
    let [labels, bars] = Layout::horizontal([
        Constraint::Length((inner.width / 3).min(30)),
        Constraint::Fill(1),
    ])
    .areas(inner);

    for (line, &index) in visible.iter().skip(*offset).take(height).enumerate() {
        let child = &app.cursor.children()[index];
        let row = inner.y + u16::try_from(line).unwrap_or_default();
        let selected = *offset + line == selected;
        let label = Rect::new(labels.x, row, labels.width, 1);
        let style = if selected {
            selection_style()
        } else {
            Style::new().fg(dtype_color(child.layout.dtype()))
        };
        Line::from(format!(
            "{} {}",
            if selected { "›" } else { " " },
            child.name
        ))
        .style(style)
        .render(label, buf);

        let mut cells = vec!['·'; usize::from(bars.width)];
        for id in &child.segments {
            cells[cell_range(&segments[**id as usize], extent, bars.width)].fill('━');
        }
        Line::from(cells.into_iter().collect::<String>())
            .style(style)
            .render(Rect::new(bars.x, row, bars.width, 1), buf);
    }
}

fn render_selection(
    child: &LayoutSummary,
    encoding: LayoutId,
    parent_size: usize,
    area: Rect,
    buf: &mut Buffer,
) {
    let density = if child.layout.row_count() == 0 {
        "—".to_string()
    } else {
        format!(
            "{:.2} B/row",
            child.total_size as f64 / child.layout.row_count() as f64
        )
    };
    let mut lines = vec![
        Line::from(child.name.clone())
            .style(Style::new().fg(dtype_color(child.layout.dtype())).bold()),
        Line::from(encoding.to_string()).dark_gray(),
        Line::default(),
        Line::from(format!("Rows          {}", child.layout.row_count())),
        Line::from(format!("Segments      {}", child.segments.len())),
        Line::from(format!(
            "Data bytes    {}",
            format_size(child.total_size, DECIMAL)
        )),
        Line::from(format!(
            "Of parent     {:.1}%",
            fraction(child.total_size, parent_size) * 100.0
        )),
        Line::from(format!("Density       {density}")),
    ];
    lines.extend(dtype_details(child.layout.dtype()));
    Paragraph::new(lines)
        .block(container(" Selection ").title_bottom(" Enter / → to explore "))
        .wrap(Wrap { trim: false })
        .render(area, buf);
}
