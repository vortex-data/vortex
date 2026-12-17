// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! Treemap of the current layout's children, in the same order as keyboard navigation.

use humansize::DECIMAL;
use humansize::format_size;
use ratatui::prelude::*;
use ratatui::widgets::Block;
use ratatui::widgets::BorderType;

use crate::browse::app::LayoutSummary;
use crate::browse::ui::dtype::dtype_color;
use crate::browse::ui::theme::selection_style;

pub(super) fn render(
    children: &[LayoutSummary],
    visible: &[usize],
    selected: usize,
    area: Rect,
    buf: &mut Buffer,
) {
    if area.is_empty() || visible.is_empty() {
        return;
    }
    // Prefix sums allow each split to find the closest half by weight. Give empty
    // layouts a nominal byte so even an entirely empty file can be explored.
    let mut offsets = Vec::with_capacity(visible.len() + 1);
    offsets.push(0);
    let mut end = 0_u128;
    for &index in visible {
        end += children[index].total_size.max(1) as u128;
        offsets.push(end);
    }

    let mut pending = vec![(0..visible.len(), area)];
    while let Some((range, rect)) = pending.pop() {
        if range.len() == 1 || rect.area() == 1 {
            // Several tiny children can occupy the same cell. Always show the selected one.
            let active = range.contains(&selected);
            let index = if active { selected } else { range.start };
            draw_tile(&children[visible[index]], active, rect, buf);
            continue;
        }

        let start = offsets[range.start];
        let total = offsets[range.end] - start;
        let middle = start + total / 2;
        let cut = range.start + offsets[range.clone()].partition_point(|&v| v < middle);
        let cut = if cut == range.end
            || (cut > range.start + 1
                && offsets[cut - 1].abs_diff(middle) <= offsets[cut].abs_diff(middle))
        {
            cut - 1
        } else {
            cut
        };
        // Terminal cells are roughly twice as tall as they are wide.
        let horizontal = rect.height == 1 || rect.width >= rect.height.saturating_mul(2);
        let length = if horizontal { rect.width } else { rect.height };
        let scaled = (offsets[cut] - start) * u128::from(length);
        let split = u16::try_from((scaled + total / 2) / total)
            .unwrap_or(length)
            .clamp(1, length - 1);
        let (mut first, mut second) = (rect, rect);
        if horizontal {
            first.width = split;
            second.x += split;
            second.width -= split;
        } else {
            first.height = split;
            second.y += split;
            second.height -= split;
        }
        pending.push((cut..range.end, second));
        pending.push((range.start..cut, first));
    }
}

fn draw_tile(child: &LayoutSummary, active: bool, rect: Rect, buf: &mut Buffer) {
    let color = dtype_color(child.layout.dtype());
    let style = if active {
        selection_style()
    } else {
        Style::new().fg(Color::Black).bg(color)
    };
    buf.set_style(rect, style);
    let inner = if rect.width >= 5 && rect.height >= 3 {
        let border = if active {
            BorderType::Thick
        } else {
            BorderType::Rounded
        };
        let block = Block::bordered().border_type(border).style(style);
        let inner = block.inner(rect);
        block.render(rect, buf);
        inner
    } else {
        rect
    };
    let mut line = Rect::new(inner.x, inner.y + (inner.height - 1) / 2, inner.width, 1);
    let label = if active {
        format!("› {}", child.name)
    } else {
        child.name.clone()
    };
    Line::from(label)
        .centered()
        .style(style.bold())
        .render(line, buf);
    if inner.height >= 2 {
        let bytes = Line::from(format_size(child.total_size, DECIMAL));
        if bytes.width() <= usize::from(inner.width) {
            line.y += 1;
            bytes.centered().style(style).render(line, buf);
        }
    }
}
