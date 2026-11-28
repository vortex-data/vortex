// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

use itertools::Itertools;
use ratatui::prelude::*;
use ratatui::widgets::Paragraph;

use super::arrays::container;
use crate::browse::arrays::ArrayState;

pub(super) fn render_buffers(state: &mut ArrayState, area: Rect, buf: &mut Buffer) {
    let buffers = &mut state.buffers;
    let Some(handle) = buffers.handles.get(buffers.index) else {
        Paragraph::new("This array has no buffers.")
            .block(container(" Buffers "))
            .render(area, buf);
        return;
    };
    let name = if buffers.names.len() == buffers.handles.len() {
        &buffers.names[buffers.index]
    } else {
        "buffer"
    };
    let block = container(format!(
        " Buffer {}/{} · {name} · {} bytes ",
        buffers.index + 1,
        buffers.handles.len(),
        handle.len()
    ))
    .title_bottom(" [ ] buffer · ↑↓ scroll · Home/End ");
    let inner = block.inner(area);
    block.render(area, buf);
    if !handle.is_on_host() {
        Paragraph::new("This buffer resides on the device.").render(inner, buf);
        return;
    }
    let data = handle.as_host().as_slice();
    if data.is_empty() {
        Paragraph::new("This buffer is empty.").render(inner, buf);
        return;
    }
    // An offset, two spaces, then three hex cells and one text cell per byte.
    let width = usize::from((inner.width.saturating_sub(12) / 4).clamp(1, 16));
    buffers.bytes_per_row = width;
    state.viewport_rows = usize::from(inner.height);
    let start = (buffers.offset / width).min(
        data.len()
            .div_ceil(width)
            .saturating_sub(state.viewport_rows),
    ) * width;
    buffers.offset = start;
    let lines = data[start..]
        .chunks(width)
        .take(state.viewport_rows)
        .enumerate()
        .map(|(row, bytes)| {
            let hex = bytes
                .iter()
                .format_with(" ", |byte, f| f(&format_args!("{byte:02x}")))
                .to_string();
            let mut ascii = String::with_capacity(bytes.len());
            for &byte in bytes {
                ascii.push(if (0x20..=0x7e).contains(&byte) {
                    char::from(byte)
                } else {
                    '.'
                });
            }
            Line::from(vec![
                Span::styled(format!("{:08x}  ", start + row * width), Color::Cyan),
                Span::raw(format!("{hex:<pad$}  ", pad = width * 3)),
                Span::styled(ascii, Color::Yellow),
            ])
        })
        .collect::<Vec<_>>();
    Paragraph::new(lines).render(inner, buf);
}
