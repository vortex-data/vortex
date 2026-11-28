// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

use std::ops::Range;

use humansize::DECIMAL;
use humansize::format_size;
use ratatui::prelude::*;
use ratatui::widgets::Block;
use ratatui::widgets::BorderType;
use ratatui::widgets::Borders;
use vortex::file::SegmentSpec;
use vortex::layout::segments::SegmentId;

use crate::browse::app::AppState;

// Integer scaling preserves byte boundaries even for file offsets above 2^53.
pub(super) fn cell_range(segment: &SegmentSpec, extent: u64, width: u16) -> Range<usize> {
    if extent == 0 || segment.length == 0 {
        return 0..0;
    }
    let start = u128::from(segment.offset) * u128::from(width) / u128::from(extent);
    let end = (u128::from(segment.offset.saturating_add(u64::from(segment.length)))
        * u128::from(width))
    .div_ceil(u128::from(extent));
    usize::try_from(start.min(u128::from(width))).unwrap_or_default()
        ..usize::try_from(end.min(u128::from(width))).unwrap_or_default()
}

pub(super) fn data_extent(segments: &[SegmentSpec]) -> u64 {
    segments
        .iter()
        .map(|segment| segment.offset.saturating_add(u64::from(segment.length)))
        .max()
        .unwrap_or_default()
}

pub(super) fn render_file_map(
    app: &AppState,
    selected: &[SegmentId],
    area: Rect,
    buf: &mut Buffer,
) {
    let segments = app.vxf.footer().segment_map();
    let extent = data_extent(segments);
    let block = Block::new()
        .title(" Segment byte map ")
        .title_bottom(Line::from(vec![
            Span::raw(format!(" 0 .. {}  ", format_size(extent, DECIMAL))),
            Span::styled("━ selected  ", Color::Cyan),
            Span::styled("━ other segments ", Color::DarkGray),
        ]))
        .borders(Borders::ALL)
        .border_type(BorderType::Rounded)
        .border_style(Color::DarkGray);
    let inner = block.inner(area);
    block.render(area, buf);
    if inner.is_empty() {
        return;
    }

    let mut cells = vec![0; usize::from(inner.width)];
    for segment in segments.iter() {
        cells[cell_range(segment, extent, inner.width)].fill(1);
    }
    // Paint selection last so even sub-cell segments remain visible.
    for id in selected {
        cells[cell_range(&segments[**id as usize], extent, inner.width)].fill(2);
    }
    let line = Line::from(
        cells
            .into_iter()
            .map(|cell| match cell {
                2 => Span::styled("━", Color::Cyan),
                1 => Span::styled("━", Color::DarkGray),
                _ => Span::styled("·", Color::DarkGray),
            })
            .collect::<Vec<_>>(),
    );
    line.render(inner, buf);
}

#[cfg(test)]
mod tests {
    use vortex::buffer::Alignment;

    use super::*;

    #[test]
    fn map_preserves_gaps_and_tiny_segments() {
        let segment = SegmentSpec {
            offset: 20,
            length: 1,
            alignment: Alignment::none(),
        };
        assert_eq!(cell_range(&segment, 100, 10), 2..3);
        assert_eq!(cell_range(&segment, 0, 10), 0..0);
        assert_eq!(cell_range(&segment, 100, 0), 0..0);
        assert_eq!(
            cell_range(
                &SegmentSpec {
                    length: 0,
                    ..segment
                },
                100,
                10
            ),
            0..0
        );
        let large = SegmentSpec {
            offset: (1_u64 << 54) - 1,
            ..segment
        };
        assert_eq!(cell_range(&large, 1_u64 << 54, 10), 9..10);
    }
}
