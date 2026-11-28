// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

use super::*;

pub(super) fn render_map(state: &mut SegmentState, area: Rect, buf: &mut Buffer) {
    let mut block = container(" Segment map · columns × chunks ");
    let inner = block.inner(area);
    let columns = usize::from((inner.width / 26).max(1)).min(state.groups.len());
    let rows = usize::from(inner.height.saturating_sub(2) / 5).max(1);
    state.visible_rows = rows;
    if let Some((column, row)) = state.map_position() {
        state.column_offset = state
            .column_offset
            .min(column)
            .max((column + 1).saturating_sub(columns));
        state.row_offset = state
            .row_offset
            .min(row)
            .max((row + 1).saturating_sub(rows));
        block = block.title_bottom(format!(
            " Column {}/{} · segment {}/{} · m table ",
            column + 1,
            state.groups.len(),
            row + 1,
            state.groups[column].entries.len(),
        ));
    }
    state.column_offset = state
        .column_offset
        .min(state.groups.len().saturating_sub(columns));
    block.render(area, buf);
    if columns == 0 {
        Paragraph::new(if state.scope.is_some() {
            "This layout has no data segments."
        } else {
            "This file has no data segments."
        })
        .render(inner, buf);
        return;
    }
    let areas = Layout::horizontal(vec![
        Constraint::Ratio(
            1,
            u32::try_from(columns).unwrap_or(1)
        );
        columns
    ])
    .split(inner);
    let entries = state.entries.as_deref().unwrap_or_default();
    for (group, &column_area) in state
        .groups
        .iter()
        .skip(state.column_offset)
        .zip(areas.iter())
    {
        let [heading, _, tiles] = Layout::vertical([
            Constraint::Length(1),
            Constraint::Length(1),
            Constraint::Min(0),
        ])
        .areas(column_area);
        Line::from(group.name.clone())
            .bold()
            .cyan()
            .render(heading, buf);
        for (slot, &index) in group
            .entries
            .iter()
            .skip(state.row_offset)
            .take(rows)
            .enumerate()
        {
            let entry = &entries[index];
            let selected = state.table_state.selected() == Some(index);
            let tile = Rect::new(
                tiles.x,
                tiles
                    .y
                    .saturating_add(u16::try_from(slot * 5).unwrap_or(u16::MAX)),
                tiles.width.saturating_sub(1),
                5,
            )
            .intersection(tiles);
            let owner = entry.owners.first();
            let color = owner
                .map(|owner| dtype_color(&owner.dtype))
                .unwrap_or(Color::Gray);
            let mut block = container(format!(
                " {}#{} · {} ",
                if selected { "› " } else { "" },
                *entry.id,
                format_size(entry.spec.length, DECIMAL)
            ))
            .border_style(if selected {
                Color::Cyan
            } else {
                Color::DarkGray
            });
            if selected {
                block = block.style(selection_style());
            }
            let name = owner
                .and_then(|owner| owner.name.rsplit(" / ").next())
                .unwrap_or("Unreferenced");
            let name = if entry.owners.len() > 1 {
                format!("{name} (+{} references)", entry.owners.len() - 1)
            } else {
                name.to_string()
            };
            let mut lines = vec![Line::from(name).fg(color)];
            if let Some(owner) = owner {
                lines.push(Line::from(format!(
                    "rows {}..{}",
                    owner.row_offset,
                    owner.row_offset.saturating_add(owner.row_count)
                )));
                lines.push(
                    Line::from(dtype_label(
                        &owner.dtype,
                        usize::from(tile.width.saturating_sub(2)),
                    ))
                    .fg(color),
                );
            }
            Paragraph::new(lines).block(block).render(tile, buf);
            if selected {
                buf.set_style(tile, selection_style());
            }
        }
    }
}
