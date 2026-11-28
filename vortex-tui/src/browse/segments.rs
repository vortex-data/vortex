// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

use std::sync::Arc;

use ratatui::widgets::TableState;
use vortex::dtype::DType;
use vortex::error::VortexExpect;
use vortex::file::Footer;
use vortex::file::SegmentSpec;
use vortex::layout::LayoutChildType;
use vortex::layout::segments::SegmentId;

/// Cached segment metadata and selection state for the segment browser.
pub struct SegmentState {
    pub(crate) entries: Option<Vec<SegmentEntry>>,
    pub(crate) table_state: TableState,
    pub(crate) map_view: bool,
    pub(crate) groups: Vec<SegmentGroup>,
    pub(crate) column_offset: usize,
    pub(crate) row_offset: usize,
    pub(crate) visible_rows: usize,
    pub(super) scope: Option<(Vec<usize>, String)>,
    owner_selection: Option<(SegmentId, usize)>,
}

pub(crate) struct SegmentGroup {
    pub name: String,
    pub entries: Vec<usize>,
}

impl Default for SegmentState {
    fn default() -> Self {
        Self {
            entries: None,
            table_state: TableState::default(),
            map_view: true,
            groups: Vec::new(),
            column_offset: 0,
            row_offset: 0,
            visible_rows: 1,
            scope: None,
            owner_selection: None,
        }
    }
}

pub(crate) struct SegmentEntry {
    pub id: SegmentId,
    pub spec: SegmentSpec,
    pub owners: Vec<SegmentOwner>,
    pub gap_before: u64,
}

pub(crate) struct SegmentOwner {
    pub name: String,
    pub group: String,
    pub path: Vec<usize>,
    pub dtype: DType,
    pub row_offset: u64,
    pub row_count: u64,
}

impl SegmentState {
    pub(crate) fn load(&mut self, footer: &Footer) {
        if self.entries.is_some() {
            return;
        }
        let mut entries = footer
            .segment_map()
            .iter()
            .enumerate()
            .map(|(index, &spec)| SegmentEntry {
                id: SegmentId::try_from(index).vortex_expect("Segment ID overflow"),
                spec,
                owners: Vec::new(),
                gap_before: 0,
            })
            .collect::<Vec<_>>();
        let mut stack = vec![(
            Arc::clone(footer.layout()),
            Vec::new(),
            "root".to_string(),
            String::new(),
            0_u64,
        )];
        while let Some((layout, path, name, group, row_offset)) = stack.pop() {
            for id in layout.segment_ids() {
                entries[*id as usize].owners.push(SegmentOwner {
                    name: name.clone(),
                    group: if group.is_empty() {
                        "root".to_string()
                    } else {
                        group.clone()
                    },
                    path: path.clone(),
                    dtype: layout.dtype().clone(),
                    row_offset,
                    row_count: layout.row_count(),
                });
            }
            let children = layout
                .children()
                .vortex_expect("Failed to load segment layouts");
            let children = children
                .into_iter()
                .zip(layout.child_types())
                .zip(layout.child_names())
                .enumerate()
                .collect::<Vec<_>>();
            for (index, ((child, child_type), child_name)) in children.into_iter().rev() {
                let child_offset = match &child_type {
                    LayoutChildType::Chunk((_, offset)) => row_offset.saturating_add(*offset),
                    LayoutChildType::Auxiliary(_) => 0,
                    _ => row_offset,
                };
                let mut child_path = path.clone();
                child_path.push(index);
                let child_group = match child_type {
                    LayoutChildType::Field(field) if group.is_empty() => field.to_string(),
                    LayoutChildType::Field(field) => format!("{group}.{field}"),
                    _ => group.clone(),
                };
                stack.push((
                    child,
                    child_path,
                    format!("{name} / {child_name}"),
                    child_group,
                    child_offset,
                ));
            }
        }
        entries.sort_by_key(|entry| (entry.spec.offset, entry.id));
        let mut previous_end = None;
        for entry in &mut entries {
            entry.gap_before = previous_end
                .map(|end| entry.spec.offset.saturating_sub(end))
                .unwrap_or_default();
            previous_end = Some(
                previous_end
                    .unwrap_or_default()
                    .max(entry.spec.byte_range().end),
            );
        }
        if let Some((path, _)) = &self.scope {
            entries.retain_mut(|entry| {
                let Some(index) = entry
                    .owners
                    .iter()
                    .position(|owner| owner.path.starts_with(path))
                else {
                    return false;
                };
                entry.owners[..=index].rotate_right(1);
                true
            });
        }
        let mut ordering = (0..entries.len()).collect::<Vec<_>>();
        ordering.sort_by_key(|&index| entries[index].owners.first().map(|owner| &owner.path));
        // Keep schema order in the map, while the table stays in physical file order.
        for index in ordering {
            let name = entries[index]
                .owners
                .first()
                .map(|owner| owner.group.as_str())
                .unwrap_or("Unreferenced");
            if let Some(group) = self.groups.iter_mut().find(|group| group.name == name) {
                group.entries.push(index);
            } else {
                self.groups.push(SegmentGroup {
                    name: name.to_string(),
                    entries: vec![index],
                });
            }
        }
        for group in &mut self.groups {
            group.entries.sort_unstable();
        }
        self.entries = Some(entries);
        self.clamp_selection();
    }

    pub(super) fn set_scope(&mut self, scope: Option<(Vec<usize>, String)>, footer: &Footer) {
        let selected = self.selected().map(|entry| entry.id);
        *self = Self {
            scope,
            map_view: false,
            ..Self::default()
        };
        self.load(footer);
        if let Some(index) = self
            .entries
            .iter()
            .flatten()
            .position(|entry| Some(entry.id) == selected)
        {
            self.table_state.select(Some(index));
        }
    }

    pub(super) fn owner_index(&self) -> usize {
        self.owner_selection
            .filter(|(id, _)| self.selected().is_some_and(|entry| entry.id == *id))
            .map_or(0, |(_, index)| index)
    }

    pub(super) fn move_owner(&mut self, next: bool) {
        let Some(entry) = self.selected() else { return };
        let index = self.owner_index();
        let index = if next {
            (index + 1).min(entry.owners.len().saturating_sub(1))
        } else {
            index.saturating_sub(1)
        };
        self.owner_selection = Some((entry.id, index));
    }

    pub(crate) fn clamp_selection(&mut self) {
        let count = self.entries.as_ref().map_or(0, Vec::len);
        self.table_state.select((count > 0).then(|| {
            self.table_state
                .selected()
                .unwrap_or_default()
                .min(count - 1)
        }));
    }

    pub(crate) fn selected(&self) -> Option<&SegmentEntry> {
        self.entries.as_ref()?.get(self.table_state.selected()?)
    }

    pub(crate) fn map_position(&self) -> Option<(usize, usize)> {
        let selected = self.table_state.selected()?;
        self.groups.iter().enumerate().find_map(|(column, group)| {
            group
                .entries
                .iter()
                .position(|&index| index == selected)
                .map(|row| (column, row))
        })
    }

    pub(crate) fn move_vertical(&mut self, down: bool, amount: usize) {
        self.clamp_selection();
        if self.map_view {
            if let Some((column, row)) = self.map_position() {
                let entries = &self.groups[column].entries;
                let row = if down {
                    row.saturating_add(amount).min(entries.len() - 1)
                } else {
                    row.saturating_sub(amount)
                };
                self.table_state.select(Some(entries[row]));
            }
        } else if down {
            self.table_state
                .scroll_down_by(amount.try_into().unwrap_or(u16::MAX));
        } else {
            self.table_state
                .scroll_up_by(amount.try_into().unwrap_or(u16::MAX));
        }
    }

    pub(crate) fn move_horizontal(&mut self, right: bool) {
        self.clamp_selection();
        if let Some((column, row)) = self.map_position() {
            let column = if right {
                (column + 1).min(self.groups.len() - 1)
            } else {
                column.saturating_sub(1)
            };
            let entries = &self.groups[column].entries;
            self.table_state
                .select(Some(entries[row.min(entries.len() - 1)]));
        }
    }
}
