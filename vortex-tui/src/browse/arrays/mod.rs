// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

use std::fmt;
use std::fmt::Write;

use arrow_array::Array;
use arrow_array::StructArray;
use arrow_cast::display::ArrayFormatter;
use arrow_cast::display::FormatOptions;
use ratatui::widgets::TableState;
use vortex::array::ArrayRef;
use vortex::array::VortexSessionExecute;
use vortex::array::buffer::BufferHandle;
use vortex::dtype::DType;
use vortex::error::VortexResult;
use vortex::session::VortexSession;
use vortex_arrow::ExecuteArrowExt;

#[cfg(test)]
mod tests;

pub(crate) const VALUE_PAGE_SIZE: usize = 100;

#[derive(Default, Clone, Copy, PartialEq, Eq)]
pub(crate) enum ArrayView {
    #[default]
    Tree,
    Values,
    Buffers,
}

#[derive(Default)]
pub(crate) struct ArrayState {
    pub view: ArrayView,
    pub nodes: Vec<ArrayNode>,
    pub tree_state: TableState,
    pub value_row: u64,
    pub value_column: usize,
    pub values_state: TableState,
    pub viewport_rows: usize,
    page: Option<(u64, Result<ValuePage, String>)>,
    pub buffers: BufferView,
}

pub(crate) struct ArrayNode {
    pub name: String,
    pub path: String,
    pub prefix: String,
    pub array: ArrayRef,
    pub nbytes: u64,
}

pub(crate) struct ValuePage {
    pub start: u64,
    pub columns: Vec<(String, DType)>,
    pub rows: Vec<Vec<String>>,
}

impl ArrayState {
    pub fn load(&mut self, array: &ArrayRef, stats_table: bool) {
        if self
            .nodes
            .first()
            .is_some_and(|node| ArrayRef::ptr_eq(&node.array, array))
        {
            return;
        }
        let requested_view = self.nodes.is_empty().then_some(self.view);
        *self = Self::default();
        self.view = if stats_table || requested_view == Some(ArrayView::Values) {
            ArrayView::Values
        } else {
            ArrayView::Tree
        };
        let mut stack = vec![(
            "root".to_string(),
            "root".to_string(),
            String::new(),
            String::new(),
            array.clone(),
        )];
        while let Some((name, path, prefix, indent, array)) = stack.pop() {
            let children = array.named_children();
            let count = children.len();
            for (index, (name, child)) in children.into_iter().enumerate().rev() {
                let last = index + 1 == count;
                stack.push((
                    name.clone(),
                    format!("{path} / {name}"),
                    format!("{indent}{}", if last { "└─ " } else { "├─ " }),
                    format!("{indent}{}", if last { "   " } else { "│  " }),
                    child,
                ));
            }
            self.nodes.push(ArrayNode {
                name,
                path,
                prefix,
                nbytes: array.nbytes(),
                array,
            });
        }
        self.tree_state.select_first();
        if requested_view == Some(ArrayView::Buffers) {
            self.open_buffers();
        }
    }

    pub fn selected(&self) -> Option<&ArrayNode> {
        self.nodes.get(
            self.tree_state
                .selected()
                .unwrap_or_default()
                .min(self.nodes.len().saturating_sub(1)),
        )
    }

    pub fn open_buffers(&mut self) {
        if self.view != ArrayView::Buffers {
            self.buffers = self
                .selected()
                .map(|node| BufferView::new(&node.array))
                .unwrap_or_default();
            self.view = ArrayView::Buffers;
        }
    }

    pub fn move_vertical(&mut self, down: bool, amount: u64, layout_rows: u64) {
        match self.view {
            ArrayView::Tree => {
                let index = self.tree_state.selected().unwrap_or_default();
                let next = move_index(index, down, amount, self.nodes.len());
                if next != index {
                    self.value_row = 0;
                    self.value_column = 0;
                    self.page = None;
                }
                self.tree_state.select(Some(next));
            }
            ArrayView::Buffers => self.buffers.scroll(down, amount),
            ArrayView::Values => {
                let count = self
                    .selected()
                    .map_or(layout_rows, |node| node.array.len() as u64);
                self.value_row = if down {
                    self.value_row
                        .saturating_add(amount)
                        .min(count.saturating_sub(1))
                } else {
                    self.value_row.saturating_sub(amount)
                };
            }
        }
    }

    pub fn move_column(&mut self, right: bool, layout_dtype: &DType) {
        if self.view == ArrayView::Buffers {
            self.buffers.select(right);
        } else if self.view == ArrayView::Values {
            let dtype = self
                .selected()
                .map_or(layout_dtype, |node| node.array.dtype());
            let count = match dtype {
                DType::Struct(fields, _) => fields.nfields(),
                _ => 1,
            };
            self.value_column = move_index(self.value_column, right, 1, count);
        }
    }

    pub fn page_start(&self) -> u64 {
        self.value_row / VALUE_PAGE_SIZE as u64 * VALUE_PAGE_SIZE as u64
    }

    pub fn load_page(&mut self, session: &VortexSession) {
        if self.page().is_some() {
            return;
        }
        let Some(node) = self.selected() else { return };
        let start = self.page_start();
        let page = usize::try_from(start)
            .map_err(Into::into)
            .and_then(|start| ValuePage::load(&node.array, start, session));
        self.set_page(start, page);
    }

    pub fn set_page(&mut self, start: u64, page: VortexResult<ValuePage>) {
        self.page = Some((start, page.map_err(|error| error.to_string())));
        self.values_state = TableState::default();
    }

    pub fn page(&self) -> Option<Result<&ValuePage, &str>> {
        self.page
            .as_ref()
            .filter(|(start, _)| *start == self.page_start())
            .map(|(_, page)| page.as_ref().map_err(String::as_str))
    }
}

fn move_index(index: usize, forward: bool, amount: u64, count: usize) -> usize {
    let amount = usize::try_from(amount).unwrap_or(usize::MAX);
    if forward {
        index.saturating_add(amount).min(count.saturating_sub(1))
    } else {
        index.saturating_sub(amount)
    }
}

#[derive(Default)]
pub(crate) struct BufferView {
    pub handles: Vec<BufferHandle>,
    pub names: Vec<String>,
    pub index: usize,
    pub offset: usize,
    pub bytes_per_row: usize,
}

impl BufferView {
    fn new(array: &ArrayRef) -> Self {
        Self {
            handles: array.buffer_handles(),
            names: array.buffer_names(),
            bytes_per_row: 16,
            ..Default::default()
        }
    }

    fn select(&mut self, right: bool) {
        let index = move_index(self.index, right, 1, self.handles.len());
        if index != self.index {
            self.index = index;
            self.offset = 0;
        }
    }

    fn scroll(&mut self, down: bool, amount: u64) {
        let width = self.bytes_per_row.max(1);
        let rows = self
            .handles
            .get(self.index)
            .map_or(0, |handle| handle.len().div_ceil(width));
        self.offset = move_index(self.offset / width, down, amount, rows) * width;
    }
}

impl ValuePage {
    fn load(array: &ArrayRef, start: usize, session: &VortexSession) -> VortexResult<Self> {
        let end = start.saturating_add(VALUE_PAGE_SIZE).min(array.len());
        Self::format(array.slice(start..end)?, start as u64, session)
    }

    pub fn format(array: ArrayRef, start: u64, session: &VortexSession) -> VortexResult<Self> {
        let columns = match array.dtype() {
            DType::Struct(fields, _) if fields.nfields() > 0 => fields
                .names()
                .iter()
                .cloned()
                .zip(fields.fields())
                .map(|(name, dtype)| (name.to_string(), dtype))
                .collect(),
            dtype => vec![("value".to_string(), dtype.clone())],
        };
        // Decode only this page, once. Arrow formatters then reuse materialized buffers,
        // including nested children and validity, for all of the displayed cells.
        let array = array.execute_arrow(None, &mut session.create_execution_ctx())?;
        let fields = array
            .as_any()
            .downcast_ref::<StructArray>()
            .filter(|array| array.num_columns() > 0);
        let arrays = fields
            .map(|array| array.columns())
            .unwrap_or_else(|| std::slice::from_ref(&array));
        let options = FormatOptions::default()
            .with_null("null")
            .with_quoted_strings(true);
        let formatters = arrays
            .iter()
            .map(|column| ArrayFormatter::try_new(column.as_ref(), &options))
            .collect::<Result<Vec<_>, _>>()?;
        let rows = (0..array.len())
            .map(|index| {
                formatters
                    .iter()
                    .map(|formatter| {
                        if array.is_null(index) {
                            "null".to_string()
                        } else {
                            cell_text(formatter.value(index))
                        }
                    })
                    .collect()
            })
            .collect();
        Ok(Self {
            start,
            columns,
            rows,
        })
    }
}

// Bound formatted output and escape controls so long strings and nested values cannot flood
// the terminal or turn a single table row into multiple lines.
fn cell_text(value: impl fmt::Display) -> String {
    struct CellWriter {
        text: String,
        remaining: usize,
    }
    impl Write for CellWriter {
        fn write_str(&mut self, text: &str) -> fmt::Result {
            for character in text.chars() {
                if self.remaining == 0 {
                    return Err(fmt::Error);
                }
                self.remaining -= 1;
                if character.is_control() {
                    self.text.extend(character.escape_default());
                } else {
                    self.text.push(character);
                }
            }
            Ok(())
        }
    }
    let mut writer = CellWriter {
        text: String::new(),
        remaining: 4096,
    };
    if write!(&mut writer, "{value}").is_err() {
        writer.text.push('…');
    }
    writer.text
}
