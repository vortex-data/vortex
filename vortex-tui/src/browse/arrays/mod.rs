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
}

#[derive(Default)]
pub(crate) struct ArrayState {
    pub view: ArrayView,
    pub nodes: Vec<ArrayNode>,
    pub tree_state: TableState,
    pub value_row: usize,
    pub value_column: usize,
    pub values_state: TableState,
    pub viewport_rows: usize,
    page: Option<(usize, usize, Result<ValuePage, String>)>,
}

pub(crate) struct ArrayNode {
    pub name: String,
    pub path: String,
    pub prefix: String,
    pub array: ArrayRef,
    pub nbytes: u64,
}

pub(crate) struct ValuePage {
    pub start: usize,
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
        *self = Self::default();
        self.view = if stats_table {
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
            let children = array
                .children_names()
                .into_iter()
                .zip(array.children())
                .collect::<Vec<_>>();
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
    }

    pub fn selected(&self) -> Option<&ArrayNode> {
        self.nodes.get(
            self.tree_state
                .selected()
                .unwrap_or_default()
                .min(self.nodes.len().saturating_sub(1)),
        )
    }

    pub fn move_vertical(&mut self, down: bool, amount: usize) {
        if self.view == ArrayView::Tree {
            let index = self.tree_state.selected().unwrap_or_default();
            let next = if down {
                index
                    .saturating_add(amount)
                    .min(self.nodes.len().saturating_sub(1))
            } else {
                index.saturating_sub(amount)
            };
            if next != index {
                self.value_row = 0;
                self.value_column = 0;
                self.values_state = TableState::default();
            }
            self.tree_state.select(Some(next));
        } else {
            let last = self
                .selected()
                .map_or(0, |node| node.array.len().saturating_sub(1));
            self.value_row = if down {
                self.value_row.saturating_add(amount).min(last)
            } else {
                self.value_row.saturating_sub(amount)
            };
        }
    }

    pub fn move_column(&mut self, right: bool) {
        let count = self.selected().map_or(1, |node| match node.array.dtype() {
            DType::Struct(fields, _) => fields.nfields().max(1),
            _ => 1,
        });
        self.value_column = if right {
            (self.value_column + 1).min(count - 1)
        } else {
            self.value_column.saturating_sub(1)
        };
    }

    pub fn load_page(&mut self, session: &VortexSession) {
        let Some(node) = self.selected() else {
            return;
        };
        let index = self.tree_state.selected().unwrap_or_default();
        let start = self.value_row / VALUE_PAGE_SIZE * VALUE_PAGE_SIZE;
        if self
            .page
            .as_ref()
            .is_some_and(|(cached_index, cached_start, _)| {
                *cached_index == index && *cached_start == start
            })
        {
            return;
        }
        let page = ValuePage::load(&node.array, start, session).map_err(|error| error.to_string());
        self.page = Some((index, start, page));
        self.values_state = TableState::default();
    }

    pub fn page(&self) -> Option<Result<&ValuePage, &str>> {
        self.page
            .as_ref()
            .map(|(_, _, page)| page.as_ref().map_err(String::as_str))
    }
}

impl ValuePage {
    fn load(array: &ArrayRef, start: usize, session: &VortexSession) -> VortexResult<Self> {
        let end = start.saturating_add(VALUE_PAGE_SIZE).min(array.len());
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
        let array = array
            .slice(start..end)?
            .execute_arrow(None, &mut session.create_execution_ctx())?;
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
