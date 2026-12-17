// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! Interactive TUI browser for Vortex files.

use app::AppState;
use app::KeyMode;
use app::LayoutView;
use app::Tab;
use arrays::ArrayView;
use input::InputEvent;
use input::InputKeyCode;
use vortex::layout::layouts::flat::Flat;

pub mod app;
mod arrays;
pub(crate) mod input;
mod read;
#[cfg(feature = "native")]
pub(crate) mod remote;
mod segments;
pub mod ui;

#[cfg(test)]
mod tests;

/// Scroll amount for single-line navigation (up/down arrows).
const SCROLL_LINE: u64 = 1;
/// Scroll amount for page navigation (PageUp/PageDown).
const SCROLL_PAGE: u64 = 10;
pub(crate) enum HandleResult {
    Continue,
    Exit,
}

fn navigate_layout(app: &mut AppState, down: bool, amount: u64) {
    if app.cursor.layout().is::<Flat>() || app.array_state.view == ArrayView::Values {
        app.array_state
            .move_vertical(down, amount, app.cursor.layout().row_count());
    } else {
        let amount = amount.try_into().unwrap_or(u16::MAX);
        if down {
            app.layouts_table_state.scroll_down_by(amount);
        } else {
            app.layouts_table_state.scroll_up_by(amount);
        }
    }
}

fn navigate_page(app: &mut AppState, down: bool) {
    match app.current_tab {
        Tab::Layout => {
            let rows =
                if app.cursor.layout().is::<Flat>() || app.array_state.view == ArrayView::Values {
                    app.array_state.viewport_rows.max(1) as u64
                } else {
                    SCROLL_PAGE
                };
            navigate_layout(app, down, rows);
        }
        Tab::Segments => app
            .segment_state
            .move_vertical(down, app.segment_state.visible_rows.max(1)),
        #[cfg(feature = "native")]
        Tab::Query if down => app.query_state.prepare_next_page(),
        #[cfg(feature = "native")]
        Tab::Query => app.query_state.prepare_prev_page(),
    }
}

fn handle_layout_key(app: &mut AppState, event: &InputEvent) -> bool {
    let flat = app.cursor.layout().is::<Flat>();
    app.prepare_array_view();
    let inspecting = flat || app.array_state.view == ArrayView::Values;
    match (&event.code, event.ctrl, event.alt) {
        (InputKeyCode::Char('s'), false, false) => app.show_layout_segments(),
        (InputKeyCode::Char('m' | 'z') | InputKeyCode::Esc, false, false) if !inspecting => {
            app.layout_view = match event.code {
                InputKeyCode::Char('m') if app.layout_view != LayoutView::ByteLanes => {
                    LayoutView::ByteLanes
                }
                InputKeyCode::Char('z') if app.layout_view != LayoutView::Treemap => {
                    LayoutView::Treemap
                }
                _ => LayoutView::Table,
            };
        }
        (InputKeyCode::Char('v'), false, false) => app.array_state.view = ArrayView::Values,
        (InputKeyCode::Char('t') | InputKeyCode::Esc, false, false) if inspecting => {
            app.array_state.view = ArrayView::Tree;
        }
        (InputKeyCode::Enter | InputKeyCode::Right | InputKeyCode::Char('l'), false, false)
            if inspecting =>
        {
            app.array_state.view = ArrayView::Values;
        }
        (InputKeyCode::Char('b'), false, false) if flat => app.array_state.open_buffers(),
        (InputKeyCode::Char(c @ ('[' | ']')), false, false) if inspecting => {
            app.array_state.move_column(*c == ']', app.cursor.dtype());
        }
        (InputKeyCode::Home | InputKeyCode::End, ..) if inspecting => {
            navigate_layout(app, matches!(event.code, InputKeyCode::End), u64::MAX);
        }
        _ => return false,
    }
    true
}

#[cfg(feature = "native")]
fn handle_sql_input(app: &mut AppState, event: InputEvent) {
    match (&event.code, event.ctrl, event.alt, event.shift) {
        (InputKeyCode::Tab, ..) => {
            app.current_tab = Tab::Layout;
        }
        (InputKeyCode::Esc, ..) => {
            app.query_state.toggle_focus();
        }
        (InputKeyCode::Enter, ..) => {
            app.query_state.sort_column = None;
            app.query_state.sort_direction = ui::SortDirection::None;
            app.query_state.prepare_initial_query();
            app.query_state.focus = ui::QueryFocus::ResultsTable;
        }
        (InputKeyCode::Left, ..) => app.query_state.move_cursor_left(),
        (InputKeyCode::Right, ..) => app.query_state.move_cursor_right(),
        (InputKeyCode::Home, ..) => app.query_state.move_cursor_start(),
        (InputKeyCode::End, ..) => app.query_state.move_cursor_end(),
        (InputKeyCode::Char('a'), true, ..) => app.query_state.move_cursor_start(),
        (InputKeyCode::Char('e'), true, ..) => app.query_state.move_cursor_end(),
        (InputKeyCode::Char('u'), true, ..) => app.query_state.clear_input(),
        (InputKeyCode::Char('b'), true, ..) => app.query_state.move_cursor_left(),
        (InputKeyCode::Char('f'), true, ..) => app.query_state.move_cursor_right(),
        (InputKeyCode::Char('d'), true, ..) => app.query_state.delete_char_forward(),
        (InputKeyCode::Backspace, ..) => app.query_state.delete_char(),
        (InputKeyCode::Delete, ..) => app.query_state.delete_char_forward(),
        (InputKeyCode::Char(c), false, false, _) => {
            app.query_state.insert_char(*c);
        }
        _ => {}
    }
}

/// Handle a key event in normal input mode.
///
/// Returns [`HandleResult::Exit`] if the user pressed the quit key.
pub(crate) fn handle_normal_mode(app: &mut AppState, event: InputEvent) -> HandleResult {
    if app.current_tab == Tab::Segments {
        app.segment_state.load(app.vxf.footer());
    }
    if app.current_tab == Tab::Layout && handle_layout_key(app, &event) {
        return HandleResult::Continue;
    }
    #[cfg(feature = "native")]
    if app.current_tab == Tab::Query && app.query_state.focus == ui::QueryFocus::SqlInput {
        handle_sql_input(app, event);
        return HandleResult::Continue;
    }

    match (&event.code, event.ctrl, event.alt, event.shift) {
        (InputKeyCode::Esc, ..)
            if app.current_tab == Tab::Segments && app.segment_state.scope.is_some() =>
        {
            app.segment_state.set_scope(None, app.vxf.footer());
        }
        (InputKeyCode::Char('[' | ']'), false, false, _) if app.current_tab == Tab::Segments => {
            app.segment_state
                .move_owner(matches!(event.code, InputKeyCode::Char(']')));
        }
        (InputKeyCode::Char('m'), false, false, _) if app.current_tab == Tab::Segments => {
            app.segment_state.map_view = !app.segment_state.map_view;
        }
        (InputKeyCode::Char('q'), ..) => {
            return HandleResult::Exit;
        }
        (InputKeyCode::Tab, ..) => {
            app.current_tab = match app.current_tab {
                Tab::Layout => Tab::Segments,
                #[cfg(feature = "native")]
                Tab::Segments => Tab::Query,
                #[cfg(feature = "native")]
                Tab::Query => Tab::Layout,
                #[cfg(not(feature = "native"))]
                Tab::Segments => Tab::Layout,
            };
        }

        #[cfg(feature = "native")]
        (InputKeyCode::Char('['), false, false, _) if app.current_tab == Tab::Query => {
            app.query_state.prepare_prev_page();
        }

        #[cfg(feature = "native")]
        (InputKeyCode::Char(']'), false, false, _) if app.current_tab == Tab::Query => {
            app.query_state.prepare_next_page();
        }

        (InputKeyCode::Up, ..)
        | (InputKeyCode::Char('k'), false, false, _)
        | (InputKeyCode::Char('p'), true, ..) => match app.current_tab {
            Tab::Layout => navigate_layout(app, false, SCROLL_LINE),
            Tab::Segments => app.segment_state.move_vertical(false, 1),
            #[cfg(feature = "native")]
            Tab::Query => {
                app.query_state.table_state.select_previous();
            }
        },
        (InputKeyCode::Down, ..)
        | (InputKeyCode::Char('j'), false, false, _)
        | (InputKeyCode::Char('n'), true, ..) => match app.current_tab {
            Tab::Layout => navigate_layout(app, true, SCROLL_LINE),
            Tab::Segments => app.segment_state.move_vertical(true, 1),
            #[cfg(feature = "native")]
            Tab::Query => {
                app.query_state.table_state.select_next();
            }
        },
        (InputKeyCode::PageUp, ..) | (InputKeyCode::Char('v'), _, true, _) => {
            navigate_page(app, false)
        }
        (InputKeyCode::PageDown, ..) | (InputKeyCode::Char('v'), true, ..) => {
            navigate_page(app, true)
        }
        (InputKeyCode::Home, ..) | (InputKeyCode::Char('<'), _, true, _) => match app.current_tab {
            Tab::Layout => app.layouts_table_state.select_first(),
            Tab::Segments => app.segment_state.table_state.select_first(),
            #[cfg(feature = "native")]
            Tab::Query => {
                app.query_state.table_state.select_first();
            }
        },
        (InputKeyCode::End, ..) | (InputKeyCode::Char('>'), _, true, _) => match app.current_tab {
            Tab::Layout => app.layouts_table_state.select_last(),
            Tab::Segments => app.segment_state.table_state.select_last(),
            #[cfg(feature = "native")]
            Tab::Query => {
                app.query_state.table_state.select_last();
            }
        },
        (InputKeyCode::Enter, ..) if app.current_tab == Tab::Segments => {
            app.open_selected_segment();
        }
        (InputKeyCode::Enter, ..)
            if app.current_tab == Tab::Layout && app.cursor.layout().nchildren() > 0 =>
        {
            app.enter_selected_child();
        }
        (InputKeyCode::Left, ..)
        | (InputKeyCode::Char('h'), false, false, _)
        | (InputKeyCode::Char('b'), true, ..) => match app.current_tab {
            Tab::Layout => app.go_to_parent(),
            Tab::Segments if app.segment_state.map_view => app.segment_state.move_horizontal(false),
            Tab::Segments => app.segment_state.table_state.select_previous(),
            #[cfg(feature = "native")]
            Tab::Query => {
                app.query_state.horizontal_scroll =
                    app.query_state.horizontal_scroll.saturating_sub(1);
            }
        },
        (InputKeyCode::Right, ..)
        | (InputKeyCode::Char('l'), false, false, _)
        | (InputKeyCode::Char('b'), _, true, _) => match app.current_tab {
            Tab::Layout => app.enter_selected_child(),
            Tab::Segments if app.segment_state.map_view => app.segment_state.move_horizontal(true),
            Tab::Segments => app.open_selected_segment(),
            #[cfg(feature = "native")]
            Tab::Query => {
                let max_col = app.query_state.column_count().saturating_sub(1);
                if app.query_state.horizontal_scroll < max_col {
                    app.query_state.horizontal_scroll += 1;
                }
            }
        },

        (InputKeyCode::Char('/'), ..) | (InputKeyCode::Char('s'), true, ..) => {
            if app.current_tab == Tab::Layout
                && app.array_state.view == ArrayView::Tree
                && app.cursor.layout().nchildren() > 0
            {
                app.key_mode = KeyMode::Search;
            }
        }

        #[cfg(feature = "native")]
        (InputKeyCode::Char('s'), false, false, _) if app.current_tab == Tab::Query => {
            let col = app.query_state.selected_column();
            app.query_state.prepare_sort(col);
        }

        #[cfg(feature = "native")]
        (InputKeyCode::Esc, ..) if app.current_tab == Tab::Query => {
            app.query_state.toggle_focus();
        }

        _ => {}
    }

    HandleResult::Continue
}

/// Handle a key event in search mode.
pub(crate) fn handle_search_mode(app: &mut AppState, event: InputEvent) -> HandleResult {
    match (&event.code, event.ctrl, event.alt, event.shift) {
        (InputKeyCode::Esc, ..) | (InputKeyCode::Char('g'), true, ..) => {
            app.key_mode = KeyMode::Normal;
            app.clear_search();
        }

        (InputKeyCode::Up, ..) | (InputKeyCode::Char('p'), true, ..)
            if app.current_tab == Tab::Layout =>
        {
            navigate_layout(app, false, SCROLL_LINE);
        }
        (InputKeyCode::Down, ..) | (InputKeyCode::Char('n'), true, ..)
            if app.current_tab == Tab::Layout =>
        {
            navigate_layout(app, true, SCROLL_LINE);
        }
        (InputKeyCode::PageUp, ..) | (InputKeyCode::Char('v'), _, true, _)
            if app.current_tab == Tab::Layout =>
        {
            navigate_layout(app, false, SCROLL_PAGE);
        }
        (InputKeyCode::PageDown, ..) | (InputKeyCode::Char('v'), true, ..)
            if app.current_tab == Tab::Layout =>
        {
            navigate_layout(app, true, SCROLL_PAGE);
        }
        (InputKeyCode::Home, ..) | (InputKeyCode::Char('<'), _, true, _)
            if app.current_tab == Tab::Layout =>
        {
            app.layouts_table_state.select_first();
        }
        (InputKeyCode::End, ..) | (InputKeyCode::Char('>'), _, true, _)
            if app.current_tab == Tab::Layout =>
        {
            app.layouts_table_state.select_last();
        }

        (InputKeyCode::Enter, ..) => {
            if app.current_tab == Tab::Layout {
                app.enter_selected_child();
            }
        }

        (InputKeyCode::Backspace, ..) | (InputKeyCode::Char('h'), true, ..) => {
            app.search_filter.pop();
            app.layouts_table_state.select_first();
        }

        (InputKeyCode::Char(c), false, false, _) => {
            app.layouts_table_state.select_first();
            app.search_filter.push(*c);
        }

        _ => {}
    }

    HandleResult::Continue
}

// --- Native-only crossterm event loop ---

#[cfg(feature = "native")]
mod native {
    use crossterm::event::Event;
    use crossterm::event::EventStream;
    use crossterm::event::KeyEventKind;
    use futures::StreamExt;
    use futures::future::OptionFuture;
    use ratatui::DefaultTerminal;
    use vortex::error::VortexResult;
    use vortex::session::VortexSession;

    use super::ui::render_app;
    use super::*;

    async fn run(mut terminal: DefaultTerminal, mut app: AppState) -> VortexResult<()> {
        let mut events = EventStream::new();
        let mut pending_read = None;
        loop {
            if let Some(read) = app.take_read() {
                pending_read = Some(Box::pin(read));
            }
            terminal.draw(|frame| render_app(&mut app, frame))?;

            let event = tokio::select! {
                event = events.next() => event,
                Some(result) = OptionFuture::from(pending_read.as_mut()) => {
                    pending_read = None;
                    app.finish_read(result);
                    continue;
                }
                Some(result) = OptionFuture::from(app.query_state.pending_rx.as_mut()) => {
                    app.query_state.pending_rx = None;
                    app.query_state.apply_pending_result(result);
                    continue;
                }
            };

            let Some(raw_event) = event else {
                break;
            };
            let raw_event = raw_event?;

            if let Event::Key(key) = raw_event {
                if key.kind != KeyEventKind::Press {
                    continue;
                }

                let input = InputEvent::from(key);
                let result = match app.key_mode {
                    KeyMode::Normal => handle_normal_mode(&mut app, input),
                    KeyMode::Search => handle_search_mode(&mut app, input),
                };

                if matches!(result, HandleResult::Exit) {
                    return Ok(());
                }

                // Spawn any pending query execution as a background task.
                app.query_state.spawn_pending(&app.session, &app.file_path);
            }
        }
        Ok(())
    }

    /// Launch the interactive TUI browser for a local Vortex file or an HTTP(S) URL.
    ///
    /// # Errors
    ///
    /// Returns an error if the file cannot be opened or if there's a terminal I/O error.
    pub async fn exec_tui(
        session: &VortexSession,
        file: impl AsRef<std::path::Path>,
    ) -> VortexResult<()> {
        let app = AppState::new(session, file).await?;

        let mut terminal = ratatui::init();
        let result = match terminal.clear() {
            Ok(()) => run(terminal, app).await,
            Err(e) => Err(e.into()),
        };
        ratatui::restore();
        result
    }
}

#[cfg(feature = "native")]
pub use native::exec_tui;
