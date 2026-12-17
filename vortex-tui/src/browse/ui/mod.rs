// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! UI rendering components for the TUI browser.

#[cfg(feature = "native")]
use std::path::Path;

mod arrays;
mod buffers;
mod dtype;
mod file_map;
mod format;
mod layouts;
#[cfg(feature = "native")]
mod query;
mod segments;
mod theme;

use layouts::render_layouts;
#[cfg(feature = "native")]
pub use query::QueryFocus;
#[cfg(feature = "native")]
pub use query::QueryState;
#[cfg(feature = "native")]
pub use query::SortDirection;
#[cfg(feature = "native")]
use query::render_query;
use ratatui::prelude::*;
use ratatui::widgets::Block;
use ratatui::widgets::BorderType;
use ratatui::widgets::Borders;
use ratatui::widgets::Tabs;
use vortex::layout::layouts::flat::Flat;

use self::theme::selection_style;
use super::app::AppState;
use super::app::KeyMode;
use super::app::LayoutView;
use super::app::Tab;
use super::arrays::ArrayView;
pub use super::segments::SegmentState;
use crate::browse::ui::segments::segments_ui;

/// Render the complete TUI application to the given frame.
///
/// This is the main entry point for rendering. It draws:
/// - The outer border with title and help text
/// - The tab bar showing available views
/// - The content area for the currently selected tab
pub fn render_app(app: &mut AppState, frame: &mut Frame<'_>) {
    // Render the outer tab view, then render the inner frame view.
    let bottom_text = if app.key_mode == KeyMode::Search {
        Line::from(format!(
            "Searching (press esc to exit): {}",
            app.search_filter.as_str()
        ))
        .yellow()
        .on_black()
        .left_aligned()
    } else {
        Line::from(match app.current_tab {
            Tab::Layout if app.array_state.view == ArrayView::Values => {
                "↑↓ rows · PgUp/PgDn page · [ ] columns · Esc tree · Tab views · q quit"
            }
            Tab::Layout if app.array_state.view == ArrayView::Buffers => {
                "[ ] buffer · ↑↓ scroll · PgUp/PgDn page · Esc tree · s segments · q quit"
            }
            Tab::Layout if app.cursor.layout().is::<Flat>() && frame.area().width < 100 => {
                "↑↓ select · v values · b buffers · s segments · ← parent · q quit"
            }
            Tab::Layout if app.cursor.layout().is::<Flat>() => {
                "↑↓ select · PgUp/PgDn page · t tree · v values · b buffers · s segments · ← parent · q quit"
            }
            Tab::Layout if frame.area().width < 72 => {
                "↑↓ · → open · ← up · v rows · m bytes · z treemap · / · Tab · q"
            }
            Tab::Layout if app.layout_view != LayoutView::Table => {
                "↑↓ select · Enter open · ← parent · Esc table · / search · Tab views · q quit"
            }
            Tab::Layout if frame.area().width < 110 => {
                "↑↓ select · → open · ← up · v rows · m bytes · z treemap · / find · Tab · q"
            }
            Tab::Layout => {
                "↑↓ select · Enter open · ← parent · v rows · m bytes · z treemap · s segments · / search · Tab views · q quit"
            }
            Tab::Segments if app.segment_state.map_view => {
                "←→/hl columns · ↑↓/jk chunks · Enter layout · m table · Tab views · q quit"
            }
            Tab::Segments => {
                "↑↓/jk select · Enter/→ layout · m map · PgUp/PgDn page · Tab views · q quit"
            }
            #[cfg(feature = "native")]
            Tab::Query => "Enter run · Esc edit/results · [ ] page · s sort · Tab views",
        })
        .centered()
    };
    #[cfg(feature = "native")]
    let title = match &app.download {
        Some(file) => format!(" Vortex · {} ", file.name),
        None => Path::new(&app.file_path)
            .file_name()
            .map(|name| format!(" Vortex · {} ", name.to_string_lossy()))
            .unwrap_or_else(|| "Vortex Browser".to_string()),
    };
    #[cfg(not(feature = "native"))]
    let title = "Vortex Browser";
    let shell = Block::default()
        .borders(Borders::ALL)
        .border_type(BorderType::Rounded)
        .border_style(Style::default().fg(Color::Rgb(89, 113, 253)))
        .title_top(title)
        .title_bottom(bottom_text)
        .title_alignment(Alignment::Center);

    // The rest of the app is rendered inside the shell.
    let inner_area = shell.inner(frame.area());

    frame.render_widget(shell, frame.area());

    // Split the inner area into a Tab view area and the rest of the screen.
    let [tab_view, app_view] = Layout::vertical([
        // Tab bar area - 1 line
        Constraint::Length(1),
        // Rest of the interior space for app view
        Constraint::Min(0),
    ])
    .areas(inner_area);

    // Display a tab indicator.
    #[cfg(feature = "native")]
    let (selected_tab, tab_names) = {
        let selected = match app.current_tab {
            Tab::Layout => 0,
            Tab::Segments => 1,
            Tab::Query => 2,
        };
        (selected, vec!["File Layout", "Segments", "Query"])
    };

    #[cfg(not(feature = "native"))]
    let (selected_tab, tab_names) = {
        let selected = match app.current_tab {
            Tab::Layout => 0,
            Tab::Segments => 1,
        };
        (selected, vec!["File Layout", "Segments"])
    };

    let tabs = Tabs::new(tab_names)
        .style(Style::default().bold().white())
        .highlight_style(selection_style())
        .select(Some(selected_tab));

    frame.render_widget(tabs, tab_view);

    // Render the view for the current tab.
    match app.current_tab {
        Tab::Layout => {
            render_layouts(app, app_view, frame.buffer_mut());
        }
        Tab::Segments => segments_ui(app, app_view, frame.buffer_mut()),
        #[cfg(feature = "native")]
        Tab::Query => render_query(app, app_view, frame.buffer_mut()),
    }
}
