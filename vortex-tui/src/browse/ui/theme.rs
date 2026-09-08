// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

use ratatui::style::Color;
use ratatui::style::Modifier;
use ratatui::style::Style;

pub(super) fn selection_style() -> Style {
    // Set both colors: terminal palettes can map DarkGray to the same color as dim text.
    Style::new()
        .fg(Color::Rgb(250, 250, 250))
        .bg(Color::Rgb(42, 69, 95))
        .add_modifier(Modifier::BOLD)
        .remove_modifier(Modifier::DIM)
}
