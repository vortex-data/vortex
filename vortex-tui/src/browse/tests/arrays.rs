// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

use ratatui::style::Color;
use vortex::array::IntoArray;
use vortex::array::arrays::PrimitiveArray;
use vortex::array::arrays::StructArray;
use vortex::buffer::buffer;
#[cfg(feature = "native")]
use vortex::io::session::RuntimeSessionExt;

use super::*;
#[cfg(feature = "native")]
use crate::convert::ConvertArgs;
#[cfg(feature = "native")]
use crate::convert::Strategy;
#[cfg(feature = "native")]
use crate::convert::exec_convert;

#[cfg(feature = "native")]
#[tokio::test]
async fn statistics_headers_fit_before_and_after_resize() -> VortexResult<()> {
    let session = VortexSession::default().with_tokio();
    let temp = tempfile::tempdir()?;
    let parquet = temp.path().join("example.parquet");
    std::fs::copy("../docs/_static/example.parquet", &parquet)?;
    exec_convert(
        &session,
        ConvertArgs {
            file: parquet.clone(),
            strategy: Strategy::default(),
            quiet: true,
        },
    )
    .await
    .map_err(|e| vortex_err!("{e}"))?;
    let mut app = AppState::new(&session, parquet.with_extension("vortex")).await?;
    app.cursor = app.cursor.child(1).child(1);
    assert!(app.cursor.is_stats_table());
    app.load_flat_data().await;
    let mut terminal = Terminal::new(TestBackend::new(120, 32))?;
    for (width, height) in [(120, 32), (80, 24), (60, 18), (120, 32)] {
        terminal.backend_mut().resize(width, height);
        terminal.draw(|frame| ui::render_app(&mut app, frame))?;
        let buffer = terminal.backend().buffer();
        let heading = buffer
            .content
            .chunks(usize::from(width))
            .find(|row| {
                row.iter()
                    .map(|cell| cell.symbol())
                    .collect::<String>()
                    .contains("chunk  max")
            })
            .ok_or_else(|| {
                vortex_err!("Missing separated chunk/max headings at {width}×{height}")
            })?;
        let max_column = heading
            .windows(3)
            .position(|cells| cells.iter().map(|cell| cell.symbol()).collect::<String>() == "max")
            .ok_or_else(|| vortex_err!("Missing max heading"))?;
        let min_column = heading
            .windows(3)
            .position(|cells| cells.iter().map(|cell| cell.symbol()).collect::<String>() == "min")
            .ok_or_else(|| vortex_err!("Missing min heading"))?;
        let row = buffer
            .content
            .chunks(usize::from(width))
            .find(|row| row.iter().any(|cell| cell.symbol() == "›"))
            .ok_or_else(|| vortex_err!("Missing selected stats row"))?;
        assert_eq!(
            row[max_column..max_column + 19]
                .iter()
                .map(|cell| cell.symbol())
                .collect::<String>(),
            "2023-11-01T01:03:35"
        );
        assert_eq!(
            row[min_column..min_column + 19]
                .iter()
                .map(|cell| cell.symbol())
                .collect::<String>(),
            "2023-10-31T21:56:08"
        );
        assert!(
            row[min_column - 2..min_column]
                .iter()
                .all(|cell| cell.symbol() == " ")
        );
    }
    Ok(())
}

#[test]
fn selected_values_keep_text_and_nulls_readable() -> VortexResult<()> {
    let mut app = app();
    app.cursor = app.cursor.child(0);
    app.cached_flat_array =
        Some(PrimitiveArray::from_option_iter([None::<i32>, Some(1)]).into_array());
    handle_normal_mode(&mut app, key(InputKeyCode::Char('v')));
    let mut terminal = Terminal::new(TestBackend::new(80, 24))?;
    terminal.draw(|frame| ui::render_app(&mut app, frame))?;
    let buffer = terminal.backend().buffer();
    let row = buffer
        .content
        .chunks(80)
        .find(|row| row.iter().any(|cell| cell.symbol() == "›"))
        .ok_or_else(|| vortex_err!("Missing selection"))?;
    for cell in row
        .iter()
        .skip_while(|cell| cell.symbol() != "›")
        .filter(|cell| matches!(cell.symbol(), "›" | "0" | "n" | "u" | "l"))
    {
        assert_ne!(cell.fg, cell.bg, "Selected text blends into its background");
        assert_ne!(
            cell.fg,
            Color::Reset,
            "Selected text depends on terminal foreground"
        );
    }
    Ok(())
}

#[test]
fn array_keys_switch_views_page_and_inspect_children() -> VortexResult<()> {
    let mut app = app();
    app.cursor = app.cursor.child(0);
    app.cached_flat_array = Some(
        StructArray::from_fields(&[
            (
                "number",
                (0..250_i32)
                    .collect::<vortex::buffer::Buffer<_>>()
                    .into_array(),
            ),
            (
                "other",
                (250..500_i32)
                    .collect::<vortex::buffer::Buffer<_>>()
                    .into_array(),
            ),
        ])?
        .into_array(),
    );
    let screen = render(&mut app, 120, 32)?;
    assert!(screen.contains("Encoding tree"));
    handle_normal_mode(&mut app, key(InputKeyCode::Char('v')));
    assert!(render(&mut app, 120, 32)?.contains("Values · root"));
    handle_normal_mode(&mut app, key(InputKeyCode::Char(']')));
    assert_eq!(app.array_state.value_column, 1);
    handle_normal_mode(&mut app, key(InputKeyCode::End));
    assert!(render(&mut app, 120, 32)?.contains("Row 250/250"));
    assert_eq!(app.array_state.value_row, 249);
    handle_normal_mode(&mut app, key(InputKeyCode::PageUp));
    assert!(app.array_state.value_row < 249);
    handle_normal_mode(&mut app, key(InputKeyCode::Char('t')));
    handle_normal_mode(&mut app, key(InputKeyCode::Down));
    handle_normal_mode(&mut app, key(InputKeyCode::Enter));
    assert!(render(&mut app, 120, 32)?.contains("Values · root / number"));
    assert_eq!(app.array_state.value_row, 0);
    handle_normal_mode(&mut app, key(InputKeyCode::Left));
    assert!(app.cached_flat_array.is_none());
    assert!(app.array_state.nodes.is_empty());
    Ok(())
}

#[test]
fn array_views_handle_empty_arrays_and_small_terminals() -> VortexResult<()> {
    let mut app = app();
    app.cursor = app.cursor.child(0);
    app.cached_flat_array = Some(buffer![1_i32, 2].into_array());
    for view in ['t', 'v'] {
        handle_normal_mode(&mut app, key(InputKeyCode::Char(view)));
        for (width, height) in [(120, 32), (80, 24), (48, 12), (20, 8), (1, 1), (0, 0)] {
            render(&mut app, width, height)?;
        }
    }
    app.cached_flat_array = Some(vortex::buffer::Buffer::<i32>::empty().into_array());
    app.prepare_array_view();
    handle_normal_mode(&mut app, key(InputKeyCode::Char('v')));
    assert!(render(&mut app, 80, 30)?.contains("This array is empty"));
    Ok(())
}
