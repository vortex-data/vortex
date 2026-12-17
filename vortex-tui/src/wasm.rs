// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! WebAssembly entry points for the Vortex TUI browser.
//!
//! Provides functions callable from JavaScript to load a Vortex file from a byte array
//! and display the interactive browser in a web page using ratzilla.

use std::cell::RefCell;
use std::rc::Rc;

use ratzilla::CanvasBackend;
use ratzilla::ratatui::Terminal;
use vortex::VortexSessionDefault;
use vortex::buffer::ByteBuffer;
use vortex::io::runtime::wasm::WasmRuntime;
use vortex::io::session::RuntimeSessionExt;
use vortex::session::VortexSession;
use wasm_bindgen::prelude::*;
use web_sys::KeyboardEvent;

use crate::browse::HandleResult;
use crate::browse::app::AppState;
use crate::browse::app::KeyMode;
use crate::browse::handle_normal_mode;
use crate::browse::handle_search_mode;
use crate::browse::input::InputEvent;
use crate::browse::ui::render_app;

/// Initialize the WASM module (sets up panic hook for better error messages).
#[wasm_bindgen(start)]
pub fn init() {
    console_error_panic_hook::set_once();
}

/// An open file and its terminal. The page owns one handle until the user closes the file.
#[wasm_bindgen]
pub struct Browser {
    state: Rc<RefCell<BrowserState>>,
}

struct BrowserState {
    app: AppState,
    terminal: Terminal<CanvasBackend>,
}

impl BrowserState {
    fn draw(&mut self) -> Result<(), JsValue> {
        self.terminal
            .draw(|frame| render_app(&mut self.app, frame))
            .map_err(|e| JsValue::from_str(&e.to_string()))?;
        Ok(())
    }
}

/// Open a Vortex file from raw bytes. Call `draw` after setting the canvas pixel ratio.
///
/// # Errors
///
/// Returns an error if the file or canvas cannot be opened.
#[wasm_bindgen]
pub fn open_vortex_file(data: Vec<u8>) -> Result<Browser, JsValue> {
    let session = VortexSession::default().with_handle(WasmRuntime::handle());
    session.allow_unknown();
    let app = AppState::from_buffer(session, ByteBuffer::from(data))
        .map_err(|e| JsValue::from_str(&e.to_string()))?;
    Ok(Browser {
        state: Rc::new(RefCell::new(BrowserState {
            app,
            terminal: new_terminal()?,
        })),
    })
}

fn new_terminal() -> Result<Terminal<CanvasBackend>, JsValue> {
    let window = web_sys::window().ok_or_else(|| JsValue::from_str("no window"))?;
    // Ratzilla needs at least one row of cells even when the window is minimized.
    let width = window.inner_width()?.as_f64().unwrap_or(1200.0).max(20.0);
    let height = window.inner_height()?.as_f64().unwrap_or(800.0).max(38.0);
    #[allow(clippy::cast_possible_truncation)]
    let backend = CanvasBackend::new_with_size(width as u32, height as u32)
        .map_err(|e| JsValue::from_str(&e.to_string()))?;
    Terminal::new(backend).map_err(|e| JsValue::from_str(&e.to_string()))
}

#[wasm_bindgen]
impl Browser {
    /// Replace the canvas while keeping the file, selection, and pending reads.
    ///
    /// # Errors
    ///
    /// Returns an error if the new canvas cannot be created.
    pub fn resize(&self) -> Result<(), JsValue> {
        self.state.borrow_mut().terminal = new_terminal()?;
        Ok(())
    }

    /// Handle one keyboard event and return whether the file should stay open.
    pub fn key(&self, event: KeyboardEvent) -> bool {
        let app = &mut self.state.borrow_mut().app;
        let input = InputEvent::from(event);
        let result = match app.key_mode {
            KeyMode::Normal => handle_normal_mode(app, input),
            KeyMode::Search => handle_search_mode(app, input),
        };
        matches!(result, HandleResult::Continue)
    }

    /// Render after input or resizing, then redraw when any requested data arrives.
    ///
    /// # Errors
    ///
    /// Returns an error if the terminal cannot draw the frame.
    pub fn draw(&self) -> Result<(), JsValue> {
        let mut state = self.state.borrow_mut();
        if let Some(read) = state.app.take_read() {
            let browser = Rc::downgrade(&self.state);
            wasm_bindgen_futures::spawn_local(async move {
                let result = read.await;
                if let Some(browser) = browser.upgrade() {
                    let mut state = browser.borrow_mut();
                    state.app.finish_read(result);
                    if let Err(error) = state.draw() {
                        web_sys::console::error_1(&error);
                    }
                }
            });
        }
        state.draw()
    }
}
