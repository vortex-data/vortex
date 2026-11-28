// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

use vortex::VortexSessionDefault;
use vortex::array::IntoArray;
use vortex::array::arrays::BoolArray;
use vortex::array::arrays::DictArray;
use vortex::array::arrays::ListArray;
use vortex::array::arrays::PrimitiveArray;
use vortex::array::arrays::StructArray as VortexStructArray;
use vortex::array::arrays::VarBinArray;
use vortex::array::validity::Validity;
use vortex::buffer::buffer;

use super::*;

#[test]
fn values_preserve_struct_validity_and_distinguish_strings_from_null() -> VortexResult<()> {
    let array = VortexStructArray::try_from_iter_with_validity(
        [
            (
                "number",
                PrimitiveArray::from_option_iter([Some(1_i32), Some(2), None]).into_array(),
            ),
            (
                "text",
                VarBinArray::from(vec!["null", "hidden", ""]).into_array(),
            ),
        ],
        Validity::Array(BoolArray::from_iter([true, false, true]).into_array()),
    )?
    .into_array();
    let page = ValuePage::load(&array, 0, &VortexSession::default())?;
    assert_eq!(
        page.rows,
        vec![
            vec!["1", "\"null\""],
            vec!["null", "null"],
            vec!["null", "\"\""]
        ]
    );
    Ok(())
}

#[test]
fn values_render_nested_lists_and_long_strings() -> VortexResult<()> {
    let array = ListArray::try_new(
        buffer![1_i32, 2, 3].into_array(),
        buffer![0_i32, 2, 3].into_array(),
        Validity::NonNullable,
        &mut VortexSession::default().create_execution_ctx(),
    )?
    .into_array();
    let page = ValuePage::load(&array, 0, &VortexSession::default())?;
    assert_eq!(page.rows, vec![vec!["[1, 2]"], vec!["[3]"]]);
    let array = VarBinArray::from(vec!["界".repeat(5000)]).into_array();
    let page = ValuePage::load(&array, 0, &VortexSession::default())?;
    assert!(page.rows[0][0].ends_with('…'));
    Ok(())
}

#[test]
fn values_decode_dictionary_and_page_through_all_rows() -> VortexResult<()> {
    let array = DictArray::try_new(
        buffer![0_u8, 1, 0].into_array(),
        buffer![42_i32, 99].into_array(),
    )?
    .into_array();
    let session = VortexSession::default();
    let page = ValuePage::load(&array, 0, &session)?;
    assert_eq!(page.rows, vec![vec!["42"], vec!["99"], vec!["42"]]);
    let array = (0..250_i32)
        .collect::<vortex::buffer::Buffer<_>>()
        .into_array();
    let page = ValuePage::load(&array, 200, &session)?;
    assert_eq!(page.rows.len(), 50);
    assert_eq!(page.rows.first(), Some(&vec!["200".to_string()]));
    assert_eq!(page.rows.last(), Some(&vec!["249".to_string()]));
    Ok(())
}

#[test]
fn tree_selection_controls_which_array_is_previewed() -> VortexResult<()> {
    let array = VortexStructArray::from_fields(&[
        ("first", buffer![1_i32, 2].into_array()),
        ("second", buffer![3_i32, 4].into_array()),
    ])?
    .into_array();
    let mut state = ArrayState::default();
    state.load(&array, false);
    assert_eq!(state.nodes.len(), 3);
    state.move_vertical(true, 2, 0);
    state.view = ArrayView::Values;
    state.load_page(&VortexSession::default());
    let page = state
        .page()
        .ok_or_else(|| vortex::error::vortex_err!("Missing page"))?
        .map_err(|error| vortex::error::vortex_err!("{error}"))?;
    assert_eq!(page.rows, vec![vec!["3"], vec!["4"]]);
    state.move_vertical(true, u64::MAX, 0);
    assert_eq!(state.value_row, 1);
    state.load(&buffer![8_i32].into_array(), false);
    assert_eq!(state.value_row, 0);
    assert_eq!(state.nodes.len(), 1);
    Ok(())
}

#[test]
fn cell_text_escapes_controls_and_bounds_long_unicode_values() {
    assert_eq!(cell_text("hello\nworld\t\u{1b}"), "hello\\nworld\\t\\u{1b}");
    let text = cell_text("界".repeat(5000));
    assert_eq!(text.chars().count(), 4097);
    assert!(text.ends_with('…'));
}
