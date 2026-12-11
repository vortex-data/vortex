// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

use std::ops::Range;

use vortex_array::arrays::VarBinViewArray;

use crate::is_sorted::IsSortedOptions;

pub(super) fn check_varbinview_sorted(
    array: &VarBinViewArray,
    valid_rows: Range<usize>,
    options: &IsSortedOptions,
) -> bool {
    let views = array.views();
    let buffers = array
        .data_buffers()
        .iter()
        .map(|b| b.as_host())
        .collect::<Vec<_>>();
    let iter = views[valid_rows].iter().map(|view| {
        if view.is_inlined() {
            view.as_inlined().value()
        } else {
            let view_ref = view.as_view();
            &buffers[view_ref.buffer_index as usize][view_ref.as_range()]
        }
    });

    options.is_sorted(iter)
}
