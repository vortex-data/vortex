// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

pub(super) fn row_count_label(rows: u64) -> String {
    for (scale, suffix) in [
        (1_000_000_000_000_000_000, "E"),
        (1_000_000_000_000_000, "P"),
        (1_000_000_000_000, "T"),
        (1_000_000_000, "B"),
        (1_000_000, "M"),
        (1_000, "k"),
    ] {
        if rows >= scale {
            return format!("{:.1}{suffix}", rows as f64 / scale as f64);
        }
    }
    rows.to_string()
}
