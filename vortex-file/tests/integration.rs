// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

#![expect(clippy::tests_outside_test_module)]

mod common;

mod integration {
    mod issue_12020_corrupt_row_count;
    mod issue_8819_footer_segment_oob;
    mod single_thread_runtime;
    mod test_write_table;
}
