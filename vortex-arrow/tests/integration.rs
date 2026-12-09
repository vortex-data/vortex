// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

#![expect(clippy::tests_outside_test_module)]

mod integration {
    mod canonical;
    mod fixed_size_binary;
    mod fixed_size_list;
    mod vortex_id;
}
