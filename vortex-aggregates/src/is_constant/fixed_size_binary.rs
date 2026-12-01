// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

use vortex_array::arrays::FixedSizeBinaryArray;
use vortex_array::arrays::fixed_size_binary::FixedSizeBinaryArrayExt;

/// Whether every value of an all-valid fixed-size binary array has the same bytes.
pub(super) fn check_fixed_size_binary_constant(array: &FixedSizeBinaryArray) -> bool {
    let width = array.byte_width() as usize;
    // Every zero-width value is empty, so all of them are equal.
    if width == 0 {
        return true;
    }

    let values = array.values();
    match values.as_slice().split_at_checked(width) {
        Some((first, rest)) => rest.chunks_exact(width).all(|value| value == first),
        // An array with no rows is trivially constant.
        None => true,
    }
}

#[cfg(test)]
mod tests {
    use std::sync::LazyLock;

    use rstest::rstest;
    use vortex_array::IntoArray;
    use vortex_array::VortexSessionExecute;
    use vortex_array::arrays::FixedSizeBinaryArray;
    use vortex_error::VortexResult;
    use vortex_session::VortexSession;

    use crate::is_constant::is_constant;

    static SESSION: LazyLock<VortexSession> = LazyLock::new(|| {
        let session = VortexSession::empty();
        crate::initialize(&session);
        session
    });

    #[rstest]
    #[case::equal_values(FixedSizeBinaryArray::from_iter([b"ab"; 3], 2), true)]
    #[case::values_differ(FixedSizeBinaryArray::from_iter([b"ab", b"ab", b"ac"], 2), false)]
    #[case::zero_width(FixedSizeBinaryArray::from_iter([[0u8; 0]; 3], 0), true)]
    fn compares_whole_values(
        #[case] array: FixedSizeBinaryArray,
        #[case] expected: bool,
    ) -> VortexResult<()> {
        let mut ctx = SESSION.create_execution_ctx();
        assert_eq!(is_constant(&array.into_array(), &mut ctx)?, expected);
        Ok(())
    }
}
