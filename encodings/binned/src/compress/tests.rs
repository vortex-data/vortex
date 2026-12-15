// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

use vortex_error::VortexResult;

use super::check_residual_payload_len;

#[test]
fn residual_payload_limit_matches_u32_offsets_plus_slack() -> VortexResult<()> {
    check_residual_payload_len(0)?;
    check_residual_payload_len(16)?;
    #[cfg(target_pointer_width = "64")]
    {
        let max_len = (u32::MAX as usize) + 16;
        check_residual_payload_len(max_len)?;
        assert!(check_residual_payload_len(max_len + 1).is_err());
    }
    Ok(())
}
