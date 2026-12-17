// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! Device-aware geometry for kernels with variable work per row.

use std::sync::LazyLock;

use parking_lot::Mutex;
use vortex::error::VortexResult;
use vortex::error::vortex_ensure;
use vortex::error::vortex_err;
use vortex_cuda_driver::CudaContext;
use vortex_cuda_driver::LaunchConfig;
use vortex_cuda_driver::sys::CUdevice_attribute;

static DEVICE_SMS: LazyLock<Mutex<Vec<(usize, u32)>>> = LazyLock::new(Mutex::default);
// Static scalar storage outlives the launch builder's borrowed device arguments.
static ROWS_PER_THREAD: [u32; 6] = [1, 2, 4, 8, 16, 32];

pub(crate) fn device_sms(context: &CudaContext) -> VortexResult<u32> {
    let mut devices = DEVICE_SMS.lock();
    if let Some((_, sms)) = devices
        .iter()
        .find(|(ordinal, _)| *ordinal == context.ordinal())
    {
        return Ok(*sms);
    }
    let sms = u32::try_from(
        context
            .attribute(CUdevice_attribute::CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT)
            .map_err(|e| vortex_err!("CUDA SM count: {e}"))?,
    )?;
    vortex_ensure!(sms > 0, "CUDA device reports zero SMs");
    devices.push((context.ordinal(), sms));
    Ok(sms)
}

pub(crate) fn launch_shape(len: usize, sms: u32) -> VortexResult<(LaunchConfig, &'static u32)> {
    vortex_ensure!(sms > 0, "string launch requires a nonzero SM count");
    // Two-warp blocks: expose up to 32 blocks/SM (64 warps), subject to the row count.
    // Large columns retain exactly the old block size, row grouping and work per thread.
    let floor = u64::from(sms) * 32;
    let rows = ROWS_PER_THREAD
        .iter()
        .rev()
        .find(|&&rows| len.div_ceil(64 * rows as usize) as u64 >= floor)
        .unwrap_or(&ROWS_PER_THREAD[0]);
    Ok((
        LaunchConfig {
            grid_dim: (u32::try_from(len.div_ceil(64 * *rows as usize))?, 1, 1),
            block_dim: (64, 1, 1),
            shared_mem_bytes: 0,
        },
        rows,
    ))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn string_launch_shape_covers_device_and_preserves_large_inputs() -> VortexResult<()> {
        for sms in [1, 16, 80, 188, 256] {
            for len in [
                0, 1, 63, 64, 65, 2047, 2048, 2049, 100_000, 2_000_000, 16_777_216,
            ] {
                let (cfg, rows) = launch_shape(len, sms)?;
                assert_eq!(cfg.block_dim, (64, 1, 1));
                assert!((1..=32).contains(rows));
                let covered = cfg.grid_dim.0 as usize * 64 * *rows as usize;
                assert!(covered >= len);
                assert!(len == 0 || covered - len < 64 * *rows as usize);
                if len == 100_000 {
                    assert!(cfg.grid_dim.0 >= sms);
                }
                let (again, again_rows) = launch_shape(len, sms)?;
                assert_eq!(cfg.grid_dim, again.grid_dim);
                assert_eq!(rows, again_rows);
            }
        }
        let (cfg, rows) = launch_shape(100_000, 188)?;
        assert_eq!((cfg.grid_dim.0, *rows), (1563, 1));
        let (cfg, rows) = launch_shape(2_000_000, 188)?;
        assert_eq!((cfg.grid_dim.0, *rows), (7813, 4));
        let (cfg, rows) = launch_shape(16_777_216, 188)?;
        assert_eq!((cfg.grid_dim.0, *rows), (8192, 32));
        assert!(launch_shape(1, 0).is_err());
        assert!(launch_shape(usize::MAX, 1).is_err());
        Ok(())
    }
}
