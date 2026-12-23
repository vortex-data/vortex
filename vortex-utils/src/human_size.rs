// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! Human-readable formatting of byte counts.

use std::fmt;
use std::fmt::Display;
use std::fmt::Formatter;

const KILO: f64 = 1000.0;

/// Enough units for `u64::MAX` bytes, which is about 18.45 EB.
const UNITS: [&str; 7] = ["B", "kB", "MB", "GB", "TB", "PB", "EB"];

/// Displays a number of bytes in decimal (SI) units, such as `1.66 kB`.
///
/// The value has two decimal places, or none when it is a whole number of its unit.
#[derive(Debug, Clone, Copy)]
pub struct HumanSize(pub u64);

impl Display for HumanSize {
    fn fmt(&self, f: &mut Formatter<'_>) -> fmt::Result {
        let mut size = self.0 as f64;
        let mut unit = 0;
        while size >= KILO {
            size /= KILO;
            unit += 1;
        }
        let decimals = if size.fract() <= f64::EPSILON { 0 } else { 2 };
        write!(f, "{size:.decimals$} {}", UNITS[unit])
    }
}

#[cfg(test)]
mod tests {
    use super::HumanSize;

    #[test]
    fn formats_decimal_units() {
        for (bytes, expected) in [
            (0, "0 B"),
            (999, "999 B"),
            (1000, "1 kB"),
            (1660, "1.66 kB"),
            (999_999, "1000.00 kB"),
            (1_000_000, "1 MB"),
            (u64::MAX, "18.45 EB"),
        ] {
            assert_eq!(HumanSize(bytes).to_string(), expected);
        }
    }
}
