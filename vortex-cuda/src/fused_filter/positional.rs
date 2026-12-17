// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! A direct gather avoids decoding unselected rows at low selectivity. Delta
//! needs a prefix decode per live chunk, so it crosses over at a lower fraction.

pub(super) fn choose(selectivity: Option<f64>, delta: bool) -> bool {
    let cutoff = if delta { 0.005 } else { 0.075 };
    selectivity.is_some_and(|value| value <= cutoff)
}

#[cfg(test)]
mod tests {
    use super::choose;

    #[test]
    fn selectivity_gates_include_the_boundary() {
        assert!(!choose(None, false));
        assert!(choose(Some(0.075), false));
        assert!(!choose(Some(0.076), false));
        assert!(choose(Some(0.005), true));
        assert!(!choose(Some(0.006), true));
    }
}
