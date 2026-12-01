//! Small statistics helpers.

/// Approximate quantile (`q` in 0..=1) of `f(v)` over a regular subsample
/// of `data` (at most ~256k values), using selection (O(n)).
pub fn quantile_by(data: &[f32], q: f32, f: impl Fn(f32) -> f32) -> f32 {
    const MAX_SAMPLES: usize = 1 << 18;
    let stride = data.len().div_ceil(MAX_SAMPLES).max(1);
    let mut s: Vec<f32> = data.iter().step_by(stride).map(|&v| f(v)).collect();
    if s.is_empty() {
        return 0.0;
    }
    let idx = ((s.len() - 1) as f32 * q.clamp(0.0, 1.0)).round() as usize;
    *s.select_nth_unstable_by(idx, f32::total_cmp).1
}

/// Median and robust spread (99 % quantile of `|v − median|`) of the
/// low-frequency layer; used by every method's low-frequency LUT.
pub fn median_spread(data: &[f32]) -> (f32, f32) {
    let median = quantile_by(data, 0.5, |v| v);
    let spread = quantile_by(data, 0.99, |v| (v - median).abs()).max(1e-6);
    (median, spread)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn quantile_simple() {
        let v: Vec<f32> = (0..101).map(|i| i as f32).collect();
        assert_eq!(quantile_by(&v, 0.5, |x| x), 50.0);
        assert_eq!(quantile_by(&v, 0.0, |x| x), 0.0);
        assert_eq!(quantile_by(&v, 1.0, |x| x), 100.0);
        assert_eq!(quantile_by(&v, 0.9, |x| -x), -10.0);
        assert_eq!(quantile_by(&[], 0.5, |x| x), 0.0);
    }
}
