//! HessHist: Hessian-matrix weighted histogram and its transfer function
//! (after Fan et al., "HessHist: A Hessian-matrix weighted histogram for
//! image contrast enhancement", IET Image Processing 16(7), 2022).
//!
//! Every pixel votes into the intensity histogram with a weight from the
//! *suppress function* of its multi-scale Hessian feature strength `t`:
//! smooth regions (low `t`) vote fully, strong texture/edges are
//! suppressed. The (clip-limited) cumulative distribution of this histogram
//! is the intensity transfer function: intensity ranges that are large and
//! smooth — where contrast is usually low — get more output range, while
//! already high-contrast texture is not stretched further.

/// Suppress function `w(t) = 1 / (1 + (t / t0)²)` (1 = smooth, → 0 = strong feature).
#[inline]
pub fn suppress(t: f32, t0: f32) -> f32 {
    let u = t / t0;
    1.0 / (1.0 + u * u)
}

/// Clip-limited, Hessian-weighted cumulative histogram.
pub struct HessHist {
    lo: f32,
    inv_step: f32,
    /// CDF at the bin edges, `bins + 1` entries, 0 … 1.
    cdf: Vec<f32>,
}

impl HessHist {
    /// `clip` limits every bin to `clip × mean bin` (excess is spread evenly,
    /// as in CLAHE) so a large flat background cannot take all the range.
    pub fn new(values: &[f32], weights: &[f32], bins: usize, clip: f32) -> Self {
        assert_eq!(values.len(), weights.len());
        let bins = bins.max(2);
        let (lo, hi) = values
            .iter()
            .fold((f32::MAX, f32::MIN), |(a, b), &v| (a.min(v), b.max(v)));
        let (lo, hi) = if values.is_empty() || hi <= lo {
            (0.0, 1.0)
        } else {
            (lo, hi)
        };
        let inv_step = bins as f32 / (hi - lo);
        let mut hist = vec![0.0f64; bins];
        for (&v, &w) in values.iter().zip(weights) {
            let i = (((v - lo) * inv_step) as usize).min(bins - 1);
            hist[i] += f64::from(w);
        }
        let total: f64 = hist.iter().sum();
        if total <= 0.0 {
            hist.fill(1.0);
        } else {
            let limit = f64::from(clip.max(1.0)) * total / bins as f64;
            for _ in 0..8 {
                let excess: f64 = hist.iter().map(|&c| (c - limit).max(0.0)).sum();
                if excess <= total * 1e-6 {
                    break;
                }
                let share = excess / bins as f64;
                for c in &mut hist {
                    *c = c.min(limit) + share;
                }
            }
        }
        let mut cdf = Vec::with_capacity(bins + 1);
        let mut acc = 0.0f64;
        cdf.push(0.0);
        for c in &hist {
            acc += c;
            cdf.push(acc as f32);
        }
        let norm = 1.0 / acc.max(1e-30) as f32;
        for c in &mut cdf {
            *c *= norm;
        }
        Self { lo, inv_step, cdf }
    }

    /// Transfer function (CDF, linearly interpolated between bin edges), 0 … 1.
    #[inline]
    pub fn map(&self, v: f32) -> f32 {
        let bins = self.cdf.len() - 1;
        let x = ((v - self.lo) * self.inv_step).clamp(0.0, bins as f32);
        let i = (x as usize).min(bins - 1);
        let f = x - i as f32;
        self.cdf[i] + (self.cdf[i + 1] - self.cdf[i]) * f
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn uniform_data_gives_identity() {
        let v: Vec<f32> = (0..10_000).map(|i| i as f32 / 9999.0).collect();
        let w = vec![1.0; v.len()];
        let h = HessHist::new(&v, &w, 256, 100.0);
        for t in [0.0, 0.25, 0.5, 0.9, 1.0] {
            assert!((h.map(t) - t).abs() < 0.01, "{t} → {}", h.map(t));
        }
    }

    #[test]
    fn transfer_is_monotonic_and_bounded() {
        let v: Vec<f32> = (0..5000).map(|i| ((i * 37) % 101) as f32 * 0.01).collect();
        let w: Vec<f32> = v.iter().map(|&x| suppress(x, 0.3)).collect();
        let h = HessHist::new(&v, &w, 64, 3.0);
        let mut prev = -1.0;
        for i in 0..=200 {
            let y = h.map(-0.5 + i as f32 * 0.01);
            assert!((0.0..=1.0).contains(&y) && y >= prev);
            prev = y;
        }
    }

    #[test]
    fn suppressed_pixels_get_less_range() {
        // two equal populations: 0.2 (smooth, weight 1) and 0.8 (texture, weight ≈ 0)
        let mut v = vec![0.2f32; 1000];
        v.extend(vec![0.8f32; 1000]);
        let mut w = vec![1.0f32; 1000];
        w.extend(vec![0.01f32; 1000]);
        let h = HessHist::new(&v, &w, 100, 1000.0);
        // nearly the whole CDF jump belongs to the smooth population
        assert!(h.map(0.5) > 0.95);
    }

    #[test]
    fn clip_limits_dominant_bin() {
        let mut v = vec![0.5f32; 9000];
        v.extend((0..1000).map(|i| i as f32 / 999.0));
        let w = vec![1.0; v.len()];
        let unclipped = HessHist::new(&v, &w, 100, 1000.0);
        let clipped = HessHist::new(&v, &w, 100, 2.0);
        let jump = |h: &HessHist| h.map(0.51) - h.map(0.49);
        assert!(jump(&clipped) < 0.5 * jump(&unclipped));
    }
}
