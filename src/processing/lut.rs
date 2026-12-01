//! Lookup tables / transfer curves shared by the methods.
//!
//! * [`DetailLut`] – soft power law for detail layers: amplifies faint
//!   details more than strong edges (strong edges → less halo/ringing).
//!   In the Hessian method its argument is the local Hessian strength, so it
//!   acts as the band-wise *suppress function*.
//! * [`SCurve`] – S-shaped curve that compresses the low-frequency layer,
//!   i.e. the global dynamic range.
//! * [`level_gain`] – per-level gain from Sharpness.

use super::filters::max_abs_filter;
use super::plane::Plane;
use super::stats::{median_spread, quantile_by};

/// Quantile of |w| used as the robust scale of a detail layer.
pub const DETAIL_SCALE_Q: f32 = 0.995;
/// Steepness of the low-frequency S-curve.
pub const S_CURVE_K: f32 = 1.5;

/// Gain factor φ(t) for a detail coefficient with normalised magnitude
/// `t = |w| / s` (s = robust scale of the layer):
///
/// ```text
/// φ(t) = ((t² + ε²) / (1 + ε²)) ^ ((p − 1) / 2)
/// ```
///
/// φ(1) = 1, φ grows towards small t (capped at t≈ε so noise is not
/// amplified without bound) and decays for t > 1 when p < 1.
pub struct DetailLut {
    table: Vec<f32>,
    p: f32,
    eps2: f32,
}

impl DetailLut {
    const SIZE: usize = 16_384;
    const T_MAX: f32 = 16.0;
    const INV_STEP: f32 = Self::SIZE as f32 / Self::T_MAX;

    pub fn new(p: f32, eps: f32) -> Self {
        let eps2 = eps * eps;
        let table = (0..=Self::SIZE)
            .map(|i| Self::phi(i as f32 / Self::INV_STEP, p, eps2))
            .collect();
        Self { table, p, eps2 }
    }

    #[inline]
    fn phi(t: f32, p: f32, eps2: f32) -> f32 {
        ((t * t + eps2) / (1.0 + eps2)).powf((p - 1.0) * 0.5)
    }

    /// φ(t) via table with linear interpolation (`t ≥ 0`).
    #[inline]
    pub fn factor(&self, t: f32) -> f32 {
        if t >= Self::T_MAX {
            return Self::phi(t, self.p, self.eps2);
        }
        let x = t * Self::INV_STEP;
        let i = x as usize;
        let f = x - i as f32;
        self.table[i] + (self.table[i + 1] - self.table[i]) * f
    }

    /// In place: `w ← gain · w · φ(|w| / scale)`.
    pub fn apply(&self, layer: &mut [f32], gain: f32, scale: f32) {
        let inv = 1.0 / scale.max(1e-12);
        for w in layer {
            *w *= gain * self.factor(w.abs() * inv);
        }
    }

    /// Envelope-steered variant: `w ← gain · w · φ(env / scale)`, where
    /// `env` is the local maximum of |w| within `radius` (and the robust
    /// scale is that of |w|). Small coefficients next to a strong one — the
    /// oscillating tails of a strong edge in a directional frame — inherit
    /// its large envelope and are not boosted (no echo contours), while an
    /// isolated faint structure keeps the full gain.
    pub fn apply_masked(&self, layer: &mut Plane, gain: f32, radius: usize) {
        let scale = quantile_by(&layer.data, DETAIL_SCALE_Q, f32::abs).max(1e-6);
        let inv = 1.0 / scale;
        let env = max_abs_filter(&layer.data, layer.width, layer.height, radius);
        for (w, e) in layer.data.iter_mut().zip(env) {
            *w *= gain * self.factor(e * inv);
        }
    }

    /// [`apply`](Self::apply) with the layer's robust scale
    /// (the [`DETAIL_SCALE_Q`] quantile of |w|).
    pub fn apply_robust(&self, layer: &mut [f32], gain: f32) {
        let scale = quantile_by(layer, DETAIL_SCALE_Q, f32::abs).max(1e-6);
        self.apply(layer, gain, scale);
    }
}

/// S-curve for the low-frequency layer:
///
/// ```text
/// out = m + spread · contrast · tanh(k·u) / tanh(k),   u = (c − m) / spread
/// ```
///
/// Values near the median `m` are scaled by ≈ contrast·k/tanh(k);
/// extremes (far dark/bright regions) are compressed further.
#[derive(Clone, Copy, Debug)]
pub struct SCurve {
    pub median: f32,
    pub spread: f32,
    pub contrast: f32,
    pub k: f32,
}

impl SCurve {
    /// Compress a low-frequency layer in place: S-curve around its median,
    /// steepness [`S_CURVE_K`], amplitude `contrast`.
    pub fn compress(layer: &mut [f32], contrast: f32) {
        let (median, spread) = median_spread(layer);
        let curve = Self {
            median,
            spread,
            contrast: contrast.max(0.0),
            k: S_CURVE_K,
        };
        layer.iter_mut().for_each(|v| *v = curve.apply(*v));
    }

    #[inline]
    pub fn apply(&self, c: f32) -> f32 {
        let u = (c - self.median) / self.spread;
        self.median + self.spread * self.contrast * (self.k * u).tanh() / self.k.tanh()
    }
}

/// Gain of detail level `level` from a per-method gain table:
/// sharpness 0 → ×1, 0.5 → ×G, 1.0 → ×(2G−1). Levels beyond the table get ×1.
pub fn level_gain(gains: &[f32], level: usize, sharpness: f32) -> f32 {
    let g = gains.get(level).copied().unwrap_or(1.0);
    1.0 + (g - 1.0) * 2.0 * sharpness
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn detail_lut_matches_formula() {
        let lut = DetailLut::new(0.7, 0.03);
        for i in 0..2000 {
            let t = i as f32 * 0.01;
            let exact = DetailLut::phi(t, 0.7, 0.0009);
            let got = lut.factor(t);
            assert!((got - exact).abs() / exact < 2e-3, "t={t} {got} vs {exact}");
        }
        assert!((lut.factor(1.0) - 1.0).abs() < 1e-4);
    }

    #[test]
    fn detail_lut_linear_when_p_is_one() {
        let lut = DetailLut::new(1.0, 0.03);
        let mut v = vec![-3.0, -0.1, 0.0, 0.2, 5.0];
        lut.apply(&mut v, 2.0, 1.0);
        assert_eq!(v, vec![-6.0, -0.2, 0.0, 0.4, 10.0]);
    }

    #[test]
    fn s_curve_is_monotonic_and_centred() {
        let s = SCurve {
            median: 0.5,
            spread: 0.2,
            contrast: 0.3,
            k: 1.5,
        };
        assert!((s.apply(0.5) - 0.5).abs() < 1e-6);
        let mut prev = f32::MIN;
        for i in 0..100 {
            let v = s.apply(i as f32 / 100.0);
            assert!(v > prev);
            prev = v;
        }
    }

    #[test]
    fn level_gain_range() {
        let g = [3.0, 2.0];
        assert_eq!(level_gain(&g, 0, 0.0), 1.0);
        assert_eq!(level_gain(&g, 0, 0.5), 3.0);
        assert_eq!(level_gain(&g, 1, 1.0), 3.0);
        assert_eq!(level_gain(&g, 5, 1.0), 1.0);
    }
}
