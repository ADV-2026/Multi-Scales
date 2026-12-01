//! **Hessian** – Hessian-steered Gaussian scale space + HessHist tone mapping.
//!
//! 1. Gaussian scale space at full resolution: `G_0 = x`,
//!    `G_{k+1} = g_{σ_k} * x`, σ_k = 2^k (1, 2, 4 … px). Detail bands
//!    `D_k = G_k − G_{k+1}` (difference of Gaussians); `x = G_N + Σ D_k`
//!    exactly (telescoping sum).
//! 2. Per band, the scale-normalised Hessian strength `R_k = σ_k²·‖H(G_{k+1})‖`
//!    is averaged over a (3σ_k)² box (`E_k`) and divided by its robust scale
//!    → `t_k`. Band gain = `g_k · φ(t_k)`; φ (soft power law) acts as a
//!    suppress function: smooth, low-contrast regions are amplified more,
//!    strong edges/texture are restrained → little halo, no ringing.
//! 3. Low frequencies: **HessHist** – the base `G_N` is mapped through the
//!    CDF of a clip-limited histogram in which every pixel is weighted by the
//!    suppress function of the feature image `FI = max_k t_k`.
//!    Contrast blends linear base ↔ HessHist mapping.
//! 4. Sum base + enhanced bands.

mod gauss;
mod hesshist;
mod strength;

use super::Tone;
use super::lut::{DetailLut, level_gain};
use super::plane::Plane;
use super::stats::{median_spread, quantile_by};
use gauss::{box_mean, gaussian};
use hesshist::{HessHist, suppress};
use strength::hessian_strength;

/// Upper limit for [`Params::scales`] (σ up to 512 px).
pub const MAX_SCALES: u32 = 10;

/// Gain per band at sharpness = 0.5. Index 0 = finest band (σ 0 → 1, mostly
/// noise → held back); bands 1–3 match small inclusions and get the most
/// boost. Tuned on `images/DedMoroz.png` for small-defect visibility.
const BAND_GAINS: [f32; 7] = [1.5, 3.8, 4.2, 3.4, 2.2, 1.4, 1.0];
/// Exponent of the Hessian suppress function φ (1 = no suppression).
const DETAIL_POWER: f32 = 0.5;
/// Linear zone of φ relative to the band scale (caps noise amplification).
const DETAIL_EPS: f32 = 0.05;
/// Quantile of the local Hessian energy used as the robust band scale.
const DETAIL_SCALE_Q: f32 = 0.995;
/// Feature strength at which a pixel's HessHist vote is halved.
const HIST_T0: f32 = 0.5;
/// HessHist clip limit (× mean bin).
const HIST_CLIP: f32 = 4.0;
/// Histogram bins.
const HIST_BINS: usize = 1024;
/// Output amplitude of the HessHist term, relative to the base spread.
const HIST_AMOUNT: f32 = 0.3;

/// Hessian-specific parameters.
#[derive(Clone, Copy, PartialEq, Debug)]
pub struct Params {
    /// Number of Hessian scales / detail bands (σ = 1 … 2^(scales−1) px).
    pub scales: u32,
}

impl Default for Params {
    fn default() -> Self {
        Self { scales: 6 }
    }
}

/// Gaussian scale-space decomposition: calls `band(k, σ_k, fine, coarse)` for
/// every scale and returns the base `G_N`.
fn scale_space(x: Plane, scales: usize, mut band: impl FnMut(usize, f32, &Plane, &Plane)) -> Plane {
    let mut fine = x;
    let mut prev_sigma = 0.0f32;
    for k in 0..scales {
        let sigma = (1u32 << k) as f32;
        // incremental blur: σ_k² = σ_{k−1}² + Δ²
        let coarse = gaussian(&fine, (sigma * sigma - prev_sigma * prev_sigma).sqrt());
        band(k, sigma, &fine, &coarse);
        fine = coarse;
        prev_sigma = sigma;
    }
    fine
}

/// Enhance the log-domain image `x`.
pub fn enhance(x: Plane, tone: &Tone, p: &Params) -> Plane {
    let (w, h) = (x.width, x.height);
    let n = w * h;

    // Hessian-steered detail bands
    let phi = DetailLut::new(DETAIL_POWER, DETAIL_EPS);
    let mut detail = vec![0.0f32; n];
    let mut feature = vec![0.0f32; n];
    let scales = p.scales.clamp(1, MAX_SCALES) as usize;
    let base = scale_space(x, scales, |k, sigma, fine, coarse| {
        let r = Plane::new(w, h, hessian_strength(coarse, sigma));
        let energy = box_mean(&r, (1.5 * sigma).round() as usize).data;
        let inv_scale = 1.0 / quantile_by(&energy, DETAIL_SCALE_Q, |v| v).max(1e-9);
        let gain = level_gain(&BAND_GAINS, k, tone.sharpness);
        for (i, &e) in energy.iter().enumerate() {
            let t = e * inv_scale;
            detail[i] += gain * phi.factor(t) * (fine.data[i] - coarse.data[i]);
            feature[i] = feature[i].max(t);
        }
    })
    .data;

    // HessHist on the base
    let weights: Vec<f32> = feature.into_iter().map(|t| suppress(t, HIST_T0)).collect();
    let hist = HessHist::new(&base, &weights, HIST_BINS, HIST_CLIP);
    drop(weights);
    let (median, spread) = median_spread(&base);
    let c = tone.contrast.clamp(0.0, 1.0);
    let hist_amp = HIST_AMOUNT * (1.0 - c) * spread;
    let t_med = hist.map(median);

    let out = base
        .iter()
        .zip(&detail)
        .map(|(&b, &d)| median + c * (b - median) + hist_amp * (hist.map(b) - t_med) + d)
        .collect();
    Plane::new(w, h, out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn scale_space_reconstructs_exactly() {
        // base + Σ bands == x for any number of scales and odd sizes
        let (w, h) = (37, 23);
        let x: Vec<f32> = (0..w * h)
            .map(|i| ((i * 7919) % 101) as f32 / 100.0)
            .collect();
        let mut sum = vec![0.0f32; w * h];
        let base = scale_space(Plane::new(w, h, x.clone()), 7, |_, _, fine, coarse| {
            for ((s, f), c) in sum.iter_mut().zip(&fine.data).zip(&coarse.data) {
                *s += f - c;
            }
        });
        for ((s, b), v) in sum.iter().zip(&base.data).zip(&x) {
            assert!((s + b - v).abs() < 1e-5);
        }
    }
}
