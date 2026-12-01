//! **Wavelets** – stationary (undecimated, "à trous") wavelet transform.
//!
//! 1. Decomposition into `levels` full-resolution detail layers
//!    (scales 1, 2, 4 … 2^(levels−1) px) and one approximation layer.
//! 2. Detail layers: level gain (Sharpness) × soft power-law LUT; the finest
//!    layer additionally gets a 5×5 high-boost filter.
//! 3. Approximation layer: S-curve LUT (Contrast).
//! 4. Reconstruction = S(approximation) + Σ modified details.

mod swt;

pub use swt::Wavelet;

use super::Tone;
use super::filters::high_boost_5x5;
use super::lut::{DetailLut, SCurve, level_gain};
use super::plane::Plane;
use swt::smooth;

/// Upper limit for [`Params::levels`].
pub const MAX_LEVELS: u32 = 10;

/// Gain per level at sharpness = 0.5. Index 0 = finest layer (1 px scale,
/// mostly detector noise → held back); layers 1–3 (2–8 px) match small
/// inclusions and get the most boost; coarse layers stay ≈1 to avoid wide
/// halos. Tuned on `images/DedMoroz.png` for small-defect visibility.
const LEVEL_GAINS: [f32; 6] = [1.3, 3.0, 3.4, 2.8, 1.6, 1.0];
/// Power-law exponent for detail compression (1 = linear).
const DETAIL_POWER: f32 = 0.6;
/// Linear zone of the power law, relative to the layer scale.
const DETAIL_EPS: f32 = 0.03;

/// Wavelet-specific parameters.
#[derive(Clone, Copy, PartialEq, Debug)]
pub struct Params {
    pub wavelet: Wavelet,
    /// Number of detail layers (largest scale = 2^(levels−1) px).
    pub levels: u32,
}

impl Default for Params {
    fn default() -> Self {
        Self {
            wavelet: Wavelet::default(),
            levels: 7,
        }
    }
}

/// Enhance the log-domain image `x`.
pub fn enhance(x: Plane, tone: &Tone, p: &Params) -> Plane {
    let Plane {
        width: w,
        height: h,
        data: mut approx,
    } = x;
    let n = w * h;
    let mut next = vec![0.0f32; n];
    let mut detail = vec![0.0f32; n];
    let mut tmp = vec![0.0f32; n];
    let mut acc = vec![0.0f32; n];

    let kernel = p.wavelet.smoothing_kernel();
    let lut = DetailLut::new(DETAIL_POWER, DETAIL_EPS);

    // Decompose and process each detail layer on the fly (one layer in memory).
    for level in 0..p.levels.min(MAX_LEVELS) as usize {
        smooth(&approx, &mut next, &mut tmp, w, h, &kernel, 1 << level);
        for ((d, &a), &b) in detail.iter_mut().zip(&approx).zip(&next) {
            *d = a - b;
        }

        lut.apply_robust(&mut detail, level_gain(&LEVEL_GAINS, level, tone.sharpness));
        if level == 0 {
            high_boost_5x5(&mut detail, w, h, 0.5 * tone.sharpness);
        }

        acc.iter_mut().zip(&detail).for_each(|(a, &d)| *a += d);
        std::mem::swap(&mut approx, &mut next);
    }

    SCurve::compress(&mut approx, tone.contrast);
    acc.iter_mut().zip(&approx).for_each(|(a, &lf)| *a += lf);

    Plane::new(w, h, acc)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn decomposition_reconstructs_exactly() {
        // With unit gains and an identity curve, c_L + Σ w_j == x.
        let (w, h) = (37, 23);
        let x: Vec<f32> = (0..w * h)
            .map(|i| ((i * 7919) % 101) as f32 / 101.0)
            .collect();
        for wv in Wavelet::ALL {
            let k = wv.smoothing_kernel();
            let mut c = x.clone();
            let mut next = vec![0.0; w * h];
            let mut tmp = vec![0.0; w * h];
            let mut acc = vec![0.0f32; w * h];
            for level in 0..6 {
                smooth(&c, &mut next, &mut tmp, w, h, &k, 1 << level);
                for i in 0..w * h {
                    acc[i] += c[i] - next[i];
                }
                std::mem::swap(&mut c, &mut next);
            }
            for i in 0..w * h {
                assert!((acc[i] + c[i] - x[i]).abs() < 1e-5);
            }
        }
    }
}
