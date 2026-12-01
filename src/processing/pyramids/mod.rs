//! **Pyramids** – Laplacian pyramid (decimated, 2048 → 1024 → 512 …).
//!
//! 1. Laplacian pyramid with `levels` detail levels `L_0 … L_{levels−1}`
//!    and one low-pass residual.
//! 2. Detail levels: level gain (Sharpness) × soft power-law LUT; the finest
//!    level additionally gets a 5×5 high-boost filter.
//! 3. Low-pass residual: S-curve LUT (Contrast).
//! 4. Collapse the modified pyramid.

pub(super) mod laplacian;

use super::Tone;
use super::filters::high_boost_5x5;
use super::lut::{DetailLut, SCurve, level_gain};
use super::plane::Plane;
use laplacian::{collapse, laplacian_pyramid, max_levels};

/// Upper limit for [`Params::levels`].
pub const MAX_LEVELS: u32 = 9;

/// Gain per level at sharpness = 0.5. Index 0 = finest level (≈ 1–2 px,
/// mostly detector noise → held back); levels 1–2 match small inclusions
/// (≈ 2–8 px) and get the most boost; coarse levels stay low to limit halos.
/// Tuned on `images/DedMoroz.png` for small-defect visibility (see CLAUDE.md).
const LEVEL_GAINS: [f32; 4] = [1.8, 3.8, 3.4, 2.0];
/// Power-law exponent for detail compression (1 = linear).
const DETAIL_POWER: f32 = 0.5;
/// Linear zone of the power law, relative to the level scale.
const DETAIL_EPS: f32 = 0.03;

/// Pyramid-specific parameters.
#[derive(Clone, Copy, PartialEq, Debug)]
pub struct Params {
    /// Number of detail levels (residual = image size / 2^levels).
    /// Each level spans ~one octave coarser than the wavelet level with the
    /// same index → 6 pyramid levels ≈ 7 wavelet levels.
    pub levels: u32,
}

impl Default for Params {
    fn default() -> Self {
        Self { levels: 6 }
    }
}

/// Enhance the log-domain image `x`.
pub fn enhance(x: Plane, tone: &Tone, p: &Params) -> Plane {
    let levels = (p.levels as usize).min(max_levels(x.width, x.height));
    let mut pyr = laplacian_pyramid(x, levels);
    let (details, residual) = pyr.split_at_mut(levels);

    let lut = DetailLut::new(DETAIL_POWER, DETAIL_EPS);
    for (k, level) in details.iter_mut().enumerate() {
        lut.apply_robust(&mut level.data, level_gain(&LEVEL_GAINS, k, tone.sharpness));
        if k == 0 {
            let (w, h) = (level.width, level.height);
            high_boost_5x5(&mut level.data, w, h, 0.5 * tone.sharpness);
        }
    }
    SCurve::compress(&mut residual[0].data, tone.contrast);

    collapse(pyr)
}
