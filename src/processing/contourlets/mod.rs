//! **Contourlets** – Laplacian pyramid + directional filter bank (Do & Vetterli),
//! here in the non-subsampled-direction variant used for enhancement (NSCT,
//! da Cunha, Zhou & Do 2006).
//!
//! * Multiscale stage: the same decimated Laplacian pyramid as the
//!   [`pyramids`](super::pyramids) method — contourlets are "pyramids plus
//!   directions", built directly in the discrete domain.
//! * Directional stage: every band-pass level `L_k` is split into
//!   `2^l` wedge-shaped subbands with equispaced **slopes** (the frequency
//!   partition of the Bamberger–Smith directional filter bank). The DFB is
//!   realised as an idealised, smooth frequency-domain filter bank on each
//!   level's own grid, without directional subsampling → no aliasing when
//!   coefficients are modified.
//! * More directions on fine levels (doubling every second level, as in the
//!   usual contourlet configurations); the finest level is undirected.

use super::Tone;
use super::filters::high_boost_5x5;
use super::frame::{self, Geometry};
use super::lut::{DetailLut, SCurve, level_gain};
use super::plane::Plane;
use super::pyramids::laplacian::{collapse, laplacian_pyramid, max_levels};

/// Upper limit for [`Params::levels`].
pub const MAX_LEVELS: u32 = 8;
/// Allowed numbers of directions at the finest directional level.
pub const DIRECTION_CHOICES: [u32; 3] = [8, 16, 32];

/// Gain per level at sharpness = 0.5 (index 0 = finest, undirected). Tuned on
/// `images/DedMoroz.png` to the same grain as the other methods (see CLAUDE.md).
const LEVEL_GAINS: [f32; 4] = [2.0, 4.0, 3.4, 1.8];
/// Power-law exponent for detail compression (1 = linear).
const DETAIL_POWER: f32 = 0.5;
/// Linear zone of the power law, relative to the subband scale.
const DETAIL_EPS: f32 = 0.03;

/// Contourlet-specific parameters.
#[derive(Clone, Copy, PartialEq, Debug)]
pub struct Params {
    /// Laplacian pyramid levels.
    pub levels: u32,
    /// Directions at the finest directional level (level 1); halved every
    /// second level towards coarse levels, at least 4.
    pub directions: u32,
}

impl Default for Params {
    fn default() -> Self {
        Self {
            levels: 6,
            directions: 16,
        }
    }
}

/// Enhance the log-domain image `x`.
pub fn enhance(x: Plane, tone: &Tone, p: &Params) -> Plane {
    let levels = (p.levels.min(MAX_LEVELS) as usize).min(max_levels(x.width, x.height));
    let mut pyr = laplacian_pyramid(x, levels);
    let (details, residual) = pyr.split_at_mut(levels);
    let lut = DetailLut::new(DETAIL_POWER, DETAIL_EPS);

    for (k, level) in details.iter_mut().enumerate() {
        let gain = level_gain(&LEVEL_GAINS, k, tone.sharpness);
        let directions = super::curvelets::directions(k, p.directions);
        if directions == 1 {
            lut.apply_robust(&mut level.data, gain);
            let (w, h) = (level.width, level.height);
            high_boost_5x5(&mut level.data, w, h, 0.5 * tone.sharpness);
        } else {
            let windows = frame::directional_windows(Geometry::Slope, directions);
            *level = frame::process(level, &windows, |_, c| lut.apply_robust(&mut c.data, gain));
        }
    }
    SCurve::compress(&mut residual[0].data, tone.contrast);
    collapse(pyr)
}
