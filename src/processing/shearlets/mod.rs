//! **Shearlets** – cone-adapted discrete shearlet transform, frequency-domain
//! tight frame in the spirit of the Fast Finite Shearlet Transform
//! (Häuser & Steidl).
//!
//! * Scales: dyadic Meyer **squares** (max-norm radius) — the natural tiling
//!   of the Cartesian grid.
//! * Directions: **shears** instead of rotations, i.e. equispaced **slopes**
//!   `k / 2^s` on the horizontal cone `|ω₂| ≤ |ω₁|` and on the vertical cone;
//!   the elements on the diagonals join the two cones ("seam" elements).
//!   Shears map the integer grid onto itself, which is why shearlets have a
//!   faithful discrete theory while rotations (curvelets) do not.
//! * Parabolic scaling as for curvelets: shears double every second scale;
//!   the finest scale is isotropic (noise-dominated, see curvelets).

use super::Tone;
use super::frame::{self, Band, Geometry, Radius};
use super::lut::{DetailLut, SCurve, level_gain};
use super::plane::Plane;

/// Upper limit for [`Params::scales`].
pub const MAX_SCALES: u32 = 6;
/// Allowed numbers of shear directions at the finest directional scale.
pub const SHEAR_CHOICES: [u32; 3] = [8, 16, 32];

/// Gain per scale at sharpness = 0.5 (index 0 = finest, isotropic). Tuned on
/// `images/DedMoroz.png` to the same grain as the other methods (see CLAUDE.md).
const SCALE_GAINS: [f32; 6] = [1.8, 4.0, 3.8, 2.4, 1.4, 1.0];
/// Power-law exponent for detail compression (1 = linear).
const DETAIL_POWER: f32 = 0.5;
/// Linear zone of the power law, relative to the subband scale.
const DETAIL_EPS: f32 = 0.03;
/// Radius (coefficient-grid pixels) of the envelope that steers the gain
/// ([`DetailLut::apply_masked`]): suppresses echo contours of strong edges
/// (background ringing 6.2 → 3.7 on DedMoroz).
const MASK_RADIUS: usize = 12;

/// Shearlet-specific parameters.
#[derive(Clone, Copy, PartialEq, Debug)]
pub struct Params {
    /// Number of detail scales (finest = isotropic).
    pub scales: u32,
    /// Shear directions (both cones together) at the finest directional
    /// scale; halved every second scale towards coarse scales, at least 4.
    pub shears: u32,
}

impl Default for Params {
    fn default() -> Self {
        Self {
            scales: 5,
            shears: 16,
        }
    }
}

/// Enhance the log-domain image `x`.
pub fn enhance(x: Plane, tone: &Tone, p: &Params) -> Plane {
    let scales = p.scales.clamp(2, MAX_SCALES) as usize;
    // same parabolic direction count as curvelets; multiples of 4 so both
    // cones get the same number of shears
    let windows = frame::multiscale_windows(scales, Radius::Square, Geometry::Slope, |j| {
        super::curvelets::directions(j, p.shears)
    });
    let lut = DetailLut::new(DETAIL_POWER, DETAIL_EPS);
    frame::process(&x, &windows, |band, c| match band {
        Band::Low => SCurve::compress(&mut c.data, tone.contrast),
        Band::Detail { scale, .. } => {
            lut.apply_masked(
                c,
                level_gain(&SCALE_GAINS, scale, tone.sharpness),
                MASK_RADIUS,
            );
        }
    })
}
