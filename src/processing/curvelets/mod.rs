//! **Curvelets** – second-generation curvelet transform (Candès & Donoho),
//! frequency-domain tight frame with **polar wedges**.
//!
//! * Scales: dyadic Meyer annuli in the Euclidean radius.
//! * Directions: equispaced in **angle** (rotation), parabolic scaling — the
//!   number of angles doubles every second scale towards fine scales
//!   (`width ≈ length²`).
//! * The finest scale is isotropic (wavelet-like), as in CurveLab's default:
//!   at the Nyquist scale directional wedges are poorly resolved and the band
//!   is dominated by noise anyway.
//!
//! Enhancement: per subband soft power-law gain, steered by the local
//! **envelope** of the coefficients (otherwise the oscillating tails of strong
//! edges are boosted into echo contours), S-curve on the coarse approximation —
//! cf. Starck, Murtagh, Candès & Donoho, "Gray and color image contrast
//! enhancement by the curvelet transform", IEEE TIP 2003.

use super::Tone;
use super::frame::{self, Band, Geometry, Radius};
use super::lut::{DetailLut, SCurve, level_gain};
use super::plane::Plane;

/// Upper limit for [`Params::scales`].
pub const MAX_SCALES: u32 = 6;
/// Allowed numbers of angles at the finest directional scale.
pub const ANGLE_CHOICES: [u32; 3] = [8, 16, 32];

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

/// Curvelet-specific parameters.
#[derive(Clone, Copy, PartialEq, Debug)]
pub struct Params {
    /// Number of detail scales (finest = isotropic).
    pub scales: u32,
    /// Angles (over 180°) at the finest directional scale; halved every
    /// second scale towards coarse scales, at least 4.
    pub angles: u32,
}

impl Default for Params {
    fn default() -> Self {
        Self {
            scales: 5,
            angles: 16,
        }
    }
}

/// Number of directions at scale `j` (0 = finest).
pub fn directions(j: usize, finest: u32) -> usize {
    match j {
        0 => 1,
        _ => ((finest as usize) >> ((j - 1) / 2)).max(4),
    }
}

/// Enhance the log-domain image `x`.
pub fn enhance(x: Plane, tone: &Tone, p: &Params) -> Plane {
    let scales = p.scales.clamp(2, MAX_SCALES) as usize;
    let windows = frame::multiscale_windows(scales, Radius::Euclid, Geometry::Angle, |j| {
        directions(j, p.angles)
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
