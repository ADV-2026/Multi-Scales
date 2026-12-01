//! Multiscale contrast enhancement – three methods behind one interface
//! (pure Rust, no GUI / IO dependencies, so it is unit-testable and runs
//! identically on WASM).
//!
//! Every method shares the same frame:
//!
//! 1. `x = ln(v)`, normalised to ≈0..1 with the 0.1 / 99.9 % percentiles
//!    (X-ray attenuation is exponential; in log space detail contrast is the
//!    same in dark and bright regions).
//! 2. **Method**: decompose into detail layers + low-frequency layer, boost
//!    details (Sharpness), compress the low frequencies (Contrast), reconstruct.
//!    Isotropic: [`pyramids`], [`wavelets`], [`hessian`];
//!    directional (via the frequency-domain [`frame`]): [`curvelets`],
//!    [`contourlets`], [`shearlets`].
//! 3. Normalise to 0..65535 (0.5 / 99.5 % percentiles), gamma LUT for
//!    Brightness.

pub mod contourlets;
pub mod curvelets;
pub mod fft;
pub mod filters;
pub mod frame;
pub mod hessian;
pub mod lut;
pub mod plane;
pub mod pyramids;
pub mod shearlets;
pub mod stats;
pub mod wavelets;

use crate::image16::Image16;
use plane::Plane;
use stats::quantile_by;

/// The common sliders, interpreted the same way by every method.
#[derive(Clone, Copy, PartialEq, Debug)]
pub struct Tone {
    /// −1 … 1, 0 = neutral (default −0.2: slightly darker, the enhanced
    /// images are otherwise rather bright). Output gamma 2^(−1.5·brightness).
    pub brightness: f32,
    /// 0 … 1: fraction of the global (low-frequency) contrast kept.
    pub contrast: f32,
    /// 0 … 1: detail amplification; 0 = no detail boost.
    pub sharpness: f32,
}

impl Default for Tone {
    fn default() -> Self {
        Self {
            brightness: -0.2,
            contrast: 0.35,
            sharpness: 0.5,
        }
    }
}

/// What a viewer side shows.
#[derive(Clone, Copy, PartialEq, Eq, Debug, Default, Hash)]
pub enum Method {
    /// No filter: the original image with a plain linear window.
    #[default]
    Original,
    Pyramids,
    Wavelets,
    Hessian,
    Curvelets,
    Contourlets,
    Shearlets,
}

impl Method {
    pub const ALL: [Self; 7] = [
        Self::Original,
        Self::Pyramids,
        Self::Wavelets,
        Self::Hessian,
        Self::Curvelets,
        Self::Contourlets,
        Self::Shearlets,
    ];

    /// Directional (multiscale + multidirectional) method?
    pub fn is_directional(self) -> bool {
        matches!(self, Self::Curvelets | Self::Contourlets | Self::Shearlets)
    }

    pub fn label(self) -> &'static str {
        match self {
            Self::Original => "No filter (original)",
            Self::Pyramids => "Pyramids",
            Self::Wavelets => "Wavelets",
            Self::Hessian => "Hessian",
            Self::Curvelets => "Curvelets",
            Self::Contourlets => "Contourlets",
            Self::Shearlets => "Shearlets",
        }
    }

    /// Short name for viewer badges.
    pub fn short_label(self) -> &'static str {
        match self {
            Self::Original => "Original",
            other => other.label(),
        }
    }

    pub fn description(self) -> &'static str {
        match self {
            Self::Original => "Linear window over 0.1 … 99.9 % of the values.",
            Self::Pyramids => {
                "Laplacian pyramid (PyrDown/PyrUp, decimated 2048 → 1024 → …).\n\
                 Details: gain × power-law LUT (+ 5×5 high-boost on level 0).\n\
                 Residual: S-curve LUT."
            }
            Self::Wavelets => {
                "Stationary (à trous) wavelet transform, full resolution.\n\
                 Details: gain × power-law LUT (+ 5×5 high-boost on level 0).\n\
                 Approximation: S-curve LUT."
            }
            Self::Hessian => {
                "Gaussian scale space (DoG bands); band gain steered by the\n\
                 local Hessian strength. Low frequencies: HessHist\n\
                 (Hessian-weighted histogram equalisation)."
            }
            Self::Curvelets => {
                "Frequency-domain curvelet frame: polar wedges, directions\n\
                 equispaced in angle (rotation), parabolic scaling.\n\
                 Gain × power-law LUT per wedge; S-curve on the coarse scale."
            }
            Self::Contourlets => {
                "Laplacian pyramid + directional filter bank (wedges with\n\
                 equispaced slopes on each pyramid level, non-subsampled).\n\
                 Gain × power-law LUT per wedge; S-curve on the residual."
            }
            Self::Shearlets => {
                "Cone-adapted shearlet frame: concentric squares, directions\n\
                 by shearing (equispaced slopes), parabolic scaling.\n\
                 Gain × power-law LUT per wedge; S-curve on the coarse scale."
            }
        }
    }
}

impl std::fmt::Display for Method {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.label())
    }
}

/// A fully specified enhancement: one method with its own parameters.
#[derive(Clone, Copy, PartialEq, Debug)]
pub enum Filter {
    Pyramids(pyramids::Params),
    Wavelets(wavelets::Params),
    Hessian(hessian::Params),
    Curvelets(curvelets::Params),
    Contourlets(contourlets::Params),
    Shearlets(shearlets::Params),
}

/// Everything one viewer side is configured with. Each method keeps its own
/// parameters, so switching method back and forth does not lose them.
#[derive(Clone, PartialEq, Debug, Default)]
pub struct Settings {
    pub method: Method,
    pub tone: Tone,
    pub pyramids: pyramids::Params,
    pub wavelets: wavelets::Params,
    pub hessian: hessian::Params,
    pub curvelets: curvelets::Params,
    pub contourlets: contourlets::Params,
    pub shearlets: shearlets::Params,
}

impl Settings {
    pub fn with_method(method: Method) -> Self {
        Self {
            method,
            ..Self::default()
        }
    }

    /// The job to run, or `None` for [`Method::Original`]. Only the selected
    /// method's parameters are part of it, so editing a hidden method's
    /// parameters never triggers re-processing.
    pub fn job(&self) -> Option<Job> {
        let filter = match self.method {
            Method::Original => return None,
            Method::Pyramids => Filter::Pyramids(self.pyramids),
            Method::Wavelets => Filter::Wavelets(self.wavelets),
            Method::Hessian => Filter::Hessian(self.hessian),
            Method::Curvelets => Filter::Curvelets(self.curvelets),
            Method::Contourlets => Filter::Contourlets(self.contourlets),
            Method::Shearlets => Filter::Shearlets(self.shearlets),
        };
        Some(Job {
            tone: self.tone,
            filter,
        })
    }

    /// Reset the common sliders and the current method's parameters.
    pub fn reset_current(&mut self) {
        self.tone = Tone::default();
        match self.method {
            Method::Original => {}
            Method::Pyramids => self.pyramids = Default::default(),
            Method::Wavelets => self.wavelets = Default::default(),
            Method::Hessian => self.hessian = Default::default(),
            Method::Curvelets => self.curvelets = Default::default(),
            Method::Contourlets => self.contourlets = Default::default(),
            Method::Shearlets => self.shearlets = Default::default(),
        }
    }
}

/// Tone + filter: the cache key and the unit of work.
#[derive(Clone, Copy, PartialEq, Debug)]
pub struct Job {
    pub tone: Tone,
    pub filter: Filter,
}

impl Job {
    pub fn run(&self, img: &Image16) -> Image16 {
        enhance(img, &self.tone, &self.filter)
    }
}

/// Run the enhancement. Output has the same size as the input.
pub fn enhance(img: &Image16, tone: &Tone, filter: &Filter) -> Image16 {
    if img.data.is_empty() {
        return img.clone();
    }
    let x = to_log_domain(img);
    let y = match filter {
        Filter::Pyramids(p) => pyramids::enhance(x, tone, p),
        Filter::Wavelets(p) => wavelets::enhance(x, tone, p),
        Filter::Hessian(p) => hessian::enhance(x, tone, p),
        Filter::Curvelets(p) => curvelets::enhance(x, tone, p),
        Filter::Contourlets(p) => contourlets::enhance(x, tone, p),
        Filter::Shearlets(p) => shearlets::enhance(x, tone, p),
    };
    to_image16(&y, tone.brightness)
}

/// Step 1: `ln(v)` normalised to ≈0..1 by the 0.1 / 99.9 % percentiles.
fn to_log_domain(img: &Image16) -> Plane {
    let (lo, hi) = img.percentile_window(0.001, 0.999);
    let (llo, lhi) = (f32::from(lo.max(1)).ln(), f32::from(hi.max(2)).ln());
    let inv = 1.0 / (lhi - llo).max(1e-6);
    let data = img
        .data
        .iter()
        .map(|&v| (f32::from(v.max(1)).ln() - llo) * inv)
        .collect();
    Plane::new(img.width, img.height, data)
}

/// Step 3: normalise (0.5 / 99.5 %) → 0..65535 with brightness gamma.
fn to_image16(y: &Plane, brightness: f32) -> Image16 {
    let lo = quantile_by(&y.data, 0.005, |v| v);
    let hi = quantile_by(&y.data, 0.995, |v| v);
    let inv = 1.0 / (hi - lo).max(1e-6);
    let gamma = 2f32.powf(-1.5 * brightness.clamp(-1.0, 1.0));
    let data = y
        .data
        .iter()
        .map(|&v| {
            let t = ((v - lo) * inv).clamp(0.0, 1.0).powf(gamma);
            (t * 65535.0).round() as u16
        })
        .collect();
    Image16::new(y.width, y.height, data)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn test_image(w: usize, h: usize) -> Image16 {
        let data = (0..w * h)
            .map(|i| {
                let (x, y) = ((i % w) as f32, (i / w) as f32);
                (20000.0 + 15000.0 * (x / w as f32) + 3000.0 * ((x * 0.7).sin() * (y * 0.3).cos()))
                    as u16
            })
            .collect();
        Image16::new(w, h, data)
    }

    /// Every method with default parameters, plus a few variants.
    fn all_filters() -> Vec<Filter> {
        let mut v = Vec::new();
        for levels in [1, 4, 7, pyramids::MAX_LEVELS] {
            v.push(Filter::Pyramids(pyramids::Params { levels }));
        }
        for wavelet in wavelets::Wavelet::ALL {
            for levels in [1, 7] {
                v.push(Filter::Wavelets(wavelets::Params { wavelet, levels }));
            }
        }
        for scales in [1, 4, 7, hessian::MAX_SCALES] {
            v.push(Filter::Hessian(hessian::Params { scales }));
        }
        for (scales, angles) in [(2, 8), (5, 16), (curvelets::MAX_SCALES, 32)] {
            v.push(Filter::Curvelets(curvelets::Params { scales, angles }));
            v.push(Filter::Shearlets(shearlets::Params {
                scales,
                shears: angles,
            }));
        }
        for (levels, directions) in [(1, 8), (4, 16), (contourlets::MAX_LEVELS, 32)] {
            v.push(Filter::Contourlets(contourlets::Params {
                levels,
                directions,
            }));
        }
        v
    }

    fn default_filters() -> [Filter; 6] {
        [
            Filter::Pyramids(Default::default()),
            Filter::Wavelets(Default::default()),
            Filter::Hessian(Default::default()),
            Filter::Curvelets(Default::default()),
            Filter::Contourlets(Default::default()),
            Filter::Shearlets(Default::default()),
        ]
    }

    #[test]
    fn enhance_keeps_size_and_uses_range() {
        for (w, h) in [(64, 40), (37, 23)] {
            let img = test_image(w, h);
            for f in all_filters() {
                let out = enhance(&img, &Tone::default(), &f);
                assert_eq!((out.width, out.height), (w, h));
                let (lo, hi) = out.min_max();
                assert!(lo < 2000 && hi > 63000, "{w}×{h} {f:?}: {lo}..{hi}");
            }
        }
    }

    #[test]
    fn neutral_params_preserve_ordering() {
        // sharpness 0, contrast 1 → no detail boost; a smooth ramp must stay monotonic.
        let (w, h) = (128, 8);
        let data = (0..w * h).map(|i| 5000 + 300 * (i % w) as u16).collect();
        let img = Image16::new(w, h, data);
        let tone = Tone {
            brightness: 0.0,
            contrast: 1.0,
            sharpness: 0.0,
        };
        for f in default_filters() {
            let out = enhance(&img, &tone, &f);
            let row = &out.data[4 * w..5 * w];
            for x in 1..w {
                assert!(
                    row[x] >= row[x - 1],
                    "{f:?} x={x}: {} < {}",
                    row[x],
                    row[x - 1]
                );
            }
        }
    }

    #[test]
    fn sharpness_increases_fine_detail() {
        let img = test_image(96, 96);
        for f in default_filters() {
            let hf = |sharpness: f32| {
                let tone = Tone {
                    sharpness,
                    ..Tone::default()
                };
                let d = enhance(&img, &tone, &f).data;
                d.windows(2)
                    .map(|p| (f64::from(p[1]) - f64::from(p[0])).abs())
                    .sum::<f64>()
            };
            assert!(hf(1.0) > hf(0.0), "{f:?}");
        }
    }

    #[test]
    fn brightness_shifts_mean() {
        let img = test_image(64, 64);
        for f in default_filters() {
            let mean = |brightness: f32| {
                let tone = Tone {
                    brightness,
                    ..Tone::default()
                };
                let o = enhance(&img, &tone, &f);
                o.data.iter().map(|&v| f64::from(v)).sum::<f64>() / o.data.len() as f64
            };
            assert!(mean(0.5) > mean(0.0), "{f:?}");
            assert!(mean(-0.5) < mean(0.0), "{f:?}");
        }
    }

    #[test]
    fn tiny_and_flat_images_do_not_panic() {
        let images = [
            Image16::new(5, 3, vec![1000; 15]),
            Image16::new(1, 1, vec![7]),
            Image16::new(1, 17, (0..17).map(|i| 1000 + i * 50).collect()),
            Image16::new(0, 0, vec![]),
        ];
        for img in &images {
            for f in all_filters() {
                let out = enhance(img, &Tone::default(), &f);
                assert_eq!(out.data.len(), img.data.len());
            }
        }
    }

    #[test]
    fn job_depends_only_on_selected_method() {
        let mut s = Settings::with_method(Method::Wavelets);
        let job = s.job();
        s.hessian.scales = 3; // hidden method
        assert_eq!(s.job(), job);
        s.wavelets.levels = 3;
        assert_ne!(s.job(), job);
        assert_eq!(Settings::with_method(Method::Original).job(), None);
    }

    #[test]
    fn reset_keeps_other_methods() {
        let mut s = Settings::with_method(Method::Pyramids);
        s.pyramids.levels = 2;
        s.hessian.scales = 2;
        s.tone.contrast = 0.9;
        s.reset_current();
        assert_eq!(s.pyramids, pyramids::Params::default());
        assert_eq!(s.tone, Tone::default());
        assert_eq!(s.hessian.scales, 2);
    }
}
