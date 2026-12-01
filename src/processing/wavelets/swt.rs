//! Stationary (undecimated, "à trous") wavelet transform.
//!
//! Level `j` smooths the previous approximation `c_j` with the wavelet's
//! low-pass filter dilated by `2^j` (zeros inserted between taps):
//!
//! ```text
//! c_{j+1} = h_j * c_j          (separable, rows then columns)
//! w_{j+1} = c_j - c_{j+1}      (detail layer at scale 2^j)
//! c_0     = c_L + Σ w_j        (exact reconstruction, by telescoping)
//! ```
//!
//! Unlike the decimated DWT (1024→512→256…), every layer keeps full
//! resolution, so modifying layers cannot produce block or aliasing
//! artefacts. The effective scales are the same: 1, 2, 4 … 2^L pixels.
//!
//! The filter used is the zero-phase autocorrelation `h ⋆ h̃` of the
//! orthogonal scaling filter, so the smoothing is symmetric and does not
//! shift the image (Haar → [1 2 1]/4, db2 → Deslauriers–Dubuc 4-point).

use crate::processing::plane::mirror;

/// Available mother wavelets.
#[derive(Clone, Copy, PartialEq, Eq, Debug, Hash, Default)]
pub enum Wavelet {
    Haar,
    #[default]
    Daubechies2,
    Daubechies4,
}

impl Wavelet {
    pub const ALL: [Self; 3] = [Self::Haar, Self::Daubechies2, Self::Daubechies4];

    pub fn label(self) -> &'static str {
        match self {
            Self::Haar => "Haar",
            Self::Daubechies2 => "Daubechies 2 (db2)",
            Self::Daubechies4 => "Daubechies 4 (db4)",
        }
    }
}

impl std::fmt::Display for Wavelet {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.label())
    }
}

impl Wavelet {
    /// Orthonormal scaling (low-pass decomposition) filter.
    pub fn scaling_filter(self) -> &'static [f64] {
        match self {
            Self::Haar => &[
                std::f64::consts::FRAC_1_SQRT_2,
                std::f64::consts::FRAC_1_SQRT_2,
            ],
            Self::Daubechies2 => &[
                0.482_962_913_144_690_25,
                0.836_516_303_737_469,
                0.224_143_868_041_857_35,
                -0.129_409_522_550_921_45,
            ],
            Self::Daubechies4 => &[
                0.230_377_813_308_855_23,
                0.714_846_570_552_541_5,
                0.630_880_767_929_590_4,
                -0.027_983_769_416_983_85,
                -0.187_034_811_718_881_14,
                0.030_841_381_835_986_965,
                0.032_883_011_666_982_945,
                -0.010_597_401_784_997_278,
            ],
        }
    }

    /// Symmetric smoothing kernel: autocorrelation of the scaling filter,
    /// normalised to unit DC gain.
    pub fn smoothing_kernel(self) -> Kernel {
        let h = self.scaling_filter();
        let n = h.len();
        let mut taps = Vec::new();
        for lag in -(n as isize - 1)..=(n as isize - 1) {
            let mut sum = 0.0;
            for (i, &hi) in h.iter().enumerate() {
                let j = i as isize + lag;
                if (0..n as isize).contains(&j) {
                    sum += hi * h[j as usize];
                }
            }
            taps.push((lag, sum));
        }
        Kernel::from_taps(&taps)
    }
}

/// A 1-D symmetric FIR kernel stored as non-zero (offset, weight) pairs.
#[derive(Clone, Debug)]
pub struct Kernel {
    pub taps: Vec<(isize, f32)>,
}

impl Kernel {
    /// Build from (offset, weight) pairs; drops ~zero taps, normalises sum to 1.
    pub fn from_taps(taps: &[(isize, f64)]) -> Self {
        let sum: f64 = taps.iter().map(|t| t.1).sum();
        let taps = taps
            .iter()
            .filter(|t| t.1.abs() > 1e-12)
            .map(|&(o, w)| (o, (w / sum) as f32))
            .collect();
        Self { taps }
    }

    pub fn radius(&self) -> usize {
        self.taps
            .iter()
            .map(|t| t.0.unsigned_abs())
            .max()
            .unwrap_or(0)
    }
}

/// Separable 2-D convolution of `src` (w×h) with `kernel` dilated by `step`,
/// mirrored borders. `tmp` must have the same length as `src`.
pub fn smooth(
    src: &[f32],
    dst: &mut [f32],
    tmp: &mut [f32],
    w: usize,
    h: usize,
    kernel: &Kernel,
    step: usize,
) {
    debug_assert!(src.len() == w * h && dst.len() == w * h && tmp.len() == w * h);
    let taps: Vec<(isize, f32)> = kernel
        .taps
        .iter()
        .map(|&(o, k)| (o * step as isize, k))
        .collect();

    // Horizontal pass: src → tmp, via a mirrored, padded copy of each row.
    let pad = kernel.radius() * step;
    let mut row = vec![0.0f32; w + 2 * pad];
    for y in 0..h {
        let s = &src[y * w..(y + 1) * w];
        for (i, r) in row.iter_mut().enumerate() {
            *r = s[mirror(i as isize - pad as isize, w)];
        }
        let out = &mut tmp[y * w..(y + 1) * w];
        out.fill(0.0);
        for &(off, k) in &taps {
            let start = (pad as isize + off) as usize;
            for (o, &v) in out.iter_mut().zip(&row[start..start + w]) {
                *o += k * v;
            }
        }
    }

    // Vertical pass: tmp → dst, whole rows at a time (cache friendly).
    for y in 0..h {
        let out = &mut dst[y * w..(y + 1) * w];
        out.fill(0.0);
        for &(off, k) in &taps {
            let yy = mirror(y as isize + off, h);
            for (o, &v) in out.iter_mut().zip(&tmp[yy * w..(yy + 1) * w]) {
                *o += k * v;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn kernels_are_symmetric_and_normalised() {
        for wv in Wavelet::ALL {
            let k = wv.smoothing_kernel();
            let sum: f32 = k.taps.iter().map(|t| t.1).sum();
            assert!((sum - 1.0).abs() < 1e-6, "{wv:?} sum {sum}");
            for &(o, v) in &k.taps {
                let mirror_tap = k.taps.iter().find(|t| t.0 == -o).expect("symmetric");
                assert!((mirror_tap.1 - v).abs() < 1e-7);
            }
        }
        let haar = Wavelet::Haar.smoothing_kernel();
        assert_eq!(haar.taps, vec![(-1, 0.25), (0, 0.5), (1, 0.25)]);
        // db2 → Deslauriers–Dubuc [-1 0 9 16 9 0 -1]/32 (zero taps dropped)
        let db2 = Wavelet::Daubechies2.smoothing_kernel();
        let expect = [(-3, -1.0), (-1, 9.0), (0, 16.0), (1, 9.0), (3, -1.0)];
        assert_eq!(db2.taps.len(), expect.len());
        for ((o, v), (eo, ev)) in db2.taps.iter().zip(expect) {
            assert_eq!(*o, eo);
            assert!((v - ev / 32.0).abs() < 1e-6);
        }
    }

    #[test]
    fn smooth_preserves_constant() {
        let (w, h) = (13, 7);
        let src = vec![3.5f32; w * h];
        let (mut dst, mut tmp) = (vec![0.0; w * h], vec![0.0; w * h]);
        for wv in Wavelet::ALL {
            for step in [1, 2, 8, 32] {
                smooth(&src, &mut dst, &mut tmp, w, h, &wv.smoothing_kernel(), step);
                assert!(dst.iter().all(|v| (v - 3.5).abs() < 1e-5));
            }
        }
    }
}
