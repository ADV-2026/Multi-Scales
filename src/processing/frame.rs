//! Frequency-domain **tight frames** – the shared engine of the directional
//! transforms (curvelets, shearlets and the directional stage of contourlets).
//!
//! A frame is a set of real, symmetric frequency windows `W_i(ω)` with
//!
//! ```text
//! Σ_i W_i(ω)² = 1        for every frequency ω   (partition of unity)
//! ```
//!
//! Analysis: `c_i = F⁻¹(W_i · F x)`; synthesis: `x = Σ_i F⁻¹(W_i · F c_i)`.
//! Because of the partition of unity, synthesis(analysis(x)) = x exactly, and
//! — like the pyramid and à-trous wavelets — modified coefficients never
//! produce aliasing: the frame is redundant (non-decimated in direction).
//!
//! Windows are products of a **radial** (scale) window and an optional
//! **directional** window:
//!
//! * radial: Meyer-type low-pass `Φ_j(r) = L(2^{j+1} r)`, band `R_j = √(Φ_{j−1}² − Φ_j²)`
//!   (`Φ_{−1} ≡ 1`; r in units of Nyquist). Band 0 (finest) covers `r > ¼`,
//!   band `j ≥ 1` lives at `2^{−j−2} < r < 2^{−j}`, so every band but the
//!   finest fits on a grid at most half the image size (cheap FFTs);
//! * directional: smooth bumps `A_l` with `Σ_l A_l² = 1`, either equispaced in
//!   **angle** (curvelets) or equispaced in **slope** on the horizontal and
//!   vertical cones (shearlets, directional filter bank of contourlets).
//!
//! Coarse bands are band-limited, so their coefficients are computed on a
//! cropped (smaller) frequency box → smaller FFTs. Two real subbands share
//! one complex FFT. The image is padded to a 5-smooth size first; the pad
//! blends the mirrored right/bottom border into the mirrored left/top border,
//! so the periodic signal the FFT sees has no jump at the wrap-around.

use super::fft::{Complex, Spectrum, fast_len};
use super::plane::{Plane, mirror};

/// Minimum padding (pixels) per axis before the FFT (see [`pad_periodic`]).
const MIN_PAD: usize = 32;

/// Smooth Meyer transition `ν(x)` on `[0, 1]` with `ν(x) + ν(1 − x) = 1`.
#[inline]
fn nu(x: f32) -> f32 {
    let x = x.clamp(0.0, 1.0);
    x.powi(4) * (35.0 - 84.0 * x + 70.0 * x * x - 20.0 * x * x * x)
}

/// Low-pass profile: 1 for `u ≤ ½`, 0 for `u ≥ 1`, smooth in between.
#[inline]
fn lowpass(u: f32) -> f32 {
    if u <= 0.5 {
        1.0
    } else if u >= 1.0 {
        0.0
    } else {
        (std::f32::consts::FRAC_PI_2 * nu(2.0 * u - 1.0)).cos()
    }
}

/// Bump of half-width `delta` at distance `d` from its centre; bumps spaced
/// `delta` apart satisfy `Σ bump² = 1`.
#[inline]
fn bump(d: f32, delta: f32) -> f32 {
    let x = d.abs() / delta;
    if x >= 1.0 {
        0.0
    } else {
        (std::f32::consts::FRAC_PI_2 * nu(x)).cos()
    }
}

/// How the frequency radius is measured.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Radius {
    /// `√(ω₁² + ω₂²)` – polar tiling (curvelets).
    Euclid,
    /// `max(|ω₁|, |ω₂|)` – concentric squares (cone-adapted shearlets).
    Square,
}

/// How directions are spaced.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Geometry {
    /// Equal angles `θ = l·π/D` (rotation – curvelets).
    Angle,
    /// Equal slopes on the horizontal cone `|ω₂| ≤ |ω₁|` and the vertical cone
    /// (shear – shearlets, directional filter bank). The two cones are joined
    /// by a periodic slope coordinate `τ ∈ [−1, 3)`; windows centred on the
    /// diagonals act as the "seam" elements.
    Slope,
}

impl Geometry {
    /// Direction coordinate and its period.
    #[inline]
    fn coord(self, f1: f32, f2: f32) -> (f32, f32) {
        match self {
            Self::Angle => (
                f2.atan2(f1).rem_euclid(std::f32::consts::PI),
                std::f32::consts::PI,
            ),
            Self::Slope => {
                let t = if f1 == 0.0 && f2 == 0.0 {
                    0.0
                } else if f2.abs() <= f1.abs() {
                    f2 / f1 // horizontal cone, τ ∈ [−1, 1]
                } else {
                    2.0 - f1 / f2 // vertical cone, τ ∈ [1, 3]
                };
                (t, 4.0)
            }
        }
    }

    /// Directional window `A_l` of `directions` equispaced windows.
    #[inline]
    fn window(self, f1: f32, f2: f32, l: usize, directions: usize) -> f32 {
        let (t, period) = self.coord(f1, f2);
        window_at(t, period, l, directions)
    }
}

/// Directional window `A_l` at direction coordinate `t`.
#[inline]
fn window_at(t: f32, period: f32, l: usize, directions: usize) -> f32 {
    let delta = period / directions as f32;
    let d = (t - l as f32 * delta).rem_euclid(period);
    bump(d.min(period - d), delta)
}

/// Radial part of a window.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Radial {
    /// Detail band `j` (0 = finest).
    Band(usize),
    /// Low-pass after `J` detail bands.
    Low(usize),
    /// No radial selection (whole spectrum).
    All,
}

impl Radial {
    #[inline]
    fn value(self, r: f32) -> f32 {
        let phi = |j: i32| {
            if j < 0 {
                1.0
            } else {
                lowpass(r * 2f32.powi(j + 1))
            }
        };
        match self {
            Self::Band(j) => {
                let (a, b) = (phi(j as i32 - 1), phi(j as i32));
                (a * a - b * b).max(0.0).sqrt()
            }
            Self::Low(levels) => phi(levels as i32 - 1),
            Self::All => 1.0,
        }
    }

    /// Bound of the support in max-norm (units of Nyquist).
    fn reach(self) -> f32 {
        match self {
            Self::Band(0) => 2.0,
            Self::Band(j) => 2f32.powi(-(j as i32)),
            Self::Low(levels) => 2f32.powi(-(levels as i32)),
            Self::All => 2.0,
        }
    }
}

/// Which subband a coefficient plane belongs to (passed to the modifier).
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Band {
    /// Low-pass (approximation).
    Low,
    /// Detail band at `scale` (0 = finest; for directional-only windows: 0).
    /// Directional subbands of a scale are passed one after another, in
    /// direction order.
    Detail { scale: usize },
}

/// One frame element: radial window × optional directional window.
#[derive(Clone, Copy, Debug)]
pub struct Window {
    pub radial: Radial,
    pub radius: Radius,
    /// `(geometry, index, count)`; `None` = isotropic.
    pub direction: Option<(Geometry, usize, usize)>,
}

impl Window {
    /// Window value at one frequency (reference implementation; the engine
    /// uses the cached per-box values of [`BoxGrid`]).
    #[cfg(test)]
    fn value(&self, f1: f32, f2: f32) -> f32 {
        let r = match self.radius {
            Radius::Euclid => f1.hypot(f2),
            Radius::Square => f1.abs().max(f2.abs()),
        };
        let mut v = self.radial.value(r);
        if v > 0.0
            && let Some((g, l, n)) = self.direction
        {
            v *= g.window(f1, f2, l, n);
        }
        v
    }

    fn band(&self) -> Band {
        match self.radial {
            Radial::Low(_) => Band::Low,
            Radial::Band(scale) => Band::Detail { scale },
            Radial::All => Band::Detail { scale: 0 },
        }
    }
}

/// Windows of a multiscale frame: `scales` detail bands, band `j` split into
/// `directions[j]` directions (1 = isotropic), plus the low-pass.
pub fn multiscale_windows(
    scales: usize,
    radius: Radius,
    geometry: Geometry,
    directions: impl Fn(usize) -> usize,
) -> Vec<Window> {
    let mut w = Vec::new();
    for j in 0..scales {
        let n = directions(j);
        for l in 0..n {
            w.push(Window {
                radial: Radial::Band(j),
                radius,
                direction: (n > 1).then_some((geometry, l, n)),
            });
        }
    }
    w.push(Window {
        radial: Radial::Low(scales),
        radius,
        direction: None,
    });
    w
}

/// Directional-only windows (no radial split): the idealised, non-subsampled
/// directional filter bank used on each contourlet pyramid level.
pub fn directional_windows(geometry: Geometry, directions: usize) -> Vec<Window> {
    (0..directions)
        .map(|l| Window {
            radial: Radial::All,
            radius: Radius::Square,
            direction: (directions > 1).then_some((geometry, l, directions)),
        })
        .collect()
}

/// Signed frequency index → array index.
#[inline]
fn wrap(k: isize, n: usize) -> usize {
    k.rem_euclid(n as isize) as usize
}

/// Signed frequency indices of an `n`-point grid.
fn signed_range(n: usize) -> std::ops::RangeInclusive<isize> {
    -((n / 2) as isize)..=((n - 1) / 2) as isize
}

/// Analysis → `modify(band, coefficients)` → synthesis. Windows must form a
/// partition of unity (`Σ W² = 1`); with an identity `modify` the result
/// equals `x` up to float round-off.
pub fn process(x: &Plane, windows: &[Window], mut modify: impl FnMut(Band, &mut Plane)) -> Plane {
    let (w, h) = (x.width, x.height);
    if w * h == 0 {
        return x.clone();
    }
    let (pw, ph) = (fast_len(w + MIN_PAD), fast_len(h + MIN_PAD));
    let padded = pad_periodic(x, pw, ph);
    let mut spec = Spectrum::from_real(pw, ph, &padded);
    spec.fft2(false);
    let mut acc = Spectrum::zeros(pw, ph);

    // Windows with the same radial part share one crop box and its radial
    // values; within such a chunk, pairs share one complex FFT.
    for chunk in windows.chunk_by(|a, b| a.radial == b.radial && a.radius == b.radius) {
        let grid = BoxGrid::new(&spec, chunk[0]);
        for group in chunk.chunks(2) {
            run_group(&spec, &mut acc, &grid, group, &mut modify);
        }
    }

    acc.fft2(true);
    let data = (0..h)
        .flat_map(|yy| (0..w).map(move |xx| yy * pw + xx))
        .map(|i| acc.data[i].re)
        .collect();
    Plane::new(w, h, data)
}

/// Extend one line of `n` samples to `len` samples (`len > n`): positions
/// `n … len−1` blend the mirror continuation beyond the right end into the
/// mirror continuation before the left end (wrapped), so `out` is smooth as
/// a periodic signal. Weight = Meyer transition ν.
fn extend_line(src: &[f32], out: &mut [f32]) {
    let (n, len) = (src.len(), out.len());
    out[..n].copy_from_slice(src);
    let pad = len - n;
    for u in 0..pad {
        let right = src[mirror(n as isize + u as isize, n)];
        let left = src[mirror(u as isize - pad as isize, n)];
        let s = nu((u as f32 + 0.5) / pad as f32);
        out[n + u] = (1.0 - s) * right + s * left;
    }
}

/// Image at the top-left of a `pw × ph` periodic canvas, rows then columns
/// extended with [`extend_line`].
fn pad_periodic(x: &Plane, pw: usize, ph: usize) -> Vec<f32> {
    let (w, h) = (x.width, x.height);
    let mut rows = vec![0.0f32; pw * h];
    for (src, dst) in x.data.chunks_exact(w).zip(rows.chunks_exact_mut(pw)) {
        extend_line(src, dst);
    }
    let mut out = vec![0.0f32; pw * ph];
    let (mut col, mut ext) = (vec![0.0f32; h], vec![0.0f32; ph]);
    for xx in 0..pw {
        for (y, c) in col.iter_mut().enumerate() {
            *c = rows[y * pw + xx];
        }
        extend_line(&col, &mut ext);
        for (y, &v) in ext.iter().enumerate() {
            out[y * pw + xx] = v;
        }
    }
    out
}

/// Crop box for a window reaching `reach` (units of Nyquist) on an `n`-grid:
/// `(box size, max |k|)`; the full grid when cropping does not pay off.
fn crop(n: usize, reach: f32) -> (usize, Option<isize>) {
    let half = (reach * n as f32 / 2.0).ceil() as isize + 1;
    let size = fast_len(2 * half as usize + 1);
    if size >= n {
        (n, None)
    } else {
        (size, Some(half))
    }
}

/// The (possibly cropped) frequency box of one radial window, with the
/// radial window values and the frequencies of its points.
struct BoxGrid {
    cw: usize,
    ch: usize,
    kxs: Vec<isize>,
    kys: Vec<isize>,
    /// Amplitude correction so that coefficients on the cropped grid have the
    /// same amplitude as on the full grid.
    gain: f32,
    /// Per point: radial window value, frequency (units of Nyquist), and
    /// whether it lies on a Nyquist column / row of an even full grid.
    points: Vec<(f32, f32, f32, bool, bool)>,
    /// Direction coordinate per point for the chunk's geometry (computed once,
    /// shared by all directions).
    coords: Option<(Geometry, Vec<f32>, f32)>,
}

impl BoxGrid {
    fn new(spec: &Spectrum, win: Window) -> Self {
        let (pw, ph) = (spec.width, spec.height);
        let reach = win.radial.reach();
        let (cw, kx_max) = crop(pw, reach);
        let (ch, ky_max) = crop(ph, reach);
        let kxs: Vec<isize> =
            kx_max.map_or_else(|| signed_range(pw).collect(), |m| (-m..=m).collect());
        let kys: Vec<isize> =
            ky_max.map_or_else(|| signed_range(ph).collect(), |m| (-m..=m).collect());
        // On the Nyquist row/column of an even grid, frequency +½ and −½ are the
        // same sample, so a directional window would see two mirrored directions
        // there; `directional` symmetrises it.
        let nyq = |k: isize, n: usize, full: bool| {
            full && n.is_multiple_of(2) && k == -((n / 2) as isize)
        };
        let points: Vec<(f32, f32, f32, bool, bool)> = kys
            .iter()
            .flat_map(|&ky| kxs.iter().map(move |&kx| (kx, ky)))
            .map(|(kx, ky)| {
                let (f1, f2) = (2.0 * kx as f32 / pw as f32, 2.0 * ky as f32 / ph as f32);
                let r = match win.radius {
                    Radius::Euclid => f1.hypot(f2),
                    Radius::Square => f1.abs().max(f2.abs()),
                };
                let ax = nyq(kx, pw, kx_max.is_none());
                let ay = nyq(ky, ph, ky_max.is_none());
                (win.radial.value(r), f1, f2, ax, ay)
            })
            .collect();
        let coords = win.direction.map(|(g, _, _)| {
            let period = g.coord(1.0, 0.0).1;
            let t = points
                .iter()
                .map(|&(_, f1, f2, _, _)| g.coord(f1, f2).0)
                .collect();
            (g, t, period)
        });
        Self {
            cw,
            ch,
            kxs,
            kys,
            gain: (cw * ch) as f32 / (pw * ph) as f32,
            points,
            coords,
        }
    }

    /// Full window values of `win` on this box (radial × directional).
    fn values(&self, win: &Window) -> Vec<f32> {
        self.points
            .iter()
            .enumerate()
            .map(|(i, &(radial, f1, f2, ax, ay))| {
                if radial == 0.0 {
                    return 0.0;
                }
                let Some((g, l, n)) = win.direction else {
                    return radial;
                };
                if !ax && !ay {
                    return match &self.coords {
                        Some((cg, t, period)) if *cg == g => {
                            radial * window_at(t[i], *period, l, n)
                        }
                        _ => radial * g.window(f1, f2, l, n),
                    };
                }
                // RMS over the aliases: keeps Σ W² = 1 and the spectrum Hermitian.
                let s1: &[f32] = if ax { &[1.0, -1.0] } else { &[1.0] };
                let s2: &[f32] = if ay { &[1.0, -1.0] } else { &[1.0] };
                let count = (s1.len() * s2.len()) as f32;
                let sq: f32 = s1
                    .iter()
                    .flat_map(|&a| s2.iter().map(move |&b| (a, b)))
                    .map(|(a, b)| g.window(a * f1, b * f2, l, n).powi(2))
                    .sum();
                radial * (sq / count).sqrt()
            })
            .collect()
    }
}

/// Analyse, modify and synthesise one or two windows of the same box.
fn run_group(
    spec: &Spectrum,
    acc: &mut Spectrum,
    grid: &BoxGrid,
    group: &[Window],
    modify: &mut impl FnMut(Band, &mut Plane),
) {
    let (pw, ph) = (spec.width, spec.height);
    let BoxGrid {
        cw,
        ch,
        ref kxs,
        ref kys,
        gain,
        ..
    } = *grid;
    let values: Vec<Vec<f32>> = group.iter().map(|w| grid.values(w)).collect();

    // Analysis: S = W₀·X + i·W₁·X  →  c₀ = Re F⁻¹S, c₁ = Im F⁻¹S
    let mut s = Spectrum::zeros(cw, ch);
    let mut idx = 0;
    for &ky in kys {
        for &kx in kxs {
            let xval = spec.data[wrap(ky, ph) * pw + wrap(kx, pw)].scale(gain);
            let v0 = values[0][idx];
            let v1 = values.get(1).map_or(0.0, |v| v[idx]);
            s.data[wrap(ky, ch) * cw + wrap(kx, cw)] =
                xval.scale(v0) + Complex::new(0.0, 1.0) * xval.scale(v1);
            idx += 1;
        }
    }
    s.fft2(true);
    let mut planes: Vec<Plane> = (0..group.len())
        .map(|g| {
            let data = s
                .data
                .iter()
                .map(|c| if g == 0 { c.re } else { c.im })
                .collect();
            Plane::new(cw, ch, data)
        })
        .collect();
    for (win, plane) in group.iter().zip(&mut planes) {
        modify(win.band(), plane);
    }

    // Synthesis: Z = F(c₀ + i·c₁) = C₀ + i·C₁; C₀(k) = (Z(k) + Z*(−k))/2, C₁(k) = (Z(k) − Z*(−k))/(2i)
    let mut z = Spectrum::zeros(cw, ch);
    for (i, c) in z.data.iter_mut().enumerate() {
        let im = planes.get(1).map_or(0.0, |p| p.data[i]);
        *c = Complex::new(planes[0].data[i], im);
    }
    z.fft2(false);
    let inv_gain = 1.0 / gain;
    let mut idx = 0;
    for &ky in kys {
        for &kx in kxs {
            let zk = z.data[wrap(ky, ch) * cw + wrap(kx, cw)];
            let zm = z.data[wrap(-ky, ch) * cw + wrap(-kx, cw)].conj();
            let c0 = (zk + zm).scale(0.5);
            let mut sum = c0.scale(values[0][idx]);
            if let Some(v1) = values.get(1) {
                let d = zk - zm; // = 2i·C₁
                let c1 = Complex::new(d.im, -d.re).scale(0.5);
                sum += c1.scale(v1[idx]);
            }
            acc.data[wrap(ky, ph) * pw + wrap(kx, pw)] += sum.scale(inv_gain);
            idx += 1;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn noise(w: usize, h: usize) -> Plane {
        Plane::new(
            w,
            h,
            (0..w * h)
                .map(|i| ((i * 7919 + 13) % 101) as f32 / 101.0)
                .collect(),
        )
    }

    #[test]
    fn meyer_pieces() {
        for i in 0..=100 {
            let x = i as f32 / 100.0;
            assert!((nu(x) + nu(1.0 - x) - 1.0).abs() < 1e-5);
            let (a, b) = (bump(x, 1.0), bump(1.0 - x, 1.0));
            assert!((a * a + b * b - 1.0).abs() < 1e-5, "x={x}");
        }
    }

    #[test]
    fn windows_form_partition_of_unity() {
        let sets = [
            multiscale_windows(4, Radius::Euclid, Geometry::Angle, |j| {
                if j == 0 { 1 } else { 8 }
            }),
            multiscale_windows(3, Radius::Square, Geometry::Slope, |_| 16),
            directional_windows(Geometry::Slope, 8),
        ];
        for ws in &sets {
            for i in 0..400 {
                let f1 = (i % 20) as f32 / 10.0 - 1.0;
                let f2 = (i / 20) as f32 / 10.0 - 1.0;
                let s: f32 = ws.iter().map(|w| w.value(f1, f2).powi(2)).sum();
                assert!((s - 1.0).abs() < 1e-4, "({f1},{f2}): {s}");
            }
        }
    }

    #[test]
    fn identity_reconstructs_exactly() {
        let sets = [
            multiscale_windows(4, Radius::Euclid, Geometry::Angle, |j| {
                if j == 0 { 1 } else { 8 }
            }),
            multiscale_windows(5, Radius::Square, Geometry::Slope, |j| {
                if j < 2 { 16 } else { 8 }
            }),
            directional_windows(Geometry::Slope, 8),
        ];
        for (w, h) in [(64, 48), (37, 23), (5, 9)] {
            let x = noise(w, h);
            for ws in &sets {
                let y = process(&x, ws, |_, _| {});
                for (a, b) in y.data.iter().zip(&x.data) {
                    assert!((a - b).abs() < 1e-4, "{w}×{h}: {a} vs {b}");
                }
            }
        }
    }

    #[test]
    fn coefficients_are_band_limited_and_directional() {
        // A vertical edge (varies along x) has energy only in directions near θ = 0.
        let (w, h) = (64, 64);
        let x = Plane::new(
            w,
            h,
            (0..w * h)
                .map(|i| if (i % w) < w / 2 { 0.0 } else { 1.0 })
                .collect(),
        );
        let ws = multiscale_windows(3, Radius::Euclid, Geometry::Angle, |_| 8);
        let mut energy = [0.0f32; 8];
        let mut next = 0; // scale-1 subbands arrive in direction order
        process(&x, &ws, |b, p| {
            if b == (Band::Detail { scale: 1 }) {
                energy[next] += p.data.iter().map(|v| v * v).sum::<f32>();
                next += 1;
            }
        });
        let total: f32 = energy.iter().sum();
        assert!(energy[0] > 0.8 * total, "{energy:?}");
    }
}
