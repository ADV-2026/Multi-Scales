//! Gaussian smoothing for the scale space.
//!
//! * σ ≤ [`EXACT_SIGMA_MAX`]: separable sampled Gaussian (radius 3σ).
//! * larger σ: three successive box filters (running sums, the 1-D form of
//!   the integral-image box sums used in the HessHist paper) — O(1) per
//!   pixel regardless of σ, and close to a true Gaussian.
//!
//! Borders are mirrored (reflect without repeating the edge sample).

use crate::processing::plane::{Plane, mirror};

/// Above this σ the 3× box approximation is used.
pub const EXACT_SIGMA_MAX: f32 = 3.0;

/// Gaussian blur of `src` with standard deviation `sigma` (pixels).
pub fn gaussian(src: &Plane, sigma: f32) -> Plane {
    let (w, h) = (src.width, src.height);
    let mut out = src.data.clone();
    if sigma <= 0.0 || w * h == 0 {
        return Plane::new(w, h, out);
    }
    let mut tmp = vec![0.0f32; w * h];
    if sigma <= EXACT_SIGMA_MAX {
        let k = gaussian_kernel(sigma);
        convolve_rows(&out, &mut tmp, w, h, &k);
        convolve_cols(&tmp, &mut out, w, h, &k);
    } else {
        for r in box_radii(sigma) {
            box_rows(&out, &mut tmp, w, h, r);
            box_cols(&tmp, &mut out, w, h, r);
        }
    }
    Plane::new(w, h, out)
}

/// Box mean of radius `r` (a (2r+1)² window — the integral-image region
/// sum of the paper, computed with separable running sums).
pub fn box_mean(src: &Plane, r: usize) -> Plane {
    let (w, h) = (src.width, src.height);
    let mut out = vec![0.0f32; w * h];
    if r == 0 || w * h == 0 {
        out.copy_from_slice(&src.data);
        return Plane::new(w, h, out);
    }
    let mut tmp = vec![0.0f32; w * h];
    box_rows(&src.data, &mut tmp, w, h, r);
    box_cols(&tmp, &mut out, w, h, r);
    Plane::new(w, h, out)
}

/// Normalised sampled Gaussian, radius ⌈3σ⌉.
fn gaussian_kernel(sigma: f32) -> Vec<f32> {
    let r = (3.0 * sigma).ceil() as isize;
    let k: Vec<f32> = (-r..=r)
        .map(|i| (-(i * i) as f32 / (2.0 * sigma * sigma)).exp())
        .collect();
    let s: f32 = k.iter().sum();
    k.into_iter().map(|v| v / s).collect()
}

/// Radii of three box filters whose cascade has variance ≈ σ²
/// (box of width 2r+1 has variance ((2r+1)² − 1)/12).
pub fn box_radii(sigma: f32) -> [usize; 3] {
    const N: f32 = 3.0;
    let w_ideal = (12.0 * sigma * sigma / N + 1.0).sqrt();
    let mut wl = w_ideal.floor() as i32;
    if wl % 2 == 0 {
        wl -= 1;
    }
    let wl = wl.max(1);
    let wu = wl + 2;
    let (wlf, s2) = (wl as f32, sigma * sigma);
    let m = ((12.0 * s2 - N * wlf * wlf - 4.0 * N * wlf - 3.0 * N) / (-4.0 * wlf - 4.0)).round();
    let m = m.clamp(0.0, N) as usize;
    let mut r = [0usize; 3];
    for (i, ri) in r.iter_mut().enumerate() {
        let wi = if i < m { wl } else { wu };
        *ri = ((wi - 1) / 2) as usize;
    }
    r
}

fn convolve_rows(src: &[f32], dst: &mut [f32], w: usize, h: usize, k: &[f32]) {
    let r = (k.len() / 2) as isize;
    for y in 0..h {
        let row = &src[y * w..(y + 1) * w];
        let out = &mut dst[y * w..(y + 1) * w];
        for (x, o) in out.iter_mut().enumerate() {
            let xi = x as isize;
            let mut acc = 0.0f32;
            if xi >= r && xi + r < w as isize {
                let s = &row[(xi - r) as usize..=(xi + r) as usize];
                for (a, b) in s.iter().zip(k) {
                    acc += a * b;
                }
            } else {
                for (j, kv) in k.iter().enumerate() {
                    acc += kv * row[mirror(xi + j as isize - r, w)];
                }
            }
            *o = acc;
        }
    }
}

fn convolve_cols(src: &[f32], dst: &mut [f32], w: usize, h: usize, k: &[f32]) {
    let r = (k.len() / 2) as isize;
    for y in 0..h {
        let out = &mut dst[y * w..(y + 1) * w];
        out.fill(0.0);
        for (j, &kv) in k.iter().enumerate() {
            let sy = mirror(y as isize + j as isize - r, h);
            let row = &src[sy * w..(sy + 1) * w];
            for (o, &v) in out.iter_mut().zip(row) {
                *o += kv * v;
            }
        }
    }
}

/// Horizontal box mean of radius r (running sum over a mirrored, padded row).
fn box_rows(src: &[f32], dst: &mut [f32], w: usize, h: usize, r: usize) {
    let ri = r as isize;
    let inv = 1.0 / (2 * r + 1) as f64;
    let mut pad = vec![0.0f32; w + 2 * r + 1];
    for y in 0..h {
        let row = &src[y * w..(y + 1) * w];
        for (j, p) in pad.iter_mut().enumerate() {
            *p = row[mirror(j as isize - ri, w)];
        }
        let out = &mut dst[y * w..(y + 1) * w];
        // f32 running sum, re-anchored exactly every 64 px (no drift streaks)
        let n = 2 * r + 1;
        let inv = inv as f32;
        for (c, chunk) in out.chunks_mut(64).enumerate() {
            let x0 = c * 64;
            let mut acc: f32 = pad[x0..x0 + n].iter().sum();
            for (j, o) in chunk.iter_mut().enumerate() {
                *o = acc * inv;
                acc += pad[x0 + j + n] - pad[x0 + j];
            }
        }
    }
}

/// Vertical box mean of radius r (running row sums, mirrored borders).
fn box_cols(src: &[f32], dst: &mut [f32], w: usize, h: usize, r: usize) {
    let ri = r as isize;
    let inv = 1.0 / (2 * r + 1) as f64;
    let mut acc = vec![0.0f64; w];
    for i in -ri..=ri {
        let sy = mirror(i, h);
        for (a, &v) in acc.iter_mut().zip(&src[sy * w..(sy + 1) * w]) {
            *a += f64::from(v);
        }
    }
    for y in 0..h {
        for (o, &a) in dst[y * w..(y + 1) * w].iter_mut().zip(&acc) {
            *o = (a * inv) as f32;
        }
        let add = mirror(y as isize + ri + 1, h);
        let sub = mirror(y as isize - ri, h);
        let (ra, rs) = (&src[add * w..(add + 1) * w], &src[sub * w..(sub + 1) * w]);
        for ((a, &p), &m) in acc.iter_mut().zip(ra).zip(rs) {
            *a += f64::from(p) - f64::from(m);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn blur_preserves_constant() {
        for sigma in [0.7, 2.0, 5.0, 40.0] {
            for (w, h) in [(33, 17), (1, 9), (8, 1)] {
                let p = Plane::new(w, h, vec![3.5; w * h]);
                let g = gaussian(&p, sigma);
                assert!(g.data.iter().all(|v| (v - 3.5).abs() < 1e-5), "σ={sigma}");
            }
        }
    }

    #[test]
    fn box_mean_matches_brute_force() {
        let (w, h, r) = (9usize, 7usize, 2usize);
        let data: Vec<f32> = (0..w * h).map(|i| ((i * 31) % 17) as f32).collect();
        let p = Plane::new(w, h, data.clone());
        let b = box_mean(&p, r);
        for y in 0..h {
            for x in 0..w {
                let mut s = 0.0;
                for dy in -(r as isize)..=r as isize {
                    for dx in -(r as isize)..=r as isize {
                        s += data[mirror(y as isize + dy, h) * w + mirror(x as isize + dx, w)];
                    }
                }
                let e = s / ((2 * r + 1) * (2 * r + 1)) as f32;
                assert!((b.data[y * w + x] - e).abs() < 1e-4);
            }
        }
    }

    #[test]
    fn box_cascade_variance_close_to_sigma() {
        for sigma in [3.5f32, 4.0, 8.0, 16.0, 32.0, 64.0] {
            let var: f32 = box_radii(sigma)
                .iter()
                .map(|&r| (((2 * r + 1) * (2 * r + 1) - 1) as f32) / 12.0)
                .sum();
            assert!(
                (var.sqrt() / sigma - 1.0).abs() < 0.08,
                "σ={sigma}: {}",
                var.sqrt()
            );
        }
    }

    #[test]
    fn impulse_response_has_right_width() {
        let n = 257;
        for sigma in [1.0f32, 2.0, 8.0] {
            let mut d = vec![0.0f32; n];
            d[n / 2] = 1.0;
            let g = gaussian(&Plane::new(n, 1, d), sigma);
            let sum: f32 = g.data.iter().sum();
            let var: f32 = g
                .data
                .iter()
                .enumerate()
                .map(|(i, v)| v * ((i as f32 - (n / 2) as f32).powi(2)))
                .sum();
            assert!((sum - 1.0).abs() < 1e-4);
            assert!(
                (var.sqrt() / sigma - 1.0).abs() < 0.08,
                "σ={sigma}: {}",
                var.sqrt()
            );
        }
    }
}
