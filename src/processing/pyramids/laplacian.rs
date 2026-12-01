//! Gaussian / Laplacian pyramid transform (classical PyrDown / PyrUp, as in Burt &
//! Adelson 1983 and OpenCV).
//!
//! ```text
//! G_0     = x
//! G_{k+1} = PyrDown(G_k)                  blur [1 4 6 4 1]/16, keep every 2nd row/column
//! L_k     = G_k − PyrUp(G_{k+1})          band-pass (detail) level k, k = 0 … N−1
//! L_N     = G_N                           low-pass residual
//! G_k     = L_k + PyrUp(G_{k+1})          collapse (exact for any L_k, by construction)
//! ```
//!
//! Sizes halve with rounding up (`ceil(n/2)`), so any image size works.
//! PyrUp inserts zeros between the coarse samples and blurs with the same
//! kernel ×2 per dimension. Borders are mirrored (reflect without repeating
//! the edge sample); this reflection preserves the parity of the index, so
//! zero-insertion and mirroring are consistent at both ends.

use crate::processing::filters::BINOMIAL5;
use crate::processing::plane::{Plane, mirror};

/// Size of the next coarser level.
#[inline]
pub fn half(n: usize) -> usize {
    n.div_ceil(2)
}

/// 1-D blur with [`BINOMIAL5`] + decimation: `out[i] = Σ k[t]·src[mirror(2i+t)]`.
fn down_1d(src: &[f32], out: &mut [f32]) {
    let n = src.len();
    if n >= 5 {
        // Fast interior, mirrored ends.
        for (i, o) in out.iter_mut().enumerate() {
            let c = 2 * i;
            *o = if c >= 2 && c + 2 < n {
                BINOMIAL5[0] * (src[c - 2] + src[c + 2])
                    + BINOMIAL5[1] * (src[c - 1] + src[c + 1])
                    + BINOMIAL5[2] * src[c]
            } else {
                down_tap(src, c)
            };
        }
    } else {
        for (i, o) in out.iter_mut().enumerate() {
            *o = down_tap(src, 2 * i);
        }
    }
}

#[inline]
fn down_tap(src: &[f32], c: usize) -> f32 {
    let n = src.len();
    (0..5)
        .map(|t| BINOMIAL5[t] * src[mirror(c as isize + t as isize - 2, n)])
        .sum()
}

/// PyrDown: blur + keep even rows/columns. Output `ceil(w/2) × ceil(h/2)`.
pub fn pyr_down(src: &Plane) -> Plane {
    let (w, h) = (src.width, src.height);
    let (w2, h2) = (half(w), half(h));

    // Horizontal: every row → w2 samples (all h rows needed for the vertical pass).
    let mut rows = vec![0.0f32; w2 * h];
    for y in 0..h {
        down_1d(
            &src.data[y * w..(y + 1) * w],
            &mut rows[y * w2..(y + 1) * w2],
        );
    }

    // Vertical: whole rows at a time (cache friendly).
    let mut out = Plane::zeros(w2, h2);
    for y2 in 0..h2 {
        let dst = &mut out.data[y2 * w2..(y2 + 1) * w2];
        for (t, &k) in BINOMIAL5.iter().enumerate() {
            let yy = mirror(2 * y2 as isize + t as isize - 2, h);
            for (o, &v) in dst.iter_mut().zip(&rows[yy * w2..(yy + 1) * w2]) {
                *o += k * v;
            }
        }
    }
    out
}

/// 1-D zero-insert upsampling to length `out.len()` + blur with 2·[`BINOMIAL5`]:
/// even output samples get (1·a + 6·b + 1·c)/8, odd ones (4·b + 4·c)/8.
fn up_1d(src: &[f32], out: &mut [f32]) {
    let n = out.len();
    if n == 1 {
        // Nothing to interpolate (all taps mirror onto the single sample).
        out[0] = src[0];
        return;
    }
    for (x, o) in out.iter_mut().enumerate() {
        let mut s = 0.0;
        for (t, &k) in BINOMIAL5.iter().enumerate() {
            let j = mirror(x as isize + t as isize - 2, n);
            if j.is_multiple_of(2) {
                s += k * src[j / 2];
            }
        }
        *o = 2.0 * s;
    }
}

/// PyrUp: upsample `src` to `width × height` (must satisfy `half(width) == src.width`).
pub fn pyr_up(src: &Plane, width: usize, height: usize) -> Plane {
    assert_eq!(half(width), src.width, "pyr_up: width mismatch");
    assert_eq!(half(height), src.height, "pyr_up: height mismatch");
    let ws = src.width;

    // Horizontal: each coarse row → full width.
    let mut rows = vec![0.0f32; width * src.height];
    for y in 0..src.height {
        up_1d(
            &src.data[y * ws..(y + 1) * ws],
            &mut rows[y * width..(y + 1) * width],
        );
    }

    // Vertical: zero-insert rows + blur, whole rows at a time.
    if height == 1 {
        return Plane::new(width, 1, rows);
    }
    let mut out = Plane::zeros(width, height);
    for y in 0..height {
        let dst = &mut out.data[y * width..(y + 1) * width];
        for (t, &k) in BINOMIAL5.iter().enumerate() {
            let j = mirror(y as isize + t as isize - 2, height);
            if j.is_multiple_of(2) {
                let r = j / 2;
                let k2 = 2.0 * k;
                for (o, &v) in dst.iter_mut().zip(&rows[r * width..(r + 1) * width]) {
                    *o += k2 * v;
                }
            }
        }
    }
    out
}

/// Number of decimations that make sense for an image (stop at 1×1).
pub fn max_levels(width: usize, height: usize) -> usize {
    let mut n = width.max(height);
    let mut levels = 0;
    while n > 1 {
        n = half(n);
        levels += 1;
    }
    levels
}

/// Gaussian pyramid `[G_0 … G_levels]` (`G_0` = `x`).
pub fn gaussian_pyramid(x: Plane, levels: usize) -> Vec<Plane> {
    let mut g = Vec::with_capacity(levels + 1);
    g.push(x);
    for k in 0..levels {
        let next = pyr_down(&g[k]);
        g.push(next);
    }
    g
}

/// Laplacian pyramid `[L_0 … L_{levels−1}, G_levels]` (last = low-pass residual).
pub fn laplacian_pyramid(x: Plane, levels: usize) -> Vec<Plane> {
    let mut g = gaussian_pyramid(x, levels);
    for k in 0..levels {
        let up = pyr_up(&g[k + 1], g[k].width, g[k].height);
        for (v, u) in g[k].data.iter_mut().zip(up.data) {
            *v -= u;
        }
    }
    g
}

/// Collapse a Laplacian pyramid: `G_k = L_k + PyrUp(G_{k+1})`, from the top.
pub fn collapse(mut pyr: Vec<Plane>) -> Plane {
    let mut acc = pyr.pop().expect("empty pyramid");
    while let Some(mut level) = pyr.pop() {
        let up = pyr_up(&acc, level.width, level.height);
        for (v, u) in level.data.iter_mut().zip(up.data) {
            *v += u;
        }
        acc = level;
    }
    acc
}

#[cfg(test)]
mod tests {
    use super::*;

    fn noise_plane(w: usize, h: usize) -> Plane {
        let data = (0..w * h)
            .map(|i| ((i * 7919 + 13) % 101) as f32 / 101.0)
            .collect();
        Plane::new(w, h, data)
    }

    #[test]
    fn sizes_halve_rounding_up() {
        let g = gaussian_pyramid(Plane::zeros(37, 23), 4);
        let sizes: Vec<_> = g.iter().map(|p| (p.width, p.height)).collect();
        assert_eq!(sizes, vec![(37, 23), (19, 12), (10, 6), (5, 3), (3, 2)]);
        assert_eq!(max_levels(2048, 2048), 11);
        assert_eq!(max_levels(1, 1), 0);
        assert_eq!(max_levels(5, 3), 3); // 5 → 3 → 2 → 1
    }

    #[test]
    fn down_and_up_preserve_constant() {
        for (w, h) in [(13, 7), (16, 16), (1, 5), (2, 2), (37, 23)] {
            let c = Plane::new(w, h, vec![3.5; w * h]);
            let d = pyr_down(&c);
            assert!(
                d.data.iter().all(|v| (v - 3.5).abs() < 1e-5),
                "down {w}×{h}"
            );
            let u = pyr_up(&d, w, h);
            assert!(u.data.iter().all(|v| (v - 3.5).abs() < 1e-5), "up {w}×{h}");
        }
    }

    #[test]
    fn pyramid_reconstructs_exactly() {
        for (w, h) in [(64, 64), (37, 23), (1, 1), (2, 9), (100, 3)] {
            let x = noise_plane(w, h);
            let levels = max_levels(w, h).min(6);
            let pyr = laplacian_pyramid(x.clone(), levels);
            assert_eq!(pyr.len(), levels + 1);
            let r = collapse(pyr);
            assert_eq!((r.width, r.height), (w, h));
            for (a, b) in r.data.iter().zip(&x.data) {
                assert!((a - b).abs() < 1e-5, "{w}×{h}: {a} vs {b}");
            }
        }
    }

    #[test]
    fn detail_levels_have_zero_mean_on_ramp() {
        // A linear ramp is reproduced by PyrUp away from borders → L ≈ 0 inside.
        let (w, h) = (32, 32);
        let x = Plane::new(w, h, (0..w * h).map(|i| (i % w) as f32).collect());
        let pyr = laplacian_pyramid(x, 2);
        let l0 = &pyr[0];
        for y in 4..h - 4 {
            for xx in 4..w - 4 {
                assert!(l0.data[y * w + xx].abs() < 1e-4);
            }
        }
    }
}
