//! Full-resolution spatial filters shared by the methods.

use super::plane::mirror;

/// 5-tap binomial (Gaussian-like) kernel [1 4 6 4 1]/16.
pub const BINOMIAL5: [f32; 5] = [1.0 / 16.0, 4.0 / 16.0, 6.0 / 16.0, 4.0 / 16.0, 1.0 / 16.0];

/// Separable 2-D blur with [`BINOMIAL5`] (mirrored borders).
/// All slices must hold `w × h` values.
pub fn blur5(src: &[f32], dst: &mut [f32], tmp: &mut [f32], w: usize, h: usize) {
    debug_assert!(src.len() == w * h && dst.len() == w * h && tmp.len() == w * h);
    for (s, out) in src.chunks_exact(w).zip(tmp.chunks_exact_mut(w)) {
        for (x, o) in out.iter_mut().enumerate() {
            *o = BINOMIAL5
                .iter()
                .enumerate()
                .map(|(t, &k)| k * s[mirror(x as isize + t as isize - 2, w)])
                .sum();
        }
    }
    for (y, out) in dst.chunks_exact_mut(w).enumerate() {
        out.fill(0.0);
        for (t, &k) in BINOMIAL5.iter().enumerate() {
            let yy = mirror(y as isize + t as isize - 2, h);
            for (o, &v) in out.iter_mut().zip(&tmp[yy * w..(yy + 1) * w]) {
                *o += k * v;
            }
        }
    }
}

/// 5×5 high-boost: `x ← x + amount · (x − G5 * x)`; `x − G5 * x` is a 5×5
/// high-pass. Allocates its own scratch buffers.
pub fn high_boost_5x5(x: &mut [f32], w: usize, h: usize, amount: f32) {
    if amount == 0.0 || x.is_empty() {
        return;
    }
    let mut low = vec![0.0f32; x.len()];
    let mut tmp = vec![0.0f32; x.len()];
    blur5(x, &mut low, &mut tmp, w, h);
    for (v, &lp) in x.iter_mut().zip(&low) {
        *v += amount * (*v - lp);
    }
}

/// Local maximum of `|x|` over a `(2r+1)²` square (separable, mirrored
/// borders) — the *envelope* of a coefficient layer.
pub fn max_abs_filter(x: &[f32], w: usize, h: usize, r: usize) -> Vec<f32> {
    let mut rows = vec![0.0f32; x.len()];
    for (src, dst) in x.chunks_exact(w).zip(rows.chunks_exact_mut(w)) {
        for (i, d) in dst.iter_mut().enumerate() {
            *d = (i.saturating_sub(r)..(i + r + 1).min(w))
                .map(|j| src[j].abs())
                .fold(0.0, f32::max);
        }
    }
    let mut out = vec![0.0f32; x.len()];
    for y in 0..h {
        let dst = &mut out[y * w..(y + 1) * w];
        for yy in y.saturating_sub(r)..(y + r + 1).min(h) {
            for (d, &v) in dst.iter_mut().zip(&rows[yy * w..(yy + 1) * w]) {
                *d = d.max(v);
            }
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn blur5_preserves_constant() {
        let (w, h) = (9, 4);
        let src = vec![2.0f32; w * h];
        let (mut d, mut t) = (vec![0.0; w * h], vec![0.0; w * h]);
        blur5(&src, &mut d, &mut t, w, h);
        assert!(d.iter().all(|v| (v - 2.0).abs() < 1e-6));
    }

    #[test]
    fn max_abs_filter_spreads_peak() {
        let (w, h) = (7, 5);
        let mut x = vec![0.0f32; w * h];
        x[2 * w + 3] = -4.0;
        let m = max_abs_filter(&x, w, h, 1);
        for y in 0..h {
            for xx in 0..w {
                let near = y.abs_diff(2) <= 1 && xx.abs_diff(3) <= 1;
                assert_eq!(m[y * w + xx], if near { 4.0 } else { 0.0 });
            }
        }
    }

    #[test]
    fn high_boost_keeps_flat_areas() {
        let (w, h) = (9, 9);
        let mut x = vec![2.0f32; w * h];
        high_boost_5x5(&mut x, w, h, 1.0);
        assert!(x.iter().all(|v| (v - 2.0).abs() < 1e-6));
    }
}
