//! Scale-normalised Hessian feature strength.
//!
//! For a smoothed image `G = g_σ * x` the Hessian is
//!
//! ```text
//! H = | Gxx  Gxy |      eigenvalues λ1,2 = tr/2 ± sqrt(tr²/4 − det)
//!     | Gxy  Gyy |
//! ```
//!
//! Second derivatives are taken with central differences on the already
//! smoothed `G`, so the scale is set by σ. The *feature strength* is the
//! scale-normalised eigenvalue magnitude
//!
//! ```text
//! R = σ² · sqrt(λ1² + λ2²) = σ² · sqrt(Gxx² + Gyy² + 2·Gxy²)
//! ```
//!
//! (rotation invariant; the Frobenius norm equals the eigenvalue norm, so no
//! per-pixel eigen-decomposition is needed). With the σ² normalisation the
//! response of a structure is comparable across scales (Lindeberg γ = 2).
//! R is high on edges, lines, corners and texture, ≈ 0 in smooth regions and
//! on linear ramps — this is the texture detector of HessHist.

use crate::processing::plane::{Plane, mirror};

/// Second derivatives (Gxx, Gyy, Gxy) at (x, y), mirrored borders.
#[inline]
pub fn second_derivatives(g: &Plane, x: usize, y: usize) -> (f32, f32, f32) {
    let (w, h) = (g.width, g.height);
    let at = |xx: isize, yy: isize| g.data[mirror(yy, h) * w + mirror(xx, w)];
    let (xi, yi) = (x as isize, y as isize);
    let c = at(xi, yi);
    let gxx = at(xi + 1, yi) - 2.0 * c + at(xi - 1, yi);
    let gyy = at(xi, yi + 1) - 2.0 * c + at(xi, yi - 1);
    let gxy =
        0.25 * (at(xi + 1, yi + 1) - at(xi - 1, yi + 1) - at(xi + 1, yi - 1) + at(xi - 1, yi - 1));
    (gxx, gyy, gxy)
}

/// Feature strength map `R = σ²·‖H‖` of a plane smoothed at scale `sigma`.
pub fn hessian_strength(g: &Plane, sigma: f32) -> Vec<f32> {
    let (w, h) = (g.width, g.height);
    let norm = sigma * sigma;
    let mut out = vec![0.0f32; w * h];
    let d = &g.data;
    for y in 0..h {
        let interior_y = y >= 1 && y + 1 < h;
        for x in 0..w {
            let (gxx, gyy, gxy) = if interior_y && x >= 1 && x + 1 < w {
                // fast path, no mirroring
                let i = y * w + x;
                let c = d[i];
                (
                    d[i + 1] - 2.0 * c + d[i - 1],
                    d[i + w] - 2.0 * c + d[i - w],
                    0.25 * (d[i + w + 1] - d[i + w - 1] - d[i - w + 1] + d[i - w - 1]),
                )
            } else {
                second_derivatives(g, x, y)
            };
            out[y * w + x] = norm * (gxx * gxx + gyy * gyy + 2.0 * gxy * gxy).sqrt();
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Eigenvalues of the symmetric 2×2 Hessian, |λ1| ≥ |λ2|.
    #[inline]
    pub fn eigenvalues(gxx: f32, gyy: f32, gxy: f32) -> (f32, f32) {
        let half_tr = 0.5 * (gxx + gyy);
        let d = (0.25 * (gxx - gyy) * (gxx - gyy) + gxy * gxy).sqrt();
        let (a, b) = (half_tr + d, half_tr - d);
        if a.abs() >= b.abs() { (a, b) } else { (b, a) }
    }

    fn plane(w: usize, h: usize, f: impl Fn(f32, f32) -> f32) -> Plane {
        let data = (0..w * h)
            .map(|i| f((i % w) as f32, (i / w) as f32))
            .collect();
        Plane::new(w, h, data)
    }

    #[test]
    fn quadratic_has_exact_hessian() {
        // f = 0.5·a·x² + b·x·y + 0.5·c·y² → H = [[a, b], [b, c]]
        let (a, b, c) = (0.3, -0.2, 0.1);
        let p = plane(16, 16, |x, y| 0.5 * a * x * x + b * x * y + 0.5 * c * y * y);
        let (gxx, gyy, gxy) = second_derivatives(&p, 7, 9);
        assert!((gxx - a).abs() < 1e-3 && (gyy - c).abs() < 1e-3 && (gxy - b).abs() < 1e-3);
    }

    #[test]
    fn frobenius_equals_eigen_norm() {
        for &(xx, yy, xy) in &[(1.0f32, 2.0, 0.5), (-3.0, 1.0, 2.0), (0.0, 0.0, 1.0)] {
            let (l1, l2) = eigenvalues(xx, yy, xy);
            assert!(l1.abs() >= l2.abs());
            let fro = (xx * xx + yy * yy + 2.0 * xy * xy).sqrt();
            assert!(((l1 * l1 + l2 * l2).sqrt() - fro).abs() < 1e-5);
            assert!((l1 + l2 - (xx + yy)).abs() < 1e-5);
            assert!((l1 * l2 - (xx * yy - xy * xy)).abs() < 1e-4);
        }
    }

    #[test]
    fn ramp_has_no_feature_strength() {
        let p = plane(20, 12, |x, y| 0.1 * x - 0.05 * y + 3.0);
        let r = hessian_strength(&p, 2.0);
        // interior only: mirrored borders fold the ramp
        for y in 1..11 {
            for x in 1..19 {
                assert!(r[y * 20 + x] < 1e-4);
            }
        }
    }

    #[test]
    fn line_is_detected() {
        let p = plane(
            21,
            21,
            |x, _| if (x - 10.0).abs() < 0.5 { 1.0 } else { 0.0 },
        );
        let r = hessian_strength(&p, 1.0);
        assert!(r[10 * 21 + 10] > 1.5);
        assert!(r[10 * 21 + 3] < 1e-6);
    }
}
