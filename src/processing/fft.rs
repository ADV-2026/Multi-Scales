//! Small mixed-radix FFT (pure Rust, no dependencies) for the frequency-domain
//! directional transforms.
//!
//! Recursive decimation-in-time Cooley–Tukey: `n = p · m`, `p` taken from the
//! factorisation of `n` (radices 4, 2, 3, 5 first, any other prime via a
//! direct DFT butterfly). Use [`fast_len`] to pick 5-smooth sizes.

use std::ops::{Add, AddAssign, Mul, Sub};

/// Complex number, `f32` (enough for 16-bit images; frame reconstruction
/// error stays ≈ 1e-6 relative).
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Complex {
    pub re: f32,
    pub im: f32,
}

impl Complex {
    pub const ZERO: Self = Self { re: 0.0, im: 0.0 };

    #[inline]
    pub const fn new(re: f32, im: f32) -> Self {
        Self { re, im }
    }

    #[inline]
    pub fn conj(self) -> Self {
        Self::new(self.re, -self.im)
    }

    #[inline]
    pub fn scale(self, s: f32) -> Self {
        Self::new(self.re * s, self.im * s)
    }
}

impl Add for Complex {
    type Output = Self;
    #[inline]
    fn add(self, o: Self) -> Self {
        Self::new(self.re + o.re, self.im + o.im)
    }
}

impl AddAssign for Complex {
    #[inline]
    fn add_assign(&mut self, o: Self) {
        self.re += o.re;
        self.im += o.im;
    }
}

impl Sub for Complex {
    type Output = Self;
    #[inline]
    fn sub(self, o: Self) -> Self {
        Self::new(self.re - o.re, self.im - o.im)
    }
}

impl Mul for Complex {
    type Output = Self;
    #[inline]
    fn mul(self, o: Self) -> Self {
        Self::new(
            self.re * o.re - self.im * o.im,
            self.re * o.im + self.im * o.re,
        )
    }
}

/// Smallest `m ≥ n` whose only prime factors are 2, 3 and 5.
pub fn fast_len(n: usize) -> usize {
    let is_smooth = |mut m: usize| {
        for p in [2, 3, 5] {
            while m.is_multiple_of(p) {
                m /= p;
            }
        }
        m == 1
    };
    (n.max(1)..)
        .find(|&m| is_smooth(m))
        .expect("unbounded range")
}

/// Precomputed plan for transforms of length `n`.
pub struct Fft {
    n: usize,
    factors: Vec<usize>,
    /// `twiddles[e] = exp(−2πi·e/n)`; `twiddles_inv` = conjugates.
    twiddles: Vec<Complex>,
    twiddles_inv: Vec<Complex>,
    /// Per generic radix `p` (not 2 or 4): the `p × p` DFT matrix `w_p^{q·r}`.
    dft_matrices: Vec<(usize, Vec<Complex>)>,
}

impl Fft {
    pub fn new(n: usize) -> Self {
        assert!(n > 0, "FFT length must be positive");
        let twiddles: Vec<Complex> = (0..n)
            .map(|e| {
                let a = -2.0 * std::f64::consts::PI * e as f64 / n as f64;
                Complex::new(a.cos() as f32, a.sin() as f32)
            })
            .collect();
        let factors = factorize(n);
        let mut dft_matrices: Vec<(usize, Vec<Complex>)> = Vec::new();
        for &p in &factors {
            if !(2..=5).contains(&p) && !dft_matrices.iter().any(|(q, _)| *q == p) {
                let m = (0..p * p)
                    .map(|i| {
                        let e = (i / p) * (i % p) % p;
                        let a = -2.0 * std::f64::consts::PI * e as f64 / p as f64;
                        Complex::new(a.cos() as f32, a.sin() as f32)
                    })
                    .collect();
                dft_matrices.push((p, m));
            }
        }
        let twiddles_inv = twiddles.iter().map(|t| t.conj()).collect();
        Self {
            n,
            factors,
            twiddles,
            twiddles_inv,
            dft_matrices,
        }
    }

    /// In-place transform. Forward: `X_k = Σ x_j e^{−2πijk/n}`;
    /// inverse: conjugate kernel **and** division by `n`.
    /// `scratch` must have length `n`.
    pub fn process(&self, data: &mut [Complex], scratch: &mut [Complex], inverse: bool) {
        assert_eq!(data.len(), self.n);
        assert_eq!(scratch.len(), self.n);
        scratch.copy_from_slice(data);
        self.rec(data, scratch, 0, 1, &self.factors, inverse);
        if inverse {
            let s = 1.0 / self.n as f32;
            data.iter_mut().for_each(|v| *v = v.scale(s));
        }
    }

    fn rec(
        &self,
        out: &mut [Complex],
        inp: &[Complex],
        offset: usize,
        stride: usize,
        factors: &[usize],
        inverse: bool,
    ) {
        let n = out.len();
        let Some((&p, rest)) = factors.split_first() else {
            out[0] = inp[offset];
            return;
        };
        let m = n / p;
        for (q, chunk) in out.chunks_exact_mut(m).enumerate() {
            self.rec(chunk, inp, offset + q * stride, stride * p, rest, inverse);
        }
        // Butterflies: out[k + r·m] = Σ_q w_n^{q·k} · out[q·m + k] · w_p^{q·r}
        let step = self.n / n; // w_n^e = W_N^{e·step}
        let mut tmp = [Complex::ZERO; 8];
        let mut big = Vec::new();
        let tmp: &mut [Complex] = if p <= 8 {
            &mut tmp[..p]
        } else {
            big.resize(p, Complex::ZERO);
            &mut big
        };
        let matrix = self
            .dft_matrices
            .iter()
            .find(|(q, _)| *q == p)
            .map(|(_, mat)| mat.as_slice());
        let tw = if inverse {
            &self.twiddles_inv
        } else {
            &self.twiddles
        };
        // sin(2π/3), and cos/sin of 2π/5, 4π/5 (sign of the sines flips for the inverse)
        let sgn = if inverse { -1.0 } else { 1.0 };
        let s3 = sgn * 0.866_025_4_f32;
        let (c51, c52) = (0.309_017_f32, -0.809_017_f32);
        let (s51, s52) = (sgn * 0.951_056_5_f32, sgn * 0.587_785_25_f32);
        // multiply by −i (forward) / +i (inverse)
        let rot = |c: Complex, s: f32| Complex::new(c.im * s, -c.re * s);
        for k in 0..m {
            // q·k·step < p·m·(N/n) = N, so no modulo is needed
            tmp[0] = out[k];
            for (q, t) in tmp.iter_mut().enumerate().skip(1) {
                *t = if k == 0 {
                    out[q * m]
                } else {
                    out[q * m + k] * tw[q * k * step]
                };
            }
            match p {
                2 => {
                    out[k] = tmp[0] + tmp[1];
                    out[m + k] = tmp[0] - tmp[1];
                }
                4 => {
                    // w_4 = −i (forward) / +i (inverse)
                    let rot = |c: Complex| {
                        if inverse {
                            Complex::new(-c.im, c.re)
                        } else {
                            Complex::new(c.im, -c.re)
                        }
                    };
                    let (a, b) = (tmp[0] + tmp[2], tmp[0] - tmp[2]);
                    let (c, d) = (tmp[1] + tmp[3], rot(tmp[1] - tmp[3]));
                    out[k] = a + c;
                    out[m + k] = b + d;
                    out[2 * m + k] = a - c;
                    out[3 * m + k] = b - d;
                }
                3 => {
                    let (a, b, c) = (tmp[0], tmp[1], tmp[2]);
                    let sum = b + c;
                    let mid = a - sum.scale(0.5);
                    let d = rot(b - c, s3);
                    out[k] = a + sum;
                    out[m + k] = mid + d;
                    out[2 * m + k] = mid - d;
                }
                5 => {
                    let a = tmp[0];
                    let (s1, d1) = (tmp[1] + tmp[4], tmp[1] - tmp[4]);
                    let (s2, d2) = (tmp[2] + tmp[3], tmp[2] - tmp[3]);
                    let m1 = a + s1.scale(c51) + s2.scale(c52);
                    let m2 = a + s1.scale(c52) + s2.scale(c51);
                    let r1 = rot(d1, s51) + rot(d2, s52);
                    let r2 = rot(d1, s52) - rot(d2, s51);
                    out[k] = a + s1 + s2;
                    out[m + k] = m1 + r1;
                    out[4 * m + k] = m1 - r1;
                    out[2 * m + k] = m2 + r2;
                    out[3 * m + k] = m2 - r2;
                }
                _ => {
                    let mat = matrix.expect("DFT matrix for generic radix");
                    for (r, row) in mat.chunks_exact(p).enumerate() {
                        let mut acc = Complex::ZERO;
                        for (&t, &wq) in tmp.iter().zip(row) {
                            acc += t * if inverse { wq.conj() } else { wq };
                        }
                        out[r * m + k] = acc;
                    }
                }
            }
        }
    }
}

/// Radices: 4s first, then 2, 3, 5, remaining primes.
fn factorize(mut n: usize) -> Vec<usize> {
    let mut f = Vec::new();
    while n.is_multiple_of(4) {
        f.push(4);
        n /= 4;
    }
    let mut p = 2;
    while n > 1 {
        while n.is_multiple_of(p) {
            f.push(p);
            n /= p;
        }
        p += 1;
        if p * p > n && n > 1 {
            f.push(n);
            break;
        }
    }
    f
}

/// Complex 2-D image, row-major (`width × height`).
#[derive(Clone, Debug)]
pub struct Spectrum {
    pub width: usize,
    pub height: usize,
    pub data: Vec<Complex>,
}

impl Spectrum {
    pub fn zeros(width: usize, height: usize) -> Self {
        Self {
            width,
            height,
            data: vec![Complex::ZERO; width * height],
        }
    }

    pub fn from_real(width: usize, height: usize, real: &[f32]) -> Self {
        assert_eq!(real.len(), width * height);
        Self {
            width,
            height,
            data: real.iter().map(|&r| Complex::new(r, 0.0)).collect(),
        }
    }

    /// 2-D FFT in place: rows, transpose, rows (= columns), transpose back.
    pub fn fft2(&mut self, inverse: bool) {
        let (w, h) = (self.width, self.height);
        rows_fft(&mut self.data, w, inverse);
        let mut t = transpose(&self.data, w, h);
        rows_fft(&mut t, h, inverse);
        self.data = transpose(&t, h, w);
    }
}

fn rows_fft(data: &mut [Complex], len: usize, inverse: bool) {
    let plan = Fft::new(len);
    let mut scratch = vec![Complex::ZERO; len];
    for row in data.chunks_exact_mut(len) {
        plan.process(row, &mut scratch, inverse);
    }
}

/// Blocked transpose of a `w × h` matrix (cache friendly).
fn transpose(src: &[Complex], w: usize, h: usize) -> Vec<Complex> {
    const B: usize = 32;
    let mut dst = vec![Complex::ZERO; w * h];
    for y0 in (0..h).step_by(B) {
        for x0 in (0..w).step_by(B) {
            for y in y0..(y0 + B).min(h) {
                for x in x0..(x0 + B).min(w) {
                    dst[x * h + y] = src[y * w + x];
                }
            }
        }
    }
    dst
}

#[cfg(test)]
mod tests {
    use super::*;

    fn naive_dft(x: &[Complex], inverse: bool) -> Vec<Complex> {
        let n = x.len();
        let sign = if inverse { 1.0 } else { -1.0 };
        (0..n)
            .map(|k| {
                let mut acc = (0.0f64, 0.0f64);
                for (j, v) in x.iter().enumerate() {
                    let a = sign * 2.0 * std::f64::consts::PI * (j * k) as f64 / n as f64;
                    let (s, c) = a.sin_cos();
                    acc.0 += f64::from(v.re) * c - f64::from(v.im) * s;
                    acc.1 += f64::from(v.re) * s + f64::from(v.im) * c;
                }
                let d = if inverse { n as f64 } else { 1.0 };
                Complex::new((acc.0 / d) as f32, (acc.1 / d) as f32)
            })
            .collect()
    }

    fn signal(n: usize) -> Vec<Complex> {
        (0..n)
            .map(|i| Complex::new(((i * 37) % 11) as f32 - 5.0, ((i * 13) % 7) as f32 * 0.5))
            .collect()
    }

    #[test]
    fn matches_naive_dft_for_many_sizes() {
        for n in [1, 2, 3, 4, 5, 6, 7, 8, 12, 16, 30, 49, 60, 64, 77, 120] {
            let plan = Fft::new(n);
            let x = signal(n);
            for inverse in [false, true] {
                let mut y = x.clone();
                let mut s = vec![Complex::ZERO; n];
                plan.process(&mut y, &mut s, inverse);
                let e = naive_dft(&x, inverse);
                for (a, b) in y.iter().zip(&e) {
                    let tol = 1e-4 * (1.0 + b.re.abs() + b.im.abs());
                    assert!(
                        (a.re - b.re).abs() < tol && (a.im - b.im).abs() < tol,
                        "n={n} inv={inverse}: {a:?} vs {b:?}"
                    );
                }
            }
        }
    }

    #[test]
    fn fft2_roundtrip() {
        let (w, h) = (30, 18);
        let real: Vec<f32> = (0..w * h).map(|i| ((i * 7919) % 101) as f32).collect();
        let mut s = Spectrum::from_real(w, h, &real);
        s.fft2(false);
        s.fft2(true);
        for (a, &b) in s.data.iter().zip(&real) {
            assert!((a.re - b).abs() < 1e-3 && a.im.abs() < 1e-3);
        }
    }

    #[test]
    fn fast_len_is_smooth() {
        assert_eq!(fast_len(1), 1);
        assert_eq!(fast_len(7), 8);
        assert_eq!(fast_len(1025), 1080);
        assert_eq!(fast_len(1056), 1080);
        assert_eq!(fast_len(1152), 1152);
    }
}
