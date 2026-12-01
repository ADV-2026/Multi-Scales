//! 16-bit grayscale image type (no GUI dependencies).

/// A single-channel 16-bit image, row-major.
#[derive(Clone, Debug)]
pub struct Image16 {
    pub width: usize,
    pub height: usize,
    pub data: Vec<u16>,
}

impl Image16 {
    pub fn new(width: usize, height: usize, data: Vec<u16>) -> Self {
        assert_eq!(width * height, data.len(), "pixel buffer size mismatch");
        Self {
            width,
            height,
            data,
        }
    }

    #[inline]
    pub fn get(&self, x: usize, y: usize) -> u16 {
        self.data[y * self.width + x]
    }

    pub fn min_max(&self) -> (u16, u16) {
        self.data
            .iter()
            .fold((u16::MAX, u16::MIN), |(lo, hi), &v| (lo.min(v), hi.max(v)))
    }

    /// Display window from histogram percentiles (e.g. 0.001 / 0.999),
    /// which ignores a few outlier pixels.
    pub fn percentile_window(&self, lo: f64, hi: f64) -> (u16, u16) {
        let mut hist = vec![0u32; 65536];
        for &v in &self.data {
            hist[v as usize] += 1;
        }
        let n = self.data.len() as f64;
        let (lo_target, hi_target) = (lo * n, hi * n);
        let (mut lo_v, mut hi_v) = (0u16, u16::MAX);
        let mut acc = 0.0f64;
        let mut lo_found = false;
        for (v, &count) in hist.iter().enumerate() {
            acc += f64::from(count);
            if !lo_found && acc > lo_target {
                lo_v = v as u16;
                lo_found = true;
            }
            if acc >= hi_target {
                hi_v = v as u16;
                break;
            }
        }
        if hi_v <= lo_v {
            hi_v = lo_v.saturating_add(1);
        }
        (lo_v, hi_v)
    }
}
