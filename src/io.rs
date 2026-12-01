//! Image loading: 16-bit PNG / TIFF via `image`, DICOM / DICONDE via `dicom-*`.

use crate::image16::Image16;

/// Load an image from raw file bytes. `name` is only used as a format hint.
pub fn load_image(bytes: &[u8], name: &str) -> Result<Image16, String> {
    let lower = name.to_ascii_lowercase();
    let has_dicm_magic = bytes.len() > 132 && &bytes[128..132] == b"DICM";
    let dicom_ext = [".dcm", ".dicom", ".dic"]
        .iter()
        .any(|e| lower.ends_with(e));

    if has_dicm_magic || dicom_ext {
        return load_dicom(bytes);
    }
    match load_raster(bytes) {
        Ok(img) => Ok(img),
        // Some DICOM files have no preamble / extension: try as a last resort.
        Err(e) => load_dicom(bytes).map_err(|_| e),
    }
}

/// PNG / TIFF (any bit depth, converted to 16-bit luma).
fn load_raster(bytes: &[u8]) -> Result<Image16, String> {
    let img = image::load_from_memory(bytes).map_err(|e| format!("Image decode error: {e}"))?;
    let luma = img.into_luma16();
    let (w, h) = luma.dimensions();
    Ok(Image16::new(w as usize, h as usize, luma.into_raw()))
}

/// DICOM / DICONDE, first frame, raw stored values (no modality/VOI LUT).
fn load_dicom(bytes: &[u8]) -> Result<Image16, String> {
    use dicom_object::OpenFileOptions;
    use dicom_object::file::ReadPreamble;
    use dicom_pixeldata::{
        ConvertOptions, ModalityLutOption, PhotometricInterpretation, PixelDecoder,
    };

    let obj = OpenFileOptions::new()
        .read_preamble(ReadPreamble::Auto)
        .from_reader(std::io::Cursor::new(bytes))
        .map_err(|e| format!("DICOM read error: {e}"))?;

    let pixels = obj
        .decode_pixel_data()
        .map_err(|e| format!("DICOM pixel decode error: {e}"))?;

    let width = pixels.columns() as usize;
    let height = pixels.rows() as usize;
    let spp = pixels.samples_per_pixel() as usize;
    let monochrome1 =
        *pixels.photometric_interpretation() == PhotometricInterpretation::Monochrome1;

    let options = ConvertOptions::new().with_modality_lut(ModalityLutOption::None);
    let values: Vec<f32> = pixels
        .to_vec_frame_with_options(0, &options)
        .map_err(|e| format!("DICOM pixel conversion error: {e}"))?;

    // Collapse colour samples to gray (unusual for X-ray, but be tolerant).
    let gray: Vec<f32> = if spp > 1 {
        values
            .chunks_exact(spp)
            .map(|c| c.iter().sum::<f32>() / spp as f32)
            .collect()
    } else {
        values
    };
    if gray.len() < width * height {
        return Err(format!(
            "DICOM pixel data too short: {} values for {width}x{height}",
            gray.len()
        ));
    }

    let (min, max) = gray
        .iter()
        .fold((f32::MAX, f32::MIN), |(lo, hi), &v| (lo.min(v), hi.max(v)));
    // Keep native values when they already fit in u16, otherwise stretch min..max.
    let fits = min >= 0.0 && max <= 65535.0;
    let scale = if fits {
        1.0
    } else {
        65535.0 / (max - min).max(1.0)
    };
    let offset = if fits { 0.0 } else { min };

    let mut data: Vec<u16> = gray[..width * height]
        .iter()
        .map(|&v| ((v - offset) * scale).round().clamp(0.0, 65535.0) as u16)
        .collect();

    if monochrome1 {
        // MONOCHROME1: high value = dark. Invert within the used range.
        let (lo, hi) = data
            .iter()
            .fold((u16::MAX, 0u16), |(a, b), &v| (a.min(v), b.max(v)));
        for v in &mut data {
            *v = hi - (*v - lo);
        }
    }

    Ok(Image16::new(width, height, data))
}
