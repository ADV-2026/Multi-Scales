# Multi-Scales

Multiscale image processing playground in Rust/egui featuring Hessian filters, pyramids, wavelets, curvelets, contourlets, and shearlets. Includes contrast enhancement, image decomposition, and a WASM demo that runs entirely in the browser.

**Seeing small defects in 16-bit X-ray images: six multiscale methods side by side.**

A 16-bit radiograph holds tens of thousands of grey levels, while a monitor shows 256. A plain linear window makes small defects disappear. Multiscale contrast enhancement splits the image into scales, compresses the large-scale brightness variation and boosts the fine detail. This educational project implements six such methods in one [egui](https://github.com/emilk/egui) application, for the desktop and the browser (WebAssembly), and compares them on the same image with synchronised zoom and pan.

![All six methods on the demo image](assets/comparison.png)
*Top row: original (linear window), Laplacian pyramid, stationary wavelet, Hessian. Bottom row: original, curvelets, contourlets, shearlets.*

![Detail at 1:1](assets/comparison_detail.png)
*1:1 detail. The small bright dots are inclusions of 2–8 px: barely visible in the original, clear after enhancement.*

## Features

- **Six methods**, all with the same Brightness / Contrast / Sharpness sliders plus method-specific parameters:

  | | Method | Decomposition | Specific parameters |
  |---|---|---|---|
  | isotropic | **Pyramids** | Laplacian pyramid (Burt & Adelson), decimated | levels |
  | | **Wavelets** | stationary "à trous" wavelet transform | wavelet (Haar / db2 / db4), levels |
  | | **Hessian** | Gaussian scale space, Hessian-steered gain + HessHist tone mapping | scales |
  | directional | **Curvelets** | frequency-domain tight frame, polar wedges (equal angles) | scales, angles |
  | | **Contourlets** | Laplacian pyramid + directional filter bank (non-subsampled) | levels, directions |
  | | **Shearlets** | cone-adapted frame, directions by shearing (equal slopes) | scales, shears |

- **Split viewer**: pick any method (or the original) for each half, drag the splitter, and zoom (wheel, buttons, Fit, 1:1) and pan both halves together. The status bar shows the pixel values of the original and both sides.
- **Input**: DICONDE / DICOM (uncompressed; compressed transfer syntaxes on desktop), 16-bit PNG, 16-bit TIFF. A demo image is embedded and loaded at start-up.
- **Pure Rust processing core** (`src/processing/`), with no GUI or I/O dependencies and no external numeric crates. It includes its own mixed-radix FFT, and the code is unit-tested. Every decomposition reconstructs the image exactly when the coefficients are left unchanged.
- **Runs natively** (Windows, Linux, macOS) **and in the browser** (WASM, via [trunk](https://trunkrs.dev)).

## Results

Measured on the demo image with default settings, on the 8-bit image you actually see. Inclusion contrast is the median of 28 auto-detected inclusions, in grey levels. CNR is inclusion contrast divided by grain. Halo is the overshoot outside the outline. Ringing measures echo contours and streaks in the background.

| | Inclusion contrast | Grain | CNR | Halo | Ringing | Time 1024²* |
|---|---|---|---|---|---|---|
| Original (linear window) | 10.5 | 0.9 | 11.2 | 10 | 1.6 | – |
| Pyramids | 40.5 | 3.3 | 12.5 | 89 | 3.1 | ≈ 0.07 s |
| Wavelets | 43.6 | 3.2 | 13.7 | 74 | 2.8 | ≈ 0.15 s |
| **Hessian** (default) | 50.7 | 3.2 | 16.0 | 84 | **2.5** | ≈ 0.3 s |
| Curvelets | **54.0** | 3.0 | **18.1** | 61 | 3.7 | ≈ 1.0–1.3 s |
| Contourlets | 42.1 | 3.1 | 13.5 | 72 | **2.5** | ≈ 0.7 s |
| Shearlets | 51.7 | 3.1 | 16.6 | **59** | 3.6 | ≈ 1.0–1.2 s |

\* single-threaded release build on a slow 2-core cloud VM.

In short: **Curvelets and Shearlets** make small defects most visible and have the smallest halo, but add a faint streak texture. **Hessian** is the best artefact-free all-rounder and the default. **Pyramids** are the fastest. Ridgelets were left out on purpose (they suit global straight lines, not small round defects). The full story, with formulas and tuning experiments, is in **[ALGORITHMS.md](ALGORITHMS.md)**.

## Build & run

Requirements: [Rust](https://rustup.rs) **1.88 or newer** (edition 2024).

```sh
cargo run --release          # desktop app (always use --release for image processing)
cargo test                   # unit tests of the processing core
cargo clippy --all-targets -- -D warnings
cargo fmt
```

On Windows, `build.cmd` builds both the desktop and the web version.

### Web (WebAssembly)

```sh
rustup target add wasm32-unknown-unknown
cargo install trunk
trunk serve --release --no-default-features                   # dev server
trunk build --release --public-url . --no-default-features    # static site in dist/
```

`--no-default-features` disables the `dicom-codecs` feature (compressed DICOM), which doesn't build for WASM, so the web version reads uncompressed DICOM only. Serve `dist/` over HTTP (for example `python -m http.server -d dist`), not via `file://`.

## Usage

| Action | How |
|---|---|
| Open an image | **File → Open DICONDE / PNG / TIFF…** |
| Choose a method per side | *Method* selector in the left / right panel |
| Adjust enhancement | Brightness, Contrast, Sharpness, plus method-specific controls; **Reset** restores the defaults |
| Zoom | mouse wheel / pinch, toolbar **Zoom In / Zoom Out / Fit / 1:1**, double-click image = fit |
| Pan | drag with left mouse (Pan mode) or middle mouse |
| Compare | drag the splitter; double-click it to centre; **⇄ Swap** exchanges left and right settings |

Processing runs when you release a slider. "Processing…" is shown while it runs.

## How it works

All methods share one frame. The image is converted to **log space** (X-ray attenuation is exponential, so defects have the same contrast in dark and bright areas there). It is then **decomposed** into detail layers and a low-frequency layer. Detail layers get a **soft power-law gain**, which boosts faint details more than strong edges and so avoids halos. The low-frequency layer is **compressed** (S-curve, or HessHist for the Hessian method). Finally the image is **reconstructed** and stretched to 16 bits with a brightness gamma. The directional methods use a frequency-domain tight frame (Meyer windows whose squares sum to 1) and an **envelope-steered gain**: coefficients are judged by their neighbourhood, so the side lobes of strong edges aren't turned into echo contours. See [ALGORITHMS.md](ALGORITHMS.md).

## Project structure

```
src/
  main.rs, app.rs, viewer.rs   egui application, split viewer, desktop + WASM entry points
  image16.rs, io.rs            16-bit image type, PNG / TIFF / DICOM loading
  processing/                  pure-Rust core (no GUI deps)
    mod.rs                     Method, Settings, Job, shared log → method → 16-bit pipeline
    plane.rs stats.rs filters.rs lut.rs   shared building blocks
    fft.rs frame.rs            mixed-radix FFT, frequency-domain tight-frame engine
    pyramids/ wavelets/ hessian/          isotropic methods
    curvelets/ contourlets/ shearlets/    directional methods
images/DedMoroz.png            demo image (1024×1024, 16-bit)
assets/                        comparison images
ALGORITHMS.md                  detailed explanation of all methods (article)
AGENTS.md                      product specification
CLAUDE.md                      architecture, conventions, tuning notes
pyramids/ wavelets/ hessian/   earlier single-method versions (reference only)
```

## References

- P. J. Burt, E. H. Adelson, *The Laplacian Pyramid as a Compact Image Code*, IEEE Trans. Communications, 1983
- I. Daubechies, *Ten Lectures on Wavelets*, SIAM (CBMS-NSF Regional Conference Series in Applied Mathematics 61), 1992
- J.-L. Starck, F. Murtagh, *Astronomical Image and Data Analysis* (à trous algorithm)
- Fan et al., *HessHist: A Hessian-matrix weighted histogram for image contrast enhancement*, IET Image Processing, 2022
- A. Vyas, S. Yu, J. Paik, *Multiscale Transforms with Application to Image Processing*, Springer, 2018
- J.-L. Starck, F. Murtagh, E. Candès, D. Donoho, *Gray and color image contrast enhancement by the curvelet transform*, IEEE TIP, 2003
- A. L. da Cunha, J. Zhou, M. N. Do, *The nonsubsampled contourlet transform*, IEEE TIP, 2006
- S. Häuser, G. Steidl, *Fast Finite Shearlet Transform*, 2012
- A. V. Bronnikov, G. Duifhuis, *Wavelet-based image enhancement in x-ray imaging and tomography*, Applied Optics 37(20), 4437, 1998, [doi:10.1364/AO.37.004437](https://doi.org/10.1364/AO.37.004437)
- M. Liu, S. Mei, P. Liu, Y. Gasimov, C. Cattani, *A New X-ray Medical-Image-Enhancement Method Based on Multiscale Shannon–Cosine Wavelet*, Entropy 24(12), 1754, 2022, [doi:10.3390/e24121754](https://doi.org/10.3390/e24121754)

More references are in [ALGORITHMS.md](ALGORITHMS.md#references).

## Status

An educational project, built step by step. Possible next steps: faster directional transforms (real-input FFT, SIMD, background thread), a view of the individual decomposition levels.
