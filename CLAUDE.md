# CLAUDE.md

Guidance for Claude when working in this repository. The product spec lives in **AGENTS.md** — read it first; this file adds working conventions and architecture decisions.

## Project

Small Rust learning project: **multiscale contrast enhancement of 16-bit X-ray images**, comparing six approaches in one
application — isotropic **Laplacian pyramids, stationary wavelets, Hessian-steered scale space** and directional
**curvelets, contourlets, shearlets** (cf. the *Multiscale Transforms* book) — with an egui GUI that runs natively
(Windows desktop) and in the browser (WASM). Purely educational.

- Input: DICONDE/DICOM, 16-bit PNG, 16-bit TIFF
- Demo image embedded at startup: `images/DedMoroz.png` (1024×1024 crop, 16-bit grayscale, values ≈ 2700–50400;
  figure with small bright inclusions of ≈ 2–8 px — the tuning target)
- Reference result: `hessian/assets/image-20261105202530094.png` (left original, right enhanced)
- The three single-method predecessor apps live in `pyramids/`, `wavelets/`, `hessian/` (each with its own CLAUDE.md
  describing tuning history). They are **reference only**; all new work happens in the root crate (`src/`).

## Build & run

```sh
cargo run --release                 # desktop (always use --release for image work)
cargo check --target wasm32-unknown-unknown
trunk build --release --public-url . --no-default-features   # web → dist/ (needs: rustup target add wasm32-unknown-unknown; cargo install trunk)
trunk serve --release --no-default-features                   # web dev server
cargo test
cargo clippy --all-targets -- -D warnings
cargo fmt
```

Web build notes: `--no-default-features` drops the `dicom-codecs` feature (compressed DICOM), so the web version reads uncompressed
DICOM only. `getrandom` 0.3 (pulled in via `ahash`) gets the `wasm_js` feature as a wasm-only dependency. Open `dist/index.html`
over HTTP (e.g. `python -m http.server -d dist`), not via `file://`.

Dev builds optimize dependencies (`[profile.dev.package."*"]`), but our own processing code is still slow in debug — prefer
`--release` for anything interactive.

## Architecture

```
src/
  main.rs            native + wasm entry points (cfg-gated), eframe setup
  app.rs             egui App: menu bar, toolbar, split viewer, one control panel per side (`Pane`), status bar
  viewer.rs          ViewState (zoom = screen pt per image px, center = image coord, split = splitter fraction),
                     show_split_viewer (two `Half`s, one transform), to_color_image (16→8 bit, downsamples above max texture side)
  image16.rs         Image16 + min/max + percentile window (no GUI deps)
  io.rs              load_image(bytes, name): PNG/TIFF via `image` (→ Luma16), DICOM via dicom-object/pixeldata
  processing/        pure Rust, no egui / IO deps
    mod.rs           Tone (brightness/contrast/sharpness), Method, Filter, Settings, Job; shared frame:
                     log-normalise → method → normalise + gamma (`enhance`)
    plane.rs         Plane (f32 work image) + mirror() border indexing — the ONE definition for all methods
    stats.rs         quantile_by, median_spread
    filters.rs       BINOMIAL5, blur5, high_boost_5x5
    filters.rs       … + max_abs_filter (coefficient envelope)
    lut.rs           DetailLut (soft power law φ; apply / apply_robust / apply_masked), SCurve (+ compress), level_gain
    fft.rs           Complex, mixed-radix FFT (radix 4/2/3/5 + generic), fast_len (5-smooth sizes), Spectrum::fft2
    frame.rs         frequency-domain tight frames: Meyer radial × directional windows (Angle / Slope geometry),
                     process(x, windows, modify): pad → FFT → per subband crop + IFFT → modify → FFT → sum → IFFT
    pyramids/        mod.rs: method; laplacian.rs: PyrDown/PyrUp, laplacian_pyramid, collapse (also used by contourlets)
    wavelets/        mod.rs: method; swt.rs: Wavelet (Haar/db2/db4), Kernel, à-trous smooth()
    hessian/         mod.rs: method + scale_space(); gauss.rs: Gaussian / box blur; strength.rs: σ²‖H‖; hesshist.rs: HessHist
    curvelets/       polar wedges (Euclidean radius, equal angles) on `frame`
    contourlets/     Laplacian pyramid + per-level directional split (equal slopes) on `frame`
    shearlets/       cone-adapted (square radius, equal slopes = shears) on `frame`
```

### Shared frame (`processing::enhance`)

1. `x = ln(v)`, normalised to ≈0..1 by the 0.1/99.9 % percentiles (log: detail contrast equal in dark and bright areas).
2. Method-specific decomposition / processing / reconstruction, each returning a log-domain `Plane`
   (`<method>::enhance`, all `fn(Plane, &Tone, &Params) -> Plane`).
3. Normalise 0.5/99.5 % → 0..65535, Brightness = gamma `2^(−1.5·b)`. Enhanced sides show 0..65535 directly; the
   "No filter" side shows the original with a 0.1/99.9 % linear window.

Common detail gain for every method: `g_k = 1 + (G_k − 1)·2·sharpness` (`lut::level_gain`), with a per-method gain table `G`.

### Methods

| | Pyramids | Wavelets | Hessian |
|---|---|---|---|
| Decomposition | Laplacian pyramid, decimated (2048→1024→…), PyrDown/PyrUp with [1 4 6 4 1]/16 | Stationary à-trous wavelet, full resolution, kernel = autocorrelation of Haar/db2/db4 scaling filter | Gaussian scale space, full resolution, σ = 1, 2, 4 … (DoG bands) |
| Specific params | levels 1…9 (default 6) | wavelet + levels 1…10 (default db2, 7) | scales 1…10 (default 6) |
| High frequencies | `g_k · φ(|L|/s_k)` (ε 0.03) + 5×5 high-boost on level 0 | same as pyramids | `g_k · φ(t_k)`, t_k = local Hessian strength (ε 0.05) — suppress function |
| Low frequency | S-curve LUT `m + spread·contrast·tanh(1.5u)/tanh(1.5)` | same S-curve | linear `contrast` + HessHist (Hessian-weighted, clip-limited histogram CDF) |
| Gains G | [1.8, 3.8, 3.4, 2.0] | [1.3, 3.0, 3.4, 2.8, 1.6, 1.0] | [1.5, 3.8, 4.2, 3.4, 2.2, 1.4, 1.0] |
| Power-law exponent p | 0.5 | 0.6 | 0.5 (on Hessian strength) |
| 1024² release (cloud VM) | ≈ 0.07 s | ≈ 0.15 s | ≈ 0.28 s |

Common Tone defaults: **brightness −0.2** (enhanced images are otherwise rather bright), **contrast 0.35**, sharpness 0.5.

### Directional methods (curvelets, contourlets, shearlets)

All three use the frequency-domain frame engine `frame.rs` (redundant, non-decimated in direction → no aliasing when
coefficients are modified, exact reconstruction, tests `identity_reconstructs_exactly`, `windows_form_partition_of_unity`):

- Windows `W = R_j(r) · A_l(direction)` with `Σ W² = 1`. Radial: Meyer `Φ_j(r) = L(2^{j+1} r)`, `R_j = √(Φ_{j−1}² − Φ_j²)`;
  band 0 (finest) = `r > ¼`, band `j ≥ 1` = `2^{−j−2} … 2^{−j}` → every band but the finest is computed on a cropped grid
  ≤ half size. Directional: Meyer bumps over the direction coordinate (angle θ mod π, or the periodic slope coordinate
  τ ∈ [−1, 3) joining horizontal and vertical cone).
- Real coefficients: windows symmetric `W(−ω) = W(ω)`; on Nyquist row/column of even grids the window is symmetrised (RMS over
  aliases) — without that the directional coefficients become complex (bug found by the reconstruction test).
- Two real subbands share one complex FFT; radial values and direction coordinates are cached per crop box.
- Padding: image at the top-left of a 5-smooth canvas (≥ +32 px); the pad blends the mirror continuation of the right/bottom
  border into that of the left/top border (Meyer ν), so the periodic FFT sees no jump (otherwise ramps get ringing).
- Finest band isotropic for curvelets/shearlets (as CurveLab's "wavelets at the finest scale"; noise-dominated, and directional
  wedges at Nyquist would need 16 full-size FFTs), finest pyramid level undirected for contourlets.
- Directions: `finest` at scale 1, halved every second scale (parabolic scaling), ≥ 4 (`curvelets::directions`).

| | Curvelets | Contourlets | Shearlets |
|---|---|---|---|
| Multiscale | Meyer annuli (Euclidean r) | Laplacian pyramid (decimated, spatial) | Meyer squares (max-norm r) |
| Directions | equal **angles** (rotation) | equal **slopes** per level (DFB wedges) | equal **slopes** on 2 cones (shear) |
| Params (default) | scales 2…6 (5), angles 8/16/32 (16) | levels 1…8 (6), directions 8/16/32 (16) | scales 2…6 (5), shears 8/16/32 (16) |
| Detail gain | `apply_masked` (envelope r = 12), p 0.5 | `apply_robust`, p 0.5 (+ high-boost L0) | `apply_masked` (r = 12), p 0.5 |
| Gains G | [1.8, 4.0, 3.8, 2.4, 1.4, 1.0] | [2.0, 4.0, 3.4, 1.8] | [1.8, 4.0, 3.8, 2.4, 1.4, 1.0] |
| 1024² release (cloud VM) | ≈ 1.0–1.3 s | ≈ 0.7 s | ≈ 1.0–1.2 s |

**Envelope-steered gain (`DetailLut::apply_masked`).** With the plain power law, the oscillating tails of the strong wall edge
in the directional subbands count as "faint detail" and are boosted up to ≈ 6× → wavy **echo contours** in the background
(ringing metric 6.2 vs 2.5–3.0 for the isotropic methods). Steering φ by the local max of |c| (radius 12 grid px) makes the
tails inherit the edge's large envelope: ringing 6.2 → 3.7, halo 75 → 60 GL, dot contrast unchanged. Contourlets don't need it
(directional split on compact pyramid levels; masking only raised their grain via the output stretch).

**Remaining trade-off.** Curvelets/shearlets boost faint *linear* structure — including the detector's column-wise gain
pattern → fine vertical streak texture in flat areas (ringing 3.7). Lowering coarse gains did not help (it comes from scales
1–2). This is inherent: the same property reveals faint cracks.

**Ridgelets: deliberately not implemented.** Ridgelets (Radon transform + 1-D wavelet) are optimal for straight lines that
cross the *whole* image; our targets are small isotropic inclusions and curved outlines. Local (block) ridgelets give block
artefacts and in the book serve mainly as the building block of first-generation curvelets — second-generation curvelets
supersede them here.

### Tuning for small-defect visibility (2026-12-01, `images/DedMoroz.png` 1024²)

(First tuning round at brightness 0 for the three isotropic methods; the final table for all six methods at the
default brightness −0.2 follows below.)

Goal: small inclusions clearly visible on an 8-bit display, without objectionable grain or halo. Measured on the displayed
8-bit result (enhanced 16-bit >> 8):
- **dot** – median contrast of 28 auto-detected inclusions (blob detector: DoG + both Hessian eigenvalues negative, ≥ 55 px
  inside the figure), core r ≤ 2 px minus median of annulus 5–9 px, in grey levels (GL)
- **noise** – std of the high-pass residual (img − G₁.₅ * img) inside the figure, GL
- **CNR** = dot / noise; **halo** – max mean overshoot in 2-px bands outside the outline vs. far background, GL

| | dot GL | noise GL | CNR | halo GL |
|---|---|---|---|---|
| original, linear window | 10.5 | 0.9 | 11.2 | 10 |
| old defaults pyr / wav / hess | 26 / 26 / 32 | 2.7 / 2.3 / 2.8 | 9.7 / 11.2 / 11.1 | 73 / 64 / 66 |
| **new defaults** pyr / wav / hess | **35 / 38 / 43** | 2.9 / 2.8 / 2.8 | **12.2 / 13.4 / 15.4** | 75 / 61 / 70 |

Findings: (1) the user sliders barely change inclusion contrast — the output stretch (0.5/99.5 %) is dominated by the strong
wall edge, so the lever is the power-law exponent: lower p compresses strong edges harder and frees display range for faint
detail (p 0.7 → 0.5: dot +30 %). (2) The finest level is mostly detector noise: lowering its gain (≈ 3 → 1.3–1.8) cuts grain
≈ 25 % at almost no dot loss; the boost moved to levels/bands 1–3 (≈ 2–8 px = inclusion size). (3) Coarse gains hardly
change the halo (it is overshoot of the very strong wall edge; ≈ 10 GL of rim is in the original); halo/dot ratio improved
from ≈ 2.8 to 1.6–2.1. (4) Contrast 0.35 instead of 0.2: ≈ 5–10 GL less halo, same dot contrast. (5) db2 ≈ db4 > Haar.
All three methods were tuned to a similar grain level (≈ 2.8–2.9 GL) so the comparison is fair. The earlier tuning (methods
matched to each other on `*/images/Part1–3.png`) is documented in `pyramids/CLAUDE.md` and `hessian/CLAUDE.md`. Each decomposition must reconstruct exactly
(tests: `pyramid_reconstructs_exactly`, `decomposition_reconstructs_exactly`, `scale_space_reconstructs_exactly`).

**All six methods, final defaults (brightness −0.2; GL values are higher than in the table above because of the gamma).**
`ring` = std of the band-pass (G₂ − G₁₂) of the background 15–150 px outside the outline (echo contours, streaks).

| | dot GL | noise GL | CNR | halo GL | ring |
|---|---|---|---|---|---|
| original, linear window | 10.5 | 0.9 | 11.2 | 10 | 1.6 |
| Pyramids | 40.5 | 3.3 | 12.5 | 89 | 3.1 |
| Wavelets | 43.6 | 3.2 | 13.7 | 74 | 2.8 |
| Hessian | 50.7 | 3.2 | 16.0 | 84 | **2.5** |
| Curvelets | **54.0** | 3.0 | **18.1** | 61 | 3.7 |
| Contourlets | 42.1 | 3.1 | 13.5 | 72 | **2.5** |
| Shearlets | 51.7 | 3.1 | 16.6 | **59** | 3.6 |

Summary: Curvelets/Shearlets show the small inclusions best (highest CNR, lowest halo) at the price of faint streak texture;
Hessian is the best artefact-free all-rounder; Contourlets ≈ Wavelets with less halo; Pyramids fastest.

**Artefact watch-outs.** Mild halos along strong contours are inherent to low-frequency compression (most visible as a bright
rim along the dark outer wall of DedMoroz). Decimated DWT was rejected earlier (gains break alias
cancellation → block artefacts); do not reintroduce it. Keep filtering moderate (AGENTS.md: "not very aggressive").

## GUI

```
+------------------------------------------------------------------+
| MenuBar:  File | Help                                            |
+------------------------------------------------------------------+
| ToolBar: Zoom In | Zoom Out | Fit | 1:1 | Pan | ⇄ Swap           |
+------------------------------------------------------------------+
| Left image   |                 |                 | Right image   |
| Method ▾     |                 |                 | Method ▾      |
| Brightness   |   left result  <|>  right result  | Brightness    |
| Contrast     |                 |                 | Contrast      |
| Sharpness    |          splitter (drag)          | Sharpness     |
| ---          |                 |                 | ---           |
| Specific     |                 |                 | Specific      |
+--------------+-----------------------------------+---------------+
| Status bar: file, size, range, zoom, x y orig *Left Right        |
+------------------------------------------------------------------+
```

- Method per side: No filter (original), Pyramids, Wavelets, Hessian | Curvelets, Contourlets, Shearlets (separator between
  isotropic and directional in the selector). Defaults: left = original, right = wavelets.
- Each side keeps its own `Settings` (tone + all three methods' params), so switching method back and forth keeps values.
  Only the selected method's parameters form the `Job` (cache key), so hidden params never trigger re-processing.
- "Specific": Pyramids → levels; Wavelets → wavelet selector + levels; Hessian → scales; Curvelets → scales + angles;
  Contourlets → levels + directions; Shearlets → scales + shears (direction counts as toggle buttons 8/16/32).
  Tone sliders are disabled for "No filter".
- One image area, one ViewState: both results use the same image→screen transform, the splitter clips them; zoom/pan always synced.
  Splitter: drag to move, double-click to centre; double-click image = fit. Dragging the splitter must not pan.
- Processing: one stale side per frame, synchronous, after the pointer is released, announced one frame ahead ("Processing…").
  "No filter" reuses the original texture (no processing).
- Menu: File → Open DICONDE…, Exit (desktop only); Help → About….

## egui 0.37 API notes (changed a lot since 0.32)

- `eframe::App` implements `fn ui(&mut self, ui: &mut egui::Ui, frame)` (not `update(ctx)`); `Ui` derefs to `Context`.
- Panels: `egui::Panel::top/bottom/left/right(id_salt)…show(ui, …)`; `CentralPanel::default().show(ui, …)`. `SidePanel`/`TopBottomPanel`/`show_inside` are deprecated.
- Menus: `egui::MenuBar::new().ui(ui, …)`, `ui.menu_button(…)`, close with `ui.close()`.
- `Id::new` is deprecated — use `ui.id().with("salt")`, `Id::unique`, or `ComboBox::from_id_salt(…)`.
- `default_fonts` is not a default eframe feature anymore; we use `default-features = false` + explicit list.
- When unsure, read the source in `%USERPROFILE%\.cargo\registry\src\…\egui-0.37.0`.

## Conventions (idiomatic Rust)

- `processing/` has no egui/IO dependencies → unit-testable, identical on WASM. GUI types never leak into it.
- One definition per concept: `Plane`, `mirror`, `quantile_by`, `DetailLut`, `SCurve`, `blur5` live once in `processing/`;
  methods import them. Don't copy helpers into method modules.
- Parameters are plain `Copy + PartialEq` structs with `Default`; enums (`Method`, `Wavelet`, `Filter`) instead of flags/ints;
  `match` exhaustively, no `_` arms on our own enums where avoidable. Per-method `Params` are named `pyramids::Params` etc.
- Core image type: `Image16 { width, height, data: Vec<u16> }`; work buffers in `f32`. Borders mirrored everywhere.
- Iterators / `chunks_exact` / `zip` over index loops where it stays readable; no `unsafe`.
- Tuning: change constants at the top of the method's `mod.rs`; verify on `images/DedMoroz.png` with the metrics above
  (dot contrast, noise, CNR, halo), and visually at 1:1.
- No threads/`rayon` in shared code — WASM is single-threaded.
- File dialogs via `rfd` (async on WASM). File → Exit is desktop-only (`#[cfg(not(target_arch = "wasm32"))]`).
- `cargo clippy --all-targets -- -D warnings` and `cargo fmt` clean before committing.
- Paths in docs use `/`; the dev machine is Windows (`R:\advent2026-dev\multi-scales`).

## Status

- [x] Root crate `multi-scales` merging `pyramids/`, `wavelets/`, `hessian/` into `src/`
- [x] Shared processing frame + `Method` / `Settings` / `Job`; shared `Plane`, `mirror`, stats, filters, LUTs
- [x] Split viewer with configurable halves; left/right control panels with method selector, tone sliders, specific params
- [x] Status bar shows original + both sides' values; Swap button
- [x] 35 unit tests in `processing/` (all three reconstructions, cross-method behaviour tests, settings/job logic)
- [x] First desktop build of the merged GUI
- [x] Defaults re-tuned for small-defect visibility on the cropped `DedMoroz.png` (see Tuning)
- [x] Curvelets, Contourlets, Shearlets (own FFT + frequency-domain frame engine), envelope-steered gain; Ridgelets rejected
  (see Directional methods); default brightness −0.2; 43 unit tests
- [ ] GUI for the three new methods written offline — first build may need small egui API fixes
- [ ] Later: speed up the directional methods (real-input FFT, SIMD, background thread)
- [ ] Later: background thread on desktop; show per-level decomposition images (educational view); difference view L − R
