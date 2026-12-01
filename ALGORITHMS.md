# Seeing the Invisible: Six Multiscale Ways to Enhance 16-bit X-ray Images

*An educational comparison of Laplacian pyramids, stationary wavelets, Hessian-steered scale space, curvelets, contourlets and shearlets, written in Rust.*

![All six methods](assets/comparison.png)
*Same 16-bit X-ray, default settings. Top row: original (linear window), Laplacian pyramid, stationary wavelet, Hessian. Bottom row: original, curvelets, contourlets, shearlets.*

![Detail at 1:1](assets/comparison_detail.png)
*Detail at 1:1, same layout. The small bright dots are inclusions of 2–8 px: barely visible in the original, obvious after enhancement.*

---

## The problem: 65,536 grey levels, a screen that shows 256

A digital X-ray detector records 12 to 16 bits per pixel, so a single image can hold tens of thousands of distinct grey levels. Thick material and thin material, dense parts and the open background all appear in the same frame. A normal monitor, however, shows **8 bits: 256 levels**.

The simplest fix is a linear window: map the darkest useful value to black, the brightest to white, and interpolate in between. The result is the leftmost image above. It is technically correct and looks flat. A crack, a pore or a thin wire inside the part might differ from its surroundings by 50 grey levels out of 35,000. After mapping to 8 bits, that's less than one display step, so it disappears.

Changing the window doesn't solve it. Narrow it to see detail in the dark areas and everything bright saturates to white. Widen it and every fine detail is gone. It's the same trade-off HDR photography faces. Radiography solved it decades ago with a simple observation:

> **The large-scale brightness variation is what uses up the dynamic range. The information you want lives in the small-scale details.**

So split the image by scale. Compress the coarse layers, amplify the fine ones, then put the image back together. That's **multiscale contrast enhancement**, and it's the core of the image processing in medical and industrial X-ray systems.

I wanted to understand it properly, so I implemented it six different ways (three isotropic, three directional) and put them all into one application where any two can be compared side by side. Here's what I learned.

---

## The shared frame

All six methods share the same frame and differ only in the middle step.

### Step 1: go logarithmic

X-ray attenuation is exponential: the intensity behind a material of thickness *d* is `I = I₀·e^(−μd)`. A small defect therefore changes the intensity by a fixed **percentage**, not a fixed amount. In absolute terms, the same pore is a 500-level step in a bright area and a 20-level step in a dark one.

Taking the logarithm turns ratios into differences:

```
x = (ln v − ln v_lo) / (ln v_hi − ln v_lo)
```

where `v_lo` and `v_hi` are the 0.1 % and 99.9 % percentiles, so a few hot or dead pixels can't set the scale. In log space, a given defect has the same contrast everywhere. That's exactly what we want, because the same detail filter can then be used for the whole image.

### Step 2: decompose, process, reconstruct

Every method writes the image as

```
x = low-frequency layer + Σ detail layers
```

then applies two different kinds of processing:

- **Detail layers (high frequencies)** are amplified, but with a **soft power law** rather than a constant gain:

  ```
  w' = g_k · w · φ(|w| / s_k)      φ(t) = ((t² + ε²) / (1 + ε²))^((p − 1)/2)
  ```

  `s_k` is a robust scale for the layer (99.5 % quantile of |w|). With `p < 1` (I ended up at 0.5–0.6), φ is large for weak coefficients and small for strong ones. **Faint details get the biggest boost, and strong edges are left almost alone.** That one detail matters most: a constant gain would turn every strong edge into a bright halo. The small `ε` keeps φ finite near zero, so pure noise isn't amplified without limit.

  The per-level gain comes from the Sharpness slider: `g_k = 1 + (G_k − 1) · 2 · sharpness`. Sharpness 0 means no boost, 0.5 means the tuned gain `G_k`, and 1.0 means `2G_k − 1`. Medium scales get the most boost, the finest level is held back (that's where noise lives), and coarse levels stay close to 1 (that's where wide halos come from).

- **The low-frequency layer** is compressed with a lookup table. Its job is to bring the bright and dark regions closer together, which frees up display range for the details.

### Step 3: back to 16 bits

The reconstructed log image is stretched between its 0.5 % and 99.5 % percentiles to fill 0…65535, and a gamma curve `2^(−1.5·brightness)` provides the Brightness slider.

**Brightness, Contrast and Sharpness mean the same thing for all six methods.** Only the decomposition changes, which is what makes the comparison fair.

---

## Algorithm 1: Laplacian pyramid

*Burt & Adelson, 1983. The classic, and still the workhorse.*

### Idea

Repeatedly blur and halve the image: 2048 → 1024 → 512 → 256 … This is a **Gaussian pyramid**:

```
G₀     = x
G_{k+1} = PyrDown(G_k)      blur with [1 4 6 4 1]/16, then keep every 2nd row and column
```

What's lost at each step, the detail that a blurred, half-size image can no longer represent, is a **Laplacian level**:

```
L_k = G_k − PyrUp(G_{k+1})        k = 0 … N−1
L_N = G_N                         (the small low-pass "residual")
```

`PyrUp` inserts zeros between the coarse samples and blurs with the same kernel (×4 to keep brightness). Each `L_k` is a band-pass image: a "Mexican hat" filtered version of the original at one octave.

### Why it reconstructs exactly

Collapsing reverses the construction:

```
G_k = L_k + PyrUp(G_{k+1})
```

This is exact **whatever you do to L_k**, because each level was defined as a difference. That's an important property: you can multiply, clip or tone-map any level and the reconstruction never produces ghost or block artefacts. A decimated orthogonal wavelet transform can't promise this (more on that below).

### Enhancement

- Each `L_k`: soft power-law gain, with gains `G = [1.8, 3.8, 3.4, 2.0]` for the four finest levels and 1 for the rest, and exponent p = 0.5.
- The finest level also gets a **5×5 high-boost**: `L₀ ← L₀ + a·(L₀ − blur₅(L₀))`. This adds a little crispness at the pixel scale.
- The residual `G_N` goes through an **S-curve**:

  ```
  out = m + spread · contrast · tanh(k·u) / tanh(k),     u = (c − m) / spread
  ```

  `m` is the median and `spread` is a robust half-range. Near the median, the slope is controlled by Contrast. Far from it, `tanh` compresses extreme dark and bright regions further, so a very dark corner can't take over the whole display range.

### Characteristics

- **Fastest by far.** Each level has a quarter of the pixels of the one above, so the whole pyramid costs about 1.33× one full-resolution pass. About 70 ms for a 1024×1024 image in my implementation.
- Six levels already reach a scale of about 64 pixels.
- Weakness: decimation makes the decomposition **shift-variant**. Move the image by one pixel and the coefficients change, not just shift. With moderate gains this isn't visible, but it's the reason the next method exists.

---

## Algorithm 2: Stationary ("à trous") wavelets

*Holschneider et al., 1989; Starck & Murtagh. Wavelets without decimation.*

### Why not the textbook DWT?

The decimated discrete wavelet transform (the 1024 → 512 → … quadtree from textbooks) is a beautiful, orthogonal and compact representation. It's also a poor choice for enhancement. The DWT reconstructs perfectly only because **aliasing errors between subbands cancel exactly**. Multiply one subband by 2.5 and the cancellation breaks: blocky and ghosting artefacts appear along edges. My first prototype did exactly that, which is why this project uses the **undecimated** transform.

### Idea

Keep every layer at full resolution. Instead of shrinking the image, **dilate the filter**: at level *j*, insert `2^j − 1` zeros between the filter taps ("à trous" is French for "with holes").

```
c₀      = x
c_{j+1} = h_j * c_j           separable: rows, then columns; h_j = h with 2^j − 1 zeros between taps
w_{j+1} = c_j − c_{j+1}       detail layer at scale 2^j
x       = c_L + Σ w_j         exact, by telescoping
```

As with the pyramid, reconstruction is a plain sum, so it stays exact under any modification of the layers.

### Which wavelet?

The smoothing filter `h` comes from the chosen mother wavelet. To avoid shifting the image, I use the **autocorrelation** of its orthonormal scaling filter, which is always symmetric (zero-phase):

| Wavelet | Smoothing kernel | Character |
|---|---|---|
| Haar | `[1 2 1] / 4` | shortest, a little "boxy" |
| Daubechies 2 (db2) | `[−1 0 9 16 9 0 −1] / 32` (Deslauriers–Dubuc interpolating filter) | default; a good balance |
| Daubechies 4 (db4) | 9 non-zero taps over a 15-tap span (interpolating, like db2) | smoothest frequency separation |

You can switch between them live in the app. On real X-ray data the differences are subtle. That's a useful lesson in itself: **for enhancement, the choice of decomposition matters far more than the choice of mother wavelet.**

### Enhancement

Same processing as the pyramid: soft power law per layer (gains `[1.3, 3.0, 3.4, 2.8, 1.6, 1.0]`, p = 0.6), 5×5 high-boost on the finest layer, S-curve on the approximation `c_L`. Seven levels by default (scale 64 px).

### Characteristics

- **Shift-invariant**: no decimation means no aliasing at all. It's the cleanest of the three isotropic methods.
- **Memory and time**: every layer is full size. I process layers on the fly (decompose, modify, accumulate, discard), so only a few full-size buffers exist at once, but compute is still about `levels ×` a full pass: about 150 ms for 1024×1024.
- Halos: the smallest of the three isotropic methods in my measurements, because coarse layers are full size, smooth and exact. What remains is a clean, smooth rim along very dark objects.

---

## Algorithm 3: Hessian-steered scale space with HessHist

*Inspired by Fan et al., "HessHist: A Hessian-matrix weighted histogram for image contrast enhancement", IET Image Processing, 2022, and adapted to multiscale detail enhancement.*

The first two methods decide how much to amplify a coefficient by looking at **its own magnitude**. That works, but it can't tell a faint edge from faint noise or from a faint smooth gradient. The Hessian method asks a different question:

> **What kind of local structure is this?** Flat, an edge, a line, a blob, texture?

### Step A: Gaussian scale space

Bands are differences of Gaussians at full resolution (σ = 1, 2, 4, 8 … px):

```
G₀ = x,   G_{k+1} = g_{σ_k} * x,     D_k = G_k − G_{k+1},     x = G_N + Σ D_k   (exact)
```

Large σ blurs use three cascaded box filters (running sums, the 1-D equivalent of integral images), which cost O(1) per pixel no matter how wide the kernel is.

### Step B: the Hessian as a structure detector

At each scale, compute the 2×2 matrix of second derivatives of the smoothed image:

```
H = | Gxx  Gxy |
    | Gxy  Gyy |
```

Its eigenvalues λ₁, λ₂ describe local curvature:

| λ₁, λ₂ | Structure |
|---|---|
| both ≈ 0 | flat region **or a linear ramp** |
| one large, one ≈ 0 | edge or line |
| both large | blob, corner, texture |

The **feature strength** is the scale-normalised eigenvalue magnitude:

```
R = σ² · √(λ₁² + λ₂²) = σ² · √(Gxx² + Gyy² + 2·Gxy²)
```

Two practical details. First, the Frobenius norm equals the eigenvalue norm, so no per-pixel eigendecomposition is needed. Second, the σ² factor (Lindeberg's γ = 2 normalisation) makes responses comparable across scales. Notice that **a smooth gradient has a zero Hessian**. The detector ignores the slow brightness variation that the other methods have to work around.

`R` is averaged over a (3σ)² box and normalised by its robust maximum, giving `t_k ∈ [0, ~1]`.

### Step C: detail gain steered by structure

```
D'_k = g_k · φ(t_k) · D_k
```

It's the same power-law φ as before, but its input is **local structure strength instead of coefficient magnitude**. Smooth, low-structure regions, where subtle variations hide, get the most gain (gains `[1.5, 3.8, 4.2, 3.4, 2.2, 1.4, 1.0]`, p = 0.5). Regions already full of strong edges or texture are held back. The result: the highest contrast-to-noise for small defects of the three isotropic methods.

### Step D: HessHist for the low frequencies

Classical histogram equalisation gives the most output range to the most frequent grey levels. In an X-ray those are usually the boring open background. HessHist fixes this by letting each pixel vote with a weight:

```
weight = 1 / (1 + (FI / t₀)²)          FI = max_k t_k   (multiscale feature image)
```

Smooth pixels vote fully and textured pixels hardly vote. On top of that, a CLAHE-style clip limit (4× the mean bin) stops any single grey level from dominating. The cumulative histogram becomes a transfer function `C`, and Contrast blends between a linear base and that mapping:

```
B' = m + contrast · (B − m) + 0.3 · (1 − contrast) · spread · (C(B) − C(m))
```

### Characteristics

- The most "intelligent": gain adapts to **what** is there, not just **how strong** it is.
- Best defect visibility per unit of noise. The tone mapping is data-driven rather than a fixed S-curve.
- Slowest (about 280 ms for 1024×1024): a full-resolution blur pass, a Hessian pass and a box filter per scale.
- Deliberate deviations from the paper: the paper uses only a global histogram mapping on 8-bit photos, which can't produce the strong local contrast X-ray inspection needs. So the Hessian is used twice: for the histogram (as in the paper) and to steer the per-band detail gain. I also use integer-order derivatives instead of the paper's fractional-order ones.

---

## Part 2: Going directional — curvelets, contourlets and shearlets

The first three methods are **isotropic**: at each scale they treat every direction the same. A thin crack, a curved outline or the edge of a casting is a 1-D structure, though. A wavelet "sees" it as a chain of separate dots, and its energy is spread over many coefficients. The *Multiscale Transforms* book follows the classic path that fixes this: ridgelets → curvelets → contourlets → shearlets. These transforms add a **direction** index to every scale, so an edge lands in the few subbands aligned with it.

Do they make sense for contrast enhancement? Three of the four do. I implemented curvelets, contourlets and shearlets and left out ridgelets (see below).

### One engine for all three: a frequency-domain tight frame

All three directional methods run on one small engine. Every subband is a smooth **window in the 2-D Fourier domain**, a radial (scale) part times an angular (direction) part:

```
W_{j,l}(ω) = R_j(|ω|) · A_l(direction of ω)          with   Σ_{j,l} W_{j,l}(ω)² = 1   for every ω
```

That **partition of unity** is the whole trick. Analysis multiplies the image spectrum by `W`. Synthesis multiplies by `W` again and adds everything up. Because the squares sum to one, the image comes back exactly, whatever you did to the coefficients in between. As with the pyramid and the à-trous wavelet, the frame is **redundant** (no decimation in direction), so boosted coefficients can't cause aliasing.

The windows are built from Meyer-type transitions: smooth bumps whose squares add up to exactly one where neighbours overlap. Some engineering details that mattered:

- **My own FFT.** The project has no external dependencies for processing, so I wrote a small mixed-radix FFT (radix 2, 3, 4, 5) and pad images to 5-smooth sizes such as 1080.
- **Crop the coarse scales.** A coarse band only occupies a small square around zero frequency, so its coefficients are computed on a smaller grid. Every band except the finest runs at half size or smaller.
- **Two subbands per FFT.** Real coefficients let two subbands share one complex FFT.
- **Smooth periodic padding.** The FFT assumes the image repeats. Plain mirror padding still leaves a jump where the right border meets the left, and smooth frequency windows spread that jump back into the image as ripples. The pad therefore blends one border into the other.
- **A subtle bug the tests caught.** On an even-sized grid, the Nyquist row and column alias two *mirrored* directions. A directional window there makes the coefficients complex, and reconstruction fails by about 1 %. The fix is to symmetrise the window on those lines while keeping the sum of squares at 1.

The three methods differ only in how they cut the frequency plane:

### Algorithm 4: Curvelets — rotate

*Candès & Donoho; enhancement: Starck, Murtagh, Candès & Donoho, 2003.*

- **Scales:** dyadic annuli of the Euclidean radius.
- **Directions:** wedges **equispaced in angle**, the continuous curvelet's rotation.
- **Parabolic scaling:** the number of wedges doubles every second scale towards fine scales, so the atoms become needles with *width ≈ length²*. That's exactly the shape needed to follow a smooth curve.
- As in CurveLab's default, the finest scale is isotropic. At the Nyquist scale, wedges are poorly resolved and mostly hold noise.

### Algorithm 5: Contourlets — pyramid plus directional filter bank

*Do & Vetterli, 2005; nonsubsampled version (NSCT): da Cunha, Zhou & Do, 2006.*

Contourlets are designed directly in the discrete domain: **the Laplacian pyramid from Algorithm 1, followed by a directional filter bank on every band-pass level.** The filter bank splits each level into wedges with **equispaced slopes**. I use the nonsubsampled variant, which is the one used for enhancement in the literature. The directional split is an idealised smooth frequency-domain filter bank on each pyramid level's own grid. This makes contourlets the most intuitive of the three: *pyramids plus directions.*

### Algorithm 6: Shearlets — shear instead of rotate

*Kutyniok & Labate; fast finite shearlet transform: Häuser & Steidl.*

- **Scales:** concentric **squares** instead of circles.
- **Directions:** produced by **shearing**, with equispaced slopes on a horizontal and a vertical cone. The elements on the diagonals glue the two cones together.
- **Why shears:** a shear maps the integer pixel grid onto itself, and a rotation doesn't. That's why shearlets have a clean discrete theory, while discrete curvelets are always an approximation.
- In my implementation, everything else (radial profile, number of directions, gains) is identical to curvelets, so the comparison isolates **rotation versus shear**.

### The echo-contour trap

My first directional results looked great on paper: the highest defect contrast so far. On screen they showed **wavy echo contours**, ghost copies of the outline repeating into the background.

The cause is subtle. In a directional subband, a strong edge leaves small oscillating side lobes next to it. The power-law gain asks only "is this coefficient small?". It answers yes and boosts the side lobes up to about 6×. A ringing measure (band-pass energy of the background next to the outline) confirmed it: 6.2, against 2.5–3.0 for the isotropic methods.

The fix is **envelope-steered gain**. Each coefficient is judged by the *local maximum* magnitude around it (radius 12 grid pixels), not by its own value. The side lobes inherit the strong edge's envelope and are left alone. An isolated faint dot or line keeps its full boost. Ringing dropped from 6.2 to 3.7 and the halo from 75 to 60 grey levels, with no loss of defect contrast. It's the same idea that makes the Hessian method clean: **decide the gain from the neighbourhood, not from the pixel.**

What remains is a faint **vertical streak texture**. The detector has slight column-to-column gain differences. A directional transform recognises them as "faint straight lines" and boosts them, which is exactly what it's designed to do with a faint crack. That's the honest trade-off of directional enhancement.

### Why no ridgelets?

A ridgelet is a Radon transform followed by a 1-D wavelet. It's optimal for **straight lines that cross the whole image**. Our targets are small isotropic inclusions and curved outlines, the opposite case. The local version (ridgelets on blocks) produces block artefacts. In the book, its main role is as the building block of first-generation curvelets, and second-generation curvelets replace it. So it's left out on purpose.

---

## Side by side

| | Laplacian pyramid | Stationary wavelet | Hessian + HessHist |
|---|---|---|---|
| Decomposition | Decimated, octave steps | Undecimated, dilated filters | Undecimated Gaussian DoG |
| Exact reconstruction under modification | ✔ | ✔ | ✔ |
| Shift-invariant | ✘ | ✔ | ✔ |
| Detail gain driven by | coefficient magnitude | coefficient magnitude | local Hessian structure |
| Low-frequency mapping | S-curve | S-curve | linear + weighted histogram |
| Cost (1024², single thread) | ≈ 70 ms | ≈ 150 ms | ≈ 280 ms |
| Best for | speed, embedded, real-time | clean, low-halo reference | best artefact-free all-rounder |

| | Curvelets | Contourlets | Shearlets |
|---|---|---|---|
| Multiscale part | Meyer annuli (Fourier) | Laplacian pyramid (spatial) | Meyer squares (Fourier) |
| Directions by | rotation (equal angles) | directional filter bank (equal slopes) | shear (equal slopes, two cones) |
| Detail gain driven by | local coefficient envelope | coefficient magnitude | local coefficient envelope |
| Cost (1024², single thread) | ≈ 1.0–1.3 s | ≈ 0.7 s | ≈ 1.0–1.2 s |
| Best for | most visible small defects, curves | pyramid speed with directions | same as curvelets, discrete-friendly |

At first glance all six results look similar. The differences show up at 1:1: how strongly the small dots stand out, how much grain rises in flat areas, how wide the bright rim along the dark wall is, and, for the directional methods, the faint streak texture in flat areas.

---

## Tuning: what actually makes a small defect visible?

"Looks better" isn't a parameter, so I measured it. A small detector finds the inclusions in the original automatically: bright blobs where both Hessian eigenvalues are negative, at least 55 px inside the part. That gave 28 of them. On the **8-bit image the viewer actually sees**, I measured:

- **Defect contrast:** brightness of the dot core minus its surrounding ring, in grey levels (GL)
- **Grain:** standard deviation of the fine high-pass residual inside the part
- **CNR:** defect contrast divided by grain
- **Halo:** the brightest overshoot just outside the part's outline

| | Defect contrast | Grain | CNR | Halo |
|---|---|---|---|---|
| Original, linear window | 10.5 GL | 0.9 | 11.2 | 10 GL |
| First defaults (pyr / wav / hess) | 26 / 26 / 32 | 2.7 / 2.3 / 2.8 | 9.7 / 11.2 / 11.1 | 73 / 64 / 66 |
| **Tuned defaults** | **35 / 38 / 43** | 2.9 / 2.8 / 2.8 | **12.2 / 13.4 / 15.4** | 75 / 61 / 70 |

A 10-grey-level dot on a mid-grey background is at the edge of what you can see; at 35–43 grey levels it jumps out. Three findings surprised me:

1. **The sliders were not the lever.** Sweeping Contrast and Sharpness changed defect contrast by only about 10 %. The final 8-bit stretch is set by the strongest structure in the image (here the dark outer wall), so boosting everything mostly makes the wall louder. The real lever was the **power-law exponent**: lowering it from 0.7 to 0.5 compresses strong edges harder and hands the freed display range to faint details (+30 % defect contrast).
2. **The finest level is mostly noise.** Cutting its gain from about 3 to 1.3–1.8 reduced grain by a quarter while the dots barely changed. The boost belongs on levels 1–3, which at this resolution matches the 2–8 px size of the defects. **Match the gain profile to the defect size, not to the image.**
3. **Halo is stubborn.** Lowering the coarse-level gains hardly moved it, because it is overshoot of a very strong edge. What improved is the ratio: halo relative to defect contrast dropped from about 2.8 to 1.6–2.1.

I tuned all methods to about the same grain level, so the comparison stays fair. Final numbers for all six at the default settings (Brightness −0.20, which shifts all grey-level values slightly compared with the first table). **Ringing** is the band-pass energy in the background next to the outline, my measure for echo contours and streaks:

| | Defect contrast | Grain | CNR | Halo | Ringing |
|---|---|---|---|---|---|
| Original | 10.5 GL | 0.9 | 11.2 | 10 | 1.6 |
| Pyramids | 40.5 | 3.3 | 12.5 | 89 | 3.1 |
| Wavelets | 43.6 | 3.2 | 13.7 | 74 | 2.8 |
| Hessian | 50.7 | 3.2 | 16.0 | 84 | **2.5** |
| Curvelets | **54.0** | 3.0 | **18.1** | 61 | 3.7 |
| Contourlets | 42.1 | 3.1 | 13.5 | 72 | **2.5** |
| Shearlets | 51.7 | 3.1 | 16.6 | **59** | 3.6 |

At equal noise, **curvelets and shearlets make small defects most visible and have the smallest halo**, at the price of faint streak texture. **Hessian is the best artefact-free all-rounder.** Contourlets behave like wavelets with less halo. Rotation versus shear makes almost no difference in practice.

---

## Seven lessons from building it

1. **Work in log space.** It turns a hard, intensity-dependent problem into a uniform one, and every later step becomes simpler.
2. **Exact reconstruction under modification matters more than elegance.** Orthogonal decimated wavelets are elegant, but they break as soon as you touch the coefficients. Overcomplete representations (pyramid, à trous, scale space) are forgiving.
3. **Nonlinear gain is what prevents halos.** A constant gain per level gives haloed results. A power law that favours faint coefficients, or a structure-aware gain, gives natural ones.
4. **The middle scales do the work.** The finest level is mostly noise and the coarsest causes halos. Most of the visual improvement comes from structures 2–16 pixels wide, so match the gain profile to the size of the defects you care about.
5. **Measure on what the viewer sees.** Tune on the final 8-bit image with a defect-contrast, noise and halo metric, not on coefficient energies. My first, "plausible" defaults were noticeably worse than the measured ones.
6. **Directional transforms need context-aware gain.** A per-coefficient boost turns the side lobes of strong edges into echo contours. Let the neighbourhood decide (envelope or Hessian), and always look at the images: my first directional "winner" by the numbers was unusable on screen.
7. **Be gentle.** Every method can produce something impressive and unusable. Good enhancement is the one the viewer doesn't notice, where the defect is simply visible.

---

## Try it yourself

The application is written in **Rust** with **egui** and runs natively on Windows or in the browser via **WebAssembly**. It loads DICONDE/DICOM, 16-bit PNG and 16-bit TIFF. Pick a method for each half of a split viewer, drag the splitter, and zoom and pan both halves together. Each algorithm is a pure-Rust module of a few hundred lines with no GUI dependencies, and each comes with unit tests that check exact reconstruction.

```sh
cargo run --release
```

If you work in X-ray, CT or NDT imaging, or you're simply curious how a radiograph turns into something a person can read, I'd be glad to hear which approach your systems use.

---

### References

- P. J. Burt, E. H. Adelson, *The Laplacian Pyramid as a Compact Image Code*, IEEE Trans. Communications, 1983.
- M. Holschneider et al., *A real-time algorithm for signal analysis with the help of the wavelet transform*, 1989; J.-L. Starck, F. Murtagh, *Astronomical Image and Data Analysis* (à trous algorithm).
- I. Daubechies, *Ten Lectures on Wavelets*, SIAM, 1992.
- T. Lindeberg, *Feature Detection with Automatic Scale Selection*, IJCV, 1998.
- Fan et al., *HessHist: A Hessian-matrix weighted histogram for image contrast enhancement*, IET Image Processing 16(7), 2022.
- S. Dippel et al., *Multiscale contrast enhancement for radiographies: Laplacian pyramid versus fast wavelet transform*, IEEE Trans. Medical Imaging, 2002.
- A. Vyas, S. Yu, J. Paik, *Multiscale Transforms with Application to Image Processing*, Springer, 2018 (ridgelets, curvelets, contourlets, shearlets).
- E. Candès, L. Demanet, D. Donoho, L. Ying, *Fast Discrete Curvelet Transforms*, Multiscale Modeling & Simulation, 2006.
- J.-L. Starck, F. Murtagh, E. Candès, D. Donoho, *Gray and color image contrast enhancement by the curvelet transform*, IEEE Trans. Image Processing, 2003.
- M. N. Do, M. Vetterli, *The contourlet transform: an efficient directional multiresolution image representation*, IEEE Trans. Image Processing, 2005.
- A. L. da Cunha, J. Zhou, M. N. Do, *The nonsubsampled contourlet transform: theory, design, and applications*, IEEE Trans. Image Processing, 2006.
- G. Kutyniok, D. Labate (eds.), *Shearlets: Multiscale Analysis for Multivariate Data*, Birkhäuser, 2012.
- S. Häuser, G. Steidl, *Fast Finite Shearlet Transform*, 2012 (arXiv:1202.1773).
- E. Candès, D. Donoho, *Ridgelets: a key to higher-dimensional intermittency?*, Phil. Trans. R. Soc. A, 1999.

*#ImageProcessing #Rust #Wavelets #Curvelets #Shearlets #XRay #NDT #ComputerVision #egui #WebAssembly*
