//! Main egui application: menu bar, toolbar, one split viewer (left result |
//! right result, draggable splitter), a control panel per side and a status
//! bar. Each side picks its own method, so any two of Original / Pyramids /
//! Wavelets / Hessian can be compared with synchronised zoom and pan.

use std::fmt::Write as _;
use std::sync::mpsc::{Receiver, Sender, channel};

use eframe::egui::{
    self, CentralPanel, Color32, ComboBox, Panel, RichText, Slider, TextureFilter, TextureHandle,
    TextureOptions, TextureWrapMode, Vec2, vec2,
};

use crate::image16::Image16;
use crate::io::load_image;
use crate::processing::{
    Job, Method, Settings, contourlets, curvelets, hessian, pyramids, shearlets, wavelets,
};
use crate::viewer::{Half, Hover, Side, ViewState, show_split_viewer, to_color_image};

const DEMO_IMAGE: &[u8] = include_bytes!("../images/DedMoroz.png");
const DEMO_NAME: &str = "DedMoroz.png";

/// Nearest when zoomed in (see real pixels), smooth + mipmaps when zoomed out.
const TEXTURE_OPTIONS: TextureOptions = TextureOptions {
    magnification: TextureFilter::Nearest,
    minification: TextureFilter::Linear,
    wrap_mode: TextureWrapMode::ClampToEdge,
    mipmap_mode: Some(TextureFilter::Linear),
};

/// A file picked by the user: (file name, bytes).
type PickedFile = (String, Vec<u8>);

/// What a pane currently displays.
#[derive(Clone, Copy, PartialEq, Debug)]
enum Shown {
    /// The original image (method "No filter").
    Original,
    /// The result of this job.
    Enhanced(Job),
}

impl From<Option<Job>> for Shown {
    fn from(job: Option<Job>) -> Self {
        job.map_or(Self::Original, Self::Enhanced)
    }
}

/// One side of the comparison: its settings and its current result.
struct Pane {
    side: Side,
    settings: Settings,
    /// What `result` / `texture` correspond to; `None` = nothing yet.
    shown: Option<Shown>,
    /// Enhanced image (`None` while showing the original or not yet computed).
    result: Option<Image16>,
    texture: Option<TextureHandle>,
    last_ms: Option<f64>,
}

impl Pane {
    fn new(side: Side, method: Method) -> Self {
        Self {
            side,
            settings: Settings::with_method(method),
            shown: None,
            result: None,
            texture: None,
            last_ms: None,
        }
    }

    fn wanted(&self) -> Shown {
        self.settings.job().into()
    }

    fn wanted_is_enhanced(&self) -> bool {
        matches!(self.wanted(), Shown::Enhanced(_))
    }

    fn is_stale(&self) -> bool {
        self.shown != Some(self.wanted())
    }

    /// Forget the result (new image loaded).
    fn invalidate(&mut self) {
        self.shown = None;
        self.result = None;
        self.texture = None;
    }

    /// Bring result and texture up to date. Cheap for "Original" (shares the
    /// original texture); runs the enhancement otherwise.
    fn update(&mut self, ctx: &egui::Context, original: &Image16, tex_original: &TextureHandle) {
        let wanted = self.wanted();
        match wanted {
            Shown::Original => {
                self.result = None;
                self.texture = Some(tex_original.clone());
            }
            Shown::Enhanced(job) => {
                let t0 = now_ms();
                let img = job.run(original);
                let ms = now_ms() - t0;
                log::info!("{} {job:?}: {ms:.0} ms", self.side.label());
                self.last_ms = Some(ms);
                // Already normalised by `enhance` → show the full range, so
                // Brightness / Contrast changes are visible as such.
                let max_side = ctx.input(|i| i.max_texture_side);
                let name = format!("{}_result", self.side.label());
                let color = to_color_image(&img, (0, u16::MAX), max_side);
                self.texture = Some(ctx.load_texture(name, color, TEXTURE_OPTIONS));
                self.result = Some(img);
            }
        }
        self.shown = Some(wanted);
    }

    /// Displayed value at (x, y): enhanced value, or the original one.
    fn value_at(&self, original: &Image16, x: usize, y: usize) -> u16 {
        self.result.as_ref().unwrap_or(original).get(x, y)
    }

    /// Badge text for the viewer.
    fn label(&self) -> &'static str {
        self.settings.method.short_label()
    }

    fn controls(&mut self, ui: &mut egui::Ui, busy: bool) {
        ui.heading(format!("{} image", self.side.label()));
        ui.add_space(6.0);

        let s = &mut self.settings;
        ui.label("Method");
        ComboBox::from_id_salt(("method", self.side.label()))
            .selected_text(s.method.label())
            .width(ui.available_width())
            .show_ui(ui, |ui| {
                let mut directional = false;
                for m in Method::ALL {
                    if m.is_directional() && !directional {
                        directional = true;
                        ui.separator(); // isotropic above, directional below
                    }
                    ui.selectable_value(&mut s.method, m, m.label());
                }
            });
        ui.small(s.method.description());

        ui.add_space(6.0);
        ui.separator();
        let enhanced = s.method != Method::Original;
        ui.add_enabled_ui(enhanced, |ui| {
            ui.label("Brightness");
            ui.add(Slider::new(&mut s.tone.brightness, -1.0..=1.0))
                .on_hover_text("Output gamma (0 = neutral)");
            ui.label("Contrast");
            ui.add(Slider::new(&mut s.tone.contrast, 0.0..=1.0))
                .on_hover_text(contrast_help(s.method));
            ui.label("Sharpness");
            ui.add(Slider::new(&mut s.tone.sharpness, 0.0..=1.0))
                .on_hover_text(sharpness_help(s.method));
        });

        ui.add_space(6.0);
        ui.separator();
        specific_controls(ui, s);

        if enhanced {
            ui.add_space(8.0);
            if ui
                .button("Reset")
                .on_hover_text("Reset the sliders of this method")
                .clicked()
            {
                s.reset_current();
            }
        }

        ui.add_space(12.0);
        if busy {
            ui.horizontal(|ui| {
                ui.spinner();
                ui.label("Processing…");
            });
        } else if enhanced && let Some(ms) = self.last_ms {
            ui.weak(format!("Processed in {ms:.0} ms"));
        }
    }
}

fn contrast_help(method: Method) -> &'static str {
    match method {
        Method::Hessian => {
            "Global (low-frequency) contrast kept linearly.\n\
             The rest is redistributed by the HessHist transfer function\n\
             (Hessian-weighted histogram: smooth regions gain contrast).\n\
             Lower = flatter image, more visible details."
        }
        _ => {
            "Global (low-frequency) contrast kept by the S-curve LUT.\n\
             Lower = flatter image, more visible details."
        }
    }
}

fn sharpness_help(method: Method) -> &'static str {
    match method {
        Method::Pyramids => {
            "Detail amplification of the Laplacian pyramid levels\n(+ 5×5 high-boost on the finest level)"
        }
        Method::Wavelets => {
            "Detail amplification of the wavelet layers\n(+ 5×5 high-boost on the finest layer)"
        }
        Method::Hessian => {
            "Detail amplification of the scale bands, steered by the\nlocal Hessian strength (faint structure boosted more than strong edges)"
        }
        Method::Curvelets | Method::Shearlets => {
            "Detail amplification of the directional subbands, steered by the\nlocal coefficient envelope (no echo contours along strong edges)"
        }
        Method::Contourlets => {
            "Detail amplification of the directional subbands of each\npyramid level (+ 5×5 high-boost on the undirected finest level)"
        }
        Method::Original => "",
    }
}

/// A row of toggle buttons choosing one of `choices`.
fn choice(ui: &mut egui::Ui, label: &str, value: &mut u32, choices: &[u32], help: &str) {
    ui.label(label).on_hover_text(help);
    ui.horizontal(|ui| {
        for &c in choices {
            ui.selectable_value(value, c, c.to_string());
        }
    });
}

/// Method-specific parameters ("Specific" block of the side panel).
fn specific_controls(ui: &mut egui::Ui, s: &mut Settings) {
    match s.method {
        Method::Original => {
            ui.weak("No parameters – the original image\nwith a linear window.");
        }
        Method::Pyramids => {
            ui.label("Pyramid levels");
            ui.add(Slider::new(
                &mut s.pyramids.levels,
                1..=pyramids::MAX_LEVELS,
            ))
            .on_hover_text(
                "Number of Laplacian detail levels (PyrDown steps);\n\
                     the low-pass residual is 2^levels times smaller than the image",
            );
        }
        Method::Wavelets => {
            ui.label("Wavelet");
            let wv = &mut s.wavelets.wavelet;
            ComboBox::from_id_salt(("wavelet", ui.id()))
                .selected_text(wv.label())
                .width(ui.available_width())
                .show_ui(ui, |ui| {
                    for w in wavelets::Wavelet::ALL {
                        ui.selectable_value(wv, w, w.label());
                    }
                });
            ui.label("Wavelet levels");
            ui.add(Slider::new(
                &mut s.wavelets.levels,
                1..=wavelets::MAX_LEVELS,
            ))
            .on_hover_text("Number of detail layers (scales 1, 2, 4 … 2^(levels−1) px)");
        }
        Method::Hessian => {
            ui.label("Hessian scales");
            ui.add(Slider::new(&mut s.hessian.scales, 1..=hessian::MAX_SCALES))
                .on_hover_text(
                    "Number of Hessian scales / detail bands\n\
                     (σ = 1, 2, 4 … 2^(scales−1) px); coarser = wider local contrast",
                );
        }
        Method::Curvelets => {
            ui.label("Scales");
            ui.add(Slider::new(
                &mut s.curvelets.scales,
                2..=curvelets::MAX_SCALES,
            ))
            .on_hover_text("Detail scales (finest = isotropic, the others split into wedges)");
            choice(
                ui,
                "Angles (finest directional scale)",
                &mut s.curvelets.angles,
                &curvelets::ANGLE_CHOICES,
                "Wedges over 180°, equispaced in angle;\nhalved every second scale towards coarse scales",
            );
        }
        Method::Contourlets => {
            ui.label("Pyramid levels");
            ui.add(Slider::new(
                &mut s.contourlets.levels,
                1..=contourlets::MAX_LEVELS,
            ))
            .on_hover_text("Laplacian pyramid levels (finest = undirected)");
            choice(
                ui,
                "Directions (level 1)",
                &mut s.contourlets.directions,
                &contourlets::DIRECTION_CHOICES,
                "Directional filter bank wedges, equispaced in slope;\nhalved every second level towards coarse levels",
            );
        }
        Method::Shearlets => {
            ui.label("Scales");
            ui.add(Slider::new(
                &mut s.shearlets.scales,
                2..=shearlets::MAX_SCALES,
            ))
            .on_hover_text("Detail scales (finest = isotropic, the others split by shearing)");
            choice(
                ui,
                "Shears (finest directional scale)",
                &mut s.shearlets.shears,
                &shearlets::SHEAR_CHOICES,
                "Shear directions on both cones together (equispaced slopes);\nhalved every second scale towards coarse scales",
            );
        }
    }
}

pub struct MultiScaleApp {
    original: Option<Image16>,
    tex_original: Option<TextureHandle>,
    /// Display range of the original (cached; the image is immutable).
    original_range: (u16, u16),
    panes: [Pane; 2],

    file_name: String,
    view: ViewState,
    /// Pane announced (one frame earlier) as about to be processed, so that
    /// "Processing…" is visible before the UI blocks.
    announced: Option<Side>,
    show_about: bool,
    status: Result<String, String>,
    hover: Option<Hover>,

    file_tx: Sender<PickedFile>,
    file_rx: Receiver<PickedFile>,
}

impl MultiScaleApp {
    pub fn new(_cc: &eframe::CreationContext<'_>) -> Self {
        let (file_tx, file_rx) = channel();
        let mut app = Self {
            original: None,
            tex_original: None,
            original_range: (0, u16::MAX),
            panes: [
                Pane::new(Side::Left, Method::Original),
                Pane::new(Side::Right, Method::Wavelets),
            ],
            file_name: String::new(),
            view: ViewState::default(),
            announced: None,
            show_about: false,
            status: Ok(String::new()),
            hover: None,
            file_tx,
            file_rx,
        };
        app.load_bytes(DEMO_NAME.to_owned(), DEMO_IMAGE);
        app
    }

    fn pane(&self, side: Side) -> &Pane {
        &self.panes[side as usize]
    }

    fn load_bytes(&mut self, name: String, bytes: &[u8]) {
        match load_image(bytes, &name) {
            Ok(img) => {
                self.status = Ok(format!("Loaded {name}"));
                self.set_image(img);
                self.file_name = name;
            }
            Err(e) => {
                log::error!("{name}: {e}");
                self.status = Err(format!("{name}: {e}"));
            }
        }
    }

    fn set_image(&mut self, img: Image16) {
        self.tex_original = None; // rebuilt by `ensure_original_texture`
        self.original_range = img.min_max();
        self.original = Some(img);
        self.panes.iter_mut().for_each(Pane::invalidate);
        self.announced = None;
        self.view.request_fit();
    }

    /// Upload the original image (inside a frame, where the GPU's maximum
    /// texture size is known). Plain linear window over 0.1…99.9 %.
    fn ensure_original_texture(&mut self, ctx: &egui::Context) {
        if self.tex_original.is_some() {
            return;
        }
        let Some(img) = &self.original else { return };
        let window = img.percentile_window(0.001, 0.999);
        let max_side = ctx.input(|i| i.max_texture_side);
        let color = to_color_image(img, window, max_side);
        self.tex_original = Some(ctx.load_texture("original", color, TEXTURE_OPTIONS));
    }

    /// First pane whose result does not match its settings.
    fn stale_pane(&self) -> Option<Side> {
        self.original.as_ref()?;
        self.panes.iter().find(|p| p.is_stale()).map(|p| p.side)
    }

    /// Bring one stale pane up to date per frame. Enhancement runs
    /// synchronously (single-threaded, also on WASM) and takes a few hundred
    /// ms at 2048², so it waits until no slider is being dragged and is
    /// announced one frame ahead so "Processing…" becomes visible.
    fn maybe_process(&mut self, ctx: &egui::Context) {
        let Some(side) = self.stale_pane() else {
            self.announced = None;
            return;
        };
        let (Some(original), Some(tex)) = (&self.original, &self.tex_original) else {
            return;
        };
        let pane = &mut self.panes[side as usize];
        if !pane.wanted_is_enhanced() {
            pane.update(ctx, original, tex); // instant
        } else if ctx.input(|i| i.pointer.any_down()) {
            // wait for the slider to be released
        } else if self.announced == Some(side) {
            self.announced = None;
            pane.update(ctx, original, tex);
        } else {
            self.announced = Some(side);
        }
        ctx.request_repaint();
    }

    fn image_size(&self) -> Vec2 {
        self.original
            .as_ref()
            .map_or(Vec2::ZERO, |i| vec2(i.width as f32, i.height as f32))
    }

    fn open_file_dialog(&self, ctx: &egui::Context) {
        let tx = self.file_tx.clone();
        let ctx = ctx.clone();

        #[cfg(not(target_arch = "wasm32"))]
        {
            let picked = rfd::FileDialog::new()
                .set_title("Open image")
                .add_filter(
                    "All supported",
                    &["dcm", "dicom", "dic", "png", "tif", "tiff"],
                )
                .add_filter("DICONDE / DICOM", &["dcm", "dicom", "dic"])
                .add_filter("PNG", &["png"])
                .add_filter("TIFF", &["tif", "tiff"])
                .add_filter("All files", &["*"])
                .pick_file();
            if let Some(path) = picked {
                let name = path.file_name().map_or_else(
                    || path.display().to_string(),
                    |n| n.to_string_lossy().into_owned(),
                );
                match std::fs::read(&path) {
                    Ok(bytes) => {
                        let _ = tx.send((name, bytes));
                    }
                    Err(e) => log::error!("Cannot read {}: {e}", path.display()),
                }
                ctx.request_repaint();
            }
        }

        #[cfg(target_arch = "wasm32")]
        wasm_bindgen_futures::spawn_local(async move {
            let picked = rfd::AsyncFileDialog::new()
                .add_filter(
                    "All supported",
                    &["dcm", "dicom", "dic", "png", "tif", "tiff"],
                )
                .pick_file()
                .await;
            if let Some(file) = picked {
                let bytes = file.read().await;
                let _ = tx.send((file.file_name(), bytes));
                ctx.request_repaint();
            }
        });
    }

    // --- UI sections ---------------------------------------------------

    fn menu_bar(&mut self, ui: &mut egui::Ui) {
        egui::MenuBar::new().ui(ui, |ui| {
            ui.menu_button("File", |ui| {
                if ui.button("Open DICONDE / PNG / TIFF…").clicked() {
                    ui.close();
                    self.open_file_dialog(ui.ctx());
                }
                #[cfg(not(target_arch = "wasm32"))]
                {
                    ui.separator();
                    if ui.button("Exit").clicked() {
                        ui.ctx().send_viewport_cmd(egui::ViewportCommand::Close);
                    }
                }
            });
            ui.menu_button("Help", |ui| {
                if ui.button("About…").clicked() {
                    ui.close();
                    self.show_about = true;
                }
            });
        });
    }

    fn toolbar(&mut self, ui: &mut egui::Ui) {
        ui.horizontal(|ui| {
            if ui
                .button("Zoom In")
                .on_hover_text("Mouse wheel over image")
                .clicked()
            {
                self.view.zoom_center(1.25);
            }
            if ui.button("Zoom Out").clicked() {
                self.view.zoom_center(1.0 / 1.25);
            }
            if ui
                .button("Fit")
                .on_hover_text("Double-click image")
                .clicked()
            {
                self.view.request_fit();
            }
            if ui
                .button("1:1")
                .on_hover_text("One image pixel per screen pixel")
                .clicked()
            {
                self.view.zoom = 1.0 / ui.ctx().pixels_per_point();
            }
            ui.separator();
            ui.toggle_value(&mut self.view.pan_mode, "Pan")
                .on_hover_text("Drag with left mouse to pan (middle mouse always pans)");
            ui.separator();
            if ui
                .button("⇄ Swap")
                .on_hover_text("Swap left and right settings")
                .clicked()
            {
                let [left, right] = &mut self.panes;
                std::mem::swap(&mut left.settings, &mut right.settings);
            }
        });
    }

    fn side_panel(&mut self, ui: &mut egui::Ui, side: Side) {
        let busy =
            self.announced == Some(side) || (self.original.is_some() && self.pane(side).is_stale());
        egui::ScrollArea::vertical().show(ui, |ui| {
            self.panes[side as usize].controls(ui, busy);
        });
    }

    fn status_bar(&self, ui: &mut egui::Ui) {
        ui.horizontal(|ui| {
            match &self.status {
                Ok(msg) => ui.label(msg),
                Err(msg) => ui.label(RichText::new(msg).color(Color32::LIGHT_RED)),
            };
            let Some(img) = &self.original else { return };
            ui.separator();
            let (lo, hi) = self.original_range;
            ui.label(format!(
                "{}  {}×{}  range {lo}–{hi}",
                self.file_name, img.width, img.height
            ));
            ui.separator();
            ui.label(format!(
                "Zoom {:.0}%",
                self.view.zoom * ui.ctx().pixels_per_point() * 100.0
            ));
            if let Some(Hover { x, y, side }) = self.hover {
                ui.separator();
                let mut text = format!("x {x:5} y {y:5}  orig {:5}", img.get(x, y));
                for pane in &self.panes {
                    // `*` marks the side under the mouse pointer
                    let mark = if pane.side == side { '*' } else { ' ' };
                    let value = pane.value_at(img, x, y);
                    let _ = write!(text, "  {mark}{} {value:5}", pane.side.label());
                }
                ui.monospace(text);
            }
        });
    }

    fn viewer(&mut self, ui: &mut egui::Ui) {
        let view = ui.available_rect_before_wrap();
        let size = self.image_size();
        if self.view.fit_pending && size.x > 0.0 {
            self.view.fit(view, size);
        }
        let halves = self.panes.each_ref().map(|p| Half {
            texture: p.texture.as_ref(),
            label: p.label(),
        });
        self.hover = show_split_viewer(
            ui,
            view,
            halves,
            self.original.is_some(),
            size,
            &mut self.view,
        );
    }

    fn about_window(&mut self, ui: &mut egui::Ui) {
        egui::Window::new("About")
            .open(&mut self.show_about)
            .collapsible(false)
            .resizable(false)
            .anchor(egui::Align2::CENTER_CENTER, Vec2::ZERO)
            .show(ui.ctx(), |ui| {
                ui.heading("Multiscale Contrast Enhancement");
                ui.label(format!("Version {}", env!("CARGO_PKG_VERSION")));
                ui.add_space(6.0);
                ui.label(
                    "Educational comparison of three multiscale contrast\n\
                     enhancement methods for 16-bit X-ray images\n\
                     (DICONDE, PNG, TIFF):",
                );
                for m in &Method::ALL[1..] {
                    ui.label(format!("  • {}", m.label()));
                }
                ui.add_space(6.0);
                ui.label(
                    "Pick a method for each side and drag the splitter\n\
                     to compare. Zoom and pan are synchronised.",
                );
                ui.add_space(6.0);
                ui.label("Built with Rust + egui.");
            });
    }
}

impl eframe::App for MultiScaleApp {
    fn ui(&mut self, ui: &mut egui::Ui, _frame: &mut eframe::Frame) {
        while let Ok((name, bytes)) = self.file_rx.try_recv() {
            self.load_bytes(name, &bytes);
        }
        self.ensure_original_texture(ui.ctx());
        self.maybe_process(ui.ctx());

        Panel::top("menu_bar").show(ui, |ui| self.menu_bar(ui));
        Panel::top("tool_bar").show(ui, |ui| self.toolbar(ui));
        Panel::bottom("status_bar").show(ui, |ui| self.status_bar(ui));
        for (side, panel) in [
            (Side::Left, Panel::left("left_controls")),
            (Side::Right, Panel::right("right_controls")),
        ] {
            panel
                .resizable(true)
                .default_size(220.0)
                .min_size(180.0)
                .show(ui, |ui| self.side_panel(ui, side));
        }
        CentralPanel::default().show(ui, |ui| self.viewer(ui));

        self.about_window(ui);
    }
}

/// Milliseconds from an arbitrary origin (std `Instant` panics on WASM).
fn now_ms() -> f64 {
    #[cfg(not(target_arch = "wasm32"))]
    {
        static T0: std::sync::OnceLock<std::time::Instant> = std::sync::OnceLock::new();
        T0.get_or_init(std::time::Instant::now)
            .elapsed()
            .as_secs_f64()
            * 1000.0
    }
    #[cfg(target_arch = "wasm32")]
    {
        web_sys::window()
            .and_then(|w| w.performance())
            .map_or(0.0, |p| p.now())
    }
}
