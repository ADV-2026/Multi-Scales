//! Split image viewer with zoom/pan: one image area, the left result drawn
//! left of a draggable vertical splitter and the right result right of it,
//! both with the same image→screen transform (one [`ViewState`]), so zoom and
//! pan are always synchronised.

use crate::image16::Image16;
use eframe::egui::{
    self, Align2, Color32, ColorImage, CursorIcon, FontId, PointerButton, Pos2, Rect, Sense, Shape,
    Stroke, StrokeKind, TextureHandle, Vec2, pos2, vec2,
};

pub const MIN_ZOOM: f32 = 0.02;
pub const MAX_ZOOM: f32 = 64.0;
/// Half width of the splitter's grab area, in points.
const SPLITTER_GRAB: f32 = 6.0;

/// Zoom/pan + splitter state. `zoom` = screen points per image pixel,
/// `center` = image coordinate shown at the centre of the viewer,
/// `split` = splitter position as a fraction (0…1) of the viewer width.
pub struct ViewState {
    pub zoom: f32,
    pub center: Vec2,
    pub split: f32,
    pub fit_pending: bool,
    pub pan_mode: bool,
}

impl Default for ViewState {
    fn default() -> Self {
        Self {
            zoom: 1.0,
            center: Vec2::ZERO,
            split: 0.5,
            fit_pending: true,
            pan_mode: true,
        }
    }
}

impl ViewState {
    pub fn request_fit(&mut self) {
        self.fit_pending = true;
    }

    pub fn fit(&mut self, view: Rect, image_size: Vec2) {
        if image_size.x <= 0.0 || image_size.y <= 0.0 || view.width() <= 0.0 {
            return;
        }
        self.zoom = (view.width() / image_size.x)
            .min(view.height() / image_size.y)
            .clamp(MIN_ZOOM, MAX_ZOOM);
        self.center = image_size * 0.5;
        self.fit_pending = false;
    }

    pub fn image_to_screen(&self, view: Rect, p: Vec2) -> Pos2 {
        view.center() + (p - self.center) * self.zoom
    }

    pub fn screen_to_image(&self, view: Rect, s: Pos2) -> Vec2 {
        self.center + (s - view.center()) / self.zoom
    }

    /// Zoom by `factor`, keeping the image point under `anchor` fixed on screen.
    pub fn zoom_about(&mut self, view: Rect, anchor: Pos2, factor: f32) {
        let before = self.screen_to_image(view, anchor);
        self.zoom = (self.zoom * factor).clamp(MIN_ZOOM, MAX_ZOOM);
        self.center = before - (anchor - view.center()) / self.zoom;
    }

    /// Zoom about the viewer centre (toolbar buttons).
    pub fn zoom_center(&mut self, factor: f32) {
        self.zoom = (self.zoom * factor).clamp(MIN_ZOOM, MAX_ZOOM);
    }

    /// Screen x of the splitter inside `view`.
    pub fn split_x(&self, view: Rect) -> f32 {
        view.left() + self.split.clamp(0.0, 1.0) * view.width()
    }
}

/// Which side of the splitter something is on.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Side {
    Left,
    Right,
}

impl Side {
    pub fn label(self) -> &'static str {
        match self {
            Self::Left => "Left",
            Self::Right => "Right",
        }
    }
}

/// One half of the split viewer: its texture (if ready) and badge text.
pub struct Half<'a> {
    pub texture: Option<&'a TextureHandle>,
    pub label: &'a str,
}

/// Pixel under the mouse pointer and the side it is shown on.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct Hover {
    pub x: usize,
    pub y: usize,
    pub side: Side,
}

/// Draw the split viewer into `view` and handle its input.
/// `has_image` = an image is loaded (otherwise "No image" is shown instead
/// of "Processing…"). Returns the hovered image pixel, if any.
pub fn show_split_viewer(
    ui: &mut egui::Ui,
    view: Rect,
    [left_half, right_half]: [Half<'_>; 2],
    has_image: bool,
    image_size: Vec2,
    state: &mut ViewState,
) -> Option<Hover> {
    // Image area first, splitter second: the later widget wins the pointer,
    // so dragging on the splitter moves it and never pans the image.
    let response = ui.interact(view, ui.id().with("split_view"), Sense::click_and_drag());
    let grab = Rect::from_x_y_ranges(
        state.split_x(view) - SPLITTER_GRAB..=state.split_x(view) + SPLITTER_GRAB,
        view.y_range(),
    );
    let splitter = ui.interact(grab, ui.id().with("splitter"), Sense::click_and_drag());

    // --- input ---------------------------------------------------------
    let pointer = ui.input(|i| i.pointer.hover_pos());
    let over_view = pointer.is_some_and(|p| view.contains(p));
    if over_view {
        let (scroll, pinch) = ui.input(|i| (i.smooth_scroll_delta().y, i.zoom_delta()));
        let factor = pinch * (scroll * 0.002).exp();
        if (factor - 1.0).abs() > 1e-4 {
            state.zoom_about(view, pointer.unwrap_or(view.center()), factor);
        }
    }

    if splitter.dragged()
        && let Some(p) = splitter.interact_pointer_pos()
    {
        state.split = ((p.x - view.left()) / view.width().max(1.0)).clamp(0.0, 1.0);
    }
    if splitter.double_clicked() {
        state.split = 0.5;
    }
    if splitter.hovered() || splitter.dragged() {
        ui.ctx().set_cursor_icon(CursorIcon::ResizeHorizontal);
    } else if response.hovered() && state.pan_mode {
        ui.ctx().set_cursor_icon(if response.dragged() {
            CursorIcon::Grabbing
        } else {
            CursorIcon::Grab
        });
    }

    let panning = (state.pan_mode && response.dragged_by(PointerButton::Primary))
        || response.dragged_by(PointerButton::Middle);
    if panning {
        state.center -= response.drag_delta() / state.zoom;
    }
    if response.double_clicked() {
        state.fit(view, image_size);
    }

    // --- drawing -------------------------------------------------------
    let painter = ui.painter_at(view);
    painter.rect_filled(view, 0.0, Color32::from_gray(20));

    let sx = state.split_x(view);
    let left = Rect::from_min_max(view.min, pos2(sx, view.bottom()));
    let right = Rect::from_min_max(pos2(sx, view.top()), view.max);
    let img_rect = Rect::from_min_max(
        state.image_to_screen(view, Vec2::ZERO),
        state.image_to_screen(view, image_size),
    );
    let uv = Rect::from_min_max(pos2(0.0, 0.0), pos2(1.0, 1.0));
    for (half, clip) in [(&left_half, left), (&right_half, right)] {
        let p = painter.with_clip_rect(clip.intersect(view));
        if let Some(tex) = half.texture {
            p.image(tex.id(), img_rect, uv, Color32::WHITE);
        } else {
            p.text(
                clip.center(),
                Align2::CENTER_CENTER,
                if has_image {
                    "Processing…"
                } else {
                    "No image"
                },
                FontId::proportional(16.0),
                Color32::GRAY,
            );
        }
    }

    // Labels (each only while its side is wide enough to show it)
    badge(
        &painter,
        view.min + Vec2::splat(8.0),
        Align2::LEFT_TOP,
        left_half.label,
        left,
    );
    badge(
        &painter,
        pos2(view.right() - 8.0, view.top() + 8.0),
        Align2::RIGHT_TOP,
        right_half.label,
        right,
    );

    // Splitter: line + round handle with two arrows
    let active = splitter.hovered() || splitter.dragged();
    let line_color = if active {
        Color32::WHITE
    } else {
        Color32::from_gray(210)
    };
    painter.line_segment(
        [pos2(sx, view.top()), pos2(sx, view.bottom())],
        Stroke::new(if active { 2.0 } else { 1.5 }, line_color),
    );
    let c = pos2(sx, view.center().y);
    painter.circle(
        c,
        13.0,
        Color32::from_black_alpha(180),
        Stroke::new(1.5, line_color),
    );
    for dir in [-1.0f32, 1.0] {
        let tip = c + vec2(dir * 9.0, 0.0);
        let base = c + vec2(dir * 3.0, 0.0);
        painter.add(Shape::convex_polygon(
            vec![tip, base + vec2(0.0, -5.0), base + vec2(0.0, 5.0)],
            line_color,
            Stroke::NONE,
        ));
    }

    painter.rect_stroke(
        view,
        0.0,
        Stroke::new(1.0, Color32::from_gray(70)),
        StrokeKind::Inside,
    );

    // --- hovered pixel -------------------------------------------------
    let pos = pointer.filter(|_| over_view)?;
    let p = state.screen_to_image(view, pos);
    let (x, y) = (p.x.floor(), p.y.floor());
    let side = if pos.x < sx { Side::Left } else { Side::Right };
    (x >= 0.0 && y >= 0.0 && x < image_size.x && y < image_size.y).then_some(Hover {
        x: x as usize,
        y: y as usize,
        side,
    })
}

/// Small text badge anchored at `pos`; skipped if it does not fit in `room`.
fn badge(painter: &egui::Painter, pos: Pos2, align: Align2, text: &str, room: Rect) {
    let galley =
        painter.layout_no_wrap(text.to_owned(), FontId::proportional(14.0), Color32::WHITE);
    let rect = align.anchor_size(pos, galley.size());
    if !room.contains_rect(rect.expand(4.0)) {
        return;
    }
    painter.rect_filled(rect.expand(4.0), 3.0, Color32::from_black_alpha(160));
    painter.galley(rect.min, galley, Color32::WHITE);
}

/// Map to 8-bit gray using a linear window `[lo, hi]`.
///
/// If the image is larger than `max_side` (GPU texture limit), it is
/// box-downsampled by an integer factor for display only.
pub fn to_color_image(img: &Image16, (lo, hi): (u16, u16), max_side: usize) -> ColorImage {
    let factor = img.width.max(img.height).div_ceil(max_side.max(1)).max(1);
    let out_w = img.width.div_ceil(factor);
    let out_h = img.height.div_ceil(factor);

    let lo = f32::from(lo);
    let scale = 255.0 / (f32::from(hi) - lo).max(1.0);
    let map = |v: f32| ((v - lo) * scale).clamp(0.0, 255.0) as u8;

    let mut gray = Vec::with_capacity(out_w * out_h);
    for oy in 0..out_h {
        for ox in 0..out_w {
            if factor == 1 {
                gray.push(map(f32::from(img.get(ox, oy))));
                continue;
            }
            let (x0, y0) = (ox * factor, oy * factor);
            let (x1, y1) = ((x0 + factor).min(img.width), (y0 + factor).min(img.height));
            let mut sum = 0u64;
            for y in y0..y1 {
                for x in x0..x1 {
                    sum += u64::from(img.get(x, y));
                }
            }
            let count = ((x1 - x0) * (y1 - y0)) as f32;
            gray.push(map(sum as f32 / count));
        }
    }
    ColorImage::from_gray([out_w, out_h], &gray)
}
