//! Multiscale contrast enhancement for 16-bit X-ray images: Laplacian
//! pyramids, stationary wavelets and Hessian-steered scale space side by side.
//! Runs natively and in the browser (WASM).

#![cfg_attr(not(debug_assertions), windows_subsystem = "windows")] // no console window in release on Windows

mod app;
mod image16;
mod io;
mod processing;
mod viewer;

#[cfg(not(target_arch = "wasm32"))]
fn main() -> eframe::Result {
    env_logger::init();

    let options = eframe::NativeOptions {
        viewport: eframe::egui::ViewportBuilder::default()
            .with_title("Multiscale Contrast Enhancement")
            .with_inner_size([1500.0, 850.0])
            .with_min_inner_size([900.0, 500.0]),
        ..Default::default()
    };
    eframe::run_native(
        "multi-scale",
        options,
        Box::new(|cc| Ok(Box::new(app::MultiScaleApp::new(cc)))),
    )
}

#[cfg(target_arch = "wasm32")]
fn main() {
    use eframe::wasm_bindgen::JsCast as _;

    eframe::WebLogger::init(log::LevelFilter::Debug).ok();

    wasm_bindgen_futures::spawn_local(async {
        let canvas = eframe::web_sys::window()
            .and_then(|w| w.document())
            .and_then(|d| d.get_element_by_id("the_canvas_id"))
            .and_then(|e| e.dyn_into::<eframe::web_sys::HtmlCanvasElement>().ok())
            .expect("canvas element 'the_canvas_id' not found");

        let result = eframe::WebRunner::new()
            .start(
                canvas,
                eframe::WebOptions::default(),
                Box::new(|cc| Ok(Box::new(app::MultiScaleApp::new(cc)))),
            )
            .await;
        if let Err(e) = result {
            log::error!("Failed to start eframe: {e:?}");
        }
    });
}
