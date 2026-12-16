#![cfg_attr(not(debug_assertions), windows_subsystem = "windows")]

use std::{path::PathBuf, sync::Arc};

use jawshift::app::JawShiftApp;

fn main() -> std::process::ExitCode {
    let initial_path: Option<PathBuf> = std::env::args_os().nth(1).map(PathBuf::from);
    match run(initial_path) {
        Ok(()) => std::process::ExitCode::SUCCESS,
        Err(error) => {
            eprintln!("JawShift could not start: {error}");
            rfd::MessageDialog::new()
                .set_level(rfd::MessageLevel::Error)
                .set_title("JawShift could not start")
                .set_description(format!(
                    "{error}\n\nJawShift needs a graphics driver with Vulkan, Metal, DirectX 12 \
                     or OpenGL ES 3."
                ))
                .show();
            std::process::ExitCode::FAILURE
        }
    }
}

fn run(initial_path: Option<PathBuf>) -> eframe::Result {
    let icon = eframe::icon_data::from_png_bytes(include_bytes!("../assets/icon.png"))
        .expect("the bundled icon is a valid PNG");
    let mut options = eframe::NativeOptions {
        viewport: egui::ViewportBuilder::default()
            .with_title("JawShift")
            .with_app_id("jawshift")
            .with_inner_size([1480.0, 960.0])
            .with_min_inner_size([920.0, 620.0])
            .with_icon(icon),
        renderer: eframe::Renderer::Wgpu,
        centered: true,
        ..Default::default()
    };
    let mut setup = egui_wgpu::WgpuSetupCreateNew::without_display_handle();
    setup.power_preference = wgpu::PowerPreference::HighPerformance;
    setup.device_descriptor = Arc::new(|adapter| wgpu::DeviceDescriptor {
        label: Some("JawShift"),
        required_features: wgpu::Features::empty(),
        required_limits: adapter.limits(),
        ..Default::default()
    });
    options.wgpu_options.wgpu_setup = setup.into();
    eframe::run_native(
        "JawShift",
        options,
        Box::new(move |cc| Ok(Box::new(JawShiftApp::new(cc, initial_path)))),
    )
}
