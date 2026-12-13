//! Design tokens, fonts, and colors matching `trislice`'s flat monochrome dark chrome.

use std::sync::Arc;

use egui::{Color32, CornerRadius, FontData, FontDefinitions, FontFamily, Shadow, Stroke};

// Layered dark surfaces (flat, zero drop shadows).
pub const CANVAS: Color32 = Color32::BLACK;
pub const WELL: Color32 = Color32::from_rgb(13, 15, 19);
pub const BACKGROUND: Color32 = Color32::from_rgb(19, 22, 27);
pub const RAISED: Color32 = Color32::from_rgb(26, 30, 37);
pub const CONTROL: Color32 = Color32::from_rgb(35, 40, 50);
pub const HOVERED: Color32 = Color32::from_rgb(45, 51, 64);
pub const SELECTED: Color32 = Color32::from_rgb(52, 60, 75);

// Hairline borders and focus cue.
pub const BORDER_SUBTLE: Color32 = Color32::from_rgb(34, 39, 49);
pub const BORDER: Color32 = Color32::from_rgb(50, 57, 70);
pub const BORDER_STRONG: Color32 = Color32::from_rgb(82, 92, 112);
pub const FOCUS: Color32 = Color32::from_rgb(220, 226, 238);

// Typography luminance ramp (WCAG AA+ on BACKGROUND and RAISED).
pub const TEXT: Color32 = Color32::from_rgb(236, 238, 242);
pub const TEXT_SECONDARY: Color32 = Color32::from_rgb(183, 190, 203);
pub const MUTED: Color32 = Color32::from_rgb(143, 151, 166);

// Semantic & functional accents.
pub const ACCENT: Color32 = Color32::from_rgb(96, 170, 238);
pub const WARNING: Color32 = Color32::from_rgb(234, 179, 80);
pub const WARNING_BG: Color32 = Color32::from_rgb(44, 36, 23);
pub const WARNING_BORDER: Color32 = Color32::from_rgb(92, 74, 38);
pub const ERROR: Color32 = Color32::from_rgb(239, 108, 108);
pub const ERROR_BG: Color32 = Color32::from_rgb(48, 27, 30);
pub const ERROR_BORDER: Color32 = Color32::from_rgb(104, 48, 52);
pub const SUCCESS: Color32 = Color32::from_rgb(104, 204, 148);
pub const SUCCESS_BG: Color32 = Color32::from_rgb(24, 44, 34);
pub const SUCCESS_BORDER: Color32 = Color32::from_rgb(46, 92, 68);

// Translucent viewport overlays.
pub const OVERLAY_BG: Color32 = Color32::from_rgba_premultiplied(12, 14, 18, 214);
pub const OVERLAY_BORDER: Color32 = Color32::from_rgba_premultiplied(54, 60, 72, 190);

// Plane header colors (Axial, Coronal, Sagittal).
pub const PLANE_AXIAL: Color32 = Color32::from_rgb(242, 190, 72);
pub const PLANE_CORONAL: Color32 = Color32::from_rgb(86, 196, 222);
pub const PLANE_SAGITTAL: Color32 = Color32::from_rgb(232, 124, 176);

pub const SPACING_SM: f32 = 4.0;
pub const SPACING: f32 = 8.0;
pub const SPACING_LG: f32 = 12.0;
pub const RADIUS: f32 = 6.0;

pub fn plane_accent(orientation: usize) -> Color32 {
    match orientation {
        0 => PLANE_AXIAL,
        1 => PLANE_CORONAL,
        _ => PLANE_SAGITTAL,
    }
}

pub fn rgb_to_color32(rgb: [f32; 3]) -> Color32 {
    Color32::from_rgb(
        (rgb[0].clamp(0.0, 1.0) * 255.0).round() as u8,
        (rgb[1].clamp(0.0, 1.0) * 255.0).round() as u8,
        (rgb[2].clamp(0.0, 1.0) * 255.0).round() as u8,
    )
}

pub fn apply(ctx: &egui::Context) {
    let mut fonts = FontDefinitions::empty();
    for (name, family, data) in [
        (
            "Inter",
            FontFamily::Proportional,
            &include_bytes!("../assets/fonts/Inter-Regular.ttf")[..],
        ),
        (
            "JetBrains Mono",
            FontFamily::Monospace,
            &include_bytes!("../assets/fonts/JetBrainsMono.ttf")[..],
        ),
    ] {
        fonts
            .font_data
            .insert(name.into(), Arc::new(FontData::from_static(data)));
        fonts.families.insert(family, vec![name.into()]);
    }
    ctx.set_fonts(fonts);
    ctx.set_theme(egui::Theme::Dark);
    ctx.all_styles_mut(|style| {
        style.animation_time = 0.0;
        style.spacing.item_spacing = egui::vec2(SPACING, SPACING);
        style.spacing.button_padding = egui::vec2(10.0, 5.0);
        style.spacing.interact_size.y = 26.0;
        style.spacing.slider_width = 140.0;
        style.spacing.slider_rail_height = 5.0;
        style.interaction.selectable_labels = false;

        let radius = CornerRadius::same(RADIUS as u8);
        let visuals = &mut style.visuals;
        visuals.panel_fill = BACKGROUND;
        visuals.window_fill = RAISED;
        visuals.window_stroke = Stroke::new(1.0, BORDER);
        visuals.window_shadow = Shadow::NONE;
        visuals.popup_shadow = Shadow::NONE;
        visuals.window_corner_radius = radius;
        visuals.menu_corner_radius = radius;
        visuals.extreme_bg_color = WELL;
        visuals.faint_bg_color = RAISED;
        visuals.override_text_color = Some(TEXT);
        visuals.weak_text_color = Some(MUTED);
        visuals.selection.bg_fill = SELECTED;
        visuals.selection.stroke = Stroke::new(1.0, BORDER_STRONG);
        visuals.slider_trailing_fill = true;

        let widgets = &mut visuals.widgets;
        for (state, fill, border, fg) in [
            (&mut widgets.noninteractive, BACKGROUND, BORDER_SUBTLE, TEXT),
            (&mut widgets.inactive, CONTROL, BORDER_SUBTLE, TEXT),
            (&mut widgets.hovered, HOVERED, BORDER, TEXT),
            (&mut widgets.active, SELECTED, BORDER_STRONG, TEXT),
            (&mut widgets.open, HOVERED, BORDER_STRONG, TEXT),
        ] {
            state.bg_fill = fill;
            state.weak_bg_fill = fill;
            state.bg_stroke = Stroke::new(1.0, border);
            state.fg_stroke = Stroke::new(1.0, fg);
            state.corner_radius = radius;
            state.expansion = 0.0;
        }
    });
}
