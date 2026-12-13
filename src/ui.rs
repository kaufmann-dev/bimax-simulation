//! Reusable flat UI widgets, narrow-sidebar numeric inputs, and truncated combo helpers.

use egui::{CornerRadius, DragValue, Frame, Margin, RichText, Stroke, Ui, Vec2};

use crate::theme;

/// Renders a subtle flat section card matching the monochrome dark theme.
pub fn section_card(ui: &mut Ui, title: &str, add_contents: impl FnOnce(&mut Ui)) {
    Frame::new()
        .fill(theme::RAISED)
        .stroke(Stroke::new(1.0, theme::BORDER_SUBTLE))
        .corner_radius(CornerRadius::same(theme::RADIUS as u8))
        .inner_margin(Margin::same(10))
        .show(ui, |ui| {
            ui.set_width(ui.available_width());
            if !title.is_empty() {
                ui.label(RichText::new(title).strong().color(theme::TEXT));
                ui.add_space(4.0);
            }
            add_contents(ui);
        });
}

/// Three-axis horizontal numeric input (`R`, `A`, `S` or custom axis labels) sized to fit a 350 px sidebar.
///
/// Returns `(changed_now, committed)` where `committed` is true on focus loss or Enter/drag stop.
#[allow(clippy::too_many_arguments)]
pub fn vec3_inputs(
    ui: &mut Ui,
    id_salt: &str,
    label: &str,
    axes: [&str; 3],
    values: &mut [f64; 3],
    min: f64,
    max: f64,
    speed: f64,
    decimals: usize,
    enabled: bool,
) -> (bool, bool) {
    let mut changed = false;
    let mut committed = false;
    ui.push_id(id_salt, |ui| {
        if !label.is_empty() {
            ui.label(RichText::new(label).small().color(theme::TEXT_SECONDARY));
        }
        let avail = ui.available_width();
        let gap = 6.0;
        let cell_w = ((avail - gap * 2.0) / 3.0).max(52.0);
        ui.add_enabled_ui(enabled, |ui| {
            ui.horizontal(|ui| {
                ui.spacing_mut().item_spacing.x = gap;
                for i in 0..3 {
                    let resp = ui.add_sized(
                        Vec2::new(cell_w, 24.0),
                        DragValue::new(&mut values[i])
                            .range(min..=max)
                            .speed(speed)
                            .fixed_decimals(decimals)
                            .prefix(format!("{} ", axes[i])),
                    );
                    if resp.changed() {
                        changed = true;
                    }
                    if resp.drag_stopped()
                        || (resp.lost_focus()
                            && !ui.input(|inp| inp.key_pressed(egui::Key::Escape)))
                    {
                        committed = true;
                    }
                }
            });
        });
    });
    (changed, committed)
}

/// Full-width action button that never overflows narrow sidebars.
pub fn full_button(ui: &mut Ui, text: &str, enabled: bool) -> egui::Response {
    ui.add_enabled_ui(enabled, |ui| {
        ui.add_sized(
            Vec2::new(ui.available_width(), 28.0),
            egui::Button::new(text),
        )
    })
    .inner
}

/// Muted wrappable note label.
pub fn note(ui: &mut Ui, text: &str) {
    ui.label(RichText::new(text).small().color(theme::MUTED));
}

/// Truncated single-line label for combo boxes so long scenario/cut names never widen the sidebar.
pub fn truncate_ellipsis(text: &str, max_chars: usize) -> String {
    let count = text.chars().count();
    if count <= max_chars {
        text.to_string()
    } else {
        let mut s: String = text.chars().take(max_chars.saturating_sub(1)).collect();
        s.push('…');
        s
    }
}
