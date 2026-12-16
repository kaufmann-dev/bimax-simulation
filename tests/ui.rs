//! Headless desktop GUI tests driving `JawShiftApp` through `egui_kittest` + `wgpu`.

mod common;

use egui::{Key, Vec2, vec2};
use egui_kittest::{Harness, kittest::Queryable};
use jawshift::{
    app::{JawShiftApp, Stage},
    commands::{Command, execute},
    error::CancellationToken,
    surfaces::make_surfaces,
};

const SIZE: Vec2 = vec2(1280.0, 860.0);

fn build_app_empty() -> Harness<'static, JawShiftApp> {
    let mut harness = Harness::builder()
        .with_size(SIZE)
        .wgpu()
        .build_eframe(|cc| JawShiftApp::new(cc, None));
    harness.run_steps(4);
    harness
}

fn build_app_with_document(long_scenario: bool) -> Harness<'static, JawShiftApp> {
    let mut doc = common::make_document();
    if long_scenario {
        execute(
            &mut doc,
            None,
            Command::CreateScenario {
                name: "Bimaxillary Advancement with Counterclockwise Pitch and Genioplasty Plan"
                    .into(),
                source: Some("Scenario 1".into()),
            },
            None,
            None,
        )
        .unwrap();
    }
    let cancel = CancellationToken::new();
    let meshes = make_surfaces(&doc.anatomy, &doc.geometry, None, &cancel).unwrap();
    let mut counts = vec![0u64; 16];
    for &lbl in doc.anatomy.iter() {
        counts[lbl as usize] += 1;
    }

    let mut harness = Harness::builder()
        .with_size(SIZE)
        .wgpu()
        .build_eframe(move |cc| {
            let mut app = JawShiftApp::new(cc, None);
            app.load_document_for_test(doc, meshes, counts);
            app
        });
    harness.run_steps(8);
    harness
}

#[test]
fn launches_empty_with_toolbar_and_stage_tabs() {
    let mut harness = build_app_empty();
    harness.get_by_label("Import volume");
    harness.get_by_label("Open project");
    harness.get_by_label("Orient");
    let frame = harness.render().unwrap();
    assert_eq!(frame.dimensions(), (1280, 860));
}

#[test]
fn loaded_document_renders_four_panes_and_toggles_expand_3d() {
    let mut harness = build_app_with_document(false);
    assert!(harness.state().doc.is_some());
    assert!(!harness.state().views.expanded_3d);

    let four_pane = harness.render().unwrap();
    assert_eq!(four_pane.dimensions(), (1280, 860));

    // Toggle Expand 3D with F11 and restore with Escape.
    harness.key_press(Key::F11);
    harness.run_steps(4);
    assert!(harness.state().views.expanded_3d);
    let expanded = harness.render().unwrap();
    assert_ne!(four_pane.as_raw(), expanded.as_raw());

    harness.key_press(Key::Escape);
    harness.run_steps(4);
    assert!(!harness.state().views.expanded_3d);
}

#[test]
fn all_four_stages_fit_narrow_sidebar_with_long_names() {
    let mut harness = build_app_with_document(true);
    harness.set_size(vec2(1024.0, 760.0));
    harness.run_steps(4);

    for (label, expected) in [
        ("Orient", Stage::Orient),
        ("Separate", Stage::Separate),
        ("Cut", Stage::Cut),
        ("Move", Stage::Move),
    ] {
        harness.get_by_label(label).click();
        harness.run_steps(6);
        assert_eq!(harness.state().stage, expected);
        // Ensure rendering succeeds cleanly across every stage at compact width.
        let img = harness.render().unwrap();
        assert_eq!(img.dimensions(), (1024, 760));
    }
}
