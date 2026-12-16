//! Headless wgpu rendering, contact sheet, 3D/slice picking, and landscape A4 PDF report tests.

mod common;

use std::{
    collections::{BTreeMap, BTreeSet},
    fs,
};

use jawshift::{
    commands::{Command, MovementUpdate, execute},
    error::CancellationToken,
    model::{CutId, MotionTarget},
    prepared::prepare_geometry,
    report::{CaseInfo, crop_pair, export_report_with_size},
    scene::{EXPORT_VIEWS, Scene, contact_sheet},
};

fn build_accepted_scene() -> (jawshift::model::Document, Scene) {
    let mut doc = common::make_document();
    execute(
        &mut doc,
        None,
        Command::SelectCuts {
            cut_ids: vec![CutId::Lefort1],
        },
        Some("Scenario 1"),
        None,
    )
    .unwrap();

    let cancel = CancellationToken::new();
    let prepared = prepare_geometry(&mut doc, None, &cancel).unwrap();
    doc.fragments = Some(prepared.fragments.clone());
    execute(
        &mut doc,
        None,
        Command::ConfirmFragment {
            fragment: "upper:lefort1".into(),
            point: [12.0, 12.0, 10.0],
        },
        Some("Scenario 1"),
        None,
    )
    .unwrap();
    execute(
        &mut doc,
        None,
        Command::AcceptCombination {
            fragments: prepared.fragments,
            fragment_counts: prepared.fragment_counts,
            anatomy_counts: prepared.anatomy_counts,
        },
        Some("Scenario 1"),
        None,
    )
    .unwrap();

    // Advance maxilla 4 mm anterior so before/after views measurably differ.
    let mut targets = BTreeMap::new();
    targets.insert(
        MotionTarget::Lefort1,
        MovementUpdate {
            translation: Some([0.0, 4.0, 0.0]),
            pivot: None,
            rotation: None,
        },
    );
    execute(
        &mut doc,
        None,
        Command::SetMovements { targets },
        Some("Scenario 1"),
        None,
    )
    .unwrap();

    let scene = Scene::new_headless(doc.clone(), prepared.surfaces, BTreeSet::new()).unwrap();
    (doc, scene)
}

#[test]
fn offscreen_scene_renders_views_contact_sheet_and_picks() {
    let (_doc, scene) = build_accepted_scene();
    let bounds = scene.comparison_bounds().unwrap();
    assert!(bounds.1.x > bounds.0.x);

    let pre = scene
        .render_views(&EXPORT_VIEWS, 96, true, Some(bounds))
        .unwrap();
    let post = scene
        .render_views(&EXPORT_VIEWS, 96, false, Some(bounds))
        .unwrap();
    assert_eq!(pre.len(), 4);
    assert_eq!(post.len(), 4);

    // Rendered images must contain non-background bone pixels.
    let bone_pixels = post[0]
        .1
        .pixels()
        .filter(|p| p[0] > 20 || p[1] > 20 || p[2] > 20)
        .count();
    assert!(
        bone_pixels > 200,
        "expected rendered bone pixels, got {bone_pixels}"
    );
    assert_ne!(
        pre[0].1.as_raw(),
        post[0].1.as_raw(),
        "right profile before/after should differ when maxilla is advanced"
    );

    // Contact sheet stacks the 4 views into a 2x2 labeled grid.
    let sheet = contact_sheet(&post).unwrap();
    assert!(sheet.width() >= 96 * 2);
    assert!(sheet.height() >= 96 * 2);

    // crop_pair preserves equal dimensions for before/after pairs.
    let (ca, cb) = crop_pair(&pre[0].1, &post[0].1, 0.03);
    assert_eq!(ca.dimensions(), cb.dimensions());
    assert!(ca.width() > 0 && ca.height() > 0);

    // 3D pick at center of front view hits a bone fragment.
    let hit_3d = scene.pick("front", 0.5, 0.5, 96, None).unwrap();
    assert!(!hit_3d.fragment.is_empty());
    assert!(hit_3d.point.iter().all(|v| v.is_finite()));

    // Axial slice preview & pick at z = 10 mm (inside maxilla, moved +4 mm anterior).
    let slice_img = scene.preview("axial", 96, Some(10.0)).unwrap();
    assert_eq!(slice_img.dimensions(), (96, 96));
    let hit_slice = scene.pick("axial", 0.5, 0.5, 96, Some(10.0)).unwrap();
    assert_eq!(hit_slice.fragment, "upper:lefort1");

    // Export all scenario images atomically into a new folder.
    let dir = tempfile::TempDir::new().unwrap();
    let out_dir = dir.path().join("images");
    let files = scene
        .export_scenario_images_with_size(&out_dir, 64)
        .unwrap();
    assert_eq!(files.len(), 5);
    for f in &files {
        assert!(f.is_file(), "missing exported image {}", f.display());
        let bytes = fs::read(f).unwrap();
        assert_eq!(&bytes[..8], b"\x89PNG\r\n\x1a\n");
    }
}

#[test]
fn report_pdf_generates_valid_pdf_document() {
    let (doc, scene) = build_accepted_scene();
    let dir = tempfile::TempDir::new().unwrap();
    let pdf_path = dir.path().join("plan-summary.pdf");
    let case = CaseInfo {
        patient: "Test Patient".into(),
        birth_date: "1995-04-12".into(),
        case_id: "CASE-001".into(),
        surgeon: "Dr. Example".into(),
        notes: "Synthetic verification report.".into(),
    };

    let written = export_report_with_size(&scene, &doc, &pdf_path, None, false, &case, 64).unwrap();
    assert_eq!(written, pdf_path);
    let bytes = fs::read(&pdf_path).unwrap();
    assert!(bytes.starts_with(b"%PDF-"), "output must start with %PDF-");
    assert!(
        bytes.len() > 4096,
        "PDF report unexpectedly tiny ({} bytes)",
        bytes.len()
    );
}
