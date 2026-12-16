//! Integration tests for atomic commands, proximal isolation, symmetry metrics, and aligners export.

mod common;

use std::{collections::BTreeMap, fs};

use glam::DVec3;
use jawshift::{
    aligners::{aligner_movements, export_aligner_movements, movements_toml, read_landmarks},
    commands::{Command, MovementUpdate, ProximalUpdate, RotationUpdate, execute},
    engine::fragment_transforms,
    error::CancellationToken,
    history::History,
    model::{CutId, MeasurementKind, MotionTarget, ProximalId},
    prepared::prepare_geometry,
    symmetry::{landmark_results, measurement_results},
};

fn accept_active(doc: &mut jawshift::model::Document) {
    let cancel = CancellationToken::new();
    let prepared = prepare_geometry(doc, None, &cancel).unwrap();
    doc.fragments = Some(prepared.fragments.clone());
    let active = doc.active_scenario.clone();
    execute(
        doc,
        None,
        Command::ConfirmFragment {
            fragment: "upper:lefort1".into(),
            point: [12.0, 12.0, 10.0],
        },
        Some(&active),
        None,
    )
    .unwrap();
    execute(
        doc,
        None,
        Command::AcceptCombination {
            fragments: prepared.fragments,
            fragment_counts: prepared.fragment_counts,
            anatomy_counts: prepared.anatomy_counts,
        },
        Some(&active),
        None,
    )
    .unwrap();
}

#[test]
fn commands_roll_back_atomically_on_validation_error() {
    let mut doc = common::make_document();
    let mut history = History::new();

    // Selecting two variants at the same Le Fort level must fail without mutating doc or history.
    let before_rev = doc.revision;
    let before_scenarios = doc.scenarios.clone();
    let err = execute(
        &mut doc,
        Some(&mut history),
        Command::SelectCuts {
            cut_ids: vec![CutId::Lefort2, CutId::ModifiedLefort2],
        },
        Some("Scenario 1"),
        None,
    )
    .unwrap_err();
    assert!(err.to_string().contains("Le Fort"));
    assert_eq!(doc.revision, before_rev);
    assert_eq!(doc.scenarios, before_scenarios);
    assert!(!history.can_undo());

    // Setting a non-finite translation must fail cleanly.
    let mut targets = BTreeMap::new();
    targets.insert(
        MotionTarget::Linked,
        MovementUpdate {
            translation: Some([f64::NAN, 0.0, 0.0]),
            pivot: None,
            rotation: None,
        },
    );
    assert!(
        execute(
            &mut doc,
            Some(&mut history),
            Command::SetMovements { targets },
            Some("Scenario 1"),
            None,
        )
        .is_err()
    );
    assert_eq!(doc.revision, before_rev);
    assert!(!history.can_undo());
}

#[test]
fn proximal_segments_rotate_about_fixed_pivot_without_inheriting_jaw_motion() {
    let mut doc = common::make_document();
    execute(
        &mut doc,
        None,
        Command::SelectCuts {
            cut_ids: vec![CutId::Lefort1, CutId::Bsso],
        },
        Some("Scenario 1"),
        None,
    )
    .unwrap();

    // Apply large linked and mandible translations, plus an independent left proximal yaw.
    let mut move_targets = BTreeMap::new();
    move_targets.insert(
        MotionTarget::Linked,
        MovementUpdate {
            translation: Some([5.0, 8.0, 3.0]),
            pivot: None,
            rotation: None,
        },
    );
    move_targets.insert(
        MotionTarget::Mandible,
        MovementUpdate {
            translation: Some([0.0, 4.0, 0.0]),
            pivot: None,
            rotation: None,
        },
    );
    execute(
        &mut doc,
        None,
        Command::SetMovements {
            targets: move_targets,
        },
        Some("Scenario 1"),
        None,
    )
    .unwrap();

    // Rotating proximal without a pivot must be rejected.
    let mut no_pivot = BTreeMap::new();
    no_pivot.insert(
        ProximalId::Left,
        ProximalUpdate {
            pivot: None,
            rotation: Some(RotationUpdate {
                pitch: None,
                roll: None,
                yaw: Some(15.0),
            }),
        },
    );
    assert!(
        execute(
            &mut doc,
            None,
            Command::SetProximalRotations { targets: no_pivot },
            Some("Scenario 1"),
            None,
        )
        .is_err()
    );

    let pivot_plan = [6.0, 10.0, 6.0];
    let mut prox_targets = BTreeMap::new();
    prox_targets.insert(
        ProximalId::Left,
        ProximalUpdate {
            pivot: Some(pivot_plan),
            rotation: Some(RotationUpdate {
                pitch: Some(0.0),
                roll: Some(0.0),
                yaw: Some(90.0),
            }),
        },
    );
    execute(
        &mut doc,
        None,
        Command::SetProximalRotations {
            targets: prox_targets,
        },
        Some("Scenario 1"),
        None,
    )
    .unwrap();

    let transforms = fragment_transforms(&doc).unwrap();
    let left_prox = transforms[&ProximalId::Left.label()];
    let right_prox = transforms[&ProximalId::Right.label()];
    let mandible = transforms[&5];

    // Right proximal is untouched -> exact identity (did NOT inherit linked/mandible translations).
    let sample_lps = doc.plan_to_world(DVec3::new(18.0, 10.0, 6.0));
    assert!(
        (right_prox.transform_point3(sample_lps) - sample_lps).length() < 1e-9,
        "right proximal must not inherit linked or mandible motion"
    );

    // Left proximal pivot is stationary under its 90° yaw rotation.
    let pivot_lps = doc.plan_to_world(DVec3::from_array(pivot_plan));
    assert!(
        (left_prox.transform_point3(pivot_lps) - pivot_lps).length() < 1e-9,
        "proximal pivot must remain fixed"
    );

    // Point 1 mm anterior of pivot rotates 90° CCW around +S (from +A to -R).
    let arm_plan = DVec3::from_array(pivot_plan) + DVec3::new(0.0, 1.0, 0.0);
    let moved_arm = doc.world_to_plan(left_prox.transform_point3(doc.plan_to_world(arm_plan)));
    let expected_arm = DVec3::from_array(pivot_plan) + DVec3::new(-1.0, 0.0, 0.0);
    assert!(
        (moved_arm - expected_arm).length() < 1e-6,
        "expected {expected_arm:?}, got {moved_arm:?}"
    );

    // Distal mandible receives linked + mandible translation only ([5, 12, 3]).
    let mand_pt = DVec3::new(12.0, 12.0, 5.0);
    let moved_mand = doc.world_to_plan(mandible.transform_point3(doc.plan_to_world(mand_pt)));
    assert!((moved_mand - (mand_pt + DVec3::new(5.0, 12.0, 3.0))).length() < 1e-6);
}

#[test]
fn symmetry_measurements_are_camera_independent_and_validate_roles() {
    let mut doc = common::make_document();
    execute(
        &mut doc,
        None,
        Command::SelectCuts {
            cut_ids: vec![CutId::Lefort1, CutId::Bsso],
        },
        Some("Scenario 1"),
        None,
    )
    .unwrap();

    // Add landmarks on maxilla, distal mandible, and proximal rami.
    for (name, frag, pt) in [
        ("chin", "mandible", [13.0, 18.0, 4.0]),
        ("gonion_l", "left-proximal", [6.0, 10.0, 4.0]),
        ("gonion_r", "right-proximal", [18.0, 10.0, 5.0]),
        ("condyle_l", "left-proximal", [6.0, 8.0, 10.0]),
        ("condyle_r", "right-proximal", [18.0, 8.0, 10.0]),
    ] {
        execute(
            &mut doc,
            None,
            Command::SetLandmark {
                name: name.into(),
                fragment: Some(frag.into()),
                point: Some(pt),
                remove: false,
            },
            Some("Scenario 1"),
            None,
        )
        .unwrap();
    }

    // Measurement without symmetry reference must fail.
    let mut midline_roles = BTreeMap::new();
    midline_roles.insert("point".into(), "chin".into());
    assert!(
        execute(
            &mut doc,
            None,
            Command::SetMeasurement {
                name: "Chin midline".into(),
                kind: Some(MeasurementKind::Midline),
                landmarks: Some(midline_roles.clone()),
                remove: false,
            },
            Some("Scenario 1"),
            None,
        )
        .is_err()
    );

    // Set symmetry reference at Right = 12.0 mm.
    execute(
        &mut doc,
        None,
        Command::SetSymmetryReference {
            right: Some(12.0),
            point: None,
        },
        None,
        None,
    )
    .unwrap();

    // Define midline, paired, and ramus measurements.
    execute(
        &mut doc,
        None,
        Command::SetMeasurement {
            name: "Chin midline".into(),
            kind: Some(MeasurementKind::Midline),
            landmarks: Some(midline_roles),
            remove: false,
        },
        Some("Scenario 1"),
        None,
    )
    .unwrap();

    let mut paired_roles = BTreeMap::new();
    paired_roles.insert("left".into(), "gonion_l".into());
    paired_roles.insert("right".into(), "gonion_r".into());
    execute(
        &mut doc,
        None,
        Command::SetMeasurement {
            name: "Gonion pair".into(),
            kind: Some(MeasurementKind::Paired),
            landmarks: Some(paired_roles),
            remove: false,
        },
        Some("Scenario 1"),
        None,
    )
    .unwrap();

    let mut ramus_roles = BTreeMap::new();
    ramus_roles.insert("left_condyle".into(), "condyle_l".into());
    ramus_roles.insert("left_angle".into(), "gonion_l".into());
    ramus_roles.insert("right_condyle".into(), "condyle_r".into());
    ramus_roles.insert("right_angle".into(), "gonion_r".into());
    execute(
        &mut doc,
        None,
        Command::SetMeasurement {
            name: "Ramus".into(),
            kind: Some(MeasurementKind::Ramus),
            landmarks: Some(ramus_roles),
            remove: false,
        },
        Some("Scenario 1"),
        None,
    )
    .unwrap();

    // Coincident paired landmarks must be rejected.
    execute(
        &mut doc,
        None,
        Command::SetLandmark {
            name: "dup_l".into(),
            fragment: Some("mandible".into()),
            point: Some([12.0, 12.0, 5.0]),
            remove: false,
        },
        Some("Scenario 1"),
        None,
    )
    .unwrap();
    execute(
        &mut doc,
        None,
        Command::SetLandmark {
            name: "dup_r".into(),
            fragment: Some("mandible".into()),
            point: Some([12.0, 12.0, 5.0]),
            remove: false,
        },
        Some("Scenario 1"),
        None,
    )
    .unwrap();
    let mut bad_pair = BTreeMap::new();
    bad_pair.insert("left".into(), "dup_l".into());
    bad_pair.insert("right".into(), "dup_r".into());
    assert!(
        execute(
            &mut doc,
            None,
            Command::SetMeasurement {
                name: "Bad pair".into(),
                kind: Some(MeasurementKind::Paired),
                landmarks: Some(bad_pair),
                remove: false,
            },
            Some("Scenario 1"),
            None,
        )
        .is_err()
    );

    // Move mandible 2 mm right -> chin lateral offset goes from +1.0 mm to +3.0 mm.
    let mut targets = BTreeMap::new();
    targets.insert(
        MotionTarget::Mandible,
        MovementUpdate {
            translation: Some([2.0, 0.0, 0.0]),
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

    let before_orient = measurement_results(&doc).unwrap();
    assert_eq!(before_orient["Chin midline"].status, "valid");
    assert!(
        (before_orient["Chin midline"].baseline.as_ref().unwrap()["signed_lateral_mm"] - 1.0).abs()
            < 1e-6
    );
    assert!(
        (before_orient["Chin midline"].moved.as_ref().unwrap()["signed_lateral_mm"] - 3.0).abs()
            < 1e-6
    );
    assert!(
        (before_orient["Gonion pair"].baseline.as_ref().unwrap()["height_difference_mm"] - (-1.0))
            .abs()
            < 1e-6
    );
    assert_eq!(before_orient["Ramus"].status, "valid");

    // Changing display orientation must NOT change any symmetry measurement!
    execute(
        &mut doc,
        None,
        Command::SetOrientation {
            angles: [18.0, -11.0, 27.0],
        },
        None,
        None,
    )
    .unwrap();
    let after_orient = measurement_results(&doc).unwrap();
    assert_eq!(
        before_orient["Chin midline"].moved,
        after_orient["Chin midline"].moved
    );
    assert_eq!(
        before_orient["Gonion pair"].moved,
        after_orient["Gonion pair"].moved
    );
    assert_eq!(before_orient["Ramus"].moved, after_orient["Ramus"].moved);

    // Deselecting BSSO while measurements still reference proximal landmarks must be rejected (no silent retargeting).
    assert!(
        execute(
            &mut doc,
            None,
            Command::SelectCuts {
                cut_ids: vec![CutId::Lefort1],
            },
            Some("Scenario 1"),
            None,
        )
        .is_err()
    );

    // After explicitly removing those measurements, deselecting BSSO succeeds and flags proximal landmarks invalid.
    for name in ["Gonion pair", "Ramus"] {
        execute(
            &mut doc,
            None,
            Command::SetMeasurement {
                name: name.into(),
                kind: None,
                landmarks: None,
                remove: true,
            },
            Some("Scenario 1"),
            None,
        )
        .unwrap();
    }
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
    let lms = landmark_results(&doc).unwrap();
    assert!(lms.iter().any(|l| l.name == "chin" && l.status == "valid"));
    assert!(
        !lms.iter().any(|l| l.name == "gonion_l"),
        "unreferenced landmarks are cleared when cuts change"
    );
    let after_cut = measurement_results(&doc).unwrap();
    assert_eq!(after_cut["Chin midline"].status, "valid");
}

#[test]
fn aligners_export_converts_ras_displacements_and_rejects_split_dentition() {
    let dir = tempfile::TempDir::new().unwrap();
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
    accept_active(&mut doc);

    // Advance maxilla 4 mm anterior, 2 mm superior, 1.5 mm right -> left_mm = -1.5.
    let mut targets = BTreeMap::new();
    targets.insert(
        MotionTarget::Lefort1,
        MovementUpdate {
            translation: Some([1.5, 4.0, 2.0]),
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

    let lm_path = dir.path().join("landmarks.json");
    fs::write(
        &lm_path,
        serde_json::to_string_pretty(&common::aligners_landmarks_json()).unwrap(),
    )
    .unwrap();

    let parsed = read_landmarks(&lm_path).unwrap();
    let moved = aligner_movements(&mut doc, &parsed).unwrap();
    let incisor = &moved.tables["maxilla"]["incisor_midline"];
    assert!((incisor.forward_mm - 4.0).abs() < 1e-6);
    assert!((incisor.up_mm - 2.0).abs() < 1e-6);
    assert!((incisor.left_mm - (-1.5)).abs() < 1e-6);
    assert_eq!(moved.fragments["maxilla"], "Maxilla");
    assert_eq!(moved.fragments["mandible"], "Distal mandible");

    let toml = movements_toml(&doc, &moved);
    assert!(toml.contains("[surgery.maxilla]"));
    assert!(toml.contains("incisor_midline = { forward_mm = 4.0, up_mm = 2.0, left_mm = -1.5 }"));

    let out_toml = dir.path().join("movements.toml");
    export_aligner_movements(&mut doc, &lm_path, &out_toml).unwrap();
    assert!(
        fs::read_to_string(&out_toml)
            .unwrap()
            .contains("up_mm = 2.0")
    );

    // Split dentition: put canine_right on the fixed skull (z=16, above the Le Fort I plane at z=12).
    let mut split = common::aligners_landmarks_json();
    split["jaws"]["maxilla"]["canine_right"]["ct_lps"] = serde_json::json!([-15.0, -14.0, 16.0]);
    split["jaws"]["maxilla"]["canine_right"]["reference_lps"] =
        serde_json::json!([-15.0, -14.0, 16.0]);
    let split_path = dir.path().join("split.json");
    fs::write(&split_path, serde_json::to_string(&split).unwrap()).unwrap();
    let parsed_split = read_landmarks(&split_path).unwrap();
    assert!(aligner_movements(&mut doc, &parsed_split).is_err());
}
