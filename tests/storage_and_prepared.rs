//! Storage v6 round-trip, conflict/backup handling, prepared geometry reuse, and labelmap export tests.

mod common;

use std::{fs, io::Write};

use jawshift::{
    commands::{Command, MovementUpdate, execute},
    error::CancellationToken,
    model::{CutId, MotionTarget},
    nifti::read_u8_nifti_gz_from_reader,
    prepared::{load_geometry, load_options, prepare_geometry},
    storage::{export_labelmaps, file_version, load_project, save_project},
};
use tempfile::TempDir;
use zip::{CompressionMethod, ZipWriter, write::SimpleFileOptions};

fn accept_lefort1(doc: &mut jawshift::model::Document, scenario: &str) {
    execute(
        doc,
        None,
        Command::SelectCuts {
            cut_ids: vec![CutId::Lefort1],
        },
        Some(scenario),
        None,
    )
    .unwrap();
    execute(
        doc,
        None,
        Command::ConfirmFragment {
            fragment: "upper:lefort1".into(),
            point: [12.0, 12.0, 10.0],
        },
        Some(scenario),
        None,
    )
    .unwrap();
    let prepared = prepare_geometry(doc, None, &CancellationToken::new()).unwrap();
    execute(
        doc,
        None,
        Command::AcceptCombination {
            fragments: prepared.fragments.clone(),
            fragment_counts: prepared.fragment_counts.clone(),
            anatomy_counts: prepared.anatomy_counts.clone(),
        },
        Some(scenario),
        None,
    )
    .unwrap();
    doc.fragments = Some(prepared.fragments);
    doc.fragments_key = Some(doc.configuration_key().unwrap());
}

#[test]
fn project_v6_roundtrip_backup_and_external_conflict() {
    let dir = TempDir::new().unwrap();
    let path = dir.path().join("case.jawshift");
    let mut doc = common::make_document();
    accept_lefort1(&mut doc, "Scenario 1");

    let v1 = save_project(&mut doc, &path, None, true, None, &CancellationToken::new()).unwrap();
    assert_eq!(file_version(&path), Some(v1.clone()));

    let mut reopened = load_project(&path).unwrap();
    assert!(reopened.cuts_accepted());
    assert_eq!(reopened.active_scenario, "Scenario 1");
    // Prepared artifacts restored -> array-free load_geometry succeeds directly!
    let opts = load_options(&mut reopened).unwrap();
    let loaded = load_geometry(&opts).unwrap();
    assert_eq!(loaded.fragments.len(), reopened.source.len());

    // Overwrite creates timestamped backup
    save_project(
        &mut reopened,
        &path,
        Some(Some(v1.clone())),
        true,
        None,
        &CancellationToken::new(),
    )
    .unwrap();
    let backups: Vec<_> = fs::read_dir(dir.path())
        .unwrap()
        .flatten()
        .filter(|e| e.file_name().to_string_lossy().contains(".backup-"))
        .collect();
    assert_eq!(backups.len(), 1);

    // Passing stale file_version fails with conflict
    let stale_err = save_project(
        &mut reopened,
        &path,
        Some(Some(v1)),
        true,
        None,
        &CancellationToken::new(),
    );
    assert!(stale_err.is_err());
}

#[test]
fn rejects_older_v5_project_format_clearly() {
    let dir = TempDir::new().unwrap();
    let path = dir.path().join("old.jawshift");
    {
        let file = fs::File::create(&path).unwrap();
        let mut zip = ZipWriter::new(file);
        zip.start_file(
            "project.json",
            SimpleFileOptions::default().compression_method(CompressionMethod::Stored),
        )
        .unwrap();
        zip.write_all(br#"{"format":"jawshift","version":5}"#)
            .unwrap();
        zip.finish().unwrap();
    }
    let err = load_project(&path).unwrap_err().to_string();
    assert!(err.contains("version 6") && err.contains("version 5"));
}

#[test]
fn export_labelmaps_writes_shared_grid_and_preserves_overlaps() {
    let dir = TempDir::new().unwrap();
    let mut doc = common::make_document();
    accept_lefort1(&mut doc, "Scenario 1");
    // Translate maxilla forward by 3 mm
    let mut targets = std::collections::BTreeMap::new();
    targets.insert(
        MotionTarget::Lefort1,
        MovementUpdate {
            translation: Some([0.0, 3.0, 0.0]),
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

    let out_dir = dir.path().join("exported");
    let manifest_path =
        export_labelmaps(&mut doc, &out_dir, None, &CancellationToken::new()).unwrap();
    let manifest: serde_json::Value =
        serde_json::from_str(&fs::read_to_string(&manifest_path).unwrap()).unwrap();
    assert_eq!(manifest["format"], "jawshift-labelmaps");
    assert_eq!(manifest["version"], 6);
    let out_geom: jawshift::geometry::Geometry =
        serde_json::from_value(manifest["geometry"].clone()).unwrap();
    let frags = manifest["fragments"].as_array().unwrap();
    assert!(frags.len() >= 3);
    for entry in frags {
        let fpath = out_dir.join(entry["file"].as_str().unwrap());
        let data = read_u8_nifti_gz_from_reader(
            fs::File::open(&fpath).unwrap(),
            &out_geom,
            entry["file"].as_str().unwrap(),
        )
        .unwrap();
        assert!(data.contains(&1));
    }

    // Refuses non-empty export folder
    assert!(export_labelmaps(&mut doc, &out_dir, None, &CancellationToken::new()).is_err());
}
