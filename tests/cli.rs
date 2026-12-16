//! End-to-end tests for the headless `jawshift-cli` command suite and JSON contract.

mod common;

use std::{fs, path::Path};

use jawshift::{cli::run_cli, error::CancellationToken, storage::save_project};
use serde_json::Value;

fn cli(args: &[&str]) -> (i32, Value) {
    let mut full = Vec::with_capacity(args.len() + 1);
    full.push("jawshift-cli");
    full.extend_from_slice(args);
    let (code, stdout) = run_cli(full);
    let parsed: Value = serde_json::from_str(&stdout)
        .unwrap_or_else(|e| panic!("CLI output was not JSON ({e}): {stdout}"));
    (code, parsed)
}

fn save_fixture(dir: &Path, name: &str) -> std::path::PathBuf {
    let mut doc = common::make_document();
    let path = dir.join(name);
    let cancel = CancellationToken::new();
    save_project(&mut doc, &path, None, false, None, &cancel).unwrap();
    path
}

#[test]
fn cli_planning_preview_pick_and_exports_work_without_backups() {
    let dir = tempfile::TempDir::new().unwrap();
    let project = save_fixture(dir.path(), "case.jawshift");
    let proj = project.to_str().unwrap();

    // 1. Inspect initial document.
    let (code, info) = cli(&["inspect", proj]);
    assert_eq!(code, 0, "{info}");
    assert_eq!(info["active_scenario"], "Scenario 1");
    assert!(info["cuts"].get("lefort1").is_some());

    // 2. Create and select a second scenario.
    let (code, created) = cli(&[
        "create-scenario",
        proj,
        "Advancement",
        "--from",
        "Scenario 1",
    ]);
    assert_eq!(code, 0, "{created}");
    assert_eq!(created["saved"], true);

    // 3. Select cuts and set a negative + positive movement (verifies allow_hyphen_values).
    let (code, cuts_out) = cli(&["select-cuts", proj, "--scenario", "Advancement", "lefort1"]);
    assert_eq!(code, 0, "{cuts_out}");
    let (code, mv_out) = cli(&[
        "set-movement",
        proj,
        "--scenario",
        "Advancement",
        "--target",
        "lefort1",
        "--translation",
        "-1.5",
        "4.0",
        "2.0",
        "--pitch",
        "-2.5",
        "--pivot",
        "12.0",
        "12.0",
        "10.0",
    ]);
    assert_eq!(code, 0, "{mv_out}");

    // Verify CLI saves never leave timestamped `.backup-` files behind.
    let backups: Vec<_> = fs::read_dir(dir.path())
        .unwrap()
        .filter_map(|e| e.ok())
        .filter(|e| e.file_name().to_string_lossy().contains(".backup-"))
        .collect();
    assert!(
        backups.is_empty(),
        "CLI created unexpected backup: {backups:?}"
    );

    // 4. Invalid edit must leave project bytes untouched.
    let bytes_before = fs::read(&project).unwrap();
    let (code, err_out) = cli(&[
        "select-cuts",
        proj,
        "--scenario",
        "Advancement",
        "lefort2",
        "modified-lefort2",
    ]);
    assert_eq!(code, 1);
    assert!(err_out["error"].as_str().unwrap().contains("Le Fort"));
    assert_eq!(fs::read(&project).unwrap(), bytes_before);

    // 5. Prepare, confirm fragment, pick, accept.
    let (code, prep) = cli(&["prepare", proj, "--scenario", "Advancement"]);
    assert_eq!(code, 0, "{prep}");
    assert_eq!(prep["empty_required"].as_array().unwrap().len(), 0);
    assert_eq!(
        prep["missing_confirmations"],
        serde_json::json!(["upper:lefort1"])
    );

    let (code, conf) = cli(&[
        "confirm-fragment",
        proj,
        "--scenario",
        "Advancement",
        "--fragment",
        "upper:lefort1",
        "--point",
        "12.0",
        "12.0",
        "10.0",
    ]);
    assert_eq!(code, 0, "{conf}");

    let (code, picked) = cli(&[
        "pick",
        proj,
        "--scenario",
        "Advancement",
        "--view",
        "front",
        "--x",
        "0.5",
        "--y",
        "0.5",
        "--size",
        "64",
    ]);
    assert_eq!(code, 0, "{picked}");
    assert!(picked["fragment"].as_str().is_some());

    let (code, acc) = cli(&["accept", proj, "--scenario", "Advancement"]);
    assert_eq!(code, 0, "{acc}");
    assert_eq!(acc["saved"], true);

    // 6. Preview PNG output.
    let preview_png = dir.path().join("preview.png");
    let (code, prev_out) = cli(&[
        "preview",
        proj,
        "--scenario",
        "Advancement",
        "--view",
        "right",
        "--size",
        "64",
        "--out",
        preview_png.to_str().unwrap(),
    ]);
    assert_eq!(code, 0, "{prev_out}");
    assert!(preview_png.is_file());

    // 7. Export images, report PDF, labelmaps, and aligners TOML.
    let img_dir = dir.path().join("images");
    let (code, img_out) = cli(&[
        "export-images",
        proj,
        "--scenario",
        "Advancement",
        "--out",
        img_dir.to_str().unwrap(),
        "--size",
        "64",
    ]);
    assert_eq!(code, 0, "{img_out}");
    assert!(img_dir.join("contact-sheet.png").is_file());

    let pdf_path = dir.path().join("summary.pdf");
    let (code, pdf_out) = cli(&[
        "export-report",
        proj,
        "--scenario",
        "Advancement",
        "--out",
        pdf_path.to_str().unwrap(),
        "--image-size",
        "64",
        "--patient",
        "CLI Patient",
    ]);
    assert_eq!(code, 0, "{pdf_out}");
    assert!(fs::read(&pdf_path).unwrap().starts_with(b"%PDF-"));

    let lbl_dir = dir.path().join("labelmaps");
    let (code, lbl_out) = cli(&[
        "export-labelmaps",
        proj,
        "--scenario",
        "Advancement",
        "--out",
        lbl_dir.to_str().unwrap(),
    ]);
    assert_eq!(code, 0, "{lbl_out}");
    assert!(lbl_dir.join("manifest.json").is_file());

    let lm_path = dir.path().join("landmarks.json");
    fs::write(
        &lm_path,
        serde_json::to_string_pretty(&common::aligners_landmarks_json()).unwrap(),
    )
    .unwrap();
    let toml_path = dir.path().join("movements.toml");
    let (code, al_out) = cli(&[
        "export-aligners",
        proj,
        "--scenario",
        "Advancement",
        "--landmarks",
        lm_path.to_str().unwrap(),
        "--out",
        toml_path.to_str().unwrap(),
    ]);
    assert_eq!(code, 0, "{al_out}");
    let toml_text = fs::read_to_string(&toml_path).unwrap();
    assert!(toml_text.contains("[surgery.maxilla]"));
    assert!(toml_text.contains("incisor_midline = {"));
}

#[test]
fn cli_batch_commits_atomically_and_rolls_back_on_error() {
    let dir = tempfile::TempDir::new().unwrap();
    let project = save_fixture(dir.path(), "batch.jawshift");
    let proj = project.to_str().unwrap();

    // Failing batch: op 0 creates scenario, op 1 selects invalid cuts -> nothing saved!
    let bad_ops = dir.path().join("bad.json");
    fs::write(
        &bad_ops,
        serde_json::json!([
            { "operation": "create_scenario", "name": "Temp" },
            { "operation": "select_cuts", "scenario": "Temp", "cut_ids": ["lefort3", "modified-lefort3"] }
        ])
        .to_string(),
    )
    .unwrap();
    let bytes_before = fs::read(&project).unwrap();
    let (code, err) = cli(&["batch", proj, bad_ops.to_str().unwrap()]);
    assert_eq!(code, 1);
    assert!(err["error"].as_str().unwrap().contains("Nothing was saved"));
    assert_eq!(fs::read(&project).unwrap(), bytes_before);

    // Valid batch: create scenario, select cuts, set symmetry reference, add landmark, accept.
    let good_ops = dir.path().join("good.json");
    fs::write(
        &good_ops,
        serde_json::json!([
            { "operation": "create_scenario", "name": "Plan A" },
            { "operation": "select_cuts", "scenario": "Plan A", "cut_ids": ["lefort1"] },
            { "operation": "set_symmetry_reference", "right": 12.0 },
            {
                "operation": "set_landmark",
                "scenario": "Plan A",
                "name": "A-point",
                "fragment": "upper:lefort1",
                "point": [12.0, 17.0, 10.0]
            },
            {
                "operation": "confirm_fragment",
                "scenario": "Plan A",
                "fragment": "upper:lefort1",
                "point": [12.0, 12.0, 10.0]
            },
            { "operation": "accept_combination", "scenario": "Plan A" }
        ])
        .to_string(),
    )
    .unwrap();
    let (code, ok) = cli(&["batch", proj, good_ops.to_str().unwrap()]);
    assert_eq!(code, 0, "{ok}");
    assert_eq!(ok["saved"], true);
    assert_eq!(ok["results"].as_array().unwrap().len(), 6);

    let (code, inspected) = cli(&["inspect", proj]);
    assert_eq!(code, 0);
    assert_eq!(inspected["active_scenario"], "Plan A");
    assert_eq!(inspected["scenarios"]["Plan A"]["accepted"], true);
}
