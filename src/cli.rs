//! Headless `jawshift-cli` planning, preview, picking, and export commands for agents and scripts.

use std::{
    collections::{BTreeMap, BTreeSet},
    ffi::OsString,
    fs,
    io::{self, Read},
    path::{Path, PathBuf},
};

use clap::{Args, Parser, Subcommand};

use crate::{
    aligners::{aligner_movements, movements_toml, read_landmarks},
    commands::{
        Command, MovementUpdate, ProximalUpdate, RotationUpdate, conventions_json, execute,
        inspect_document,
    },
    engine::{default_cuts, required_fragment_labels},
    error::{CancellationToken, JawShiftError, Result},
    model::{
        CutGeometry, CutId, Document, MeasurementKind, MotionTarget, ProximalId, fragment_color,
    },
    prepared::{PreparedGeometry, prepare_geometry},
    report::{CaseInfo, export_report_with_size},
    scene::{
        EXPORT_IMAGE_SIZE, EXPORT_VIEWS, PREVIEW_VIEWS, REPORT_IMAGE_SIZE, Scene, VIEW_NAMES,
        save_png,
    },
    storage::{FileVersion, export_labelmaps, file_version, load_project, save_project},
};

#[derive(Parser, Debug)]
#[command(
    name = "jawshift-cli",
    version,
    about = "Headless planning commands for .jawshift projects (JSON on stdout)"
)]
struct Cli {
    #[command(subcommand)]
    command: CliCommand,
}

#[derive(Args, Debug)]
struct RotationArgs {
    #[arg(
        long,
        allow_hyphen_values = true,
        help = "degrees, + counterclockwise in right profile"
    )]
    pitch: Option<f64>,
    #[arg(long, allow_hyphen_values = true, help = "degrees, + right side down")]
    roll: Option<f64>,
    #[arg(
        long,
        allow_hyphen_values = true,
        help = "degrees, + front to the left"
    )]
    yaw: Option<f64>,
}

impl RotationArgs {
    fn to_update(&self) -> Option<RotationUpdate> {
        if self.pitch.is_none() && self.roll.is_none() && self.yaw.is_none() {
            None
        } else {
            Some(RotationUpdate {
                pitch: self.pitch,
                roll: self.roll,
                yaw: self.yaw,
            })
        }
    }
}

#[derive(Subcommand, Debug)]
enum CliCommand {
    /// Inspect scenarios, shared cuts, movements, landmarks, measurements, and acceptance.
    Inspect { project: PathBuf },
    /// Symmetry reference, landmarks, and baseline/moved measurement results of a scenario.
    Measurements {
        project: PathBuf,
        #[arg(long)]
        scenario: String,
    },
    /// Create a scenario (optionally duplicating an existing one) and make it active.
    CreateScenario {
        project: PathBuf,
        name: String,
        #[arg(long = "from")]
        source: Option<String>,
    },
    /// Make a scenario the project's active scenario.
    SelectScenario { project: PathBuf, name: String },
    /// Replace a scenario's selected shared cuts.
    SelectCuts {
        project: PathBuf,
        #[arg(long)]
        scenario: String,
        cut_ids: Vec<String>,
    },
    /// Replace a shared cut's complete geometry (JSON object or @file.json).
    ReplaceCut {
        project: PathBuf,
        cut_id: String,
        #[arg(long)]
        geometry: String,
    },
    /// Set one movement target; omitted values are kept.
    SetMovement {
        project: PathBuf,
        #[arg(long)]
        scenario: String,
        #[arg(long)]
        target: String,
        #[arg(long, num_args = 3, allow_hyphen_values = true, value_names = ["R", "A", "S"])]
        translation: Option<Vec<f64>>,
        #[arg(long, num_args = 3, allow_hyphen_values = true, value_names = ["R", "A", "S"])]
        pivot: Option<Vec<f64>>,
        #[command(flatten)]
        rotation: RotationArgs,
    },
    /// Clear a target's pivot and rotation, keeping its translation.
    ResetPivot {
        project: PathBuf,
        #[arg(long)]
        scenario: String,
        #[arg(long)]
        target: String,
    },
    /// Rotate a BSSO proximal segment about a fixed condyle pivot.
    SetProximal {
        project: PathBuf,
        #[arg(long)]
        scenario: String,
        #[arg(long, value_parser = ["left", "right"])]
        side: String,
        #[arg(long, num_args = 3, allow_hyphen_values = true, value_names = ["R", "A", "S"])]
        pivot: Option<Vec<f64>>,
        #[command(flatten)]
        rotation: RotationArgs,
    },
    /// Zero proximal rotations (optionally clearing pivots).
    ResetProximal {
        project: PathBuf,
        #[arg(long)]
        scenario: String,
        #[arg(long, num_args = 1.., required = true, value_parser = ["left", "right"])]
        sides: Vec<String>,
        #[arg(long)]
        clear_pivots: bool,
    },
    /// Set the midline reference plane by a Right offset or a baseline point.
    SetSymmetry {
        project: PathBuf,
        #[arg(long, allow_hyphen_values = true, conflicts_with = "point")]
        right: Option<f64>,
        #[arg(long, num_args = 3, allow_hyphen_values = true, value_names = ["R", "A", "S"], conflicts_with = "right")]
        point: Option<Vec<f64>>,
    },
    /// Create or update a named symmetry measurement over named landmarks.
    SetMeasurement {
        project: PathBuf,
        #[arg(long)]
        scenario: String,
        name: String,
        #[arg(long)]
        kind: String,
        #[arg(long = "role", num_args = 1.., required = true, value_name = "ROLE=LANDMARK")]
        roles: Vec<String>,
    },
    /// Remove a measurement definition.
    RemoveMeasurement {
        project: PathBuf,
        #[arg(long)]
        scenario: String,
        name: String,
    },
    /// Set whole-skull display orientation for images.
    SetOrientation {
        project: PathBuf,
        #[arg(long, allow_hyphen_values = true)]
        pitch: f64,
        #[arg(long, allow_hyphen_values = true)]
        roll: f64,
        #[arg(long, allow_hyphen_values = true)]
        yaw: f64,
    },
    /// Create or update a named baseline landmark on a fragment.
    SetLandmark {
        project: PathBuf,
        #[arg(long)]
        scenario: String,
        name: String,
        #[arg(long)]
        fragment: String,
        #[arg(long, num_args = 3, allow_hyphen_values = true, value_names = ["R", "A", "S"])]
        point: Vec<f64>,
    },
    /// Remove a landmark not used by a measurement.
    RemoveLandmark {
        project: PathBuf,
        #[arg(long)]
        scenario: String,
        name: String,
    },
    /// Place a baseline confirmation point inside a fragment.
    ConfirmFragment {
        project: PathBuf,
        #[arg(long)]
        scenario: String,
        #[arg(long)]
        fragment: String,
        #[arg(long, num_args = 3, allow_hyphen_values = true, value_names = ["R", "A", "S"])]
        point: Vec<f64>,
    },
    /// Build the scenario's fragments and report sizes and missing confirmations.
    Prepare {
        project: PathBuf,
        #[arg(long)]
        scenario: String,
    },
    /// Validate and accept the scenario's cut combination.
    Accept {
        project: PathBuf,
        #[arg(long)]
        scenario: String,
    },
    /// Render the scenario with its movements to a PNG (contact-sheet, 3D view, or slice).
    Preview {
        project: PathBuf,
        #[arg(long)]
        scenario: String,
        #[arg(long, default_value = "contact-sheet")]
        view: String,
        #[arg(long, allow_hyphen_values = true)]
        position: Option<f64>,
        #[arg(long)]
        out: PathBuf,
        #[arg(long, num_args = 1..)]
        hide: Vec<String>,
        #[arg(long, default_value_t = 1024)]
        size: u32,
    },
    /// Return fragment identity and baseline point at normalized top-left image coordinates.
    Pick {
        project: PathBuf,
        #[arg(long)]
        scenario: String,
        #[arg(long)]
        view: String,
        #[arg(long, allow_hyphen_values = true)]
        x: f64,
        #[arg(long, allow_hyphen_values = true)]
        y: f64,
        #[arg(long, allow_hyphen_values = true)]
        position: Option<f64>,
        #[arg(long, num_args = 1..)]
        hide: Vec<String>,
        #[arg(long, default_value_t = 1024)]
        size: u32,
    },
    /// Export moved fragment labelmaps (NIfTI) and manifest.json on a shared grid.
    ExportLabelmaps {
        project: PathBuf,
        #[arg(long)]
        scenario: String,
        #[arg(long)]
        out: PathBuf,
    },
    /// Export standardized right, left, front, bird's-eye PNGs and contact sheet.
    ExportImages {
        project: PathBuf,
        #[arg(long)]
        scenario: String,
        #[arg(long)]
        out: PathBuf,
        #[arg(long, num_args = 1..)]
        hide: Vec<String>,
        #[arg(long, hide = true)]
        size: Option<u32>,
    },
    /// Export landscape A4 PDF plan summary for surgeons.
    ExportReport {
        project: PathBuf,
        #[arg(long)]
        scenario: String,
        #[arg(long)]
        out: PathBuf,
        #[arg(long, num_args = 1..)]
        hide: Vec<String>,
        #[arg(long, default_value = "")]
        patient: String,
        #[arg(long = "birth-date", default_value = "")]
        birth_date: String,
        #[arg(long = "case-id", default_value = "")]
        case_id: String,
        #[arg(long, default_value = "")]
        surgeon: String,
        #[arg(long, default_value = "")]
        notes: String,
        #[arg(long, hide = true)]
        image_size: Option<u32>,
    },
    /// Export jaw movements as plan.toml tables for the aligners app.
    ExportAligners {
        project: PathBuf,
        #[arg(long)]
        scenario: String,
        #[arg(long)]
        landmarks: PathBuf,
        #[arg(long)]
        out: PathBuf,
    },
    /// Apply several edits atomically with one save (JSON file or `-` for stdin).
    Batch {
        project: PathBuf,
        operations: String,
    },
}

fn abs_project(path: &Path) -> Result<PathBuf> {
    let abs = if path.is_absolute() {
        path.to_path_buf()
    } else {
        std::env::current_dir()?.join(path)
    };
    let is_jawshift = abs
        .extension()
        .and_then(|e| e.to_str())
        .is_some_and(|e| e.eq_ignore_ascii_case("jawshift"));
    if !is_jawshift || !abs.is_file() {
        return Err(JawShiftError::validation(format!(
            "{} is not an existing .jawshift project file.",
            path.display()
        )));
    }
    Ok(abs)
}

fn load_doc(path: &Path) -> Result<(Document, PathBuf, Option<FileVersion>)> {
    let abs = abs_project(path)?;
    let ver = file_version(&abs);
    let mut doc = load_project(&abs)?;
    if doc.cuts.is_empty() {
        doc.cuts = default_cuts(&doc)?;
    }
    Ok((doc, abs, ver))
}

fn save_in_place(doc: &mut Document, path: &Path, version: Option<FileVersion>) -> Result<()> {
    save_project(
        doc,
        path,
        Some(version),
        false,
        None,
        &CancellationToken::new(),
    )?;
    Ok(())
}

fn activate(doc: &mut Document, scenario: &str) -> Result<()> {
    if !doc.scenarios.contains_key(scenario) {
        let names: Vec<&str> = doc.scenarios.keys().collect();
        return Err(JawShiftError::validation(format!(
            "Unknown scenario {scenario:?}; scenarios: {}.",
            names.join(", ")
        )));
    }
    doc.active_scenario = scenario.to_string();
    Ok(())
}

fn prepare_active(doc: &mut Document, scenario: &str) -> Result<PreparedGeometry> {
    activate(doc, scenario)?;
    let prepared = prepare_geometry(doc, None, &CancellationToken::new())?;
    doc.fragments = Some(prepared.fragments.clone());
    doc.fragments_key = Some(doc.configuration_key()?);
    Ok(prepared)
}

fn resolve_hidden(doc: &Document, identities: &[String]) -> Result<BTreeSet<u8>> {
    let labels = doc.fragment_labels()?;
    let mut unknown = Vec::new();
    let mut set = BTreeSet::new();
    for id in identities {
        if let Some(&l) = labels.get(id) {
            set.insert(l);
        } else {
            unknown.push(id.as_str());
        }
    }
    if !unknown.is_empty() {
        let available: Vec<&str> = labels.keys().map(String::as_str).collect();
        return Err(JawShiftError::validation(format!(
            "Unknown fragment(s) {}; fragments: {}.",
            unknown.join(", "),
            available.join(", ")
        )));
    }
    Ok(set)
}

fn vec3_arg(v: Vec<f64>) -> Result<[f64; 3]> {
    if v.len() != 3 {
        return Err(JawShiftError::validation(
            "Expected three numeric coordinates R A S.",
        ));
    }
    Ok([v[0], v[1], v[2]])
}

fn run_edit(project: &Path, command: Command, scenario: Option<&str>) -> Result<serde_json::Value> {
    let (mut doc, path, version) = load_doc(project)?;
    let outcome = execute(&mut doc, None, command, scenario, None)?;
    if outcome.changed {
        save_in_place(&mut doc, &path, version)?;
    }
    Ok(serde_json::json!({
        "changed": outcome.changed,
        "affected_scenarios": outcome.affected_scenarios,
        "revision": outcome.revision,
        "saved": outcome.changed,
        "project": path.to_string_lossy(),
    }))
}

fn parse_json_arg(arg: &str) -> Result<serde_json::Value> {
    let text = if let Some(file) = arg.strip_prefix('@') {
        fs::read_to_string(file)?
    } else {
        arg.to_string()
    };
    serde_json::from_str(&text).map_err(|e| JawShiftError::validation(format!("Invalid JSON: {e}")))
}

fn parse_batch_command(
    operation: &str,
    mut obj: serde_json::Map<String, serde_json::Value>,
) -> Result<Command> {
    match operation {
        "create_scenario" => {
            let name = obj
                .remove("name")
                .and_then(|v| v.as_str().map(String::from))
                .ok_or_else(|| JawShiftError::validation("create_scenario requires name."))?;
            let source = match obj.remove("source") {
                None | Some(serde_json::Value::Null) => None,
                Some(serde_json::Value::String(s)) => Some(s),
                _ => return Err(JawShiftError::validation("source must be a string.")),
            };
            Ok(Command::CreateScenario { name, source })
        }
        "select_scenario" => Ok(Command::SelectScenario),
        "select_cuts" => {
            let ids_val = obj
                .remove("cut_ids")
                .ok_or_else(|| JawShiftError::validation("select_cuts requires cut_ids."))?;
            let arr = ids_val
                .as_array()
                .ok_or_else(|| JawShiftError::validation("cut_ids must be a list."))?;
            let mut cut_ids = Vec::with_capacity(arr.len());
            for item in arr {
                let s = item
                    .as_str()
                    .ok_or_else(|| JawShiftError::validation("Cut IDs must be strings."))?;
                cut_ids.push(CutId::parse(s)?);
            }
            Ok(Command::SelectCuts { cut_ids })
        }
        "replace_cut" => {
            let cid = obj
                .remove("cut_id")
                .and_then(|v| v.as_str().map(String::from))
                .ok_or_else(|| JawShiftError::validation("replace_cut requires cut_id."))?;
            let cut_id = CutId::parse(&cid)?;
            let geom_val = obj
                .remove("geometry")
                .ok_or_else(|| JawShiftError::validation("replace_cut requires geometry."))?;
            let geometry: CutGeometry = serde_json::from_value(geom_val)
                .map_err(|e| JawShiftError::validation(format!("Invalid cut geometry: {e}")))?;
            Ok(Command::ReplaceCut {
                cut_id,
                geometry: Box::new(geometry),
            })
        }
        "set_movements" => {
            let targets_val = obj
                .remove("targets")
                .ok_or_else(|| JawShiftError::validation("set_movements requires targets."))?;
            let map = targets_val
                .as_object()
                .ok_or_else(|| JawShiftError::validation("targets must be an object."))?;
            let mut targets = BTreeMap::new();
            for (k, v) in map {
                let target = MotionTarget::parse(k)?;
                let fields = v.as_object().ok_or_else(|| {
                    JawShiftError::validation("Unknown movement target or field.")
                })?;
                let mut update = MovementUpdate::default();
                for (fk, fv) in fields {
                    match fk.as_str() {
                        "translation" if !fv.is_null() => {
                            update.translation = Some(serde_json::from_value(fv.clone())?);
                        }
                        "pivot" if !fv.is_null() => {
                            update.pivot = Some(serde_json::from_value(fv.clone())?);
                        }
                        "rotation" if !fv.is_null() => {
                            update.rotation = Some(parse_rotation_value(fv)?);
                        }
                        "translation" | "pivot" | "rotation" => {}
                        _ => {
                            return Err(JawShiftError::validation(
                                "Unknown movement target or field.",
                            ));
                        }
                    }
                }
                targets.insert(target, update);
            }
            Ok(Command::SetMovements { targets })
        }
        "reset_pivot" => {
            let target = obj
                .remove("target")
                .and_then(|v| v.as_str().map(String::from))
                .ok_or_else(|| JawShiftError::validation("reset_pivot requires target."))?;
            Ok(Command::ResetPivot {
                target: MotionTarget::parse(&target)?,
            })
        }
        "set_proximal_rotations" => {
            let targets_val = obj.remove("targets").ok_or_else(|| {
                JawShiftError::validation("set_proximal_rotations requires targets.")
            })?;
            let map = targets_val
                .as_object()
                .ok_or_else(|| JawShiftError::validation("targets must be an object."))?;
            let mut targets = BTreeMap::new();
            for (k, v) in map {
                let pid = ProximalId::parse(k)?;
                let fields = v.as_object().ok_or_else(|| {
                    JawShiftError::validation(
                        "Proximal targets support rotation and pivot only; translation is unavailable.",
                    )
                })?;
                let mut update = ProximalUpdate::default();
                for (fk, fv) in fields {
                    match fk.as_str() {
                        "pivot" => update.pivot = Some(serde_json::from_value(fv.clone())?),
                        "rotation" => update.rotation = Some(parse_rotation_value(fv)?),
                        _ => {
                            return Err(JawShiftError::validation(
                                "Proximal targets support rotation and pivot only; translation is unavailable.",
                            ));
                        }
                    }
                }
                targets.insert(pid, update);
            }
            Ok(Command::SetProximalRotations { targets })
        }
        "reset_proximal_rotations" => {
            let targets_val = obj.remove("targets").ok_or_else(|| {
                JawShiftError::validation("reset_proximal_rotations requires targets.")
            })?;
            let arr = targets_val
                .as_array()
                .ok_or_else(|| JawShiftError::validation("targets must be a list."))?;
            let mut targets = Vec::with_capacity(arr.len());
            for item in arr {
                let s = item
                    .as_str()
                    .ok_or_else(|| JawShiftError::validation("Invalid proximal target."))?;
                targets.push(ProximalId::parse(s)?);
            }
            let clear_pivots = obj
                .remove("clear_pivots")
                .and_then(|v| v.as_bool())
                .unwrap_or(false);
            Ok(Command::ResetProximalRotations {
                targets,
                clear_pivots,
            })
        }
        "set_symmetry_reference" => {
            let right = obj.remove("right").and_then(|v| v.as_f64());
            let point = match obj.remove("point") {
                None | Some(serde_json::Value::Null) => None,
                Some(v) => Some(serde_json::from_value(v)?),
            };
            Ok(Command::SetSymmetryReference { right, point })
        }
        "set_measurement" => {
            let name = obj
                .remove("name")
                .and_then(|v| v.as_str().map(String::from))
                .ok_or_else(|| JawShiftError::validation("set_measurement requires name."))?;
            let remove = obj
                .remove("remove")
                .and_then(|v| v.as_bool())
                .unwrap_or(false);
            let kind = match obj.remove("kind") {
                None | Some(serde_json::Value::Null) => None,
                Some(serde_json::Value::String(s)) => Some(MeasurementKind::parse(&s)?),
                _ => return Err(JawShiftError::validation("Invalid measurement kind.")),
            };
            let landmarks = match obj.remove("landmarks") {
                None | Some(serde_json::Value::Null) => None,
                Some(v) => Some(serde_json::from_value(v)?),
            };
            Ok(Command::SetMeasurement {
                name,
                kind,
                landmarks,
                remove,
            })
        }
        "set_orientation" => {
            let rot = obj.remove("rotation").ok_or_else(|| {
                JawShiftError::validation("Orientation requires pitch, roll and yaw.")
            })?;
            let map = rot.as_object().ok_or_else(|| {
                JawShiftError::validation("Orientation requires pitch, roll and yaw.")
            })?;
            if map.len() != 3 {
                return Err(JawShiftError::validation(
                    "Orientation requires pitch, roll and yaw.",
                ));
            }
            let pitch = map.get("pitch").and_then(|v| v.as_f64()).ok_or_else(|| {
                JawShiftError::validation("Orientation requires pitch, roll and yaw.")
            })?;
            let roll = map.get("roll").and_then(|v| v.as_f64()).ok_or_else(|| {
                JawShiftError::validation("Orientation requires pitch, roll and yaw.")
            })?;
            let yaw = map.get("yaw").and_then(|v| v.as_f64()).ok_or_else(|| {
                JawShiftError::validation("Orientation requires pitch, roll and yaw.")
            })?;
            Ok(Command::SetOrientation {
                angles: [pitch, roll, yaw],
            })
        }
        "set_landmark" => {
            let name = obj
                .remove("name")
                .and_then(|v| v.as_str().map(String::from))
                .ok_or_else(|| JawShiftError::validation("set_landmark requires name."))?;
            let remove = obj
                .remove("remove")
                .and_then(|v| v.as_bool())
                .unwrap_or(false);
            let fragment = obj
                .remove("fragment")
                .and_then(|v| v.as_str().map(String::from));
            let point = match obj.remove("point") {
                None | Some(serde_json::Value::Null) => None,
                Some(v) => Some(serde_json::from_value(v)?),
            };
            Ok(Command::SetLandmark {
                name,
                fragment,
                point,
                remove,
            })
        }
        "confirm_fragment" => {
            let fragment = obj
                .remove("fragment")
                .and_then(|v| v.as_str().map(String::from))
                .ok_or_else(|| JawShiftError::validation("confirm_fragment requires fragment."))?;
            let point =
                serde_json::from_value(obj.remove("point").ok_or_else(|| {
                    JawShiftError::validation("confirm_fragment requires point.")
                })?)?;
            Ok(Command::ConfirmFragment { fragment, point })
        }
        other => Err(JawShiftError::validation(format!(
            "Unknown planning command {other}."
        ))),
    }
}

fn parse_rotation_value(v: &serde_json::Value) -> Result<RotationUpdate> {
    let map = v
        .as_object()
        .ok_or_else(|| JawShiftError::validation("Rotation uses named pitch, roll, yaw fields."))?;
    let mut rot = RotationUpdate::default();
    for (k, val) in map {
        let num = val
            .as_f64()
            .ok_or_else(|| JawShiftError::validation("Rotation angles must be finite numbers."))?;
        match k.as_str() {
            "pitch" => rot.pitch = Some(num),
            "roll" => rot.roll = Some(num),
            "yaw" => rot.yaw = Some(num),
            _ => {
                return Err(JawShiftError::validation(
                    "Rotation uses named pitch, roll, yaw fields.",
                ));
            }
        }
    }
    Ok(rot)
}

/// Runs `jawshift-cli` on `argv` and returns `(exit_code, json_stdout)`.
pub fn run_cli<I, T>(argv: I) -> (i32, String)
where
    I: IntoIterator<Item = T>,
    T: Into<OsString> + Clone,
{
    let parsed = match Cli::try_parse_from(argv) {
        Ok(c) => c,
        Err(err) => {
            // Preserve standard --help / --version behavior when invoked from terminal
            if matches!(
                err.kind(),
                clap::error::ErrorKind::DisplayHelp | clap::error::ErrorKind::DisplayVersion
            ) {
                return (0, err.to_string());
            }
            let payload = serde_json::json!({ "error": err.to_string().trim() });
            return (1, format!("{payload}\n"));
        }
    };
    match dispatch(parsed.command) {
        Ok(value) => {
            let formatted = serde_json::to_string_pretty(&value).unwrap_or_else(|_| "{}".into());
            (0, format!("{formatted}\n"))
        }
        Err(err) => {
            let payload = serde_json::json!({ "error": err.to_string() });
            (1, format!("{payload}\n"))
        }
    }
}

fn dispatch(cmd: CliCommand) -> Result<serde_json::Value> {
    match cmd {
        CliCommand::Inspect { project } => {
            let (mut doc, path, _) = load_doc(&project)?;
            let mut val = inspect_document(&mut doc)?;
            if let Some(obj) = val.as_object_mut() {
                obj.insert("project".into(), serde_json::json!(path.to_string_lossy()));
            }
            Ok(val)
        }
        CliCommand::Measurements { project, scenario } => {
            let (mut doc, _, _) = load_doc(&project)?;
            activate(&mut doc, &scenario)?;
            let state = inspect_document(&mut doc)?;
            let mut sc = state["scenarios"][&scenario]
                .as_object()
                .cloned()
                .unwrap_or_default();
            sc.insert(
                "symmetry_reference".into(),
                state["symmetry_reference"].clone(),
            );
            sc.insert("scenario".into(), serde_json::json!(scenario));
            Ok(serde_json::Value::Object(sc))
        }
        CliCommand::CreateScenario {
            project,
            name,
            source,
        } => run_edit(&project, Command::CreateScenario { name, source }, None),
        CliCommand::SelectScenario { project, name } => {
            run_edit(&project, Command::SelectScenario, Some(&name))
        }
        CliCommand::SelectCuts {
            project,
            scenario,
            cut_ids,
        } => {
            let parsed: Result<Vec<CutId>> = cut_ids.iter().map(|s| CutId::parse(s)).collect();
            run_edit(
                &project,
                Command::SelectCuts { cut_ids: parsed? },
                Some(&scenario),
            )
        }
        CliCommand::ReplaceCut {
            project,
            cut_id,
            geometry,
        } => {
            let cid = CutId::parse(&cut_id)?;
            let val = parse_json_arg(&geometry)?;
            let parsed_geom: CutGeometry = serde_json::from_value(val)
                .map_err(|e| JawShiftError::validation(format!("Invalid cut geometry: {e}")))?;
            run_edit(
                &project,
                Command::ReplaceCut {
                    cut_id: cid,
                    geometry: Box::new(parsed_geom),
                },
                None,
            )
        }
        CliCommand::SetMovement {
            project,
            scenario,
            target,
            translation,
            pivot,
            rotation,
        } => {
            let update = MovementUpdate {
                translation: translation.map(vec3_arg).transpose()?,
                pivot: pivot.map(vec3_arg).transpose()?,
                rotation: rotation.to_update(),
            };
            if update.translation.is_none() && update.pivot.is_none() && update.rotation.is_none() {
                return Err(JawShiftError::validation(
                    "Give --translation, --pivot and/or --pitch/--roll/--yaw.",
                ));
            }
            let mut targets = BTreeMap::new();
            targets.insert(MotionTarget::parse(&target)?, update);
            run_edit(&project, Command::SetMovements { targets }, Some(&scenario))
        }
        CliCommand::ResetPivot {
            project,
            scenario,
            target,
        } => run_edit(
            &project,
            Command::ResetPivot {
                target: MotionTarget::parse(&target)?,
            },
            Some(&scenario),
        ),
        CliCommand::SetProximal {
            project,
            scenario,
            side,
            pivot,
            rotation,
        } => {
            let update = ProximalUpdate {
                pivot: pivot.map(vec3_arg).transpose()?,
                rotation: rotation.to_update(),
            };
            if update.pivot.is_none() && update.rotation.is_none() {
                return Err(JawShiftError::validation(
                    "Give --pivot and/or --pitch/--roll/--yaw.",
                ));
            }
            let pid = ProximalId::parse(&format!("{side}-proximal"))?;
            let mut targets = BTreeMap::new();
            targets.insert(pid, update);
            run_edit(
                &project,
                Command::SetProximalRotations { targets },
                Some(&scenario),
            )
        }
        CliCommand::ResetProximal {
            project,
            scenario,
            sides,
            clear_pivots,
        } => {
            let targets: Result<Vec<ProximalId>> = sides
                .iter()
                .map(|s| ProximalId::parse(&format!("{s}-proximal")))
                .collect();
            run_edit(
                &project,
                Command::ResetProximalRotations {
                    targets: targets?,
                    clear_pivots,
                },
                Some(&scenario),
            )
        }
        CliCommand::SetSymmetry {
            project,
            right,
            point,
        } => run_edit(
            &project,
            Command::SetSymmetryReference {
                right,
                point: point.map(vec3_arg).transpose()?,
            },
            None,
        ),
        CliCommand::SetMeasurement {
            project,
            scenario,
            name,
            kind,
            roles,
        } => {
            let mut landmarks = BTreeMap::new();
            for item in roles {
                let (role, lm) = item.split_once('=').ok_or_else(|| {
                    JawShiftError::validation(format!("--role takes ROLE=LANDMARK, got {item:?}."))
                })?;
                if role.is_empty() || lm.is_empty() {
                    return Err(JawShiftError::validation(format!(
                        "--role takes ROLE=LANDMARK, got {item:?}."
                    )));
                }
                landmarks.insert(role.to_string(), lm.to_string());
            }
            run_edit(
                &project,
                Command::SetMeasurement {
                    name,
                    kind: Some(MeasurementKind::parse(&kind)?),
                    landmarks: Some(landmarks),
                    remove: false,
                },
                Some(&scenario),
            )
        }
        CliCommand::RemoveMeasurement {
            project,
            scenario,
            name,
        } => run_edit(
            &project,
            Command::SetMeasurement {
                name,
                kind: None,
                landmarks: None,
                remove: true,
            },
            Some(&scenario),
        ),
        CliCommand::SetOrientation {
            project,
            pitch,
            roll,
            yaw,
        } => run_edit(
            &project,
            Command::SetOrientation {
                angles: [pitch, roll, yaw],
            },
            None,
        ),
        CliCommand::SetLandmark {
            project,
            scenario,
            name,
            fragment,
            point,
        } => run_edit(
            &project,
            Command::SetLandmark {
                name,
                fragment: Some(fragment),
                point: Some(vec3_arg(point)?),
                remove: false,
            },
            Some(&scenario),
        ),
        CliCommand::RemoveLandmark {
            project,
            scenario,
            name,
        } => run_edit(
            &project,
            Command::SetLandmark {
                name,
                fragment: None,
                point: None,
                remove: true,
            },
            Some(&scenario),
        ),
        CliCommand::ConfirmFragment {
            project,
            scenario,
            fragment,
            point,
        } => run_edit(
            &project,
            Command::ConfirmFragment {
                fragment,
                point: vec3_arg(point)?,
            },
            Some(&scenario),
        ),
        CliCommand::Prepare { project, scenario } => {
            let (mut doc, _, _) = load_doc(&project)?;
            let prepared = prepare_active(&mut doc, &scenario)?;
            let required = required_fragment_labels(&doc)?;
            let confirmations = doc.review_mut()?.confirmations.clone();
            let descriptors = doc.fragment_descriptors()?;
            let mut fragments = Vec::new();
            let mut empty_required = Vec::new();
            let mut missing_confirmations = Vec::new();
            for (label, desc) in descriptors {
                let voxels = *prepared.fragment_counts.get(label as usize).unwrap_or(&0);
                let is_req = required.contains(&label);
                let conf = confirmations.get(&desc.id).copied();
                if is_req && voxels == 0 {
                    empty_required.push(desc.id.clone());
                }
                if is_req && conf.is_none() {
                    missing_confirmations.push(desc.id.clone());
                }
                fragments.push(serde_json::json!({
                    "id": desc.id,
                    "name": desc.name,
                    "voxels": voxels,
                    "required": is_req,
                    "confirmation": conf,
                }));
            }
            Ok(serde_json::json!({
                "scenario": scenario,
                "accepted": doc.cuts_accepted(),
                "fragments": fragments,
                "empty_required": empty_required,
                "missing_confirmations": missing_confirmations,
                "preparation_key": doc.configuration_key()?,
            }))
        }
        CliCommand::Accept { project, scenario } => {
            let (mut doc, path, version) = load_doc(&project)?;
            let prepared = prepare_active(&mut doc, &scenario)?;
            let outcome = execute(
                &mut doc,
                None,
                Command::AcceptCombination {
                    fragments: prepared.fragments,
                    fragment_counts: prepared.fragment_counts,
                    anatomy_counts: prepared.anatomy_counts,
                },
                Some(&scenario),
                None,
            )?;
            save_in_place(&mut doc, &path, version)?;
            Ok(serde_json::json!({
                "changed": outcome.changed,
                "affected_scenarios": outcome.affected_scenarios,
                "revision": outcome.revision,
                "saved": true,
                "project": path.to_string_lossy(),
            }))
        }
        CliCommand::Preview {
            project,
            scenario,
            view,
            position,
            out,
            hide,
            size,
        } => {
            if !PREVIEW_VIEWS.contains(&view.as_str()) {
                return Err(JawShiftError::validation(format!(
                    "Unknown view {view:?}; use one of {}.",
                    PREVIEW_VIEWS.join(", ")
                )));
            }
            let (mut doc, _, _) = load_doc(&project)?;
            let prepared = prepare_active(&mut doc, &scenario)?;
            let hidden = resolve_hidden(&doc, &hide)?;
            let accepted = doc.cuts_accepted();
            let descriptors = doc.fragment_descriptors()?;
            let view_angles = doc.view_angles;
            let scene = Scene::new_headless(doc, prepared.surfaces, hidden)?;
            let image = scene.preview(&view, size, position)?;
            let abs_out = if out.is_absolute() {
                out
            } else {
                std::env::current_dir()?.join(out)
            };
            if let Some(parent) = abs_out.parent() {
                fs::create_dir_all(parent)?;
            }
            save_png(&image, &abs_out)?;
            let mut frag_colours = serde_json::Map::new();
            for &label in scene.meshes.keys() {
                if scene.is_visible(label)
                    && let Some(desc) = descriptors.get(&label)
                {
                    frag_colours.insert(desc.id.clone(), serde_json::json!(fragment_color(label)));
                }
            }
            let tiles: Vec<&str> = if view == "contact-sheet" {
                EXPORT_VIEWS.iter().map(|v| v.id).collect()
            } else {
                vec![view.as_str()]
            };
            Ok(serde_json::json!({
                "image": abs_out.to_string_lossy(),
                "scenario": scenario,
                "view": view,
                "tiles": tiles,
                "size": [image.width(), image.height()],
                "position": position,
                "review_state": if accepted { "accepted" } else { "unreviewed" },
                "orientation": {
                    "pitch": view_angles[0],
                    "roll": view_angles[1],
                    "yaw": view_angles[2],
                },
                "fragment_colours": frag_colours,
                "conventions": conventions_json(),
            }))
        }
        CliCommand::Pick {
            project,
            scenario,
            view,
            x,
            y,
            position,
            hide,
            size,
        } => {
            if !VIEW_NAMES.contains(&view.as_str()) {
                return Err(JawShiftError::validation(format!(
                    "Unknown view {view:?}; use one of {}.",
                    VIEW_NAMES.join(", ")
                )));
            }
            let (mut doc, _, _) = load_doc(&project)?;
            let prepared = prepare_active(&mut doc, &scenario)?;
            let hidden = resolve_hidden(&doc, &hide)?;
            let scene = Scene::new_headless(doc, prepared.surfaces, hidden)?;
            let hit = scene.pick(&view, x, y, size, position)?;
            Ok(serde_json::to_value(hit)?)
        }
        CliCommand::ExportLabelmaps {
            project,
            scenario,
            out,
        } => {
            let (mut doc, _, _) = load_doc(&project)?;
            prepare_active(&mut doc, &scenario)?;
            let manifest = export_labelmaps(&mut doc, &out, None, &CancellationToken::new())?;
            Ok(serde_json::json!({ "manifest": manifest.to_string_lossy() }))
        }
        CliCommand::ExportImages {
            project,
            scenario,
            out,
            hide,
            size,
        } => {
            let (mut doc, _, _) = load_doc(&project)?;
            let prepared = prepare_active(&mut doc, &scenario)?;
            let hidden = resolve_hidden(&doc, &hide)?;
            let scene = Scene::new_headless(doc, prepared.surfaces, hidden)?;
            let paths =
                scene.export_scenario_images_with_size(&out, size.unwrap_or(EXPORT_IMAGE_SIZE))?;
            Ok(serde_json::json!({
                "images": paths.into_iter().map(|p| p.to_string_lossy().into_owned()).collect::<Vec<_>>(),
            }))
        }
        CliCommand::ExportReport {
            project,
            scenario,
            out,
            hide,
            patient,
            birth_date,
            case_id,
            surgeon,
            notes,
            image_size,
        } => {
            let (mut doc, project_abs, _) = load_doc(&project)?;
            let prepared = prepare_active(&mut doc, &scenario)?;
            let hidden = resolve_hidden(&doc, &hide)?;
            let doc_copy = doc.clone();
            let scene = Scene::new_headless(doc, prepared.surfaces, hidden)?;
            let case = CaseInfo {
                patient,
                birth_date,
                case_id,
                surgeon,
                notes,
            };
            let out_pdf = if out
                .extension()
                .and_then(|e| e.to_str())
                .is_some_and(|e| e.eq_ignore_ascii_case("pdf"))
            {
                out
            } else {
                let mut s = out.into_os_string();
                s.push(".pdf");
                PathBuf::from(s)
            };
            let exported = export_report_with_size(
                &scene,
                &doc_copy,
                &out_pdf,
                Some(&project_abs),
                false,
                &case,
                image_size.unwrap_or(REPORT_IMAGE_SIZE),
            )?;
            Ok(serde_json::json!({ "report": exported.to_string_lossy() }))
        }
        CliCommand::ExportAligners {
            project,
            scenario,
            landmarks,
            out,
        } => {
            let (mut doc, _, _) = load_doc(&project)?;
            prepare_active(&mut doc, &scenario)?;
            let lm = read_landmarks(&landmarks)?;
            let movements = aligner_movements(&mut doc, &lm)?;
            let abs_out = if out.is_absolute() {
                out
            } else {
                std::env::current_dir()?.join(out)
            };
            if let Some(parent) = abs_out.parent() {
                fs::create_dir_all(parent)?;
            }
            fs::write(&abs_out, movements_toml(&doc, &movements))?;
            Ok(serde_json::json!({
                "movements": abs_out.to_string_lossy(),
                "tables": movements.tables,
                "moved_with": movements.fragments,
            }))
        }
        CliCommand::Batch {
            project,
            operations,
        } => {
            let raw = if operations == "-" {
                let mut buf = String::new();
                io::stdin().read_to_string(&mut buf)?;
                buf
            } else {
                fs::read_to_string(&operations)?
            };
            let parsed: serde_json::Value = serde_json::from_str(&raw)
                .map_err(|e| JawShiftError::validation(format!("Invalid JSON operations: {e}")))?;
            let list = parsed.as_array().ok_or_else(|| {
                JawShiftError::validation(
                    "Operations must be a JSON list of {\"operation\": ..., \"scenario\": ..., ...}.",
                )
            })?;
            let (mut doc, path, version) = load_doc(&project)?;
            let mut results = Vec::with_capacity(list.len());
            let mut any_changed = false;

            for (index, item) in list.iter().enumerate() {
                let mut obj = item.as_object().cloned().ok_or_else(|| {
                    JawShiftError::validation(
                        "Operations must be a JSON list of {\"operation\": ..., \"scenario\": ..., ...}.",
                    )
                })?;
                let op = obj
                    .remove("operation")
                    .and_then(|v| v.as_str().map(String::from))
                    .unwrap_or_default();
                let sc = match obj.remove("scenario") {
                    None | Some(serde_json::Value::Null) => None,
                    Some(serde_json::Value::String(s)) => Some(s),
                    _ => {
                        return Err(JawShiftError::validation(format!(
                            "Operation {index} ({op}): scenario must be a string. Nothing was saved."
                        )));
                    }
                };
                let outcome = (|| -> Result<_> {
                    if op == "accept_combination" {
                        if !obj.is_empty() {
                            return Err(JawShiftError::validation(
                                "accept_combination takes only a scenario.",
                            ));
                        }
                        let sc_name = sc.as_deref().ok_or_else(|| {
                            JawShiftError::validation(
                                "Scenario edits require an explicit scenario name.",
                            )
                        })?;
                        let prepared = prepare_active(&mut doc, sc_name)?;
                        execute(
                            &mut doc,
                            None,
                            Command::AcceptCombination {
                                fragments: prepared.fragments,
                                fragment_counts: prepared.fragment_counts,
                                anatomy_counts: prepared.anatomy_counts,
                            },
                            Some(sc_name),
                            None,
                        )
                    } else {
                        let cmd = parse_batch_command(&op, obj)?;
                        execute(&mut doc, None, cmd, sc.as_deref(), None)
                    }
                })();
                match outcome {
                    Ok(res) => {
                        any_changed |= res.changed;
                        results.push(serde_json::to_value(res)?);
                    }
                    Err(err) => {
                        return Err(JawShiftError::validation(format!(
                            "Operation {index} ({op}): {err}. Nothing was saved."
                        )));
                    }
                }
            }
            if any_changed {
                save_in_place(&mut doc, &path, version)?;
            }
            Ok(serde_json::json!({
                "results": results,
                "saved": any_changed,
                "project": path.to_string_lossy(),
            }))
        }
    }
}
