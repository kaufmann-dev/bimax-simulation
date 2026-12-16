//! Validated, atomic planning commands shared by the desktop app and `jawshift-cli`.

use std::{
    collections::{BTreeMap, BTreeSet},
    sync::Arc,
};

use serde::Serialize;

use crate::{
    engine::{motion_matrix, validate_cut, validate_fragment_preview, validate_name},
    error::{JawShiftError, Result},
    geometry::validate_vec3,
    history::{Edit, History, MetadataState},
    model::{
        CutGeometry, CutId, Document, Landmark, Measurement, MeasurementKind, Motion, MotionTarget,
        ProximalId, Scenario,
    },
    symmetry::{active_fragment_ids, landmark_results, measurement_results, validate_definition},
};

pub const MAX_CONFIGURATIONS: usize = 256;

#[derive(Clone, Debug, Default)]
pub struct RotationUpdate {
    pub pitch: Option<f64>,
    pub roll: Option<f64>,
    pub yaw: Option<f64>,
}

#[derive(Clone, Debug, Default)]
pub struct MovementUpdate {
    pub translation: Option<[f64; 3]>,
    pub pivot: Option<[f64; 3]>,
    pub rotation: Option<RotationUpdate>,
}

#[derive(Clone, Debug, Default)]
pub struct ProximalUpdate {
    pub pivot: Option<[f64; 3]>,
    pub rotation: Option<RotationUpdate>,
}

#[derive(Clone, Debug)]
pub enum Command {
    CreateScenario {
        name: String,
        source: Option<String>,
    },
    SelectScenario,
    SelectCuts {
        cut_ids: Vec<CutId>,
    },
    ReplaceCut {
        cut_id: CutId,
        geometry: Box<CutGeometry>,
    },
    SetMovements {
        targets: BTreeMap<MotionTarget, MovementUpdate>,
    },
    ResetPivot {
        target: MotionTarget,
    },
    SetProximalRotations {
        targets: BTreeMap<ProximalId, ProximalUpdate>,
    },
    ResetProximalRotations {
        targets: Vec<ProximalId>,
        clear_pivots: bool,
    },
    SetSymmetryReference {
        right: Option<f64>,
        point: Option<[f64; 3]>,
    },
    SetMeasurement {
        name: String,
        kind: Option<MeasurementKind>,
        landmarks: Option<BTreeMap<String, String>>,
        remove: bool,
    },
    SetOrientation {
        angles: [f64; 3],
    },
    SetLandmark {
        name: String,
        fragment: Option<String>,
        point: Option<[f64; 3]>,
        remove: bool,
    },
    ConfirmFragment {
        fragment: String,
        point: [f64; 3],
    },
    AcceptCombination {
        fragments: Arc<Vec<u8>>,
        fragment_counts: Vec<u64>,
        anatomy_counts: Vec<u64>,
    },
}

impl Command {
    pub fn default_label(&self) -> &'static str {
        match self {
            Self::CreateScenario { .. } => "Create scenario",
            Self::SelectScenario => "Select scenario",
            Self::SelectCuts { .. } => "Select cuts",
            Self::ReplaceCut { .. } => "Replace cut",
            Self::SetMovements { .. } => "Set movements",
            Self::ResetPivot { .. } => "Reset pivot",
            Self::SetProximalRotations { .. } => "Set proximal rotations",
            Self::ResetProximalRotations { .. } => "Reset proximal rotations",
            Self::SetSymmetryReference { .. } => "Set symmetry reference",
            Self::SetMeasurement { .. } => "Set measurement",
            Self::SetOrientation { .. } => "Set orientation",
            Self::SetLandmark { .. } => "Set landmark",
            Self::ConfirmFragment { .. } => "Confirm fragment",
            Self::AcceptCombination { .. } => "Accept combination",
        }
    }

    fn requires_scenario(&self) -> bool {
        matches!(
            self,
            Self::SelectScenario
                | Self::SelectCuts { .. }
                | Self::SetMovements { .. }
                | Self::ResetPivot { .. }
                | Self::SetProximalRotations { .. }
                | Self::ResetProximalRotations { .. }
                | Self::SetMeasurement { .. }
                | Self::SetLandmark { .. }
                | Self::ConfirmFragment { .. }
                | Self::AcceptCombination { .. }
        )
    }
}

#[derive(Clone, Debug, Serialize)]
pub struct CommandOutcome {
    pub changed: bool,
    pub affected_scenarios: Vec<String>,
    pub revision: u64,
}

pub fn conventions_json() -> serde_json::Value {
    serde_json::json!({
        "coordinates": "planning Right/Anterior/Superior, millimetres; baseline points",
        "angles": "pitch, roll, yaw in degrees; Rz(yaw) Ry(roll) Rx(pitch)",
        "inheritance": "linked → outer to inner upper cuts; linked → mandible → chin; parent-relative. Proximal segments rotate independently around fixed baseline pivots, without translation or inheritance",
    })
}

/// Executes one validated planning command atomically against `doc`.
pub fn execute(
    doc: &mut Document,
    history: Option<&mut History>,
    command: Command,
    scenario: Option<&str>,
    action_label: Option<&str>,
) -> Result<CommandOutcome> {
    if command.requires_scenario() && scenario.is_none() {
        return Err(JawShiftError::validation(
            "Scenario edits require an explicit scenario name.",
        ));
    }

    // Clone only metadata into a lightweight candidate document (Arc volumes are O(1)).
    let mut candidate = doc.clone();
    if let Some(name) = scenario {
        if !candidate.scenarios.contains_key(name) {
            return Err(JawShiftError::validation(format!(
                "Unknown scenario {name:?}. Inspect state for scenario names."
            )));
        }
        candidate.active_scenario = name.to_string();
    }

    let mut affected: Vec<String> = Vec::new();
    let label = action_label.unwrap_or_else(|| command.default_label());

    match command {
        Command::CreateScenario { name, source } => {
            if !validate_name(&name) || candidate.scenarios.contains_key(&name) {
                return Err(JawShiftError::validation(
                    "Use a unique scenario name of 1–256 characters.",
                ));
            }
            let new_sc = if let Some(src) = source {
                candidate
                    .scenarios
                    .get(&src)
                    .cloned()
                    .ok_or_else(|| JawShiftError::validation("Unknown source scenario."))?
            } else {
                Scenario::new(Vec::new())
            };
            candidate.scenarios.insert(name.clone(), new_sc);
            candidate.active_scenario = name;
        }
        Command::SelectScenario => {}
        Command::SelectCuts { cut_ids } => {
            let unique: BTreeSet<CutId> = cut_ids.iter().copied().collect();
            if unique.len() != cut_ids.len()
                || cut_ids.iter().any(|id| !candidate.cuts.contains_key(id))
            {
                return Err(JawShiftError::validation(
                    "Provide unique IDs from the seven shared cuts.",
                ));
            }
            let prev_ids = candidate.scenario().cut_ids.clone();
            candidate.scenario_mut().cut_ids = cut_ids;
            let _ = candidate.upper_cuts()?;
            if candidate.scenario().cut_ids != prev_ids {
                let referenced: BTreeSet<String> = candidate
                    .scenario()
                    .measurements
                    .values()
                    .flat_map(|m| m.landmarks.values().cloned())
                    .collect();
                candidate
                    .scenario_mut()
                    .landmarks
                    .retain(|l| referenced.contains(&l.name));
                let defs: Vec<Measurement> = candidate
                    .scenario()
                    .measurements
                    .values()
                    .cloned()
                    .collect();
                for def in defs {
                    if let Err(err) = validate_definition(&candidate, &def) {
                        return Err(JawShiftError::validation(format!(
                            "Update or remove measurement definitions explicitly before changing selected cuts: {err}"
                        )));
                    }
                }
            }
        }
        Command::ReplaceCut { cut_id, geometry } => {
            if !candidate.cuts.contains_key(&cut_id) {
                return Err(JawShiftError::validation("Unknown shared cut ID."));
            }
            let prev_geom = candidate.cuts[&cut_id].geometry.clone();
            {
                let cut = candidate.cuts.get_mut(&cut_id).unwrap();
                cut.geometry = *geometry;
                validate_cut(cut)?;
            }
            affected = candidate
                .scenarios
                .iter()
                .filter(|(_, s)| s.cut_ids.contains(&cut_id))
                .map(|(n, _)| n.to_string())
                .collect();
            if candidate.cuts[&cut_id].geometry != prev_geom {
                let cut = candidate.cuts.get_mut(&cut_id).unwrap();
                cut.accepted = false;
                cut.confirmations.clear();
                cut.revision += 1;
                for name in &affected {
                    let sc = candidate.scenarios.get_mut(name).unwrap();
                    let referenced: BTreeSet<String> = sc
                        .measurements
                        .values()
                        .flat_map(|m| m.landmarks.values().cloned())
                        .collect();
                    sc.landmarks.retain(|l| referenced.contains(&l.name));
                }
            }
        }
        Command::SetMovements { targets } => {
            if targets.is_empty() {
                return Err(JawShiftError::validation(
                    "Provide at least one movement target.",
                ));
            }
            for (target, update) in targets {
                let motion = candidate
                    .scenario_mut()
                    .motions
                    .get_mut(&target)
                    .ok_or_else(|| JawShiftError::validation("Unknown movement target."))?;
                if let Some(t) = update.translation {
                    motion.translation = validate_vec3(t, "translation")?;
                }
                if let Some(p) = update.pivot {
                    motion.pivot = validate_vec3(p, "pivot")?;
                    motion.pivot_set = true;
                }
                if let Some(rot) = update.rotation {
                    let next = [
                        rot.pitch.unwrap_or(motion.angles[0]),
                        rot.roll.unwrap_or(motion.angles[1]),
                        rot.yaw.unwrap_or(motion.angles[2]),
                    ];
                    motion.angles = validate_vec3(next, "Rotation")?;
                }
                motion_matrix(motion)?;
            }
        }
        Command::ResetPivot { target } => {
            let motion = candidate
                .scenario_mut()
                .motions
                .get_mut(&target)
                .ok_or_else(|| JawShiftError::validation("Unknown movement target."))?;
            motion.pivot = [0.0; 3];
            motion.angles = [0.0; 3];
            motion.pivot_set = false;
        }
        Command::SetProximalRotations { targets } => {
            if !candidate.scenario().cut_ids.contains(&CutId::Bsso) {
                return Err(JawShiftError::validation(
                    "Select BSSO for this scenario before rotating proximal segments.",
                ));
            }
            if targets.is_empty() {
                return Err(JawShiftError::validation(
                    "Provide one or both proximal targets.",
                ));
            }
            for (pid, update) in targets {
                let control = candidate
                    .scenario_mut()
                    .proximal_rotations
                    .get_mut(&pid)
                    .ok_or_else(|| {
                        JawShiftError::validation(
                            "Proximal targets support rotation and pivot only; translation is unavailable.",
                        )
                    })?;
                if let Some(p) = update.pivot {
                    control.pivot = validate_vec3(p, "Condyle pivot")?;
                    control.pivot_set = true;
                }
                if let Some(rot) = update.rotation {
                    let next = [
                        rot.pitch.unwrap_or(control.angles[0]),
                        rot.roll.unwrap_or(control.angles[1]),
                        rot.yaw.unwrap_or(control.angles[2]),
                    ];
                    control.angles = validate_vec3(next, "Proximal rotation")?;
                }
                motion_matrix(&Motion {
                    translation: [0.0; 3],
                    angles: control.angles,
                    pivot: control.pivot,
                    pivot_set: control.pivot_set,
                })?;
            }
        }
        Command::ResetProximalRotations {
            targets,
            clear_pivots,
        } => {
            let unique: BTreeSet<ProximalId> = targets.iter().copied().collect();
            if targets.is_empty() || unique.len() != targets.len() {
                return Err(JawShiftError::validation(
                    "Choose one or both proximal segments to reset.",
                ));
            }
            for pid in targets {
                let control = candidate
                    .scenario_mut()
                    .proximal_rotations
                    .get_mut(&pid)
                    .unwrap();
                control.angles = [0.0; 3];
                if clear_pivots {
                    control.pivot = [0.0; 3];
                    control.pivot_set = false;
                }
            }
        }
        Command::SetSymmetryReference { right, point } => match (right, point) {
            (Some(r), None) => {
                if !r.is_finite() {
                    return Err(JawShiftError::validation(
                        "Symmetry Right offset must be finite.",
                    ));
                }
                candidate.symmetry_right = Some(r);
            }
            (None, Some(pt)) => {
                validate_vec3(pt, "Symmetry reference point")?;
                candidate.symmetry_right = Some(pt[0]);
            }
            _ => {
                return Err(JawShiftError::validation(
                    "Provide either a Right offset or a baseline planning point for the symmetry reference.",
                ));
            }
        },
        Command::SetMeasurement {
            name,
            kind,
            landmarks,
            remove,
        } => {
            if !validate_name(&name) {
                return Err(JawShiftError::validation(
                    "Measurement name must contain 1–256 characters.",
                ));
            }
            if remove {
                if candidate
                    .scenario_mut()
                    .measurements
                    .remove(&name)
                    .is_none()
                {
                    return Err(JawShiftError::validation("Unknown measurement definition."));
                }
            } else {
                let kind = kind.ok_or_else(|| {
                    JawShiftError::validation(
                        "Provide a measurement kind and its named landmark roles.",
                    )
                })?;
                let landmarks = landmarks.ok_or_else(|| {
                    JawShiftError::validation(
                        "Provide a measurement kind and its named landmark roles.",
                    )
                })?;
                let def = Measurement { kind, landmarks };
                validate_definition(&candidate, &def)?;
                candidate.scenario_mut().measurements.insert(name, def);
            }
        }
        Command::SetOrientation { angles } => {
            validate_vec3(angles, "Orientation")?;
            if angles.iter().any(|&a| a.abs() > 180.0) {
                return Err(JawShiftError::validation(
                    "Orientation angles must be between -180 and 180 degrees.",
                ));
            }
            candidate.view_angles = angles;
        }
        Command::SetLandmark {
            name,
            fragment,
            point,
            remove,
        } => {
            if !validate_name(&name) {
                return Err(JawShiftError::validation(
                    "Landmark name must contain 1–256 characters.",
                ));
            }
            if remove
                && candidate
                    .scenario()
                    .measurements
                    .values()
                    .any(|m| m.landmarks.values().any(|l| l == &name))
            {
                return Err(JawShiftError::validation(
                    "Landmark is referenced by a measurement. Remove or update that definition explicitly first.",
                ));
            }
            candidate
                .scenario_mut()
                .landmarks
                .retain(|l| l.name != name);
            if !remove {
                let frag = fragment.ok_or_else(|| {
                    JawShiftError::validation("Unknown fragment identity for this scenario.")
                })?;
                if !active_fragment_ids(&candidate)?.contains(&frag) {
                    return Err(JawShiftError::validation(
                        "Unknown fragment identity for this scenario.",
                    ));
                }
                let pt = point
                    .ok_or_else(|| JawShiftError::validation("Landmark point is required."))?;
                validate_vec3(pt, "Landmark")?;
                candidate.scenario_mut().landmarks.push(Landmark {
                    name,
                    point: pt,
                    fragment: frag,
                });
            }
            let defs: Vec<Measurement> = candidate
                .scenario()
                .measurements
                .values()
                .cloned()
                .collect();
            for def in defs {
                validate_definition(&candidate, &def)?;
            }
        }
        Command::ConfirmFragment { fragment, point } => {
            if !candidate.fragment_labels()?.contains_key(&fragment) {
                return Err(JawShiftError::validation("Unknown fragment identity."));
            }
            validate_vec3(point, "Confirmation")?;
            let review = candidate.review_mut()?;
            review.confirmations.insert(fragment, point);
            review.accepted = false;
        }
        Command::AcceptCombination {
            fragments,
            fragment_counts,
            anatomy_counts,
        } => {
            validate_fragment_preview(
                &mut candidate,
                &fragments,
                &fragment_counts,
                &anatomy_counts,
            )?;
            candidate.accept_review()?;
        }
    }

    if candidate.scenarios.len() > MAX_CONFIGURATIONS
        || candidate
            .scenarios
            .values()
            .any(|s| s.measurements.len() > MAX_CONFIGURATIONS)
    {
        return Err(JawShiftError::validation(
            "A project supports at most 256 scenarios and 256 measurements per scenario.",
        ));
    }

    let old_key = doc.configuration_key().ok();
    let mut before = MetadataState::default();
    let mut after = MetadataState::default();
    let mut changed = false;

    if doc.scenarios != candidate.scenarios {
        before.scenarios = Some(doc.scenarios.clone());
        after.scenarios = Some(candidate.scenarios.clone());
        doc.scenarios = candidate.scenarios;
        changed = true;
    }
    if doc.active_scenario != candidate.active_scenario {
        before.active_scenario = Some(doc.active_scenario.clone());
        after.active_scenario = Some(candidate.active_scenario.clone());
        doc.active_scenario = candidate.active_scenario;
        changed = true;
    }
    if doc.cuts != candidate.cuts {
        before.cuts = Some(doc.cuts.clone());
        after.cuts = Some(candidate.cuts.clone());
        doc.cuts = candidate.cuts;
        changed = true;
    }
    if doc.reviews != candidate.reviews {
        before.reviews = Some(doc.reviews.clone());
        after.reviews = Some(candidate.reviews.clone());
        doc.reviews = candidate.reviews;
        changed = true;
    }
    if doc.view_angles != candidate.view_angles {
        before.view_angles = Some(doc.view_angles);
        after.view_angles = Some(candidate.view_angles);
        doc.view_angles = candidate.view_angles;
        changed = true;
    }
    if doc.symmetry_right != candidate.symmetry_right {
        before.symmetry_right = Some(doc.symmetry_right);
        after.symmetry_right = Some(candidate.symmetry_right);
        doc.symmetry_right = candidate.symmetry_right;
        changed = true;
    }

    if changed {
        if let Some(hist) = history {
            hist.push(Edit {
                name: label.to_string(),
                patches: Vec::new(),
                before,
                after,
            });
        }
        doc.revision += 1;
    }

    let new_key = doc.configuration_key().ok();
    if old_key != new_key {
        doc.fragments = None;
        doc.fragments_key = None;
    }

    Ok(CommandOutcome {
        changed,
        affected_scenarios: affected,
        revision: doc.revision,
    })
}

/// Read-only full project inspection JSON matching the `jawshift-cli inspect` schema.
pub fn inspect_document(doc: &mut Document) -> Result<serde_json::Value> {
    let active = doc.active_scenario.clone();
    let names: Vec<String> = doc.scenarios.keys().map(String::from).collect();
    let mut scenarios_map = serde_json::Map::new();

    let inspect_result = (|| -> Result<()> {
        for name in names {
            doc.active_scenario = name.clone();
            let scenario = doc.scenario().clone();
            let landmarks = landmark_results(doc)?;
            let measurements = measurement_results(doc)?;
            let descriptors: Vec<_> = doc.fragment_descriptors()?.into_values().collect();
            let accepted = doc.cuts_accepted();
            let config_key = doc.configuration_key()?;
            let confirmations = doc
                .reviews
                .get(&config_key)
                .map(|r| r.confirmations.clone())
                .unwrap_or_default();

            let mut movements = serde_json::Map::new();
            for (target, m) in &scenario.motions {
                movements.insert(
                    target.as_str().into(),
                    serde_json::json!({
                        "translation": m.translation,
                        "rotation": {
                            "pitch": m.angles[0],
                            "roll": m.angles[1],
                            "yaw": m.angles[2],
                        },
                        "pivot": if m.pivot_set { serde_json::json!(m.pivot) } else { serde_json::Value::Null },
                    }),
                );
            }

            let mut proximal = serde_json::Map::new();
            for (pid, rot) in &scenario.proximal_rotations {
                proximal.insert(
                    pid.as_str().into(),
                    serde_json::json!({
                        "rotation": {
                            "pitch": rot.angles[0],
                            "roll": rot.angles[1],
                            "yaw": rot.angles[2],
                        },
                        "pivot": if rot.pivot_set { serde_json::json!(rot.pivot) } else { serde_json::Value::Null },
                    }),
                );
            }

            scenarios_map.insert(
                name,
                serde_json::json!({
                    "cut_ids": scenario.cut_ids,
                    "movements": movements,
                    "landmarks": landmarks,
                    "proximal_rotations": proximal,
                    "measurements": measurements,
                    "fragments": descriptors,
                    "accepted": accepted,
                    "confirmations": confirmations,
                    "preparation_key": config_key,
                }),
            );
        }
        Ok(())
    })();
    doc.active_scenario = active.clone();
    inspect_result?;

    let mut cuts_map = serde_json::Map::new();
    for (&cid, cut) in &doc.cuts {
        let affected: Vec<String> = doc
            .scenarios
            .iter()
            .filter(|(_, s)| s.cut_ids.contains(&cid))
            .map(|(n, _)| n.to_string())
            .collect();
        let mut cut_val = serde_json::to_value(cut)?;
        if let Some(obj) = cut_val.as_object_mut() {
            obj.insert("affected_scenarios".into(), serde_json::json!(affected));
        }
        cuts_map.insert(cid.as_str().into(), cut_val);
    }

    let symmetry_reference = doc.symmetry_right.map(|r| {
        serde_json::json!({
            "right_mm": r,
            "normal": [1, 0, 0],
            "plane": "parallel to planning Anterior/Superior",
        })
    });

    Ok(serde_json::json!({
        "document_id": doc.identity,
        "revision": doc.revision,
        "active_scenario": active,
        "orientation": {
            "pitch": doc.view_angles[0],
            "roll": doc.view_angles[1],
            "yaw": doc.view_angles[2],
        },
        "conventions": conventions_json(),
        "symmetry_reference": symmetry_reference,
        "scenarios": scenarios_map,
        "cuts": cuts_map,
    }))
}
