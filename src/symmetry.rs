//! Camera-independent symmetry measurements in the explicit planning Right/Anterior/Superior frame.

use std::collections::{BTreeMap, BTreeSet};

use glam::DVec3;
use serde::Serialize;

use crate::{
    engine::fragment_transforms,
    error::{JawShiftError, Result},
    model::{Document, Measurement, MeasurementKind},
};

#[derive(Clone, Debug, Serialize)]
pub struct LandmarkResult {
    pub name: String,
    pub point: [f64; 3],
    pub fragment: String,
    pub baseline: [f64; 3],
    pub status: &'static str,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub error: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub moved: Option<[f64; 3]>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub displacement: Option<[f64; 3]>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub distance_mm: Option<f64>,
}

#[derive(Clone, Debug, Serialize)]
pub struct MeasurementResult {
    pub definition: Measurement,
    pub sign_conventions: &'static str,
    pub status: &'static str,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub error: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub baseline: Option<BTreeMap<String, f64>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub moved: Option<BTreeMap<String, f64>>,
}

pub fn active_fragment_ids(doc: &Document) -> Result<BTreeSet<String>> {
    let selected: BTreeSet<&str> = doc.scenario().cut_ids.iter().map(|c| c.as_str()).collect();
    let descriptors = doc.fragment_descriptors()?;
    Ok(descriptors
        .into_values()
        .filter(|f| f.cut_id.as_deref().is_none_or(|cid| selected.contains(cid)))
        .map(|f| f.id)
        .collect())
}

pub fn validate_definition(doc: &Document, definition: &Measurement) -> Result<()> {
    let expected_roles: BTreeSet<&str> = definition.kind.roles().iter().copied().collect();
    let actual_roles: BTreeSet<&str> = definition.landmarks.keys().map(String::as_str).collect();
    if actual_roles != expected_roles {
        return Err(JawShiftError::validation(
            "Measurement landmarks must match the named roles for midline, paired or ramus.",
        ));
    }
    if doc.symmetry_right.is_none() {
        return Err(JawShiftError::validation(
            "Set an explicit project symmetry reference plane before defining measurements.",
        ));
    }
    let named: BTreeMap<&str, &crate::model::Landmark> = doc
        .scenario()
        .landmarks
        .iter()
        .map(|l| (l.name.as_str(), l))
        .collect();
    let mut allowed = active_fragment_ids(doc)?;
    allowed.remove("unassigned");
    allowed.remove("excluded");

    let mut values: BTreeMap<&str, DVec3> = BTreeMap::new();
    for (role, landmark_name) in &definition.landmarks {
        let Some(&item) = named.get(landmark_name.as_str()) else {
            return Err(JawShiftError::validation(format!(
                "Missing measurement landmark {landmark_name:?}. Update or remove the definition explicitly."
            )));
        };
        if !allowed.contains(&item.fragment) {
            return Err(JawShiftError::validation(format!(
                "Landmark {landmark_name:?} references an unavailable or unsuitable fragment. Update it explicitly."
            )));
        }
        if definition.kind == MeasurementKind::Ramus {
            let side = role.split('_').next().unwrap_or("");
            let expected_prox = format!("{side}-proximal");
            if item.fragment != "mandible" && item.fragment != expected_prox {
                return Err(JawShiftError::validation(format!(
                    "Ramus landmark {landmark_name:?} must be attached to the {side} proximal segment or distal mandible."
                )));
            }
        }
        values.insert(role.as_str(), DVec3::from_array(item.point));
    }

    if definition.kind == MeasurementKind::Paired
        && (values["left"] - values["right"]).length() < 1e-8
    {
        return Err(JawShiftError::validation(
            "Paired landmarks must be distinct; the points coincide.",
        ));
    }
    if definition.kind == MeasurementKind::Ramus {
        for side in ["left", "right"] {
            let condyle = values[format!("{side}_condyle").as_str()];
            let angle = values[format!("{side}_angle").as_str()];
            inclinations(condyle - angle, side)?;
        }
    }
    Ok(())
}

pub fn landmark_results(doc: &Document) -> Result<Vec<LandmarkResult>> {
    let transforms = fragment_transforms(doc)?;
    let active = active_fragment_ids(doc)?;
    let labels = doc.fragment_labels()?;
    let mut results = Vec::with_capacity(doc.scenario().landmarks.len());
    for item in &doc.scenario().landmarks {
        if !active.contains(&item.fragment) {
            results.push(LandmarkResult {
                name: item.name.clone(),
                point: item.point,
                fragment: item.fragment.clone(),
                baseline: item.point,
                status: "invalid",
                error: Some("Attached fragment is unavailable in this scenario.".into()),
                moved: None,
                displacement: None,
                distance_mm: None,
            });
        } else {
            let label = labels[&item.fragment];
            let mat = transforms[&label];
            let baseline_world = doc.plan_to_world(DVec3::from_array(item.point));
            let moved_plan = doc.world_to_plan(mat.transform_point3(baseline_world));
            let delta = moved_plan - DVec3::from_array(item.point);
            results.push(LandmarkResult {
                name: item.name.clone(),
                point: item.point,
                fragment: item.fragment.clone(),
                baseline: item.point,
                status: "valid",
                error: None,
                moved: Some(moved_plan.to_array()),
                displacement: Some(delta.to_array()),
                distance_mm: Some(delta.length()),
            });
        }
    }
    Ok(results)
}

fn inclinations(vector: DVec3, side: &str) -> Result<(f64, f64)> {
    if vector.length() < 1e-8 {
        return Err(JawShiftError::validation(format!(
            "The {side} condyle and jaw-angle points coincide."
        )));
    }
    if vector.x.hypot(vector.z) < 1e-8 || vector.y.hypot(vector.z) < 1e-8 {
        return Err(JawShiftError::validation(format!(
            "The {side} ramus has an undefined frontal or sagittal projection."
        )));
    }
    let sign = if side == "left" { -1.0 } else { 1.0 };
    let frontal_deg = (sign * vector.x).atan2(vector.z).to_degrees();
    let sagittal_deg = vector.y.atan2(vector.z).to_degrees();
    Ok((frontal_deg, sagittal_deg))
}

fn evaluate(
    kind: MeasurementKind,
    points: &BTreeMap<&str, DVec3>,
    right_ref: f64,
) -> Result<BTreeMap<String, f64>> {
    let mut out = BTreeMap::new();
    match kind {
        MeasurementKind::Midline => {
            let signed = points["point"].x - right_ref;
            out.insert("signed_lateral_mm".into(), signed);
            out.insert("distance_mm".into(), signed.abs());
        }
        MeasurementKind::Paired => {
            let left = points["left"];
            let right = points["right"];
            if (left - right).length() < 1e-8 {
                return Err(JawShiftError::validation(
                    "The moved paired landmarks coincide.",
                ));
            }
            out.insert("height_difference_mm".into(), left.z - right.z);
            out.insert("anterior_difference_mm".into(), left.y - right.y);
            out.insert(
                "lateral_distance_difference_mm".into(),
                (left.x - right_ref).abs() - (right.x - right_ref).abs(),
            );
        }
        MeasurementKind::Ramus => {
            let (lf, ls) = inclinations(points["left_condyle"] - points["left_angle"], "left")?;
            let (rf, rs) = inclinations(points["right_condyle"] - points["right_angle"], "right")?;
            out.insert("left_frontal_deg".into(), lf);
            out.insert("right_frontal_deg".into(), rf);
            out.insert("frontal_difference_deg".into(), lf - rf);
            out.insert("left_sagittal_deg".into(), ls);
            out.insert("right_sagittal_deg".into(), rs);
            out.insert("sagittal_difference_deg".into(), ls - rs);
        }
    }
    Ok(out)
}

pub fn measurement_results(doc: &Document) -> Result<BTreeMap<String, MeasurementResult>> {
    let landmarks = landmark_results(doc)?;
    let by_name: BTreeMap<&str, &LandmarkResult> =
        landmarks.iter().map(|l| (l.name.as_str(), l)).collect();
    let mut results = BTreeMap::new();
    for (name, def) in &doc.scenario().measurements {
        let sign_conventions = def.kind.sign_conventions();
        let outcome = (|| -> Result<(BTreeMap<String, f64>, BTreeMap<String, f64>)> {
            validate_definition(doc, def)?;
            let right_ref = doc.symmetry_right.ok_or_else(|| {
                JawShiftError::validation(
                    "Set an explicit project symmetry reference plane before defining measurements.",
                )
            })?;
            let mut baseline_pts = BTreeMap::new();
            let mut moved_pts = BTreeMap::new();
            for (role, l_name) in &def.landmarks {
                let entry = by_name.get(l_name.as_str()).ok_or_else(|| {
                    JawShiftError::validation(format!("Missing measurement landmark {l_name:?}."))
                })?;
                let moved = entry.moved.ok_or_else(|| {
                    JawShiftError::validation(
                        entry
                            .error
                            .clone()
                            .unwrap_or_else(|| "Landmark is invalid.".into()),
                    )
                })?;
                baseline_pts.insert(role.as_str(), DVec3::from_array(entry.baseline));
                moved_pts.insert(role.as_str(), DVec3::from_array(moved));
            }
            Ok((
                evaluate(def.kind, &baseline_pts, right_ref)?,
                evaluate(def.kind, &moved_pts, right_ref)?,
            ))
        })();

        match outcome {
            Ok((baseline, moved)) => {
                results.insert(
                    name.clone(),
                    MeasurementResult {
                        definition: def.clone(),
                        sign_conventions,
                        status: "valid",
                        error: None,
                        baseline: Some(baseline),
                        moved: Some(moved),
                    },
                );
            }
            Err(error) => {
                results.insert(
                    name.clone(),
                    MeasurementResult {
                        definition: def.clone(),
                        sign_conventions,
                        status: "invalid",
                        error: Some(error.to_string()),
                        baseline: None,
                        moved: None,
                    },
                );
            }
        }
    }
    Ok(results)
}
