//! Planned jaw movements in the `opensource-aligners` `plan.toml` format.

use std::{
    collections::{BTreeMap, BTreeSet},
    fs,
    path::{Path, PathBuf},
};

use glam::{DMat3, DVec3};
use serde::{Deserialize, Serialize};

use crate::{
    engine::fragment_transforms,
    error::{CancellationToken, JawShiftError, Result},
    geometry::{mat3_approx_eq, validate_vec3},
    model::Document,
    prepared::prepare_geometry,
};

const FORMAT: &str = "aligners-surgery-landmarks";
const FORMAT_VERSION: u32 = 1;
const LANDMARKS: [&str; 5] = [
    "incisor_midline",
    "canine_right",
    "canine_left",
    "molar_right",
    "molar_left",
];
const DISTAL_MANDIBLE: u8 = 5;
const SEARCH_MM: f64 = 3.0;

#[derive(Clone, Debug, Deserialize)]
pub struct HeadFrame {
    pub x_patient_right: [f64; 3],
    pub y_anterior: [f64; 3],
    pub z_superior: [f64; 3],
}

#[derive(Clone, Debug, Deserialize)]
pub struct AlignerLandmarkPoint {
    pub reference_lps: [f64; 3],
    pub ct_lps: [f64; 3],
}

#[derive(Clone, Debug, Deserialize)]
pub struct AlignerLandmarksFile {
    pub format: String,
    pub version: u32,
    pub head_frame: HeadFrame,
    pub jaws: BTreeMap<String, BTreeMap<String, AlignerLandmarkPoint>>,
    #[serde(default)]
    pub head_pitch_deg: f64,
}

#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct LandmarkDisplacement {
    pub forward_mm: f64,
    pub up_mm: f64,
    pub left_mm: f64,
}

#[derive(Clone, Debug, Serialize)]
pub struct AlignerMovements {
    pub tables: BTreeMap<String, BTreeMap<String, LandmarkDisplacement>>,
    pub fragments: BTreeMap<String, String>,
    pub head_pitch_deg: f64,
}

pub fn read_landmarks(path: &Path) -> Result<AlignerLandmarksFile> {
    let text = fs::read_to_string(path)
        .map_err(|e| JawShiftError::validation(format!("Cannot read {}: {e}", path.display())))?;
    let data: AlignerLandmarksFile = serde_json::from_str(&text)
        .map_err(|e| JawShiftError::validation(format!("Cannot read {}: {e}", path.display())))?;
    if data.format != FORMAT {
        return Err(JawShiftError::validation(format!(
            "{} is not an aligners landmarks.json (out/surgery/landmarks.json).",
            path.display()
        )));
    }
    if data.version != FORMAT_VERSION {
        return Err(JawShiftError::validation(format!(
            "{} has landmarks format version {}; this JawShift reads version {FORMAT_VERSION}.",
            path.display(),
            data.version
        )));
    }
    let rx = DVec3::from_array(validate_vec3(
        data.head_frame.x_patient_right,
        "head_frame.x_patient_right",
    )?);
    let ay = DVec3::from_array(validate_vec3(
        data.head_frame.y_anterior,
        "head_frame.y_anterior",
    )?);
    let sz = DVec3::from_array(validate_vec3(
        data.head_frame.z_superior,
        "head_frame.z_superior",
    )?);
    let axes = DMat3::from_cols(rx, ay, sz).transpose();
    if !mat3_approx_eq(axes * axes.transpose(), DMat3::IDENTITY, 1e-6) || axes.determinant() < 0.0 {
        return Err(JawShiftError::validation(
            "landmarks.json: the head-frame axes are not right-handed and orthonormal.",
        ));
    }
    if data.jaws.is_empty() || !data.jaws.keys().all(|k| k == "maxilla" || k == "mandible") {
        return Err(JawShiftError::validation(
            "landmarks.json: 'jaws' must list maxilla and/or mandible landmarks.",
        ));
    }
    let valid_landmarks: BTreeSet<&str> = LANDMARKS.into_iter().collect();
    for (jaw, pts) in &data.jaws {
        if pts.is_empty() || !pts.keys().all(|k| valid_landmarks.contains(k.as_str())) {
            return Err(JawShiftError::validation(format!(
                "landmarks.json: unknown or missing {jaw} landmarks."
            )));
        }
        for (name, entry) in pts {
            validate_vec3(entry.reference_lps, &format!("{jaw}.{name}.reference_lps"))?;
            validate_vec3(entry.ct_lps, &format!("{jaw}.{name}.ct_lps"))?;
        }
    }
    Ok(data)
}

fn owning_labels(
    doc: &Document,
    fragments: &[u8],
    points: &[DVec3],
    anatomy: u8,
) -> Result<Vec<Option<u8>>> {
    let geometry = &doc.geometry;
    let parents = doc.parent_labels()?;
    let [nz, ny, nx] = geometry.shape;
    let reach = [
        (SEARCH_MM / geometry.spacing[0]).ceil() as isize,
        (SEARCH_MM / geometry.spacing[1]).ceil() as isize,
        (SEARCH_MM / geometry.spacing[2]).ceil() as isize,
    ];
    let mut out = Vec::with_capacity(points.len());
    for &point in points {
        let centre = geometry.world_to_index(point);
        let cx = centre.x.round() as isize;
        let cy = centre.y.round() as isize;
        let cz = centre.z.round() as isize;
        let lx = (cx - reach[0]).max(0);
        let ly = (cy - reach[1]).max(0);
        let lz = (cz - reach[2]).max(0);
        let hx = (cx + reach[0]).min(nx as isize - 1);
        let hy = (cy + reach[1]).min(ny as isize - 1);
        let hz = (cz + reach[2]).min(nz as isize - 1);
        if lx > hx || ly > hy || lz > hz {
            out.push(None);
            continue;
        }
        let mut best_dist = f64::INFINITY;
        let mut best_label: Option<u8> = None;
        for z in lz..=hz {
            for y in ly..=hy {
                let row_off = (z as usize * ny + y as usize) * nx;
                for x in lx..=hx {
                    let lbl = fragments[row_off + x as usize];
                    if lbl == 0 {
                        continue;
                    }
                    let parent = parents[(lbl as usize).min(parents.len() - 1)];
                    if parent != anatomy {
                        continue;
                    }
                    let world = geometry.index_to_world(DVec3::new(x as f64, y as f64, z as f64));
                    let dist = world.distance(point);
                    if dist < best_dist {
                        best_dist = dist;
                        best_label = Some(lbl);
                    }
                }
            }
        }
        out.push(if best_dist <= SEARCH_MM {
            best_label
        } else {
            None
        });
    }
    Ok(out)
}

fn round1(value: f64) -> f64 {
    let r = (value * 10.0).round() / 10.0;
    if r == 0.0 { 0.0 } else { r }
}

pub fn aligner_movements(
    doc: &mut Document,
    landmarks: &AlignerLandmarksFile,
) -> Result<AlignerMovements> {
    if !doc.cuts_accepted() {
        return Err(JawShiftError::validation(
            "Review and accept the active cut combination before exporting aligner movements.",
        ));
    }
    if doc.fragments.is_none() {
        let prepared = prepare_geometry(doc, None, &CancellationToken::new())?;
        doc.fragments = Some(prepared.fragments);
        doc.fragments_key = Some(doc.configuration_key()?);
    }
    let fragments = doc.fragments.clone().unwrap();
    let axes = DMat3::from_cols(
        DVec3::from_array(landmarks.head_frame.x_patient_right),
        DVec3::from_array(landmarks.head_frame.y_anterior),
        DVec3::from_array(landmarks.head_frame.z_superior),
    )
    .transpose();
    let transforms = fragment_transforms(doc)?;
    let names = doc.fragment_names()?;

    let mut tables = BTreeMap::new();
    let mut used = BTreeMap::new();

    for jaw in ["maxilla", "mandible"] {
        let Some(points_map) = landmarks.jaws.get(jaw) else {
            continue;
        };
        let anatomy = if jaw == "maxilla" { 2u8 } else { 3u8 };
        let ordered: Vec<&str> = LANDMARKS
            .iter()
            .copied()
            .filter(|&k| points_map.contains_key(k))
            .collect();
        let ct_points: Vec<DVec3> = ordered
            .iter()
            .map(|&k| DVec3::from_array(points_map[k].ct_lps))
            .collect();
        let labels = owning_labels(doc, &fragments, &ct_points, anatomy)?;
        let missing: Vec<&str> = ordered
            .iter()
            .zip(labels.iter())
            .filter_map(|(&name, lbl)| lbl.is_none().then_some(name))
            .collect();
        if !missing.is_empty() {
            return Err(JawShiftError::validation(format!(
                "The {jaw} landmark(s) {} are more than {SEARCH_MM} mm from \
                 the {jaw} bone of this volume: landmarks.json must come from the same CT.",
                missing.join(", ")
            )));
        }
        let found: BTreeSet<u8> = labels.iter().copied().flatten().collect();
        if found.len() > 1 {
            let parts: Vec<String> = ordered
                .iter()
                .zip(labels.iter())
                .filter_map(|(&name, &lbl)| lbl.map(|l| format!("{name} in {}", names[&l])))
                .collect();
            return Err(JawShiftError::validation(format!(
                "The {jaw} landmarks lie on different fragments ({}): a cut divides the dentition.",
                parts.join(", ")
            )));
        }
        let label = *found.iter().next().unwrap();
        if jaw == "mandible" && label != DISTAL_MANDIBLE {
            return Err(JawShiftError::validation(format!(
                "The mandible landmarks lie in the {}: the BSSO and genioplasty cuts \
                 must leave the lower dentition on the distal mandible.",
                names[&label]
            )));
        }

        let mat = transforms
            .get(&label)
            .copied()
            .unwrap_or(glam::DMat4::IDENTITY);
        let mut jaw_table = BTreeMap::new();
        for (&name, &ct) in ordered.iter().zip(ct_points.iter()) {
            let moved = mat.transform_point3(ct);
            let ref_pt = DVec3::from_array(points_map[name].reference_lps);
            let projected = axes * (moved - ref_pt);
            jaw_table.insert(
                name.to_string(),
                LandmarkDisplacement {
                    forward_mm: round1(projected.y),
                    up_mm: round1(projected.z),
                    left_mm: round1(-projected.x),
                },
            );
        }
        tables.insert(jaw.to_string(), jaw_table);
        used.insert(jaw.to_string(), names[&label].clone());
    }

    Ok(AlignerMovements {
        tables,
        fragments: used,
        head_pitch_deg: landmarks.head_pitch_deg,
    })
}

pub fn movements_toml(doc: &Document, movements: &AlignerMovements) -> String {
    let moved_with: Vec<String> = ["maxilla", "mandible"]
        .into_iter()
        .filter_map(|jaw| {
            movements
                .fragments
                .get(jaw)
                .map(|frag| format!("{jaw} with {frag}"))
        })
        .collect();
    let scenario_json = serde_json::to_string(&doc.active_scenario).unwrap_or_default();
    let mut lines = vec![
        format!(
            "# Planned jaw movements from JawShift {}, scenario {}, for aligners.",
            env!("CARGO_PKG_VERSION"),
            scenario_json
        ),
        "# Replace [surgery.maxilla] and [surgery.mandible] in plan.toml with these and set".into(),
        "# [surgery] mode = \"manual\" (head frame of landmarks.json, mm: + forward, + up,".into(),
        "# + patient-left).".into(),
        format!("# head_pitch_deg = {}", movements.head_pitch_deg),
        format!("# Landmarks moved {}.", moved_with.join(", ")),
    ];
    for (jaw, comment) in [
        ("maxilla", "Le Fort I"),
        ("mandible", "BSSO distal segment"),
    ] {
        let Some(table) = movements.tables.get(jaw) else {
            continue;
        };
        lines.push(String::new());
        lines.push(format!("[surgery.{jaw}]  # {comment}"));
        for name in LANDMARKS {
            if let Some(m) = table.get(name) {
                lines.push(format!(
                    "{name} = {{ forward_mm = {:.1}, up_mm = {:.1}, left_mm = {:.1} }}",
                    m.forward_mm, m.up_mm, m.left_mm
                ));
            }
        }
    }
    lines.join("\n") + "\n"
}

pub fn export_aligner_movements(
    doc: &mut Document,
    landmarks_path: &Path,
    output_path: &Path,
) -> Result<PathBuf> {
    let landmarks = read_landmarks(landmarks_path)?;
    let movements = aligner_movements(doc, &landmarks)?;
    let destination = if output_path.is_absolute() {
        output_path.to_path_buf()
    } else {
        std::env::current_dir()?.join(output_path)
    };
    if let Some(parent) = destination.parent() {
        fs::create_dir_all(parent)?;
    }
    fs::write(&destination, movements_toml(doc, &movements))?;
    Ok(destination)
}
