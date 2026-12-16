//! Version 6 portable `.jawshift` projects and physical-space fragment labelmap exports.

use std::{
    collections::{BTreeMap, BTreeSet},
    fs::{self, File},
    io::{self, BufReader, Read, Write},
    path::{Path, PathBuf},
    time::UNIX_EPOCH,
};

use glam::{DMat4, DVec3};
use jiff::Timestamp;
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use tempfile::NamedTempFile;
use zip::{CompressionMethod, ZipArchive, ZipWriter, write::SimpleFileOptions};

use crate::{
    engine::{
        fragment_labels_at_points, fragment_transforms, motion_matrix, required_fragment_labels,
        validate_cut, validate_fragment_preview, validate_name,
    },
    error::{CancellationToken, JawShiftError, MAX_VOXELS, Progress, Result},
    geometry::{Geometry, mat4_from_row_major, mat4_to_row_major, validate_frame, validate_vec3},
    model::{
        ArtifactKind, ArtifactRef, Cut, CutId, CutKind, Document, Motion, MotionTarget, ProximalId,
        Review, ScenarioMap, is_valid_sha256_hex,
    },
    nifti::{read_u8_nifti_gz_from_reader, write_u8_nifti_gz, write_u8_nifti_gz_to_writer},
    prepared::{
        MAX_ARTIFACT_BYTES, artifact_path, file_digest, prepare_geometry, prune_references,
        read_artifact_verified, sample_cut_labels, sample_labels,
    },
    symmetry::validate_definition,
};

pub const PROJECT_VERSION: u32 = 6;
const MAX_METADATA_BYTES: u64 = 8 * 1024 * 1024;
const MAX_SCENARIOS: usize = 256;
const VOLUMES: [&str; 4] = ["source", "anatomy", "seeds", "barriers"];

/// Cross-platform optimistic file identity for conflict detection before save/backup.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct FileVersion {
    #[cfg(unix)]
    dev: u64,
    #[cfg(unix)]
    ino: u64,
    len: u64,
    mtime_nanos: i128,
    #[cfg(not(unix))]
    ctime_nanos: i128,
}

pub fn file_version(path: &Path) -> Option<FileVersion> {
    let meta = fs::symlink_metadata(path).ok()?;
    let mtime_nanos = meta
        .modified()
        .ok()
        .and_then(|t| t.duration_since(UNIX_EPOCH).ok())
        .map_or(0, |d| d.as_nanos() as i128);
    #[cfg(unix)]
    {
        use std::os::unix::fs::MetadataExt;
        Some(FileVersion {
            dev: meta.dev(),
            ino: meta.ino(),
            len: meta.len(),
            mtime_nanos,
        })
    }
    #[cfg(not(unix))]
    {
        let ctime_nanos = meta
            .created()
            .ok()
            .and_then(|t| t.duration_since(UNIX_EPOCH).ok())
            .map_or(0, |d| d.as_nanos() as i128);
        Some(FileVersion {
            len: meta.len(),
            mtime_nanos,
            ctime_nanos,
        })
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct ArtifactMeta {
    kind: ArtifactKind,
    digest: String,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct ProjectMetadata {
    format: String,
    version: u32,
    geometry: Geometry,
    frame: [[f64; 4]; 4],
    view_angles: [f64; 3],
    symmetry_right: Option<f64>,
    cuts: BTreeMap<CutId, Cut>,
    scenarios: ScenarioMap,
    reviews: BTreeMap<String, Review>,
    artifacts: BTreeMap<String, ArtifactMeta>,
    active_scenario: String,
    anatomy_revision: u64,
    source_name: String,
    revision: u64,
    volumes: Vec<String>,
}

fn build_metadata(doc: &Document) -> ProjectMetadata {
    ProjectMetadata {
        format: "jawshift".into(),
        version: PROJECT_VERSION,
        geometry: doc.geometry.clone(),
        frame: mat4_to_row_major(doc.frame),
        view_angles: doc.view_angles,
        symmetry_right: doc.symmetry_right,
        cuts: doc.cuts.clone(),
        scenarios: doc.scenarios.clone(),
        reviews: doc.reviews.clone(),
        artifacts: doc
            .artifacts
            .iter()
            .map(|(k, v)| {
                (
                    k.clone(),
                    ArtifactMeta {
                        kind: v.kind,
                        digest: v.digest.clone(),
                    },
                )
            })
            .collect(),
        active_scenario: doc.active_scenario.clone(),
        anatomy_revision: doc.anatomy_revision,
        source_name: doc.source_name.clone(),
        revision: doc.revision,
        volumes: VOLUMES.iter().map(|s| (*s).to_string()).collect(),
    }
}

fn validate_metadata(meta: &ProjectMetadata) -> Result<()> {
    if meta.format != "jawshift" || meta.version != PROJECT_VERSION {
        return Err(JawShiftError::validation(format!(
            "Open a version {PROJECT_VERSION} JawShift project; older project formats are unsupported."
        )));
    }
    meta.geometry.validate()?;
    if let Some(sr) = meta.symmetry_right
        && !sr.is_finite()
    {
        return Err(JawShiftError::validation(
            "Symmetry reference Right offset must be finite.",
        ));
    }
    validate_vec3(meta.view_angles, "Whole-skull orientation")?;
    if meta.view_angles.iter().any(|&a| a.abs() > 180.0) {
        return Err(JawShiftError::validation(
            "Whole-skull orientation must be between -180 and 180 degrees.",
        ));
    }
    let frame = mat4_from_row_major(meta.frame);
    validate_frame(&frame)?;

    if meta.cuts.len() != CutId::ALL.len()
        || !CutId::ALL.iter().all(|id| meta.cuts.contains_key(id))
    {
        return Err(JawShiftError::validation(
            "A project needs exactly seven reusable cut definitions.",
        ));
    }
    let mut all_fragment_ids: BTreeSet<String> = [
        "skull",
        "left-proximal",
        "right-proximal",
        "mandible",
        "chin",
        "excluded",
        "unassigned",
    ]
    .into_iter()
    .map(String::from)
    .collect();
    for id in CutId::ALL {
        if id.kind() == CutKind::Lefort {
            all_fragment_ids.insert(id.fragment_id());
        }
    }

    for (&id, cut) in &meta.cuts {
        if !validate_name(&cut.name) || cut.kind != id.kind() || cut.level != id.level() {
            return Err(JawShiftError::validation(
                "Invalid shared cut identity or review state.",
            ));
        }
        validate_cut(cut)?;
        let required: BTreeSet<String> = match id.kind() {
            CutKind::Lefort => [id.fragment_id()].into_iter().collect(),
            CutKind::Bsso => ["left-proximal", "right-proximal", "mandible"]
                .into_iter()
                .map(String::from)
                .collect(),
            CutKind::Genio => ["chin", "mandible"].into_iter().map(String::from).collect(),
        };
        for (fid, &pt) in &cut.confirmations {
            if !required.contains(fid) {
                return Err(JawShiftError::validation(
                    "Unknown fragment confirmation identity.",
                ));
            }
            validate_vec3(pt, "Fragment confirmation")?;
        }
        if cut.accepted && !required.iter().all(|r| cut.confirmations.contains_key(r)) {
            return Err(JawShiftError::validation(
                "Accepted cuts need confirmation points for every required fragment.",
            ));
        }
    }

    if meta.scenarios.is_empty() || meta.scenarios.len() > MAX_SCENARIOS {
        return Err(JawShiftError::validation(
            "A project needs between 1 and 256 movement scenarios.",
        ));
    }
    for (name, scenario) in meta.scenarios.iter() {
        if !validate_name(name) {
            return Err(JawShiftError::validation(
                "Scenario names must contain 1–256 non-blank characters.",
            ));
        }
        let unique_cuts: BTreeSet<CutId> = scenario.cut_ids.iter().copied().collect();
        if unique_cuts.len() != scenario.cut_ids.len() {
            return Err(JawShiftError::validation(
                "Scenario cut list contains duplicate cuts.",
            ));
        }
        let mut levels = BTreeSet::new();
        for &cid in &scenario.cut_ids {
            if cid.kind() == CutKind::Lefort && !levels.insert(cid.level()) {
                return Err(JawShiftError::validation(
                    "Select only one variant per Le Fort level.",
                ));
            }
        }
        if scenario.motions.len() != MotionTarget::ALL.len()
            || !MotionTarget::ALL
                .iter()
                .all(|t| scenario.motions.contains_key(t))
        {
            return Err(JawShiftError::validation("Invalid movement parameters."));
        }
        for motion in scenario.motions.values() {
            motion_matrix(motion)?;
        }
        if scenario.proximal_rotations.len() != ProximalId::ALL.len()
            || !ProximalId::ALL
                .iter()
                .all(|p| scenario.proximal_rotations.contains_key(p))
        {
            return Err(JawShiftError::validation(
                "A scenario requires left and right proximal rotation controls.",
            ));
        }
        for rot in scenario.proximal_rotations.values() {
            motion_matrix(&Motion {
                translation: [0.0; 3],
                angles: rot.angles,
                pivot: rot.pivot,
                pivot_set: rot.pivot_set,
            })?;
        }
        let mut active_ids: BTreeSet<String> = ["skull", "mandible", "excluded", "unassigned"]
            .into_iter()
            .map(String::from)
            .collect();
        for &cid in &scenario.cut_ids {
            match cid.kind() {
                CutKind::Lefort => {
                    active_ids.insert(cid.fragment_id());
                }
                CutKind::Bsso => {
                    active_ids.insert("left-proximal".into());
                    active_ids.insert("right-proximal".into());
                }
                CutKind::Genio => {
                    active_ids.insert("chin".into());
                }
            }
        }
        let mut seen_landmarks = BTreeSet::new();
        for lm in &scenario.landmarks {
            if !validate_name(&lm.name) || !active_ids.contains(&lm.fragment) {
                return Err(JawShiftError::validation("Invalid scenario landmark."));
            }
            validate_vec3(lm.point, "Landmark point")?;
            if !seen_landmarks.insert(lm.name.as_str()) {
                return Err(JawShiftError::validation(
                    "Landmark names must be unique within each scenario.",
                ));
            }
        }
        if scenario.measurements.len() > MAX_SCENARIOS {
            return Err(JawShiftError::validation(
                "Scenario measurement definitions must contain at most 256 entries.",
            ));
        }
        // Validate measurement definitions against a lightweight dummy document
        let mut dummy = Document::new(
            meta.geometry.clone(),
            Vec::new(),
            Vec::new(),
            Vec::new(),
            Vec::new(),
            meta.source_name.clone(),
        );
        dummy.frame = frame;
        dummy.cuts = meta.cuts.clone();
        dummy.symmetry_right = meta.symmetry_right;
        dummy.scenarios = ScenarioMap::new();
        dummy.scenarios.insert(name.to_string(), scenario.clone());
        dummy.active_scenario = name.to_string();
        for (mname, def) in &scenario.measurements {
            if !validate_name(mname)
                || def
                    .landmarks
                    .iter()
                    .any(|(r, l)| !validate_name(r) || !validate_name(l))
            {
                return Err(JawShiftError::validation(
                    "Invalid named measurement definition.",
                ));
            }
            validate_definition(&dummy, def)?;
        }
    }

    if !meta.scenarios.contains_key(&meta.active_scenario) {
        return Err(JawShiftError::validation(
            "Active scenario is missing from the project.",
        ));
    }
    if meta.reviews.len() > 1024 {
        return Err(JawShiftError::validation("Invalid combination reviews."));
    }
    for (key, review) in &meta.reviews {
        if !is_valid_sha256_hex(key) {
            return Err(JawShiftError::validation("Invalid combination review."));
        }
        for (fid, &pt) in &review.confirmations {
            if !all_fragment_ids.contains(fid) {
                return Err(JawShiftError::validation(
                    "Unknown fragment confirmation identity.",
                ));
            }
            validate_vec3(pt, "Fragment confirmation")?;
        }
    }
    if meta.artifacts.len() > 1024 {
        return Err(JawShiftError::validation(
            "Invalid prepared geometry index.",
        ));
    }
    for (key, art) in &meta.artifacts {
        if !is_valid_sha256_hex(key) || !is_valid_sha256_hex(&art.digest) {
            return Err(JawShiftError::validation(
                "Invalid prepared geometry reference.",
            ));
        }
    }
    let expected_vols: Vec<String> = VOLUMES.iter().map(|s| (*s).to_string()).collect();
    if meta.volumes != expected_vols {
        return Err(JawShiftError::validation("Invalid volume list."));
    }
    Ok(())
}

fn validate_arrays(doc: &mut Document) -> Result<()> {
    let total = doc.geometry.voxel_count();
    if doc.source.len() != total
        || doc.anatomy.len() != total
        || doc.seeds.len() != total
        || doc.barriers.len() != total
    {
        return Err(JawShiftError::validation(
            "Volume array sizes do not match the project geometry.",
        ));
    }
    if let Some(fragments) = &doc.fragments {
        if fragments.len() != total {
            return Err(JawShiftError::validation(
                "Fragment volume size does not match the project geometry.",
            ));
        }
        let accepted = doc.cuts_accepted();
        let config_key = doc.configuration_key()?;
        if !accepted || doc.fragments_key.as_deref() != Some(config_key.as_str()) {
            return Err(JawShiftError::validation(
                "Active fragments are stale or unreviewed; rebuild and review the selected cuts.",
            ));
        }
    } else if doc.fragments_key.is_some() {
        return Err(JawShiftError::validation(
            "Fragment geometry key exists without active geometry.",
        ));
    }

    let reviewed = doc.cuts.values().any(|c| c.accepted);
    let parents = doc.parent_labels()?;
    let max_label = parents.len() - 1;
    let mut any_bone = false;
    let mut frag_counts = vec![0u64; parents.len()];
    let mut anat_counts = vec![0u64; 5];

    for i in 0..total {
        let s = doc.source[i];
        let a = doc.anatomy[i];
        let seed = doc.seeds[i];
        let bar = doc.barriers[i];
        if s > 1 {
            return Err(JawShiftError::validation(
                "Source must be a binary bone mask containing only 0 and 1.",
            ));
        }
        let bone = s != 0;
        any_bone |= bone;
        if a > 4 || (a != 0) != bone {
            return Err(JawShiftError::validation(
                "Anatomical labels must preserve every source foreground voxel.",
            ));
        }
        if reviewed && a == 1 {
            return Err(JawShiftError::validation(
                "Assign all bone to anatomy or explicitly exclude it before accepting cuts.",
            ));
        }
        if seed > 4 || seed == 1 || (seed != 0 && !bone) {
            return Err(JawShiftError::validation(
                "Seeds must be 0, 2, 3 or 4 and lie inside source bone.",
            ));
        }
        if bar > 1 || (bar != 0 && !bone) {
            return Err(JawShiftError::validation(
                "Barriers must be binary and lie inside source bone.",
            ));
        }
        if let Some(fragments) = &doc.fragments {
            let l = fragments[i] as usize;
            if l > max_label || (l != 0) != bone {
                return Err(JawShiftError::validation(
                    "Fragment labels must preserve every source foreground voxel.",
                ));
            }
            if parents[l] != a {
                return Err(JawShiftError::validation(
                    "Fragment ownership does not match its anatomical parent; rebuild cuts.",
                ));
            }
            frag_counts[l] += 1;
            anat_counts[a as usize] += 1;
        }
    }

    if !any_bone {
        return Err(JawShiftError::validation("Source bone mask is empty."));
    }
    if let Some(fragments) = doc.fragments.clone() {
        validate_fragment_preview(doc, &fragments, &frag_counts, &anat_counts)?;
    }
    Ok(())
}

/// Validates accepted cut and scenario confirmation points using saved compact artifacts when present.
pub fn validate_reviews(doc: &mut Document) -> Result<()> {
    let original_ids = doc.scenario().cut_ids.clone();
    let cut_ids: Vec<CutId> = doc.cuts.keys().copied().collect();
    let check_cuts = (|| -> Result<()> {
        for cut_id in cut_ids {
            let cut = doc.cuts[&cut_id].clone();
            if !cut.accepted {
                continue;
            }
            doc.scenario_mut().cut_ids = vec![cut_id];
            let required: Vec<u8> = required_fragment_labels(doc)?.into_iter().collect();
            let descriptors = doc.fragment_descriptors()?;
            let mut points = Vec::with_capacity(required.len());
            for &label in &required {
                let Some(&pt) = cut.confirmations.get(&descriptors[&label].id) else {
                    return Err(JawShiftError::validation(format!(
                        "Accepted cut '{}' needs confirmation points.",
                        cut.name
                    )));
                };
                points.push(pt);
            }
            let actual = sample_cut_labels(doc, cut_id, &points)
                .or_else(|_| fragment_labels_at_points(doc, &points))?;
            if actual != required {
                return Err(JawShiftError::validation(format!(
                    "Accepted cut '{}' has confirmation points outside its fragments.",
                    cut.name
                )));
            }
        }
        Ok(())
    })();
    doc.scenario_mut().cut_ids = original_ids;
    check_cuts?;

    let active = doc.active_scenario.clone();
    let scenario_names: Vec<String> = doc.scenarios.keys().map(String::from).collect();
    let check_scenarios = (|| -> Result<()> {
        for name in scenario_names {
            doc.active_scenario = name.clone();
            if !doc.cuts_accepted() {
                continue;
            }
            let required: Vec<u8> = required_fragment_labels(doc)?.into_iter().collect();
            let descriptors = doc.fragment_descriptors()?;
            let confirmations = doc.review_mut()?.confirmations.clone();
            let mut points = Vec::with_capacity(required.len());
            for &label in &required {
                let Some(&pt) = confirmations.get(&descriptors[&label].id) else {
                    return Err(JawShiftError::validation(format!(
                        "Accepted scenario '{name}' needs confirmation points for every required fragment."
                    )));
                };
                points.push(pt);
            }
            if points.is_empty() {
                continue;
            }
            let actual =
                sample_labels(doc, &points).or_else(|_| fragment_labels_at_points(doc, &points))?;
            if actual != required {
                return Err(JawShiftError::validation(format!(
                    "Accepted scenario '{name}' has confirmation points outside its fragments."
                )));
            }
        }
        Ok(())
    })();
    doc.active_scenario = active;
    check_scenarios
}

/// Saves a portable version-6 `.jawshift` project atomically with optimistic conflict detection.
pub fn save_project(
    doc: &mut Document,
    path: &Path,
    expected_version: Option<Option<FileVersion>>,
    backup: bool,
    progress: Progress<'_>,
    cancel: &CancellationToken,
) -> Result<FileVersion> {
    let destination = if path.is_absolute() {
        path.to_path_buf()
    } else {
        std::env::current_dir()?.join(path)
    };
    let has_jawshift_ext = destination
        .extension()
        .and_then(|e| e.to_str())
        .is_some_and(|e| e.eq_ignore_ascii_case("jawshift"));
    if !has_jawshift_ext {
        return Err(JawShiftError::validation(
            "Choose a regular .jawshift project filename.",
        ));
    }
    if let Ok(meta) = fs::symlink_metadata(&destination)
        && (meta.file_type().is_symlink() || !meta.is_file())
    {
        return Err(JawShiftError::validation(
            "Choose a regular .jawshift project filename.",
        ));
    }

    let expected = expected_version.unwrap_or_else(|| file_version(&destination));
    if file_version(&destination) != expected {
        return Err(JawShiftError::conflict(
            "External file conflict. Reopen the project or save to another filename.",
        ));
    }

    validate_metadata(&build_metadata(doc))?;
    validate_arrays(doc)?;
    validate_reviews(doc)?;

    let active = doc.active_scenario.clone();
    let names: Vec<String> = doc.scenarios.keys().map(String::from).collect();
    let prep_result = (|| -> Result<()> {
        for name in names {
            cancel.check()?;
            doc.active_scenario = name;
            if doc.cuts_accepted() {
                let prepared = prepare_geometry(doc, progress, cancel)?;
                validate_fragment_preview(
                    doc,
                    &prepared.fragments,
                    &prepared.fragment_counts,
                    &prepared.anatomy_counts,
                )?;
            }
        }
        Ok(())
    })();
    doc.active_scenario = active;
    prep_result?;

    prune_references(doc)?;
    let metadata = build_metadata(doc);
    validate_metadata(&metadata)?;
    let encoded = serde_json::to_vec_pretty(&metadata)?;
    if encoded.len() as u64 > MAX_METADATA_BYTES {
        return Err(JawShiftError::validation(
            "Project metadata exceeds the 8 MiB limit.",
        ));
    }

    let parent = destination
        .parent()
        .ok_or_else(|| JawShiftError::validation("Invalid destination path."))?;
    fs::create_dir_all(parent)?;

    let mut tmp = NamedTempFile::new_in(parent)?;
    {
        let mut zip = ZipWriter::new(tmp.as_file_mut());
        let stored = SimpleFileOptions::default()
            .compression_method(CompressionMethod::Stored)
            .large_file(true);

        zip.start_file("project.json", stored)?;
        zip.write_all(&encoded)?;

        let volumes: [(&str, &[u8]); 4] = [
            ("source", &doc.source),
            ("anatomy", &doc.anatomy),
            ("seeds", &doc.seeds),
            ("barriers", &doc.barriers),
        ];
        for (name, data) in volumes {
            cancel.check()?;
            zip.start_file(format!("volumes/{name}.nii.gz"), stored)?;
            write_u8_nifti_gz_to_writer(&mut zip, data, &doc.geometry)?;
        }

        for (key, art) in &doc.artifacts {
            cancel.check()?;
            read_artifact_verified(art, art.kind)?;
            let art_path = Path::new(&art.path);
            if fs::metadata(art_path)?.len() > MAX_ARTIFACT_BYTES {
                return Err(JawShiftError::validation(
                    "Prepared geometry is unexpectedly large.",
                ));
            }
            zip.start_file(format!("artifacts/{key}.bin.gz"), stored)?;
            let mut src = File::open(art_path)?;
            io::copy(&mut src, &mut zip)?;
        }
        zip.finish()?;
    }
    tmp.as_file().sync_all()?;

    if file_version(&destination) != expected {
        return Err(JawShiftError::conflict(
            "External file conflict. Reopen the project or save to another filename.",
        ));
    }

    if backup && expected.is_some() {
        let now = Timestamp::now();
        let stamp = now.strftime("%Y%m%dT%H%M%S%.6fZ");
        let stem = destination
            .file_stem()
            .and_then(|s| s.to_str())
            .unwrap_or("project");
        let copy_path = destination.with_file_name(format!("{stem}.backup-{stamp}.jawshift"));
        let mut orig = File::open(&destination)?;
        let mut copy = File::options()
            .write(true)
            .create_new(true)
            .open(&copy_path)?;
        io::copy(&mut orig, &mut copy)?;
        copy.sync_all()?;
        if file_version(&destination) != expected {
            return Err(JawShiftError::conflict(
                "External file conflict during backup. Save to another filename.",
            ));
        }
    }

    tmp.persist(&destination)
        .map_err(|e| JawShiftError::Io(e.error))?;
    file_version(&destination)
        .ok_or_else(|| JawShiftError::validation("Saved project could not be verified on disk."))
}

/// Rejects duplicate object keys in raw JSON text before deserialization.
fn check_json_no_duplicate_keys(bytes: &[u8]) -> Result<()> {
    struct NoDupValue;
    impl<'de> serde::Deserialize<'de> for NoDupValue {
        fn deserialize<D: serde::Deserializer<'de>>(
            deserializer: D,
        ) -> std::result::Result<Self, D::Error> {
            struct Visitor;
            impl<'de> serde::de::Visitor<'de> for Visitor {
                type Value = NoDupValue;
                fn expecting(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
                    write!(f, "valid JSON without duplicate keys")
                }
                fn visit_bool<E>(self, _: bool) -> std::result::Result<Self::Value, E> {
                    Ok(NoDupValue)
                }
                fn visit_i64<E>(self, _: i64) -> std::result::Result<Self::Value, E> {
                    Ok(NoDupValue)
                }
                fn visit_u64<E>(self, _: u64) -> std::result::Result<Self::Value, E> {
                    Ok(NoDupValue)
                }
                fn visit_f64<E>(self, _: f64) -> std::result::Result<Self::Value, E> {
                    Ok(NoDupValue)
                }
                fn visit_str<E>(self, _: &str) -> std::result::Result<Self::Value, E> {
                    Ok(NoDupValue)
                }
                fn visit_unit<E>(self) -> std::result::Result<Self::Value, E> {
                    Ok(NoDupValue)
                }
                fn visit_seq<A: serde::de::SeqAccess<'de>>(
                    self,
                    mut seq: A,
                ) -> std::result::Result<Self::Value, A::Error> {
                    while seq.next_element::<NoDupValue>()?.is_some() {}
                    Ok(NoDupValue)
                }
                fn visit_map<A: serde::de::MapAccess<'de>>(
                    self,
                    mut map: A,
                ) -> std::result::Result<Self::Value, A::Error> {
                    let mut seen = BTreeSet::new();
                    while let Some(key) = map.next_key::<String>()? {
                        if !seen.insert(key.clone()) {
                            return Err(serde::de::Error::custom(format!(
                                "Duplicate metadata key: {key}."
                            )));
                        }
                        let _ = map.next_value::<NoDupValue>()?;
                    }
                    Ok(NoDupValue)
                }
            }
            deserializer.deserialize_any(Visitor)
        }
    }
    serde_json::from_slice::<NoDupValue>(bytes)
        .map(|_| ())
        .map_err(|e| {
            JawShiftError::validation(format!("Cannot read JawShift project metadata: {e}"))
        })
}

/// Loads a version-6 `.jawshift` archive, restoring valid artifacts to the local cache.
pub fn load_project(path: &Path) -> Result<Document> {
    let file = File::open(path)?;
    let mut archive = ZipArchive::new(BufReader::new(file))?;

    let mut names = Vec::with_capacity(archive.len());
    let mut unique = BTreeSet::new();
    for i in 0..archive.len() {
        let entry = archive.by_index(i)?;
        let name = entry.name()?.into_owned();
        if !unique.insert(name.clone()) {
            return Err(JawShiftError::validation(
                "Project archive contains duplicate or missing metadata.",
            ));
        }
        names.push(name);
    }
    if !unique.contains("project.json") {
        return Err(JawShiftError::validation(
            "Project archive contains duplicate or missing metadata.",
        ));
    }

    let meta_bytes = {
        let mut entry = archive.by_name("project.json")?;
        if entry.size() > MAX_METADATA_BYTES {
            return Err(JawShiftError::validation(
                "Project metadata exceeds the 8 MiB limit.",
            ));
        }
        let mut buf = Vec::with_capacity(entry.size() as usize);
        entry
            .by_ref()
            .take(MAX_METADATA_BYTES + 1)
            .read_to_end(&mut buf)?;
        if buf.len() as u64 > MAX_METADATA_BYTES {
            return Err(JawShiftError::validation(
                "Project metadata exceeds the 8 MiB limit.",
            ));
        }
        buf
    };
    check_json_no_duplicate_keys(&meta_bytes)?;

    // Give a helpful error if a user tries to open an older v5 Python project
    if let Ok(raw_json) = serde_json::from_slice::<serde_json::Value>(&meta_bytes)
        && raw_json.get("format").and_then(|v| v.as_str()) == Some("jawshift")
        && let Some(ver) = raw_json.get("version").and_then(|v| v.as_u64())
        && ver != u64::from(PROJECT_VERSION)
    {
        return Err(JawShiftError::validation(format!(
            "Open a version {PROJECT_VERSION} JawShift project; version {ver} projects are unsupported."
        )));
    }

    let metadata: ProjectMetadata = serde_json::from_slice(&meta_bytes)
        .map_err(|e| JawShiftError::validation(format!("Cannot read JawShift project: {e}")))?;
    validate_metadata(&metadata)?;

    let mut required: BTreeSet<String> = ["project.json".to_string()].into_iter().collect();
    for v in VOLUMES {
        required.insert(format!("volumes/{v}.nii.gz"));
    }
    let mut allowed = required.clone();
    for key in metadata.artifacts.keys() {
        allowed.insert(format!("artifacts/{key}.bin.gz"));
    }
    if !required.is_subset(&unique) || !unique.is_subset(&allowed) {
        return Err(JawShiftError::validation(
            "Project archive contains missing or unexpected members.",
        ));
    }

    let max_member = metadata.geometry.voxel_count() as u64 + 1024 * 1024;
    let mut arrays: BTreeMap<&str, Vec<u8>> = BTreeMap::new();
    for v in VOLUMES {
        let member = format!("volumes/{v}.nii.gz");
        let entry = archive.by_name(&member)?;
        if entry.size() > max_member {
            return Err(JawShiftError::validation(format!(
                "Project volume {v} is unexpectedly large."
            )));
        }
        let data = read_u8_nifti_gz_from_reader(entry, &metadata.geometry, &member)?;
        arrays.insert(v, data);
    }

    let mut refs = BTreeMap::new();
    for (key, art_meta) in &metadata.artifacts {
        let member = format!("artifacts/{key}.bin.gz");
        if !unique.contains(&member) {
            continue;
        }
        let dest = match artifact_path(key) {
            Ok(p) => p,
            Err(_) => continue,
        };
        if let Ok(meta) = fs::symlink_metadata(&dest)
            && meta.is_file()
            && !meta.file_type().is_symlink()
            && file_digest(&dest).ok().as_deref() == Some(art_meta.digest.as_str())
        {
            refs.insert(
                key.clone(),
                ArtifactRef {
                    kind: art_meta.kind,
                    digest: art_meta.digest.clone(),
                    path: dest.to_string_lossy().into_owned(),
                },
            );
            continue;
        }
        let mut entry = archive.by_name(&member)?;
        if entry.size() > MAX_ARTIFACT_BYTES {
            continue;
        }
        let Some(parent) = dest.parent() else {
            continue;
        };
        if let Ok(mut tmp) = NamedTempFile::new_in(parent)
            && io::copy(&mut entry, &mut tmp).is_ok()
            && tmp.as_file().flush().is_ok()
            && file_digest(tmp.path()).ok().as_deref() == Some(art_meta.digest.as_str())
            && tmp.persist(&dest).is_ok()
        {
            refs.insert(
                key.clone(),
                ArtifactRef {
                    kind: art_meta.kind,
                    digest: art_meta.digest.clone(),
                    path: dest.to_string_lossy().into_owned(),
                },
            );
        }
    }

    let mut doc = Document::new(
        metadata.geometry,
        arrays.remove("source").unwrap(),
        arrays.remove("anatomy").unwrap(),
        arrays.remove("seeds").unwrap(),
        arrays.remove("barriers").unwrap(),
        metadata.source_name,
    );
    doc.frame = mat4_from_row_major(metadata.frame);
    doc.view_angles = metadata.view_angles;
    doc.symmetry_right = metadata.symmetry_right;
    doc.cuts = metadata.cuts;
    doc.scenarios = metadata.scenarios;
    doc.active_scenario = metadata.active_scenario;
    doc.reviews = metadata.reviews;
    doc.artifacts = refs;
    doc.anatomy_revision = metadata.anatomy_revision;
    doc.revision = metadata.revision;

    validate_arrays(&mut doc)?;
    validate_reviews(&mut doc)?;
    Ok(doc)
}

#[derive(Clone, Copy)]
struct LabelBox {
    z_min: usize,
    z_max: usize,
    y_min: usize,
    y_max: usize,
    x_min: usize,
    x_max: usize,
}

fn find_label_boxes(labels: &[u8], shape: [usize; 3], max_label: u8) -> Vec<Option<LabelBox>> {
    let [nz, ny, nx] = shape;
    let mut boxes: Vec<Option<LabelBox>> = vec![None; max_label as usize + 1];
    for z in 0..nz {
        let z_off = z * ny * nx;
        for y in 0..ny {
            let row = &labels[z_off + y * nx..z_off + (y + 1) * nx];
            for (x, &v) in row.iter().enumerate() {
                if v == 0 || v > max_label {
                    continue;
                }
                let slot = &mut boxes[v as usize];
                match slot {
                    None => {
                        *slot = Some(LabelBox {
                            z_min: z,
                            z_max: z,
                            y_min: y,
                            y_max: y,
                            x_min: x,
                            x_max: x,
                        });
                    }
                    Some(b) => {
                        b.z_min = b.z_min.min(z);
                        b.z_max = b.z_max.max(z);
                        b.y_min = b.y_min.min(y);
                        b.y_max = b.y_max.max(y);
                        b.x_min = b.x_min.min(x);
                        b.x_max = b.x_max.max(x);
                    }
                }
            }
        }
    }
    boxes
}

fn compute_export_grid(
    doc: &Document,
    fragments: &[u8],
    transforms: &BTreeMap<u8, DMat4>,
) -> Result<(Geometry, Vec<Option<LabelBox>>)> {
    let max_label = doc
        .fragment_descriptors()?
        .keys()
        .copied()
        .max()
        .unwrap_or(8);
    let boxes = find_label_boxes(fragments, doc.geometry.shape, max_label);
    let inv_grid = doc.geometry.inverse_affine();
    let grid = doc.geometry.affine();

    let mut min_idx = DVec3::splat(f64::INFINITY);
    let mut max_idx = DVec3::splat(f64::NEG_INFINITY);
    let mut any = false;
    for (label_idx, maybe_box) in boxes.iter().enumerate().skip(1) {
        let Some(b) = maybe_box else {
            continue;
        };
        let label = label_idx as u8;
        let transform = transforms[&label];
        let matrix = inv_grid * transform * grid;
        for &x in &[b.x_min as f64 - 0.5, b.x_max as f64 + 0.5] {
            for &y in &[b.y_min as f64 - 0.5, b.y_max as f64 + 0.5] {
                for &z in &[b.z_min as f64 - 0.5, b.z_max as f64 + 0.5] {
                    let pt = matrix.transform_point3(DVec3::new(x, y, z));
                    min_idx = min_idx.min(pt);
                    max_idx = max_idx.max(pt);
                    any = true;
                }
            }
        }
    }
    if !any {
        return Err(JawShiftError::validation("No bone fragments to export."));
    }
    let low = (min_idx + DVec3::splat(0.5 + 1e-8)).floor() - DVec3::ONE;
    let high = (max_idx - DVec3::splat(0.5 + 1e-8)).ceil() + DVec3::ONE;
    let size = high - low + DVec3::ONE;
    if size.x <= 0.0
        || size.y <= 0.0
        || size.z <= 0.0
        || size.x * size.y * size.z > MAX_VOXELS as f64
    {
        return Err(JawShiftError::validation(
            "Transformed export grid is too large; reduce movement or source extent.",
        ));
    }
    let shape = [size.z as usize, size.y as usize, size.x as usize];
    let origin = doc.geometry.index_to_world(low).to_array();
    let geometry = Geometry::new(shape, doc.geometry.spacing, origin, doc.geometry.direction)?;
    Ok((geometry, boxes))
}

/// Exports separate binary `.nii.gz` fragment volumes on a shared physical grid plus `manifest.json`.
pub fn export_labelmaps(
    doc: &mut Document,
    output_dir: &Path,
    progress: Progress<'_>,
    cancel: &CancellationToken,
) -> Result<PathBuf> {
    validate_metadata(&build_metadata(doc))?;
    validate_arrays(doc)?;
    if !doc.cuts_accepted() {
        return Err(JawShiftError::validation(
            "Build and review the selected cuts before exporting.",
        ));
    }
    if doc.fragments.is_none() {
        let prepared = prepare_geometry(doc, progress, cancel)?;
        doc.fragments = Some(prepared.fragments);
        doc.fragments_key = Some(doc.configuration_key()?);
    }
    let fragments = doc.fragments.clone().unwrap();
    if doc.anatomy.contains(&1) || fragments.contains(&8) {
        return Err(JawShiftError::validation(
            "Assign or explicitly exclude every foreground voxel before exporting.",
        ));
    }

    let destination = if output_dir.is_absolute() {
        output_dir.to_path_buf()
    } else {
        std::env::current_dir()?.join(output_dir)
    };
    let existed_empty = if let Ok(meta) = fs::symlink_metadata(&destination) {
        if meta.file_type().is_symlink() || !meta.is_dir() {
            return Err(JawShiftError::validation(
                "Export destination must be a new or empty directory.",
            ));
        }
        if fs::read_dir(&destination)?.next().is_some() {
            return Err(JawShiftError::validation(
                "Export destination must be a new or empty directory.",
            ));
        }
        true
    } else {
        false
    };

    let transforms = fragment_transforms(doc)?;
    let (out_geom, boxes) = compute_export_grid(doc, &fragments, &transforms)?;
    let descriptors = doc.fragment_descriptors()?;

    let parent = destination
        .parent()
        .ok_or_else(|| JawShiftError::validation("Invalid export directory."))?;
    fs::create_dir_all(parent)?;
    let temp_dir = tempfile::Builder::new()
        .prefix(".jawshift-export-")
        .tempdir_in(parent)?;

    let mut manifest_fragments = Vec::new();
    let src_shape = doc.geometry.shape;
    let [_out_nz, out_ny, out_nx] = out_geom.shape;
    let src_inv_affine = doc.geometry.inverse_affine();
    let out_affine = out_geom.affine();

    for (label_idx, maybe_box) in boxes.iter().enumerate().skip(1) {
        cancel.check()?;
        let Some(_) = maybe_box else {
            continue;
        };
        let label = label_idx as u8;
        let desc = &descriptors[&label];
        let inv_transform = transforms[&label].inverse();
        // Combined matrix mapping output voxel (ox, oy, oz) directly to source voxel (sx, sy, sz).
        let out_to_src = src_inv_affine * inv_transform * out_affine;

        let mut resampled = vec![0u8; out_geom.voxel_count()];
        let plane_len = out_ny * out_nx;
        resampled
            .par_chunks_mut(plane_len)
            .enumerate()
            .for_each(|(oz, slice)| {
                let ozf = oz as f64;
                for oy in 0..out_ny {
                    let oyf = oy as f64;
                    let row_off = oy * out_nx;
                    for ox in 0..out_nx {
                        let sp = out_to_src.transform_point3(DVec3::new(ox as f64, oyf, ozf));
                        let sx = sp.x.round() as isize;
                        let sy = sp.y.round() as isize;
                        let sz = sp.z.round() as isize;
                        if sx >= 0
                            && sy >= 0
                            && sz >= 0
                            && (sx as usize) < src_shape[2]
                            && (sy as usize) < src_shape[1]
                            && (sz as usize) < src_shape[0]
                        {
                            let flat = (sz as usize * src_shape[1] + sy as usize) * src_shape[2]
                                + sx as usize;
                            if fragments[flat] == label {
                                slice[row_off + ox] = 1;
                            }
                        }
                    }
                }
            });

        let slug = desc.name.to_ascii_lowercase().replace(' ', "-");
        let filename = format!("{label:02}-{slug}.nii.gz");
        write_u8_nifti_gz(&temp_dir.path().join(&filename), &resampled, &out_geom)?;

        manifest_fragments.push(serde_json::json!({
            "id": label,
            "identity": desc.id,
            "anatomy": desc.anatomy,
            "motion": desc.motion,
            "name": desc.name,
            "file": filename,
            "transform_lps": mat4_to_row_major(transforms[&label]),
        }));
    }

    let manifest = serde_json::json!({
        "format": "jawshift-labelmaps",
        "version": PROJECT_VERSION,
        "scenario": doc.active_scenario,
        "cuts": doc.scenario().cut_ids.iter().map(|cid| {
            let cut = &doc.cuts[cid];
            serde_json::json!({
                "id": cid.as_str(),
                "name": cut.name,
                "kind": cut.kind,
                "level": cut.level,
                "revision": cut.revision,
            })
        }).collect::<Vec<_>>(),
        "anatomy_revision": doc.anatomy_revision,
        "source_name": doc.source_name,
        "physical_coordinates": "LPS millimetres",
        "array_order": "ZYX",
        "geometry": out_geom,
        "fragments": manifest_fragments,
    });
    let manifest_path = temp_dir.path().join("manifest.json");
    {
        let mut f = File::create(&manifest_path)?;
        serde_json::to_writer_pretty(&mut f, &manifest)?;
        f.write_all(b"\n")?;
        f.sync_all()?;
    }

    let temp_path = temp_dir.keep();
    if existed_empty {
        let _ = fs::remove_dir(&destination);
    }
    if let Err(err) = fs::rename(&temp_path, &destination) {
        let _ = fs::remove_dir_all(&temp_path);
        return Err(JawShiftError::Io(err));
    }

    Ok(destination.join("manifest.json"))
}
