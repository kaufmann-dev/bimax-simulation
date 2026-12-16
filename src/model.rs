//! Shared anatomy, reusable cuts, scenarios, fragments, and canonical fingerprinting.

use std::{
    collections::{BTreeMap, BTreeSet},
    sync::Arc,
};

use glam::{DMat4, DVec3};
use serde::{Deserialize, Deserializer, Serialize, Serializer};
use sha2::{Digest, Sha256};
use uuid::Uuid;

use crate::{
    error::{JawShiftError, Result},
    geometry::{Geometry, default_planning_frame, mat4_to_row_major},
};

/// Bump whenever cut predicates, fragment composition, or display mesh generation change.
pub const PREPARATION_VERSION: u32 = 2;

pub const ANATOMY_NAMES: [(u8, &str); 4] = [
    (1, "Unassigned"),
    (2, "Skull and upper jaw"),
    (3, "Mandible and lower teeth"),
    (4, "Excluded"),
];

pub fn anatomy_name(label: u8) -> &'static str {
    match label {
        1 => "Unassigned",
        2 => "Skull and upper jaw",
        3 => "Mandible and lower teeth",
        4 => "Excluded",
        _ => "Background",
    }
}

pub fn fragment_color(label: u8) -> [f32; 3] {
    match label {
        1 => [0.75, 0.77, 0.80],
        2 => [0.28, 0.72, 0.95],
        3 => [0.95, 0.63, 0.27],
        4 => [0.70, 0.42, 0.90],
        5 => [0.30, 0.83, 0.63],
        6 => [0.98, 0.43, 0.55],
        7 => [0.38, 0.38, 0.38],
        8 => [0.95, 0.86, 0.28],
        9 => [0.37, 0.55, 0.95],
        10 => [0.30, 0.80, 0.85],
        _ => [0.80, 0.80, 0.80],
    }
}

pub fn anatomy_color(label: u8) -> [f32; 3] {
    match label {
        1 => fragment_color(8),
        2 => fragment_color(2),
        3 => fragment_color(5),
        4 => fragment_color(7),
        _ => [0.0, 0.0, 0.0],
    }
}

/// Canonical SHA-256 hex digest of any serializable value (canonical sorted JSON keys).
pub fn fingerprint<T: Serialize>(value: &T) -> String {
    let val = serde_json::to_value(value).expect("fingerprint input must be JSON-serializable");
    let canonical = canonicalize_json(val);
    let encoded = serde_json::to_vec(&canonical).expect("canonical JSON serialization");
    sha256_hex(&encoded)
}

pub fn sha256_hex(bytes: &[u8]) -> String {
    let digest = Sha256::digest(bytes);
    hex_encode(&digest)
}

pub fn hex_encode(bytes: &[u8]) -> String {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut out = String::with_capacity(bytes.len() * 2);
    for &b in bytes {
        out.push(HEX[(b >> 4) as usize] as char);
        out.push(HEX[(b & 0x0f) as usize] as char);
    }
    out
}

pub fn is_valid_sha256_hex(value: &str) -> bool {
    value.len() == 64
        && value
            .bytes()
            .all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f'))
}

fn canonicalize_json(value: serde_json::Value) -> serde_json::Value {
    match value {
        serde_json::Value::Array(items) => {
            serde_json::Value::Array(items.into_iter().map(canonicalize_json).collect())
        }
        serde_json::Value::Object(map) => {
            let sorted: BTreeMap<String, serde_json::Value> = map
                .into_iter()
                .map(|(k, v)| (k, canonicalize_json(v)))
                .collect();
            let mut out = serde_json::Map::new();
            for (k, v) in sorted {
                out.insert(k, v);
            }
            serde_json::Value::Object(out)
        }
        other => other,
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub enum CutId {
    #[serde(rename = "lefort1")]
    Lefort1,
    #[serde(rename = "lefort2")]
    Lefort2,
    #[serde(rename = "lefort3")]
    Lefort3,
    #[serde(rename = "modified-lefort2")]
    ModifiedLefort2,
    #[serde(rename = "modified-lefort3")]
    ModifiedLefort3,
    #[serde(rename = "bsso")]
    Bsso,
    #[serde(rename = "genio")]
    Genio,
}

impl CutId {
    pub const ALL: [Self; 7] = [
        Self::Lefort1,
        Self::Lefort2,
        Self::Lefort3,
        Self::ModifiedLefort2,
        Self::ModifiedLefort3,
        Self::Bsso,
        Self::Genio,
    ];

    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Lefort1 => "lefort1",
            Self::Lefort2 => "lefort2",
            Self::Lefort3 => "lefort3",
            Self::ModifiedLefort2 => "modified-lefort2",
            Self::ModifiedLefort3 => "modified-lefort3",
            Self::Bsso => "bsso",
            Self::Genio => "genio",
        }
    }

    pub fn parse(value: &str) -> Result<Self> {
        match value {
            "lefort1" => Ok(Self::Lefort1),
            "lefort2" => Ok(Self::Lefort2),
            "lefort3" => Ok(Self::Lefort3),
            "modified-lefort2" => Ok(Self::ModifiedLefort2),
            "modified-lefort3" => Ok(Self::ModifiedLefort3),
            "bsso" => Ok(Self::Bsso),
            "genio" => Ok(Self::Genio),
            _ => Err(JawShiftError::validation(format!(
                "Unknown cut ID {value:?}."
            ))),
        }
    }

    pub const fn default_name(self) -> &'static str {
        match self {
            Self::Lefort1 => "Le Fort I",
            Self::Lefort2 => "Le Fort II",
            Self::Lefort3 => "Le Fort III",
            Self::ModifiedLefort2 => "Modified Le Fort II",
            Self::ModifiedLefort3 => "Modified Le Fort III",
            Self::Bsso => "BSSO",
            Self::Genio => "Genioplasty",
        }
    }

    pub const fn kind(self) -> CutKind {
        match self {
            Self::Lefort1
            | Self::Lefort2
            | Self::Lefort3
            | Self::ModifiedLefort2
            | Self::ModifiedLefort3 => CutKind::Lefort,
            Self::Bsso => CutKind::Bsso,
            Self::Genio => CutKind::Genio,
        }
    }

    pub const fn level(self) -> u8 {
        match self {
            Self::Lefort1 => 1,
            Self::Lefort2 | Self::ModifiedLefort2 => 2,
            Self::Lefort3 | Self::ModifiedLefort3 => 3,
            Self::Bsso | Self::Genio => 0,
        }
    }

    pub fn fragment_id(self) -> String {
        match self.kind() {
            CutKind::Lefort => format!("upper:{}", self.as_str()),
            CutKind::Bsso => "bsso".into(),
            CutKind::Genio => "chin".into(),
        }
    }

    pub fn to_motion_target(self) -> Option<MotionTarget> {
        match self {
            Self::Lefort1 => Some(MotionTarget::Lefort1),
            Self::Lefort2 => Some(MotionTarget::Lefort2),
            Self::Lefort3 => Some(MotionTarget::Lefort3),
            Self::ModifiedLefort2 => Some(MotionTarget::ModifiedLefort2),
            Self::ModifiedLefort3 => Some(MotionTarget::ModifiedLefort3),
            Self::Genio => Some(MotionTarget::Chin),
            Self::Bsso => None,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum CutKind {
    Lefort,
    Bsso,
    Genio,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Plane {
    pub origin: [f64; 3],
    pub normal: [f64; 3],
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct BoxRegion {
    pub min: [f64; 3],
    pub max: [f64; 3],
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct BssoSide {
    pub front: Plane,
    pub upper: Plane,
    pub sagittal: Plane,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(untagged)]
pub enum CutGeometry {
    Lefort {
        planes: BTreeMap<String, Plane>,
        groups: Vec<Vec<String>>,
        region: BoxRegion,
    },
    Bsso {
        midline: f64,
        left: BssoSide,
        right: BssoSide,
    },
    Genio {
        plane: Plane,
        region: BoxRegion,
    },
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Cut {
    pub name: String,
    pub kind: CutKind,
    pub level: u8,
    pub geometry: CutGeometry,
    pub confirmations: BTreeMap<String, [f64; 3]>,
    pub accepted: bool,
    pub revision: u64,
}

impl Cut {
    pub fn signature(&self) -> String {
        fingerprint(&(self.kind, self.level, &self.geometry))
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub enum MotionTarget {
    #[serde(rename = "linked")]
    Linked,
    #[serde(rename = "mandible")]
    Mandible,
    #[serde(rename = "chin")]
    Chin,
    #[serde(rename = "lefort1")]
    Lefort1,
    #[serde(rename = "lefort2")]
    Lefort2,
    #[serde(rename = "lefort3")]
    Lefort3,
    #[serde(rename = "modified-lefort2")]
    ModifiedLefort2,
    #[serde(rename = "modified-lefort3")]
    ModifiedLefort3,
}

impl MotionTarget {
    pub const ALL: [Self; 8] = [
        Self::Linked,
        Self::Mandible,
        Self::Chin,
        Self::Lefort1,
        Self::Lefort2,
        Self::Lefort3,
        Self::ModifiedLefort2,
        Self::ModifiedLefort3,
    ];

    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Linked => "linked",
            Self::Mandible => "mandible",
            Self::Chin => "chin",
            Self::Lefort1 => "lefort1",
            Self::Lefort2 => "lefort2",
            Self::Lefort3 => "lefort3",
            Self::ModifiedLefort2 => "modified-lefort2",
            Self::ModifiedLefort3 => "modified-lefort3",
        }
    }

    pub fn parse(value: &str) -> Result<Self> {
        match value {
            "linked" => Ok(Self::Linked),
            "mandible" => Ok(Self::Mandible),
            "chin" => Ok(Self::Chin),
            "lefort1" => Ok(Self::Lefort1),
            "lefort2" => Ok(Self::Lefort2),
            "lefort3" => Ok(Self::Lefort3),
            "modified-lefort2" => Ok(Self::ModifiedLefort2),
            "modified-lefort3" => Ok(Self::ModifiedLefort3),
            _ => Err(JawShiftError::validation("Unknown movement target.")),
        }
    }
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Motion {
    pub translation: [f64; 3],
    pub angles: [f64; 3],
    pub pivot: [f64; 3],
    pub pivot_set: bool,
}

impl Default for Motion {
    fn default() -> Self {
        Self {
            translation: [0.0; 3],
            angles: [0.0; 3],
            pivot: [0.0; 3],
            pivot_set: false,
        }
    }
}

pub fn new_motions() -> BTreeMap<MotionTarget, Motion> {
    MotionTarget::ALL
        .into_iter()
        .map(|k| (k, Motion::default()))
        .collect()
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub enum ProximalId {
    #[serde(rename = "left-proximal")]
    Left,
    #[serde(rename = "right-proximal")]
    Right,
}

impl ProximalId {
    pub const ALL: [Self; 2] = [Self::Left, Self::Right];

    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Left => "left-proximal",
            Self::Right => "right-proximal",
        }
    }

    pub const fn label(self) -> u8 {
        match self {
            Self::Left => 3,
            Self::Right => 4,
        }
    }

    pub fn parse(value: &str) -> Result<Self> {
        match value {
            "left-proximal" => Ok(Self::Left),
            "right-proximal" => Ok(Self::Right),
            _ => Err(JawShiftError::validation(
                "Proximal targets support left-proximal and right-proximal only.",
            )),
        }
    }
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ProximalRotation {
    pub angles: [f64; 3],
    pub pivot: [f64; 3],
    pub pivot_set: bool,
}

impl Default for ProximalRotation {
    fn default() -> Self {
        Self {
            angles: [0.0; 3],
            pivot: [0.0; 3],
            pivot_set: false,
        }
    }
}

pub fn new_proximal_rotations() -> BTreeMap<ProximalId, ProximalRotation> {
    ProximalId::ALL
        .into_iter()
        .map(|k| (k, ProximalRotation::default()))
        .collect()
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Landmark {
    pub name: String,
    pub point: [f64; 3],
    pub fragment: String,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum MeasurementKind {
    Midline,
    Paired,
    Ramus,
}

impl MeasurementKind {
    pub const fn roles(self) -> &'static [&'static str] {
        match self {
            Self::Midline => &["point"],
            Self::Paired => &["left", "right"],
            Self::Ramus => &["left_condyle", "left_angle", "right_condyle", "right_angle"],
        }
    }

    pub const fn sign_conventions(self) -> &'static str {
        match self {
            Self::Midline => {
                "mm: signed = Right − reference Right (positive right); distance = absolute signed offset"
            }
            Self::Paired => {
                "mm: left − right for Superior height, Anterior position, and absolute lateral distance from the reference"
            }
            Self::Ramus => {
                "degrees: condyle minus jaw angle; frontal atan2(outward lateral, Superior), sagittal atan2(Anterior, Superior); differences left − right"
            }
        }
    }

    pub fn parse(value: &str) -> Result<Self> {
        match value {
            "midline" => Ok(Self::Midline),
            "paired" => Ok(Self::Paired),
            "ramus" => Ok(Self::Ramus),
            _ => Err(JawShiftError::validation(
                "Measurement kind must be midline, paired, or ramus.",
            )),
        }
    }
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Measurement {
    pub kind: MeasurementKind,
    pub landmarks: BTreeMap<String, String>,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Scenario {
    pub cut_ids: Vec<CutId>,
    pub motions: BTreeMap<MotionTarget, Motion>,
    pub landmarks: Vec<Landmark>,
    pub proximal_rotations: BTreeMap<ProximalId, ProximalRotation>,
    pub measurements: BTreeMap<String, Measurement>,
}

impl Scenario {
    pub fn new(cut_ids: Vec<CutId>) -> Self {
        Self {
            cut_ids,
            motions: new_motions(),
            landmarks: Vec::new(),
            proximal_rotations: new_proximal_rotations(),
            measurements: BTreeMap::new(),
        }
    }
}

/// Insertion-order-preserving map of scenarios (max 256) serialized as a JSON object.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct ScenarioMap(Vec<(String, Scenario)>);

impl ScenarioMap {
    pub fn new() -> Self {
        Self(Vec::new())
    }

    pub fn len(&self) -> usize {
        self.0.len()
    }

    pub fn is_empty(&self) -> bool {
        self.0.is_empty()
    }

    pub fn contains_key(&self, key: &str) -> bool {
        self.0.iter().any(|(k, _)| k == key)
    }

    pub fn get(&self, key: &str) -> Option<&Scenario> {
        self.0.iter().find(|(k, _)| k == key).map(|(_, v)| v)
    }

    pub fn get_mut(&mut self, key: &str) -> Option<&mut Scenario> {
        self.0.iter_mut().find(|(k, _)| k == key).map(|(_, v)| v)
    }

    pub fn insert(&mut self, key: String, value: Scenario) {
        if let Some((_, existing)) = self.0.iter_mut().find(|(k, _)| k == &key) {
            *existing = value;
        } else {
            self.0.push((key, value));
        }
    }

    pub fn keys(&self) -> impl Iterator<Item = &str> {
        self.0.iter().map(|(k, _)| k.as_str())
    }

    pub fn iter(&self) -> impl Iterator<Item = (&str, &Scenario)> {
        self.0.iter().map(|(k, v)| (k.as_str(), v))
    }

    pub fn iter_mut(&mut self) -> impl Iterator<Item = (&str, &mut Scenario)> {
        self.0.iter_mut().map(|(k, v)| (k.as_str(), v))
    }

    pub fn values(&self) -> impl Iterator<Item = &Scenario> {
        self.0.iter().map(|(_, v)| v)
    }

    pub fn values_mut(&mut self) -> impl Iterator<Item = &mut Scenario> {
        self.0.iter_mut().map(|(_, v)| v)
    }

    pub fn first_key(&self) -> Option<&str> {
        self.0.first().map(|(k, _)| k.as_str())
    }
}

impl Serialize for ScenarioMap {
    fn serialize<S: Serializer>(&self, serializer: S) -> std::result::Result<S::Ok, S::Error> {
        use serde::ser::SerializeMap;
        let mut map = serializer.serialize_map(Some(self.0.len()))?;
        for (k, v) in &self.0 {
            map.serialize_entry(k, v)?;
        }
        map.end()
    }
}

impl<'de> Deserialize<'de> for ScenarioMap {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> std::result::Result<Self, D::Error> {
        struct Visitor;
        impl<'de> serde::de::Visitor<'de> for Visitor {
            type Value = ScenarioMap;
            fn expecting(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
                write!(f, "a map of scenario names to scenarios")
            }
            fn visit_map<A: serde::de::MapAccess<'de>>(
                self,
                mut map: A,
            ) -> std::result::Result<Self::Value, A::Error> {
                let mut entries = Vec::new();
                let mut seen = BTreeSet::new();
                while let Some((k, v)) = map.next_entry::<String, Scenario>()? {
                    if !seen.insert(k.clone()) {
                        return Err(serde::de::Error::custom(format!(
                            "Duplicate scenario name: {k}."
                        )));
                    }
                    entries.push((k, v));
                }
                Ok(ScenarioMap(entries))
            }
        }
        deserializer.deserialize_map(Visitor)
    }
}

#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Review {
    pub confirmations: BTreeMap<String, [f64; 3]>,
    pub accepted: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum ArtifactKind {
    Basis,
    Cut,
    Upper,
    Lower,
    Scene,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ArtifactRef {
    pub kind: ArtifactKind,
    pub digest: String,
    #[serde(skip)]
    pub path: String,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct FragmentDescriptor {
    pub id: String,
    pub label: u8,
    pub name: String,
    pub anatomy: u8,
    pub motion: Option<String>,
    pub cut_id: Option<String>,
}

/// Core JawShift project document in memory.
#[derive(Clone, Debug)]
pub struct Document {
    pub geometry: Geometry,
    pub source: Arc<Vec<u8>>,
    pub anatomy: Arc<Vec<u8>>,
    pub seeds: Vec<u8>,
    pub barriers: Vec<u8>,
    pub fragments: Option<Arc<Vec<u8>>>,
    pub fragments_key: Option<String>,
    pub frame: DMat4,
    pub view_angles: [f64; 3],
    pub symmetry_right: Option<f64>,
    pub cuts: BTreeMap<CutId, Cut>,
    pub scenarios: ScenarioMap,
    pub active_scenario: String,
    pub reviews: BTreeMap<String, Review>,
    pub artifacts: BTreeMap<String, ArtifactRef>,
    pub anatomy_revision: u64,
    pub source_name: String,
    pub revision: u64,
    pub identity: String,
    anatomy_digest_cache: (Option<u64>, String),
}

impl Document {
    pub fn new(
        geometry: Geometry,
        source: Vec<u8>,
        anatomy: Vec<u8>,
        seeds: Vec<u8>,
        barriers: Vec<u8>,
        source_name: String,
    ) -> Self {
        let mut scenarios = ScenarioMap::new();
        scenarios.insert("Scenario 1".into(), Scenario::new(Vec::new()));
        Self {
            geometry,
            source: Arc::new(source),
            anatomy: Arc::new(anatomy),
            seeds,
            barriers,
            fragments: None,
            fragments_key: None,
            frame: default_planning_frame(),
            view_angles: [0.0; 3],
            symmetry_right: None,
            cuts: BTreeMap::new(),
            scenarios,
            active_scenario: "Scenario 1".into(),
            reviews: BTreeMap::new(),
            artifacts: BTreeMap::new(),
            anatomy_revision: 0,
            source_name,
            revision: 0,
            identity: Uuid::new_v4().simple().to_string(),
            anatomy_digest_cache: (None, String::new()),
        }
    }

    pub fn world_to_plan(&self, point: DVec3) -> DVec3 {
        self.frame.transform_point3(point)
    }

    pub fn plan_to_world(&self, point: DVec3) -> DVec3 {
        self.frame.inverse().transform_point3(point)
    }

    pub fn scenario(&self) -> &Scenario {
        self.scenarios
            .get(&self.active_scenario)
            .expect("active_scenario must exist in scenarios")
    }

    pub fn scenario_mut(&mut self) -> &mut Scenario {
        self.scenarios
            .get_mut(&self.active_scenario)
            .expect("active_scenario must exist in scenarios")
    }

    /// Selected Le Fort cuts in ascending level order (1, 2, 3), validating uniqueness per level.
    pub fn upper_cuts(&self) -> Result<Vec<CutId>> {
        let mut ids: Vec<CutId> = self
            .scenario()
            .cut_ids
            .iter()
            .copied()
            .filter(|id| id.kind() == CutKind::Lefort)
            .collect();
        ids.sort_by_key(|id| id.level());
        for pair in ids.windows(2) {
            if pair[0].level() == pair[1].level() {
                return Err(JawShiftError::validation(
                    "Select only one variant per Le Fort level.",
                ));
            }
        }
        Ok(ids)
    }

    /// SHA-256 hex digest of `self.anatomy`, cached by `anatomy_revision`.
    pub fn anatomy_digest(&mut self) -> String {
        if self.anatomy_digest_cache.0 != Some(self.anatomy_revision) {
            let digest = sha256_hex(&self.anatomy);
            self.anatomy_digest_cache = (Some(self.anatomy_revision), digest);
        }
        self.anatomy_digest_cache.1.clone()
    }

    pub fn set_cached_anatomy_digest(&mut self, revision: u64, digest: String) {
        if revision == self.anatomy_revision {
            self.anatomy_digest_cache = (Some(revision), digest);
        }
    }

    pub fn anatomy_key_with_digest(&self, anatomy_digest: &str) -> String {
        fingerprint(&(
            PREPARATION_VERSION,
            anatomy_digest,
            &self.geometry,
            mat4_to_row_major(self.frame),
        ))
    }

    pub fn anatomy_key(&mut self) -> String {
        let digest = self.anatomy_digest();
        self.anatomy_key_with_digest(&digest)
    }

    pub fn cut_key(&mut self, id: CutId) -> String {
        let akey = self.anatomy_key();
        let sig = self.cuts[&id].signature();
        fingerprint(&("cut", akey, id.as_str(), sig))
    }

    pub fn subsystem_key(&mut self, upper: bool) -> Result<String> {
        let akey = self.anatomy_key();
        let ids: Vec<CutId> = if upper {
            self.upper_cuts()?
        } else {
            let mut lower: Vec<CutId> = self
                .scenario()
                .cut_ids
                .iter()
                .copied()
                .filter(|id| id.kind() != CutKind::Lefort)
                .collect();
            lower.sort_by_key(|id| id.as_str());
            lower
        };
        let cut_keys: Vec<String> = ids.into_iter().map(|id| self.cut_key(id)).collect();
        let kind = if upper { "upper" } else { "lower" };
        Ok(fingerprint(&(kind, akey, cut_keys)))
    }

    pub fn configuration_key(&mut self) -> Result<String> {
        let akey = self.anatomy_key();
        let uk = self.subsystem_key(true)?;
        let lk = self.subsystem_key(false)?;
        Ok(fingerprint(&("scene", akey, uk, lk)))
    }

    pub fn basis_key(&mut self) -> String {
        let akey = self.anatomy_key();
        fingerprint(&("basis", akey))
    }

    pub fn review_mut(&mut self) -> Result<&mut Review> {
        let key = self.configuration_key()?;
        if !self.reviews.contains_key(&key) {
            let mut confirmations = BTreeMap::new();
            for cut_id in &self.scenario().cut_ids {
                if let Some(cut) = self.cuts.get(cut_id) {
                    for (fid, pt) in &cut.confirmations {
                        confirmations.insert(fid.clone(), *pt);
                    }
                }
            }
            self.reviews.insert(
                key.clone(),
                Review {
                    confirmations,
                    accepted: false,
                },
            );
        }
        Ok(self.reviews.get_mut(&key).expect("just inserted"))
    }

    pub fn cuts_accepted(&mut self) -> bool {
        if self.reviews.is_empty()
            || self
                .scenario()
                .cut_ids
                .iter()
                .any(|id| !self.cuts.get(id).is_some_and(|c| c.accepted))
        {
            return false;
        }
        let Ok(key) = self.configuration_key() else {
            return false;
        };
        self.reviews.get(&key).is_some_and(|r| r.accepted)
    }

    /// Fragment metadata for the active scenario's selected cuts.
    pub fn fragment_descriptors(&self) -> Result<BTreeMap<u8, FragmentDescriptor>> {
        let mut result = BTreeMap::new();
        result.insert(
            1,
            FragmentDescriptor {
                id: "skull".into(),
                label: 1,
                name: "Fixed skull".into(),
                anatomy: 2,
                motion: None,
                cut_id: None,
            },
        );
        result.insert(
            3,
            FragmentDescriptor {
                id: "left-proximal".into(),
                label: 3,
                name: "Left proximal".into(),
                anatomy: 3,
                motion: Some("left-proximal".into()),
                cut_id: Some("bsso".into()),
            },
        );
        result.insert(
            4,
            FragmentDescriptor {
                id: "right-proximal".into(),
                label: 4,
                name: "Right proximal".into(),
                anatomy: 3,
                motion: None,
                cut_id: Some("bsso".into()),
            },
        );
        result.insert(
            5,
            FragmentDescriptor {
                id: "mandible".into(),
                label: 5,
                name: "Distal mandible".into(),
                anatomy: 3,
                motion: Some("mandible".into()),
                cut_id: None,
            },
        );
        result.insert(
            6,
            FragmentDescriptor {
                id: "chin".into(),
                label: 6,
                name: "Chin".into(),
                anatomy: 3,
                motion: Some("chin".into()),
                cut_id: Some("genio".into()),
            },
        );
        result.insert(
            7,
            FragmentDescriptor {
                id: "excluded".into(),
                label: 7,
                name: "Excluded".into(),
                anatomy: 4,
                motion: None,
                cut_id: None,
            },
        );
        result.insert(
            8,
            FragmentDescriptor {
                id: "unassigned".into(),
                label: 8,
                name: "Unassigned".into(),
                anatomy: 1,
                motion: None,
                cut_id: None,
            },
        );
        let upper_slots = [2u8, 9, 10];
        for (cut_id, label) in self.upper_cuts()?.into_iter().zip(upper_slots) {
            let base = match cut_id.level() {
                1 => "Maxilla",
                2 => "Central midface",
                _ => "Midface",
            };
            let name = if cut_id.as_str().starts_with("modified-") {
                format!("Modified {}", base.to_ascii_lowercase())
            } else {
                base.to_string()
            };
            result.insert(
                label,
                FragmentDescriptor {
                    id: cut_id.fragment_id(),
                    label,
                    name,
                    anatomy: 2,
                    motion: Some(cut_id.as_str().into()),
                    cut_id: Some(cut_id.as_str().into()),
                },
            );
        }
        Ok(result)
    }

    pub fn fragment_labels(&self) -> Result<BTreeMap<String, u8>> {
        Ok(self
            .fragment_descriptors()?
            .into_iter()
            .map(|(label, desc)| (desc.id, label))
            .collect())
    }

    pub fn fragment_names(&self) -> Result<BTreeMap<u8, String>> {
        Ok(self
            .fragment_descriptors()?
            .into_iter()
            .map(|(label, desc)| (label, desc.name))
            .collect())
    }

    pub fn parent_labels(&self) -> Result<Vec<u8>> {
        let descriptors = self.fragment_descriptors()?;
        let max_label = descriptors.keys().copied().max().unwrap_or(8) as usize;
        let mut parents = vec![0u8; max_label + 1];
        for (label, desc) in descriptors {
            parents[label as usize] = desc.anatomy;
        }
        Ok(parents)
    }

    pub fn accept_review(&mut self) -> Result<()> {
        let descriptors = self.fragment_descriptors()?;
        let confirmations = {
            let review = self.review_mut()?;
            review.accepted = true;
            review.confirmations.clone()
        };
        let cut_ids = self.scenario().cut_ids.clone();
        for cut_id in cut_ids {
            let mut ids: BTreeSet<String> = descriptors
                .values()
                .filter(|f| f.cut_id.as_deref() == Some(cut_id.as_str()))
                .map(|f| f.id.clone())
                .collect();
            if matches!(cut_id.kind(), CutKind::Bsso | CutKind::Genio) {
                ids.insert("mandible".into());
            }
            if let Some(cut) = self.cuts.get_mut(&cut_id) {
                cut.accepted = true;
                for (fid, point) in &confirmations {
                    if ids.contains(fid) {
                        cut.confirmations.insert(fid.clone(), *point);
                    }
                }
            }
        }
        Ok(())
    }
}
