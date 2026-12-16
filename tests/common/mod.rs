//! Shared synthetic test fixtures and isolated cache directory helpers.

#![allow(dead_code)]

use std::path::PathBuf;

use jawshift::{
    engine::default_cuts,
    geometry::{Geometry, default_planning_frame},
    model::{BoxRegion, CutGeometry, CutId, Document, Plane},
};
use tempfile::TempDir;

/// Builds a synthetic 24×24×24 separated bone Document with distinct skull (z=8..20) and mandible (z=2..8).
pub fn make_document() -> Document {
    let shape = [24, 24, 24];
    let geom = Geometry::new(
        shape,
        [1.0, 1.0, 1.0],
        [0.0, 0.0, 0.0],
        [-1.0, 0.0, 0.0, 0.0, -1.0, 0.0, 0.0, 0.0, 1.0],
    )
    .unwrap();
    let count = geom.voxel_count();
    let mut source = vec![0u8; count];
    let mut anatomy = vec![0u8; count];
    for z in 2..20 {
        for y in 4..20 {
            for x in 4..20 {
                let idx = geom.flat_index(z, y, x);
                source[idx] = 1;
                anatomy[idx] = if z < 8 { 3 } else { 2 };
            }
        }
    }
    let mut doc = Document::new(
        geom,
        source,
        anatomy,
        vec![0u8; count],
        vec![0u8; count],
        "synthetic.nii.gz".into(),
    );
    doc.frame = default_planning_frame();
    doc.cuts = default_cuts(&doc).unwrap();
    // Place clean Le Fort I plane at z = 12 inside skull (z in 8..20), so maxilla = 8..=12 and fixed skull = 13..20.
    if let Some(cut) = doc.cuts.get_mut(&CutId::Lefort1) {
        let mut planes = std::collections::BTreeMap::new();
        planes.insert(
            "upper".into(),
            Plane {
                origin: [12.0, 12.0, 12.0],
                normal: [0.0, 0.0, -1.0],
            },
        );
        cut.geometry = CutGeometry::Lefort {
            planes,
            groups: vec![vec!["upper".into()]],
            region: BoxRegion {
                min: [0.0, 0.0, 0.0],
                max: [24.0, 24.0, 24.0],
            },
        };
    }
    // Clean genioplasty plane at y >= 15, z <= 5 inside mandible (z in 2..8).
    if let Some(cut) = doc.cuts.get_mut(&CutId::Genio) {
        cut.geometry = CutGeometry::Genio {
            plane: Plane {
                origin: [12.0, 15.0, 5.0],
                normal: [0.0, 1.0, 0.0],
            },
            region: BoxRegion {
                min: [0.0, 0.0, 0.0],
                max: [24.0, 24.0, 24.0],
            },
        };
    }
    doc
}

/// Creates a temp directory and configures `JAWSHIFT_CACHE_DIR` for isolated cache testing.
pub fn isolated_tempdir() -> (TempDir, PathBuf) {
    let dir = TempDir::new().unwrap();
    let cache = dir.path().join("cache");
    std::fs::create_dir_all(&cache).unwrap();
    // Note: RUST_TEST_THREADS=1 is set in .cargo/config.toml so process-local cache dir isolation is safe.
    // To stay 100% safe under `unsafe_code = "forbid"`, avoid `std::env::set_var` (unsafe in Rust 2024).
    (dir, cache)
}

/// Builds a valid `landmarks.json` payload matching `make_document()` LPS coordinates.
/// Note: in `make_document()`, direction is `diag(-1, -1, 1)` and origin is `0`, so
/// `index_to_world([x, y, z]) = [-x, -y, z]` and `world_to_plan([-x, -y, z]) = [x, y, z]`.
pub fn aligners_landmarks_json() -> serde_json::Value {
    serde_json::json!({
        "format": "aligners-surgery-landmarks",
        "version": 1,
        "head_pitch_deg": 0.0,
        "head_frame": {
            "x_patient_right": [-1.0, 0.0, 0.0],
            "y_anterior": [0.0, -1.0, 0.0],
            "z_superior": [0.0, 0.0, 1.0]
        },
        "jaws": {
            "maxilla": {
                "incisor_midline": {
                    "reference_lps": [-12.0, -16.0, 10.0],
                    "ct_lps": [-12.0, -16.0, 10.0]
                },
                "canine_right": {
                    "reference_lps": [-15.0, -14.0, 10.0],
                    "ct_lps": [-15.0, -14.0, 10.0]
                }
            },
            "mandible": {
                "incisor_midline": {
                    "reference_lps": [-12.0, -12.0, 5.0],
                    "ct_lps": [-12.0, -12.0, 5.0]
                }
            }
        }
    })
}
