//! Engine tests: NIfTI geometry, anisotropic EDT watershed, barriers, ROI, cuts, and motion hierarchy.

mod common;

use glam::DVec3;
use jawshift::{
    engine::{
        VoxelRoi, build_fragments, component_indices, fragment_labels_at_points,
        fragment_transforms, load_volume, motion_matrix, separate,
    },
    error::CancellationToken,
    geometry::{Geometry, euler_xyz_to_mat3, mat3_to_row_major, slice_approx_eq},
    model::{CutId, Motion, MotionTarget, ProximalId},
    nifti::write_u8_nifti_gz,
};
use tempfile::TempDir;

#[test]
fn load_preserves_anisotropic_oblique_reflected_geometry() {
    let dir = TempDir::new().unwrap();
    let mut rot = euler_xyz_to_mat3([10.0, -15.0, 20.0]);
    rot.z_axis = -rot.z_axis; // reflected
    let geom = Geometry::new(
        [6, 7, 8],
        [0.4, 0.6, 1.2],
        [15.0, -25.0, 40.0],
        mat3_to_row_major(rot),
    )
    .unwrap();
    let mut data = vec![0u8; geom.voxel_count()];
    data[geom.flat_index(2, 3, 4)] = 1;
    let path = dir.path().join("oblique.nii.gz");
    write_u8_nifti_gz(&path, &data, &geom).unwrap();

    let doc = load_volume(&path, None, &CancellationToken::new()).unwrap();
    assert!(doc.geometry.approx_eq(&geom));
    assert_eq!(&*doc.source, &data);
    assert_eq!(doc.cuts.len(), 7);
}

#[test]
fn load_rejects_empty_and_non_binary_nifti() {
    let dir = TempDir::new().unwrap();
    let geom = Geometry::new(
        [4, 4, 4],
        [1.0; 3],
        [0.0; 3],
        [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0],
    )
    .unwrap();

    let empty_path = dir.path().join("empty.nii.gz");
    write_u8_nifti_gz(&empty_path, &[0u8; 64], &geom).unwrap();
    assert!(load_volume(&empty_path, None, &CancellationToken::new()).is_err());

    let mut nonbin = vec![0u8; 64];
    nonbin[0] = 2;
    let nonbin_path = dir.path().join("nonbin.nii.gz");
    write_u8_nifti_gz(&nonbin_path, &nonbin, &geom).unwrap();
    assert!(load_volume(&nonbin_path, None, &CancellationToken::new()).is_err());

    let bad_ext = dir.path().join("bone.txt");
    std::fs::write(&bad_ext, b"nope").unwrap();
    assert!(load_volume(&bad_ext, None, &CancellationToken::new()).is_err());
}

#[test]
fn seeded_watershed_separates_bridge_and_respects_barriers_and_roi() {
    // Two bone cubes joined by a thin 1-voxel neck, plus an unseeded island.
    let geom = Geometry::new(
        [10, 10, 20],
        [0.5, 1.0, 1.0],
        [0.0; 3],
        [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0],
    )
    .unwrap();
    let n = geom.voxel_count();
    let mut source = vec![0u8; n];
    for z in 2..8 {
        for y in 2..8 {
            for x in 1..6 {
                source[geom.flat_index(z, y, x)] = 1;
            }
            for x in 9..14 {
                source[geom.flat_index(z, y, x)] = 1;
            }
        }
    }
    // Thin neck connecting them at (z=5, y=5, x=6..9)
    for x in 6..9 {
        source[geom.flat_index(5, 5, x)] = 1;
    }
    // Unseeded isolated island
    source[geom.flat_index(8, 8, 18)] = 1;

    let mut doc = jawshift::model::Document::new(
        geom.clone(),
        source.clone(),
        source.clone(),
        vec![0u8; n],
        vec![0u8; n],
        "bridge.nii.gz".into(),
    );
    doc.seeds[geom.flat_index(5, 5, 3)] = 2; // skull seed
    doc.seeds[geom.flat_index(5, 5, 11)] = 3; // mandible seed

    let separated = separate(&doc, None, None, &CancellationToken::new()).unwrap();
    assert_eq!(separated[geom.flat_index(5, 5, 3)], 2);
    assert_eq!(separated[geom.flat_index(5, 5, 11)], 3);
    // Unseeded island stays unassigned (1)
    assert_eq!(separated[geom.flat_index(8, 8, 18)], 1);

    // Barrier voxel stays unassigned and splits component cleanly
    doc.barriers[geom.flat_index(5, 5, 7)] = 1;
    let with_barrier = separate(&doc, None, None, &CancellationToken::new()).unwrap();
    assert_eq!(with_barrier[geom.flat_index(5, 5, 7)], 1);
    assert_eq!(with_barrier[geom.flat_index(5, 5, 6)], 2);
    assert_eq!(with_barrier[geom.flat_index(5, 5, 8)], 3);

    // ROI preserves outside accepted labels
    doc.anatomy = std::sync::Arc::new(with_barrier.clone());
    let roi = VoxelRoi {
        z: 0..10,
        y: 0..10,
        x: 9..15,
    };
    let roi_result = separate(&doc, Some(roi), None, &CancellationToken::new()).unwrap();
    assert_eq!(roi_result[geom.flat_index(5, 5, 3)], 2);
    assert_eq!(roi_result[geom.flat_index(5, 5, 11)], 3);
}

#[test]
fn component_indices_is_face_connected() {
    let doc = common::make_document();
    let indices = component_indices(&doc, [10.0, 10.0, 10.0]).unwrap();
    // Single connected block 18*16*16 = 4608 voxels
    assert_eq!(indices.len(), 18 * 16 * 16);
}

#[test]
fn cut_partition_matches_exact_point_predicates_and_checks_nesting() {
    let mut doc = common::make_document();
    doc.scenario_mut().cut_ids = vec![CutId::Lefort1, CutId::Bsso, CutId::Genio];
    let frags = build_fragments(&mut doc, false, None, &CancellationToken::new()).unwrap();

    // Sample points across skull, maxilla, mandible, proximal, chin
    let samples = [
        [12.0, 12.0, 17.0], // fixed skull (1)
        [12.0, 12.0, 10.0], // maxilla (2)
        [12.0, 10.0, 5.0],  // distal mandible (5)
        [12.0, 18.0, 5.0],  // chin (6)
    ];
    let expected: Vec<u8> = samples
        .iter()
        .map(|&p| {
            let idx = doc
                .geometry
                .world_to_index(doc.plan_to_world(DVec3::from_array(p)));
            frags[doc.geometry.flat_index(
                idx.z.round() as usize,
                idx.y.round() as usize,
                idx.x.round() as usize,
            )]
        })
        .collect();
    let actual = fragment_labels_at_points(&doc, &samples).unwrap();
    assert_eq!(actual, expected);
    assert_eq!(actual[0], 1);
    assert_eq!(actual[1], 2);
    assert_eq!(actual[3], 6);

    // Same-level Le Fort variants must be rejected
    doc.scenario_mut().cut_ids = vec![CutId::Lefort2, CutId::ModifiedLefort2];
    assert!(doc.upper_cuts().is_err());
}

#[test]
fn motion_pitch_pivot_and_inheritance_hierarchy() {
    let mut m = Motion {
        translation: [1.0, 2.0, 3.0],
        angles: [10.0, 0.0, 0.0],
        pivot: [0.0; 3],
        pivot_set: false,
    };
    // Rotation without pivot fails
    assert!(motion_matrix(&m).is_err());

    // Positive 90° pitch rotates +A (0, 1, 0) toward +S (0, 0, 1) around pivot
    m.translation = [0.0; 3];
    m.angles = [90.0, 0.0, 0.0];
    m.pivot = [0.0, 10.0, 0.0];
    m.pivot_set = true;
    let mat = motion_matrix(&m).unwrap();
    let moved = mat.transform_point3(DVec3::new(0.0, 11.0, 0.0));
    assert!(slice_approx_eq(
        &moved.to_array(),
        &[0.0, 10.0, 1.0],
        1e-6,
        1e-6
    ));

    // Verify nested upper-jaw + mandible + chin inheritance and proximal independence
    let mut doc = common::make_document();
    doc.scenario_mut().cut_ids = vec![CutId::Lefort3, CutId::Lefort1, CutId::Bsso, CutId::Genio];
    doc.scenario_mut()
        .motions
        .get_mut(&MotionTarget::Linked)
        .unwrap()
        .translation = [1.0, 0.0, 0.0];
    doc.scenario_mut()
        .motions
        .get_mut(&MotionTarget::Lefort3)
        .unwrap()
        .translation = [0.0, 2.0, 0.0];
    doc.scenario_mut()
        .motions
        .get_mut(&MotionTarget::Lefort1)
        .unwrap()
        .translation = [0.0, 3.0, 0.0];
    doc.scenario_mut()
        .motions
        .get_mut(&MotionTarget::Mandible)
        .unwrap()
        .translation = [0.0, 4.0, 0.0];
    doc.scenario_mut()
        .motions
        .get_mut(&MotionTarget::Chin)
        .unwrap()
        .translation = [0.0, 0.0, 5.0];
    {
        let lp = doc
            .scenario_mut()
            .proximal_rotations
            .get_mut(&ProximalId::Left)
            .unwrap();
        lp.pivot = [5.0, 5.0, 5.0];
        lp.pivot_set = true;
        lp.angles = [15.0, 0.0, 0.0];
    }

    let transforms = fragment_transforms(&doc).unwrap();
    let labels = doc.fragment_labels().unwrap();

    // Check planning displacement of a point on each fragment
    let disp = |label: u8, p: DVec3| {
        let w = doc.plan_to_world(p);
        doc.world_to_plan(transforms[&label].transform_point3(w)) - p
    };
    let origin = DVec3::new(5.0, 5.0, 5.0);
    // Midface (lefort3) gets linked + lefort3 = (1, 2, 0)
    assert!(slice_approx_eq(
        &disp(labels["upper:lefort3"], origin).to_array(),
        &[1.0, 2.0, 0.0],
        1e-6,
        1e-6
    ));
    // Maxilla (lefort1) gets linked + lefort3 + lefort1 = (1, 5, 0)
    assert!(slice_approx_eq(
        &disp(labels["upper:lefort1"], origin).to_array(),
        &[1.0, 5.0, 0.0],
        1e-6,
        1e-6
    ));
    // Chin (6) gets linked + mandible + chin = (1, 4, 5)
    assert!(slice_approx_eq(
        &disp(6, origin).to_array(),
        &[1.0, 4.0, 5.0],
        1e-6,
        1e-6
    ));
    // Left proximal (3) rotates about (5,5,5) with ZERO translation & ZERO linked inheritance
    assert!(slice_approx_eq(
        &disp(3, origin).to_array(),
        &[0.0, 0.0, 0.0],
        1e-6,
        1e-6
    ));
}
