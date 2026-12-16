//! Surface extraction, topology-preserving QEM decimation, BVH ray picking, and surface cache tests.

use std::collections::BTreeMap;

use glam::{DMat4, DVec3};
use jawshift::{
    bvh::{Bvh, pick_scene},
    error::CancellationToken,
    geometry::Geometry,
    surface_cache::{read_meshes_binary, write_meshes_binary},
    surfaces::{decimate_mesh, make_surfaces},
};

#[test]
fn surface_nets_handles_boundary_objects_and_reflected_winding() {
    for reflected in [false, true] {
        let dir = if reflected {
            [-1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0]
        } else {
            [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0]
        };
        let geom = Geometry::new([8, 8, 8], [1.0; 3], [0.0; 3], dir).unwrap();
        let mut labels = vec![0u8; geom.voxel_count()];
        // Touch volume boundary z=0..4, y=0..4, x=0..4
        for z in 0..4 {
            for y in 0..4 {
                for x in 0..4 {
                    labels[geom.flat_index(z, y, x)] = 2;
                }
            }
        }
        let meshes = make_surfaces(&labels, &geom, None, &CancellationToken::new()).unwrap();
        let mesh = &meshes[&2];
        mesh.validate().unwrap();

        // Signed volume of a closed outward-wound mesh must be positive
        let mut signed_vol = 0.0f64;
        for &f in &mesh.faces {
            let a = DVec3::from_array(mesh.vertices[f[0] as usize].map(f64::from));
            let b = DVec3::from_array(mesh.vertices[f[1] as usize].map(f64::from));
            let c = DVec3::from_array(mesh.vertices[f[2] as usize].map(f64::from));
            signed_vol += a.dot(b.cross(c)) / 6.0;
        }
        assert!(
            signed_vol > 20.0,
            "expected positive outward volume for reflected={reflected}, got {signed_vol}"
        );
    }
}

#[test]
fn qem_decimation_reduces_triangles_within_error_budget() {
    let geom = Geometry::new(
        [28, 28, 28],
        [1.0; 3],
        [0.0; 3],
        [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0],
    )
    .unwrap();
    let mut labels = vec![0u8; geom.voxel_count()];
    for z in 3..25 {
        for y in 3..25 {
            for x in 3..25 {
                let d = ((x as f64 - 14.0).powi(2)
                    + (y as f64 - 14.0).powi(2)
                    + (z as f64 - 14.0).powi(2))
                .sqrt();
                if d <= 9.5 {
                    labels[geom.flat_index(z, y, x)] = 1;
                }
            }
        }
    }
    let meshes = make_surfaces(&labels, &geom, None, &CancellationToken::new()).unwrap();
    let orig = &meshes[&1];
    assert!(orig.faces.len() > 800);

    let reduced = decimate_mesh(orig, 400, 0.35, &CancellationToken::new()).unwrap();
    reduced.validate().unwrap();
    assert!(reduced.faces.len() < orig.faces.len());
}

#[test]
fn bvh_pick_returns_exact_fragment_and_baseline_point() {
    let geom = Geometry::new(
        [12, 12, 12],
        [1.0; 3],
        [0.0; 3],
        [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0],
    )
    .unwrap();
    let mut labels = vec![0u8; geom.voxel_count()];
    for z in 3..9 {
        for y in 3..9 {
            for x in 3..9 {
                labels[geom.flat_index(z, y, x)] = 5;
            }
        }
    }
    let meshes = make_surfaces(&labels, &geom, None, &CancellationToken::new()).unwrap();
    let mut bvhs = BTreeMap::new();
    bvhs.insert(5, Bvh::build(&meshes[&5]));
    let mut transforms = BTreeMap::new();
    // Move fragment by +10 mm in X
    transforms.insert(5, DMat4::from_translation(DVec3::new(10.0, 0.0, 0.0)));

    let hit = pick_scene(
        &meshes,
        &bvhs,
        &transforms,
        |_| true,
        DVec3::new(15.5, 5.5, 30.0),
        DVec3::new(0.0, 0.0, -1.0),
    )
    .expect("should hit moved cube");
    assert_eq!(hit.label, 5);
    // Baseline X must be shifted back by -10 mm (~5.5)
    assert!((hit.baseline_lps.x - 5.5).abs() < 0.5);
    assert!((hit.world_lps.x - 15.5).abs() < 0.5);
}

#[test]
fn binary_mesh_cache_roundtrip_and_corruption_rejection() {
    let geom = Geometry::new(
        [8, 8, 8],
        [1.0; 3],
        [0.0; 3],
        [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0],
    )
    .unwrap();
    let mut labels = vec![0u8; geom.voxel_count()];
    for z in 2..6 {
        for y in 2..6 {
            for x in 2..6 {
                labels[geom.flat_index(z, y, x)] = 3;
            }
        }
    }
    let meshes = make_surfaces(&labels, &geom, None, &CancellationToken::new()).unwrap();
    let mut encoded = Vec::new();
    write_meshes_binary(&mut encoded, &meshes).unwrap();

    let decoded = read_meshes_binary(&encoded[..], 16 * 1024 * 1024).unwrap();
    assert_eq!(decoded, meshes);

    // Flip one byte -> checksum failure
    encoded[12] ^= 0xFF;
    assert!(read_meshes_binary(&encoded[..], 16 * 1024 * 1024).is_err());
}
