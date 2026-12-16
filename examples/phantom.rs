//! Generates a synthetic 3D binary skull + mandible NIfTI volume for testing and CI smoke checks.

use std::path::PathBuf;

use jawshift::{geometry::Geometry, nifti::write_u8_nifti_gz};

fn main() {
    let mut args = std::env::args().skip(1);
    let out = PathBuf::from(
        args.next()
            .unwrap_or_else(|| "/tmp/jawshift-phantom.nii.gz".into()),
    );
    let size: usize = args.next().and_then(|s| s.parse().ok()).unwrap_or(64);
    let shape = [size, size, size];
    let spacing = [160.0 / size as f64; 3];
    let origin = [-80.0, -80.0, -80.0];
    let direction = [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0];
    let geom = Geometry::new(shape, spacing, origin, direction).expect("valid geometry");
    let mut data = vec![0u8; geom.voxel_count()];

    let size_f = size as f64;
    let mid = size_f * 0.5;
    let r_outer = size_f * 0.34;
    let r_inner = size_f * 0.27;
    for z in 0..size {
        let dz = z as f64 - mid;
        for y in 0..size {
            let dy = y as f64 - mid;
            for x in 0..size {
                let dx = x as f64 - mid;
                let r = (dx * dx + dy * dy + dz * dz).sqrt();
                // Upper skull shell + maxilla block
                let upper_shell = dz >= -size_f * 0.06 && r <= r_outer && r >= r_inner;
                let maxilla = dz >= -size_f * 0.14
                    && dz <= -size_f * 0.02
                    && dy <= -size_f * 0.05
                    && dy >= -size_f * 0.30
                    && dx.abs() <= size_f * 0.22;
                // Mandible U-arch + rami
                let jaw_r = (dx * dx + (dy + size_f * 0.05).powi(2)).sqrt();
                let mandible_body = dz <= -size_f * 0.18
                    && dz >= -size_f * 0.32
                    && dy <= size_f * 0.04
                    && jaw_r <= size_f * 0.26
                    && jaw_r >= size_f * 0.18;
                let ramus = dz >= -size_f * 0.26
                    && dz <= -size_f * 0.02
                    && dy >= -size_f * 0.02
                    && dy <= size_f * 0.10
                    && dx.abs() >= size_f * 0.18
                    && dx.abs() <= size_f * 0.25;
                if upper_shell || maxilla || mandible_body || ramus {
                    data[geom.flat_index(z, y, x)] = 1;
                }
            }
        }
    }

    if let Some(parent) = out.parent()
        && !parent.as_os_str().is_empty()
    {
        std::fs::create_dir_all(parent).expect("create output parent");
    }
    write_u8_nifti_gz(&out, &data, &geom).expect("write phantom nifti");
    println!("Wrote synthetic phantom to {}", out.display());
}
