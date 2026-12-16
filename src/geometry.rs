//! Physical LPS geometry, rigid planning frames, and Euler rotation helpers.

use glam::{DMat3, DMat4, DVec3};
use serde::{Deserialize, Serialize};

use crate::error::{JawShiftError, Result, checked_voxel_count};

/// Default planning frame: converts DICOM LPS millimetres to planning RAS millimetres.
pub fn default_planning_frame() -> DMat4 {
    DMat4::from_diagonal(glam::DVec4::new(-1.0, -1.0, 1.0, 1.0))
}

/// Physical grid geometry in DICOM LPS millimetres.
///
/// `shape` is stored in ZYX order `[nz, ny, nx]` matching flat array layout `(z * ny + y) * nx + x`.
/// `spacing`, `origin`, and row-major 3×3 `direction` follow XYZ voxel index order.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Geometry {
    pub shape: [usize; 3],
    pub spacing: [f64; 3],
    pub origin: [f64; 3],
    pub direction: [f64; 9],
}

impl Geometry {
    pub fn new(
        shape: [usize; 3],
        spacing: [f64; 3],
        origin: [f64; 3],
        direction: [f64; 9],
    ) -> Result<Self> {
        let geometry = Self {
            shape,
            spacing,
            origin,
            direction,
        };
        geometry.validate()?;
        Ok(geometry)
    }

    pub fn validate(&self) -> Result<()> {
        checked_voxel_count(self.shape)?;
        if !self.spacing.iter().all(|v| v.is_finite() && *v > 0.0)
            || !self.origin.iter().all(|v| v.is_finite())
            || !self.direction.iter().all(|v| v.is_finite())
        {
            return Err(JawShiftError::validation(
                "The input has invalid physical geometry.",
            ));
        }
        let dir = self.direction_mat3();
        let gram = dir.transpose() * dir;
        if !mat3_approx_eq(gram, DMat3::IDENTITY, 1e-5) {
            return Err(JawShiftError::validation(
                "Spacing must be positive and image directions must be orthonormal.",
            ));
        }
        Ok(())
    }

    pub fn direction_mat3(&self) -> DMat3 {
        mat3_from_row_major(self.direction)
    }

    /// 4×4 affine mapping XYZ voxel indices to physical LPS millimetres.
    pub fn affine(&self) -> DMat4 {
        let dir = self.direction_mat3();
        let scaled = DMat3::from_cols(
            dir.x_axis * self.spacing[0],
            dir.y_axis * self.spacing[1],
            dir.z_axis * self.spacing[2],
        );
        DMat4::from_cols(
            scaled.x_axis.extend(0.0),
            scaled.y_axis.extend(0.0),
            scaled.z_axis.extend(0.0),
            DVec3::from_array(self.origin).extend(1.0),
        )
    }

    pub fn inverse_affine(&self) -> DMat4 {
        self.affine().inverse()
    }

    pub fn index_to_world(&self, xyz: DVec3) -> DVec3 {
        self.affine().transform_point3(xyz)
    }

    pub fn world_to_index(&self, lps: DVec3) -> DVec3 {
        self.inverse_affine().transform_point3(lps)
    }

    pub fn voxel_count(&self) -> usize {
        self.shape[0] * self.shape[1] * self.shape[2]
    }

    pub fn min_spacing(&self) -> f64 {
        self.spacing[0].min(self.spacing[1]).min(self.spacing[2])
    }

    #[inline]
    pub fn flat_index(&self, z: usize, y: usize, x: usize) -> usize {
        (z * self.shape[1] + y) * self.shape[2] + x
    }

    #[inline]
    pub fn unravel(&self, flat: usize) -> (usize, usize, usize) {
        let nx = self.shape[2];
        let ny = self.shape[1];
        let x = flat % nx;
        let rem = flat / nx;
        let y = rem % ny;
        let z = rem / ny;
        (z, y, x)
    }

    /// Physical LPS axis-aligned bounding box of all voxel half-extents `[-0.5, n - 0.5]`.
    pub fn world_bounds(&self) -> (DVec3, DVec3) {
        let affine = self.affine();
        let mut low = DVec3::splat(f64::INFINITY);
        let mut high = DVec3::splat(f64::NEG_INFINITY);
        let dims = [
            self.shape[2] as f64,
            self.shape[1] as f64,
            self.shape[0] as f64,
        ];
        for &x in &[-0.5, dims[0] - 0.5] {
            for &y in &[-0.5, dims[1] - 0.5] {
                for &z in &[-0.5, dims[2] - 0.5] {
                    let world = affine.transform_point3(DVec3::new(x, y, z));
                    low = low.min(world);
                    high = high.max(world);
                }
            }
        }
        (low, high)
    }

    /// Checks whether another geometry matches within NIfTI float32 header tolerances.
    pub fn approx_eq(&self, other: &Self) -> bool {
        self.shape == other.shape
            && slice_approx_eq(&self.spacing, &other.spacing, 1e-6, 1e-4)
            && slice_approx_eq(&self.origin, &other.origin, 1e-6, 1e-4)
            && slice_approx_eq(&self.direction, &other.direction, 1e-6, 1e-4)
    }
}

/// Validates that a 3-element vector contains finite numbers.
pub fn validate_vec3(value: [f64; 3], name: &str) -> Result<[f64; 3]> {
    if value.iter().all(|v| v.is_finite()) {
        Ok(value)
    } else {
        Err(JawShiftError::validation(format!(
            "{name} must contain three finite coordinates."
        )))
    }
}

/// Validates a finite, right-handed rigid 4×4 planning frame transform.
pub fn validate_frame(frame: &DMat4) -> Result<()> {
    let rows = mat4_to_row_major(*frame);
    if !rows.iter().flatten().all(|v| v.is_finite()) {
        return Err(JawShiftError::validation(
            "Planning frame must be a finite, right-handed rigid transform.",
        ));
    }
    let expected_bottom = [0.0, 0.0, 0.0, 1.0];
    if !slice_approx_eq(&rows[3], &expected_bottom, 1e-5, 1e-8) {
        return Err(JawShiftError::validation(
            "Planning frame must be a finite, right-handed rigid transform.",
        ));
    }
    let rot = mat3_from_mat4(*frame);
    let gram = rot.transpose() * rot;
    let det = rot.determinant();
    if !mat3_approx_eq(gram, DMat3::IDENTITY, 1e-6) || (det - 1.0).abs() > 1e-5 {
        return Err(JawShiftError::validation(
            "Planning frame must be a finite, right-handed rigid transform.",
        ));
    }
    Ok(())
}

/// Extrinsic XYZ Euler rotation `Rz(yaw) * Ry(roll) * Rx(pitch)` from degrees.
pub fn euler_xyz_to_mat3(angles_deg: [f64; 3]) -> DMat3 {
    let pitch = angles_deg[0].to_radians();
    let roll = angles_deg[1].to_radians();
    let yaw = angles_deg[2].to_radians();
    let (sx, cx) = pitch.sin_cos();
    let (sy, cy) = roll.sin_cos();
    let (sz, cz) = yaw.sin_cos();
    let rx = mat3_from_row_major([1.0, 0.0, 0.0, 0.0, cx, -sx, 0.0, sx, cx]);
    let ry = mat3_from_row_major([cy, 0.0, sy, 0.0, 1.0, 0.0, -sy, 0.0, cy]);
    let rz = mat3_from_row_major([cz, -sz, 0.0, sz, cz, 0.0, 0.0, 0.0, 1.0]);
    rz * ry * rx
}

/// Inverse of `euler_xyz_to_mat3`, returning `[pitch, roll, yaw]` in degrees.
pub fn mat3_to_euler_xyz(m: DMat3) -> [f64; 3] {
    let m20 = mat3_elem(m, 2, 0);
    let roll = (-m20).clamp(-1.0, 1.0).asin();
    let (pitch, yaw) = if roll.cos().abs() > 1e-10 {
        (
            mat3_elem(m, 2, 1).atan2(mat3_elem(m, 2, 2)),
            mat3_elem(m, 1, 0).atan2(mat3_elem(m, 0, 0)),
        )
    } else {
        (0.0, (-mat3_elem(m, 0, 1)).atan2(mat3_elem(m, 1, 1)))
    };
    [pitch.to_degrees(), roll.to_degrees(), yaw.to_degrees()]
}

/// Builds a head planning frame from Euler `[pitch, roll, yaw]` degrees relative to LPS→RAS.
pub fn frame_from_euler_deg(angles_deg: [f64; 3]) -> DMat4 {
    let flip = DMat3::from_diagonal(DVec3::new(-1.0, -1.0, 1.0));
    let rot = euler_xyz_to_mat3(angles_deg) * flip;
    DMat4::from_cols(
        rot.x_axis.extend(0.0),
        rot.y_axis.extend(0.0),
        rot.z_axis.extend(0.0),
        glam::DVec4::W,
    )
}

/// Extracts head reference frame Euler angles `[pitch, roll, yaw]` in degrees.
pub fn frame_to_euler_deg(frame: &DMat4) -> [f64; 3] {
    let flip = DMat3::from_diagonal(DVec3::new(-1.0, -1.0, 1.0));
    let rot = mat3_from_mat4(*frame) * flip;
    mat3_to_euler_xyz(rot)
}

#[inline]
pub fn mat3_elem(m: DMat3, row: usize, col: usize) -> f64 {
    m.col(col)[row]
}

pub fn mat3_from_row_major(r: [f64; 9]) -> DMat3 {
    DMat3::from_cols(
        DVec3::new(r[0], r[3], r[6]),
        DVec3::new(r[1], r[4], r[7]),
        DVec3::new(r[2], r[5], r[8]),
    )
}

pub fn mat3_to_row_major(m: DMat3) -> [f64; 9] {
    [
        m.x_axis.x, m.y_axis.x, m.z_axis.x, m.x_axis.y, m.y_axis.y, m.z_axis.y, m.x_axis.z,
        m.y_axis.z, m.z_axis.z,
    ]
}

pub fn mat3_from_mat4(m: DMat4) -> DMat3 {
    DMat3::from_cols(
        m.x_axis.truncate(),
        m.y_axis.truncate(),
        m.z_axis.truncate(),
    )
}

pub fn mat4_from_row_major(rows: [[f64; 4]; 4]) -> DMat4 {
    DMat4::from_cols_array_2d(&[
        [rows[0][0], rows[1][0], rows[2][0], rows[3][0]],
        [rows[0][1], rows[1][1], rows[2][1], rows[3][1]],
        [rows[0][2], rows[1][2], rows[2][2], rows[3][2]],
        [rows[0][3], rows[1][3], rows[2][3], rows[3][3]],
    ])
}

pub fn mat4_to_row_major(m: DMat4) -> [[f64; 4]; 4] {
    let c = m.to_cols_array_2d();
    [
        [c[0][0], c[1][0], c[2][0], c[3][0]],
        [c[0][1], c[1][1], c[2][1], c[3][1]],
        [c[0][2], c[1][2], c[2][2], c[3][2]],
        [c[0][3], c[1][3], c[2][3], c[3][3]],
    ]
}

pub fn mat3_approx_eq(a: DMat3, b: DMat3, atol: f64) -> bool {
    let ar = mat3_to_row_major(a);
    let br = mat3_to_row_major(b);
    ar.iter().zip(br.iter()).all(|(x, y)| (x - y).abs() <= atol)
}

pub fn slice_approx_eq(a: &[f64], b: &[f64], rtol: f64, atol: f64) -> bool {
    a.len() == b.len()
        && a.iter()
            .zip(b.iter())
            .all(|(&x, &y)| (x - y).abs() <= atol + rtol * y.abs())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn euler_xyz_round_trip() {
        let angles = [12.5, -8.25, 24.0];
        let mat = euler_xyz_to_mat3(angles);
        let recovered = mat3_to_euler_xyz(mat);
        assert!(slice_approx_eq(&angles, &recovered, 1e-9, 1e-9));
    }

    #[test]
    fn frame_euler_round_trip() {
        let angles = [-15.0, 7.5, 33.0];
        let frame = frame_from_euler_deg(angles);
        validate_frame(&frame).unwrap();
        let recovered = frame_to_euler_deg(&frame);
        assert!(slice_approx_eq(&angles, &recovered, 1e-9, 1e-9));
    }
}
