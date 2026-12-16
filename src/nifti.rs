//! Pure-Rust NIfTI-1 and NIfTI-2 reader/writer with SimpleITK-compatible LPS↔RAS geometry.

use std::{
    fs::File,
    io::{BufReader, BufWriter, Read, Write},
    path::Path,
};

use flate2::{Compression, read::GzDecoder, write::GzEncoder};
use glam::{DMat3, DVec3};

use crate::{
    error::{
        CancellationToken, JawShiftError, MEMORY_BUDGET, Progress, Result, checked_voxel_count,
        report,
    },
    geometry::{Geometry, mat3_approx_eq, mat3_elem, mat3_to_row_major},
};

const NIFTI_1_HEADER_SIZE: usize = 348;
const NIFTI_2_HEADER_SIZE: usize = 540;
const NIFTI_1_MAGIC: [u8; 4] = *b"n+1\0";
const NIFTI_2_MAGIC: [u8; 8] = [b'n', b'+', b'2', 0, 13, 10, 26, 10];
const CHUNK_BYTES: usize = 4 * 1024 * 1024;

#[derive(Clone, Copy, Debug)]
enum Endian {
    Little,
    Big,
}

impl Endian {
    fn i16(self, bytes: &[u8], offset: usize) -> i16 {
        let arr = [bytes[offset], bytes[offset + 1]];
        match self {
            Self::Little => i16::from_le_bytes(arr),
            Self::Big => i16::from_be_bytes(arr),
        }
    }

    fn u16(self, bytes: &[u8], offset: usize) -> u16 {
        let arr = [bytes[offset], bytes[offset + 1]];
        match self {
            Self::Little => u16::from_le_bytes(arr),
            Self::Big => u16::from_be_bytes(arr),
        }
    }

    fn i32(self, bytes: &[u8], offset: usize) -> i32 {
        let arr = [
            bytes[offset],
            bytes[offset + 1],
            bytes[offset + 2],
            bytes[offset + 3],
        ];
        match self {
            Self::Little => i32::from_le_bytes(arr),
            Self::Big => i32::from_be_bytes(arr),
        }
    }

    fn u32(self, bytes: &[u8], offset: usize) -> u32 {
        let arr = [
            bytes[offset],
            bytes[offset + 1],
            bytes[offset + 2],
            bytes[offset + 3],
        ];
        match self {
            Self::Little => u32::from_le_bytes(arr),
            Self::Big => u32::from_be_bytes(arr),
        }
    }

    fn i64(self, bytes: &[u8], offset: usize) -> i64 {
        let arr: [u8; 8] = bytes[offset..offset + 8].try_into().unwrap();
        match self {
            Self::Little => i64::from_le_bytes(arr),
            Self::Big => i64::from_be_bytes(arr),
        }
    }

    fn u64(self, bytes: &[u8], offset: usize) -> u64 {
        let arr: [u8; 8] = bytes[offset..offset + 8].try_into().unwrap();
        match self {
            Self::Little => u64::from_le_bytes(arr),
            Self::Big => u64::from_be_bytes(arr),
        }
    }

    fn f32(self, bytes: &[u8], offset: usize) -> f32 {
        let arr = [
            bytes[offset],
            bytes[offset + 1],
            bytes[offset + 2],
            bytes[offset + 3],
        ];
        match self {
            Self::Little => f32::from_le_bytes(arr),
            Self::Big => f32::from_be_bytes(arr),
        }
    }

    fn f64(self, bytes: &[u8], offset: usize) -> f64 {
        let arr: [u8; 8] = bytes[offset..offset + 8].try_into().unwrap();
        match self {
            Self::Little => f64::from_le_bytes(arr),
            Self::Big => f64::from_be_bytes(arr),
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ScalarType {
    U8,
    I8,
    U16,
    I16,
    U32,
    I32,
    U64,
    I64,
    F32,
    F64,
}

impl ScalarType {
    fn from_code(datatype: i16, bitpix: i16) -> Result<Self> {
        let (ty, expected_bits) = match datatype {
            2 => (Self::U8, 8),
            4 => (Self::I16, 16),
            8 => (Self::I32, 32),
            16 => (Self::F32, 32),
            64 => (Self::F64, 64),
            256 => (Self::I8, 8),
            512 => (Self::U16, 16),
            768 => (Self::U32, 32),
            1024 => (Self::I64, 64),
            1280 => (Self::U64, 64),
            _ => {
                return Err(JawShiftError::validation(
                    "The input must be a scalar real-valued binary bone mask.",
                ));
            }
        };
        if bitpix != expected_bits {
            return Err(JawShiftError::validation(format!(
                "Invalid NIfTI bitpix {bitpix} for datatype {datatype}."
            )));
        }
        Ok(ty)
    }

    const fn bytes(self) -> usize {
        match self {
            Self::U8 | Self::I8 => 1,
            Self::U16 | Self::I16 => 2,
            Self::U32 | Self::I32 | Self::F32 => 4,
            Self::U64 | Self::I64 | Self::F64 => 8,
        }
    }

    fn read_f64(self, bytes: &[u8], endian: Endian) -> f64 {
        match self {
            Self::U8 => f64::from(bytes[0]),
            Self::I8 => f64::from(i8::from_ne_bytes([bytes[0]])),
            Self::U16 => f64::from(endian.u16(bytes, 0)),
            Self::I16 => f64::from(endian.i16(bytes, 0)),
            Self::U32 => f64::from(endian.u32(bytes, 0)),
            Self::I32 => f64::from(endian.i32(bytes, 0)),
            Self::U64 => endian.u64(bytes, 0) as f64,
            Self::I64 => endian.i64(bytes, 0) as f64,
            Self::F32 => f64::from(endian.f32(bytes, 0)),
            Self::F64 => endian.f64(bytes, 0),
        }
    }
}

struct ParsedNifti {
    geometry: Geometry,
    scalar: ScalarType,
    endian: Endian,
    vox_offset: u64,
    scl_slope: f64,
    scl_inter: f64,
    header_size: usize,
}

fn parse_header<R: Read>(reader: &mut R) -> Result<ParsedNifti> {
    let mut size_bytes = [0u8; 4];
    reader
        .read_exact(&mut size_bytes)
        .map_err(|_| JawShiftError::validation("The NIfTI header is truncated or unreadable."))?;
    let le = i32::from_le_bytes(size_bytes);
    let be = i32::from_be_bytes(size_bytes);
    let (endian, header_size) = if le == NIFTI_1_HEADER_SIZE as i32 {
        (Endian::Little, NIFTI_1_HEADER_SIZE)
    } else if le == NIFTI_2_HEADER_SIZE as i32 {
        (Endian::Little, NIFTI_2_HEADER_SIZE)
    } else if be == NIFTI_1_HEADER_SIZE as i32 {
        (Endian::Big, NIFTI_1_HEADER_SIZE)
    } else if be == NIFTI_2_HEADER_SIZE as i32 {
        (Endian::Big, NIFTI_2_HEADER_SIZE)
    } else {
        return Err(JawShiftError::validation("Unrecognized NIfTI header size."));
    };

    let mut header = vec![0u8; header_size];
    header[..4].copy_from_slice(&size_bytes);
    reader
        .read_exact(&mut header[4..])
        .map_err(|_| JawShiftError::validation("The NIfTI header is truncated."))?;

    let (
        dims,
        pixdim,
        datatype,
        bitpix,
        vox_offset,
        scl_slope,
        scl_inter,
        qform_code,
        sform_code,
        quatern,
        qoffset,
        srow,
    ) = if header_size == NIFTI_1_HEADER_SIZE {
        if header[344..348] != NIFTI_1_MAGIC {
            return Err(JawShiftError::validation(
                "Import a single-file .nii or .nii.gz NIfTI volume.",
            ));
        }
        let dims = std::array::from_fn::<i64, 8, _>(|i| i64::from(endian.i16(&header, 40 + i * 2)));
        let datatype = endian.i16(&header, 70);
        let bitpix = endian.i16(&header, 72);
        let pixdim =
            std::array::from_fn::<f64, 8, _>(|i| f64::from(endian.f32(&header, 76 + i * 4)));
        let vox_offset_f = f64::from(endian.f32(&header, 108));
        if !vox_offset_f.is_finite() || vox_offset_f < NIFTI_1_HEADER_SIZE as f64 {
            return Err(JawShiftError::validation("Invalid NIfTI voxel offset."));
        }
        let scl_slope = f64::from(endian.f32(&header, 112));
        let scl_inter = f64::from(endian.f32(&header, 116));
        let qform_code = i32::from(endian.i16(&header, 252));
        let sform_code = i32::from(endian.i16(&header, 254));
        let quatern = [
            f64::from(endian.f32(&header, 256)),
            f64::from(endian.f32(&header, 260)),
            f64::from(endian.f32(&header, 264)),
        ];
        let qoffset = [
            f64::from(endian.f32(&header, 268)),
            f64::from(endian.f32(&header, 272)),
            f64::from(endian.f32(&header, 276)),
        ];
        let srow = [
            std::array::from_fn(|j| f64::from(endian.f32(&header, 280 + j * 4))),
            std::array::from_fn(|j| f64::from(endian.f32(&header, 296 + j * 4))),
            std::array::from_fn(|j| f64::from(endian.f32(&header, 312 + j * 4))),
        ];
        (
            dims,
            pixdim,
            datatype,
            bitpix,
            vox_offset_f.round() as u64,
            scl_slope,
            scl_inter,
            qform_code,
            sform_code,
            quatern,
            qoffset,
            srow,
        )
    } else {
        if header[4..12] != NIFTI_2_MAGIC {
            return Err(JawShiftError::validation(
                "Import a single-file .nii or .nii.gz NIfTI volume.",
            ));
        }
        let datatype = endian.i16(&header, 12);
        let bitpix = endian.i16(&header, 14);
        let dims = std::array::from_fn::<i64, 8, _>(|i| endian.i64(&header, 16 + i * 8));
        let pixdim = std::array::from_fn::<f64, 8, _>(|i| endian.f64(&header, 104 + i * 8));
        let vox_offset_i = endian.i64(&header, 168);
        if vox_offset_i < NIFTI_2_HEADER_SIZE as i64 {
            return Err(JawShiftError::validation("Invalid NIfTI-2 voxel offset."));
        }
        let scl_slope = endian.f64(&header, 176);
        let scl_inter = endian.f64(&header, 184);
        let qform_code = endian.i32(&header, 344);
        let sform_code = endian.i32(&header, 348);
        let quatern = [
            endian.f64(&header, 352),
            endian.f64(&header, 360),
            endian.f64(&header, 368),
        ];
        let qoffset = [
            endian.f64(&header, 376),
            endian.f64(&header, 384),
            endian.f64(&header, 392),
        ];
        let srow = [
            std::array::from_fn(|j| endian.f64(&header, 400 + j * 8)),
            std::array::from_fn(|j| endian.f64(&header, 432 + j * 8)),
            std::array::from_fn(|j| endian.f64(&header, 464 + j * 8)),
        ];
        (
            dims,
            pixdim,
            datatype,
            bitpix,
            vox_offset_i as u64,
            scl_slope,
            scl_inter,
            qform_code,
            sform_code,
            quatern,
            qoffset,
            srow,
        )
    };

    if !scl_slope.is_finite() || !scl_inter.is_finite() {
        return Err(JawShiftError::validation(
            "The input has nonfinite NIfTI intensity scaling.",
        ));
    }

    let ndim = dims[0];
    let trailing_scalar = (4..=7).all(|axis| axis as i64 > ndim || dims[axis] <= 1);
    if !(3..=7).contains(&ndim) || !trailing_scalar || dims[1] <= 0 || dims[2] <= 0 || dims[3] <= 0
    {
        return Err(JawShiftError::validation(
            "The input must be one scalar three-dimensional NIfTI volume.",
        ));
    }
    let nx = usize::try_from(dims[1])
        .map_err(|_| JawShiftError::validation("Volume dimensions are too large."))?;
    let ny = usize::try_from(dims[2])
        .map_err(|_| JawShiftError::validation("Volume dimensions are too large."))?;
    let nz = usize::try_from(dims[3])
        .map_err(|_| JawShiftError::validation("Volume dimensions are too large."))?;
    let shape = [nz, ny, nx];
    checked_voxel_count(shape)?;

    let scalar = ScalarType::from_code(datatype, bitpix)?;

    // Build RAS+ affine from sform (if orthogonal and sform_code > 0), else qform, else pixdim.
    let ras_affine = choose_ras_affine(sform_code, srow, qform_code, quatern, qoffset, pixdim)?;
    let geometry = geometry_from_ras_affine(shape, ras_affine)?;

    Ok(ParsedNifti {
        geometry,
        scalar,
        endian,
        vox_offset,
        scl_slope,
        scl_inter,
        header_size,
    })
}

fn choose_ras_affine(
    sform_code: i32,
    srow: [[f64; 4]; 3],
    qform_code: i32,
    quatern: [f64; 3],
    qoffset: [f64; 3],
    pixdim: [f64; 8],
) -> Result<[[f64; 4]; 3]> {
    if sform_code > 0 && is_orthogonal_affine(srow) {
        return Ok(srow);
    }
    if qform_code > 0
        && let Some(qmat) = quaternion_to_ras(quatern, qoffset, pixdim)
    {
        return Ok(qmat);
    }
    if sform_code > 0 {
        return Err(JawShiftError::validation(
            "The input has invalid physical geometry.",
        ));
    }
    let sx = if pixdim[1].is_finite() && pixdim[1] > 0.0 {
        pixdim[1]
    } else {
        1.0
    };
    let sy = if pixdim[2].is_finite() && pixdim[2] > 0.0 {
        pixdim[2]
    } else {
        1.0
    };
    let sz = if pixdim[3].is_finite() && pixdim[3] > 0.0 {
        pixdim[3]
    } else {
        1.0
    };
    Ok([
        [sx, 0.0, 0.0, 0.0],
        [0.0, sy, 0.0, 0.0],
        [0.0, 0.0, sz, 0.0],
    ])
}

fn is_orthogonal_affine(rows: [[f64; 4]; 3]) -> bool {
    if !rows.iter().flatten().all(|v| v.is_finite()) {
        return false;
    }
    let cols = [
        DVec3::new(rows[0][0], rows[1][0], rows[2][0]),
        DVec3::new(rows[0][1], rows[1][1], rows[2][1]),
        DVec3::new(rows[0][2], rows[1][2], rows[2][2]),
    ];
    let lengths = cols.map(|c| c.length());
    if lengths.iter().any(|&l| !l.is_finite() || l <= 1e-9) {
        return false;
    }
    let dir = DMat3::from_cols(
        cols[0] / lengths[0],
        cols[1] / lengths[1],
        cols[2] / lengths[2],
    );
    mat3_approx_eq(dir.transpose() * dir, DMat3::IDENTITY, 1e-4)
}

fn quaternion_to_ras(
    quatern: [f64; 3],
    qoffset: [f64; 3],
    pixdim: [f64; 8],
) -> Option<[[f64; 4]; 3]> {
    let [mut b, mut c, mut d] = quatern;
    if !quatern.iter().chain(qoffset.iter()).all(|v| v.is_finite()) {
        return None;
    }
    let sq_sum = b * b + c * c + d * d;
    let a = if 1.0 - sq_sum < 1e-7 {
        let len = sq_sum.sqrt();
        if !len.is_finite() || len <= 0.0 {
            return None;
        }
        b /= len;
        c /= len;
        d /= len;
        0.0
    } else {
        (1.0 - sq_sum).sqrt()
    };
    let dx = pixdim[1];
    let dy = pixdim[2];
    let dz = pixdim[3];
    if ![dx, dy, dz].iter().all(|v| v.is_finite() && *v > 0.0) {
        return None;
    }
    let qfac = if pixdim[0] < 0.0 { -1.0 } else { 1.0 };
    let aa = a * a;
    let bb = b * b;
    let cc = c * c;
    let dd = d * d;
    Some([
        [
            (aa + bb - cc - dd) * dx,
            2.0 * (b * c - a * d) * dy,
            2.0 * (b * d + a * c) * dz * qfac,
            qoffset[0],
        ],
        [
            2.0 * (b * c + a * d) * dx,
            (aa + cc - bb - dd) * dy,
            2.0 * (c * d - a * b) * dz * qfac,
            qoffset[1],
        ],
        [
            2.0 * (b * d - a * c) * dx,
            2.0 * (c * d + a * b) * dy,
            (aa + dd - cc - bb) * dz * qfac,
            qoffset[2],
        ],
    ])
}

/// Converts a NIfTI RAS+ affine to a DICOM LPS+ `Geometry` (`A_lps = diag(-1, -1, 1) * A_ras`).
fn geometry_from_ras_affine(shape: [usize; 3], ras: [[f64; 4]; 3]) -> Result<Geometry> {
    let lps = [
        [-ras[0][0], -ras[0][1], -ras[0][2], -ras[0][3]],
        [-ras[1][0], -ras[1][1], -ras[1][2], -ras[1][3]],
        [ras[2][0], ras[2][1], ras[2][2], ras[2][3]],
    ];
    let cols = [
        DVec3::new(lps[0][0], lps[1][0], lps[2][0]),
        DVec3::new(lps[0][1], lps[1][1], lps[2][1]),
        DVec3::new(lps[0][2], lps[1][2], lps[2][2]),
    ];
    let spacing = [cols[0].length(), cols[1].length(), cols[2].length()];
    if spacing.iter().any(|&s| !s.is_finite() || s <= 0.0) {
        return Err(JawShiftError::validation(
            "The input has invalid physical geometry.",
        ));
    }
    let dir = DMat3::from_cols(
        cols[0] / spacing[0],
        cols[1] / spacing[1],
        cols[2] / spacing[2],
    );
    let origin = [lps[0][3], lps[1][3], lps[2][3]];
    Geometry::new(shape, spacing, origin, mat3_to_row_major(dir))
}

fn skip_to_payload<R: Read>(reader: &mut R, already_read: usize, vox_offset: u64) -> Result<()> {
    let skip = vox_offset
        .checked_sub(already_read as u64)
        .ok_or_else(|| JawShiftError::validation("Invalid NIfTI voxel offset."))?;
    let mut remaining = skip;
    let mut scratch = [0u8; 4096];
    while remaining > 0 {
        let take = (remaining as usize).min(scratch.len());
        reader.read_exact(&mut scratch[..take]).map_err(|_| {
            JawShiftError::validation("The NIfTI header/extension payload is truncated.")
        })?;
        remaining -= take as u64;
    }
    Ok(())
}

fn read_binary_from_reader<R: Read>(
    reader: &mut R,
    progress: Progress<'_>,
    cancel: &CancellationToken,
) -> Result<(Geometry, Vec<u8>)> {
    report(progress, 0.05, "Reading binary bone volume");
    let parsed = parse_header(reader)?;
    let count = parsed.geometry.voxel_count();
    if (count as u64).saturating_mul(12) > MEMORY_BUDGET {
        return Err(JawShiftError::memory(
            "This volume exceeds the 16 GiB memory budget. Crop it before import.",
        ));
    }
    skip_to_payload(reader, parsed.header_size, parsed.vox_offset)?;

    let item_size = parsed.scalar.bytes();
    let use_scaling =
        parsed.scl_slope != 0.0 && (parsed.scl_slope != 1.0 || parsed.scl_inter != 0.0);
    let mut output = vec![0u8; count];
    let mut has_bone = false;
    let chunk_voxels = (CHUNK_BYTES / item_size).max(1);
    let mut buf = vec![0u8; chunk_voxels * item_size];

    let mut offset = 0usize;
    while offset < count {
        cancel.check()?;
        let take = (count - offset).min(chunk_voxels);
        let slice = &mut buf[..take * item_size];
        reader
            .read_exact(slice)
            .map_err(|_| JawShiftError::validation("The NIfTI voxel payload is truncated."))?;

        if parsed.scalar == ScalarType::U8 && !use_scaling {
            for (dst, &byte) in output[offset..offset + take].iter_mut().zip(slice.iter()) {
                match byte {
                    0 => *dst = 0,
                    1 => {
                        *dst = 1;
                        has_bone = true;
                    }
                    _ => {
                        return Err(JawShiftError::validation(
                            "The input must contain only background 0 and bone 1. \
                             Convert the intensity scan or labeled volume to a binary bone mask first.",
                        ));
                    }
                }
            }
        } else {
            for (i, dst) in output[offset..offset + take].iter_mut().enumerate() {
                let raw = parsed
                    .scalar
                    .read_f64(&slice[i * item_size..(i + 1) * item_size], parsed.endian);
                if !raw.is_finite() {
                    return Err(JawShiftError::validation(
                        "The input must contain only background 0 and bone 1; nonfinite voxels are invalid.",
                    ));
                }
                let value = if use_scaling {
                    raw * parsed.scl_slope + parsed.scl_inter
                } else {
                    raw
                };
                if value == 0.0 {
                    *dst = 0;
                } else if value == 1.0 {
                    *dst = 1;
                    has_bone = true;
                } else {
                    return Err(JawShiftError::validation(
                        "The input must contain only background 0 and bone 1. \
                         Convert the intensity scan or labeled volume to a binary bone mask first.",
                    ));
                }
            }
        }

        offset += take;
        report(
            progress,
            0.05 + 0.90 * (offset as f32 / count.max(1) as f32),
            "Reading binary bone volume",
        );
    }

    if !has_bone {
        return Err(JawShiftError::validation("The bone mask is empty."));
    }
    Ok((parsed.geometry, output))
}

/// Reads a strictly 0/1 3D NIfTI volume (`.nii` or `.nii.gz`) without resampling its grid.
pub fn read_binary_nifti(
    path: &Path,
    progress: Progress<'_>,
    cancel: &CancellationToken,
) -> Result<(Geometry, Vec<u8>)> {
    let lower = path
        .file_name()
        .and_then(|n| n.to_str())
        .unwrap_or("")
        .to_ascii_lowercase();
    if !lower.ends_with(".nii") && !lower.ends_with(".nii.gz") {
        return Err(JawShiftError::validation(
            "Import a binary bone mask in .nii or .nii.gz format.",
        ));
    }
    let file = BufReader::new(File::open(path)?);
    if lower.ends_with(".gz") {
        let mut decoder = GzDecoder::new(file);
        read_binary_from_reader(&mut decoder, progress, cancel)
    } else {
        let mut reader = file;
        read_binary_from_reader(&mut reader, progress, cancel)
    }
}

/// Reads a gzipped `uint8` NIfTI volume from any reader and verifies exact geometry match.
pub fn read_u8_nifti_gz_from_reader<R: Read>(
    reader: R,
    expected: &Geometry,
    label: &str,
) -> Result<Vec<u8>> {
    let mut decoder = GzDecoder::new(reader);
    let parsed = parse_header(&mut decoder)?;
    if parsed.scalar != ScalarType::U8
        || parsed.geometry.shape != expected.shape
        || (parsed.scl_slope != 0.0 && (parsed.scl_slope != 1.0 || parsed.scl_inter != 0.0))
    {
        return Err(JawShiftError::validation(format!(
            "{label} has unexpected dimensions or pixel type."
        )));
    }
    if !parsed.geometry.approx_eq(expected) {
        return Err(JawShiftError::validation(format!(
            "{label} geometry does not match project metadata."
        )));
    }
    skip_to_payload(&mut decoder, parsed.header_size, parsed.vox_offset)?;
    let count = expected.voxel_count();
    let mut data = vec![0u8; count];
    decoder
        .read_exact(&mut data)
        .map_err(|_| JawShiftError::validation(format!("{label} voxel payload is truncated.")))?;
    Ok(data)
}

/// Encodes a `uint8` volume into a gzipped NIfTI-1 file on disk.
pub fn write_u8_nifti_gz(path: &Path, data: &[u8], geometry: &Geometry) -> Result<()> {
    let file = File::create(path)?;
    let mut writer = BufWriter::new(file);
    write_u8_nifti_gz_to_writer(&mut writer, data, geometry)?;
    writer.flush()?;
    Ok(())
}

/// Encodes a `uint8` volume as gzipped NIfTI-1 (`n+1\0`, LPS→RAS sform + qform) into `writer`.
pub fn write_u8_nifti_gz_to_writer<W: Write>(
    writer: W,
    data: &[u8],
    geometry: &Geometry,
) -> Result<()> {
    geometry.validate()?;
    let count = geometry.voxel_count();
    if data.len() != count {
        return Err(JawShiftError::validation(
            "Volume byte count does not match geometry dimensions.",
        ));
    }
    let header = build_nifti1_header(geometry)?;
    let mut encoder = GzEncoder::new(writer, Compression::fast());
    encoder.write_all(&header)?;
    // 4-byte zero extender -> vox_offset = 352
    encoder.write_all(&[0u8; 4])?;
    encoder.write_all(data)?;
    encoder.finish()?;
    Ok(())
}

fn build_nifti1_header(geometry: &Geometry) -> Result<[u8; NIFTI_1_HEADER_SIZE]> {
    let mut h = [0u8; NIFTI_1_HEADER_SIZE];
    let nx = i16::try_from(geometry.shape[2])
        .map_err(|_| JawShiftError::validation("Dimension exceeds NIfTI-1 limit (32767)."))?;
    let ny = i16::try_from(geometry.shape[1])
        .map_err(|_| JawShiftError::validation("Dimension exceeds NIfTI-1 limit (32767)."))?;
    let nz = i16::try_from(geometry.shape[0])
        .map_err(|_| JawShiftError::validation("Dimension exceeds NIfTI-1 limit (32767)."))?;

    h[0..4].copy_from_slice(&(NIFTI_1_HEADER_SIZE as i32).to_le_bytes());
    // dim[0..8]
    let dims = [3i16, nx, ny, nz, 1, 1, 1, 1];
    for (i, d) in dims.into_iter().enumerate() {
        h[40 + i * 2..42 + i * 2].copy_from_slice(&d.to_le_bytes());
    }
    // datatype = 2 (UINT8), bitpix = 8
    h[70..72].copy_from_slice(&2i16.to_le_bytes());
    h[72..74].copy_from_slice(&8i16.to_le_bytes());

    // Convert LPS direction & origin to NIfTI RAS+ (`diag(-1, -1, 1) * A_lps`).
    let dir_lps = geometry.direction_mat3();
    let flip = DMat3::from_diagonal(DVec3::new(-1.0, -1.0, 1.0));
    let dir_ras = flip * dir_lps;
    let origin_ras = DVec3::new(-geometry.origin[0], -geometry.origin[1], geometry.origin[2]);
    let (qfac, quatern) = mat3_to_nifti_quaternion(dir_ras);

    // pixdim[0..8]
    let pixdims = [
        qfac as f32,
        geometry.spacing[0] as f32,
        geometry.spacing[1] as f32,
        geometry.spacing[2] as f32,
        0.0f32,
        0.0,
        0.0,
        0.0,
    ];
    for (i, p) in pixdims.into_iter().enumerate() {
        h[76 + i * 4..80 + i * 4].copy_from_slice(&p.to_le_bytes());
    }

    // vox_offset = 352.0, scl_slope = 1.0, scl_inter = 0.0
    h[108..112].copy_from_slice(&352.0f32.to_le_bytes());
    h[112..116].copy_from_slice(&1.0f32.to_le_bytes());
    h[116..120].copy_from_slice(&0.0f32.to_le_bytes());
    // xyzt_units = 2 (mm)
    h[123] = 2;

    // qform_code = 1, sform_code = 1
    h[252..254].copy_from_slice(&1i16.to_le_bytes());
    h[254..256].copy_from_slice(&1i16.to_le_bytes());

    // quatern_b/c/d, qoffset_x/y/z
    for (i, v) in [
        quatern[0],
        quatern[1],
        quatern[2],
        origin_ras.x,
        origin_ras.y,
        origin_ras.z,
    ]
    .into_iter()
    .enumerate()
    {
        h[256 + i * 4..260 + i * 4].copy_from_slice(&(v as f32).to_le_bytes());
    }

    // srow_x, srow_y, srow_z
    let scaled = DMat3::from_cols(
        dir_ras.x_axis * geometry.spacing[0],
        dir_ras.y_axis * geometry.spacing[1],
        dir_ras.z_axis * geometry.spacing[2],
    );
    let srows = [
        [
            scaled.x_axis.x,
            scaled.y_axis.x,
            scaled.z_axis.x,
            origin_ras.x,
        ],
        [
            scaled.x_axis.y,
            scaled.y_axis.y,
            scaled.z_axis.y,
            origin_ras.y,
        ],
        [
            scaled.x_axis.z,
            scaled.y_axis.z,
            scaled.z_axis.z,
            origin_ras.z,
        ],
    ];
    for (r, row) in srows.into_iter().enumerate() {
        for (c, val) in row.into_iter().enumerate() {
            let off = 280 + r * 16 + c * 4;
            h[off..off + 4].copy_from_slice(&(val as f32).to_le_bytes());
        }
    }

    h[344..348].copy_from_slice(&NIFTI_1_MAGIC);
    Ok(h)
}

/// Converts an orthonormal 3×3 RAS matrix into `(qfac, [qb, qc, qd])` with `qa >= 0`.
fn mat3_to_nifti_quaternion(mut r: DMat3) -> (f64, [f64; 3]) {
    let qfac = if r.determinant() < 0.0 {
        r.z_axis = -r.z_axis;
        -1.0
    } else {
        1.0
    };
    let r11 = mat3_elem(r, 0, 0);
    let r12 = mat3_elem(r, 0, 1);
    let r13 = mat3_elem(r, 0, 2);
    let r21 = mat3_elem(r, 1, 0);
    let r22 = mat3_elem(r, 1, 1);
    let r23 = mat3_elem(r, 1, 2);
    let r31 = mat3_elem(r, 2, 0);
    let r32 = mat3_elem(r, 2, 1);
    let r33 = mat3_elem(r, 2, 2);

    let trace = r11 + r22 + r33 + 1.0;
    let (mut a, mut b, mut c, mut d) = if trace > 0.5 {
        let a = 0.5 * trace.sqrt();
        (
            a,
            0.25 * (r32 - r23) / a,
            0.25 * (r13 - r31) / a,
            0.25 * (r21 - r12) / a,
        )
    } else if r11 >= r22 && r11 >= r33 {
        let xd = (1.0 + r11 - r22 - r33).max(0.0).sqrt();
        let b = 0.5 * xd;
        (
            0.25 * (r32 - r23) / b,
            b,
            0.25 * (r12 + r21) / b,
            0.25 * (r13 + r31) / b,
        )
    } else if r22 >= r33 {
        let yd = (1.0 + r22 - r11 - r33).max(0.0).sqrt();
        let c = 0.5 * yd;
        (
            0.25 * (r13 - r31) / c,
            0.25 * (r12 + r21) / c,
            c,
            0.25 * (r23 + r32) / c,
        )
    } else {
        let zd = (1.0 + r33 - r11 - r22).max(0.0).sqrt();
        let d = 0.5 * zd;
        (
            0.25 * (r21 - r12) / d,
            0.25 * (r13 + r31) / d,
            0.25 * (r23 + r32) / d,
            d,
        )
    };
    if a < 0.0 {
        a = -a;
        b = -b;
        c = -c;
        d = -d;
    }
    let _ = a;
    (qfac, [b, c, d])
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::geometry::euler_xyz_to_mat3;

    #[test]
    fn round_trips_oblique_and_reflected_geometry() {
        for reflected in [false, true] {
            let mut dir = euler_xyz_to_mat3([15.0, -22.0, 35.0]);
            if reflected {
                dir.z_axis = -dir.z_axis;
            }
            let geom = Geometry::new(
                [5, 6, 7],
                [0.4, 0.5, 0.8],
                [12.5, -34.25, 67.0],
                mat3_to_row_major(dir),
            )
            .unwrap();
            let mut data = vec![0u8; geom.voxel_count()];
            data[geom.flat_index(2, 3, 4)] = 1;

            let mut bytes = Vec::new();
            write_u8_nifti_gz_to_writer(&mut bytes, &data, &geom).unwrap();

            // Verify both sform and qform decode identically
            let decoded = read_u8_nifti_gz_from_reader(&bytes[..], &geom, "test").unwrap();
            assert_eq!(decoded, data);

            let mut gz = GzDecoder::new(&bytes[..]);
            let mut raw = Vec::new();
            gz.read_to_end(&mut raw).unwrap();
            // Zero sform_code to force qform decoding
            raw[254..256].copy_from_slice(&0i16.to_le_bytes());
            let mut cursor = std::io::Cursor::new(raw);
            let (qgeom, qdata) =
                read_binary_from_reader(&mut cursor, None, &CancellationToken::new()).unwrap();
            assert!(qgeom.approx_eq(&geom));
            assert_eq!(qdata, data);
        }
    }
}
