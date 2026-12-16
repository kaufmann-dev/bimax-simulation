//! Private, disposable local display-mesh cache (cross-platform, SHA-256 verified, LRU-pruned).

use std::{
    collections::BTreeMap,
    fs::{self, File},
    io::{BufReader, BufWriter, Read, Write},
    path::{Path, PathBuf},
    time::SystemTime,
};

use directories::ProjectDirs;
use sha2::{Digest, Sha256};
use tempfile::NamedTempFile;

use crate::{
    error::{CancellationToken, JawShiftError, Progress, Result, report},
    geometry::Geometry,
    model::{hex_encode, is_valid_sha256_hex},
    surfaces::{self, DISPLAY_ERROR_VOXEL_FRACTION, DISPLAY_TRIANGLE_TARGET, Mesh},
};

pub const ALGORITHM_VERSION: u32 = 2;
pub const CACHE_BYTES: u64 = 512 * 1024 * 1024;
const MAGIC: &[u8; 5] = b"JAWS\x01";

/// Resolves the cross-platform base cache directory (honoring `JAWSHIFT_CACHE_DIR` or `XDG_CACHE_HOME`).
pub fn cache_base_dir() -> Result<PathBuf> {
    if let Some(dir) = std::env::var_os("JAWSHIFT_CACHE_DIR")
        && !dir.is_empty()
    {
        return Ok(PathBuf::from(dir));
    }
    if let Some(xdg) = std::env::var_os("XDG_CACHE_HOME") {
        let p = PathBuf::from(xdg);
        if p.is_absolute() {
            return Ok(p.join("jawshift"));
        }
    }
    let dirs = ProjectDirs::from("dev", "kaufmann", "jawshift")
        .ok_or_else(|| JawShiftError::validation("Could not resolve a user cache directory."))?;
    Ok(dirs.cache_dir().to_path_buf())
}

fn surfaces_dir() -> Result<PathBuf> {
    let dir = cache_base_dir()?.join("surfaces");
    ensure_private_dir(&dir)?;
    Ok(dir)
}

pub fn ensure_private_dir(path: &Path) -> Result<()> {
    if let Ok(meta) = fs::symlink_metadata(path)
        && meta.file_type().is_symlink()
    {
        return Err(JawShiftError::validation(
            "The cache directory must not be a symlink.",
        ));
    }
    fs::create_dir_all(path)?;
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        let _ = fs::set_permissions(path, fs::Permissions::from_mode(0o700));
    }
    Ok(())
}

pub fn surface_cache_key(labels: &[u8], geometry: &Geometry) -> String {
    let meta = serde_json::json!({
        "algorithm": ALGORITHM_VERSION,
        "engine": "surface-nets-qem-v1",
        "triangle_target": DISPLAY_TRIANGLE_TARGET,
        "error_voxel_fraction": DISPLAY_ERROR_VOXEL_FRACTION,
        "geometry": geometry,
    });
    let mut hasher = Sha256::new();
    hasher.update(serde_json::to_vec(&meta).unwrap_or_default());
    hasher.update(labels);
    hex_encode(&hasher.finalize())
}

pub fn write_meshes_binary<W: Write>(mut writer: W, meshes: &BTreeMap<u8, Mesh>) -> Result<()> {
    let mut payload = Vec::new();
    payload.extend_from_slice(MAGIC);
    payload.extend_from_slice(&(meshes.len() as u32).to_le_bytes());
    for (&label, mesh) in meshes {
        mesh.validate()?;
        payload.push(label);
        payload.extend_from_slice(&(mesh.vertices.len() as u32).to_le_bytes());
        payload.extend_from_slice(&(mesh.faces.len() as u32).to_le_bytes());
        for v in &mesh.vertices {
            for &c in v {
                payload.extend_from_slice(&c.to_le_bytes());
            }
        }
        for f in &mesh.faces {
            for &i in f {
                payload.extend_from_slice(&i.to_le_bytes());
            }
        }
        for n in &mesh.normals {
            for &c in n {
                payload.extend_from_slice(&c.to_le_bytes());
            }
        }
    }
    if payload.len() as u64 > CACHE_BYTES {
        return Err(JawShiftError::validation(
            "Cached display mesh exceeds size limit.",
        ));
    }
    let digest = Sha256::digest(&payload);
    writer.write_all(&payload)?;
    writer.write_all(&digest)?;
    Ok(())
}

pub fn read_meshes_binary<R: Read>(reader: R, max_bytes: u64) -> Result<BTreeMap<u8, Mesh>> {
    let mut raw = Vec::new();
    reader
        .take(max_bytes.saturating_add(1))
        .read_to_end(&mut raw)?;
    if raw.len() as u64 > max_bytes || raw.len() < MAGIC.len() + 4 + 32 {
        return Err(JawShiftError::validation(
            "Invalid or oversized display cache entry.",
        ));
    }
    let split = raw.len() - 32;
    let (payload, stored_hash) = raw.split_at(split);
    if Sha256::digest(payload).as_slice() != stored_hash {
        return Err(JawShiftError::validation("Corrupt display cache checksum."));
    }
    if &payload[..MAGIC.len()] != MAGIC {
        return Err(JawShiftError::validation("Invalid display cache header."));
    }
    let mut pos = MAGIC.len();
    let count = read_u32(payload, &mut pos)? as usize;
    if count > 16 {
        return Err(JawShiftError::validation("Unexpected mesh count in cache."));
    }
    let mut meshes = BTreeMap::new();
    for _ in 0..count {
        if pos >= payload.len() {
            return Err(JawShiftError::validation("Truncated display cache entry."));
        }
        let label = payload[pos];
        pos += 1;
        if !(1..=10).contains(&label) || meshes.contains_key(&label) {
            return Err(JawShiftError::validation("Invalid label in display cache."));
        }
        let n_verts = read_u32(payload, &mut pos)? as usize;
        let n_faces = read_u32(payload, &mut pos)? as usize;
        let vertices = read_vec3_f32(payload, &mut pos, n_verts)?;
        let faces = read_vec3_u32(payload, &mut pos, n_faces)?;
        let normals = read_vec3_f32(payload, &mut pos, n_verts)?;
        let mesh = Mesh {
            vertices,
            faces,
            normals,
        };
        mesh.validate()?;
        meshes.insert(label, mesh);
    }
    if pos != payload.len() {
        return Err(JawShiftError::validation(
            "Trailing bytes in display cache.",
        ));
    }
    Ok(meshes)
}

fn read_u32(buf: &[u8], pos: &mut usize) -> Result<u32> {
    if *pos + 4 > buf.len() {
        return Err(JawShiftError::validation("Truncated binary cache."));
    }
    let val = u32::from_le_bytes(buf[*pos..*pos + 4].try_into().unwrap());
    *pos += 4;
    Ok(val)
}

fn read_vec3_f32(buf: &[u8], pos: &mut usize, count: usize) -> Result<Vec<[f32; 3]>> {
    let byte_len = count
        .checked_mul(12)
        .ok_or_else(|| JawShiftError::validation("Oversized mesh array."))?;
    if *pos + byte_len > buf.len() {
        return Err(JawShiftError::validation("Truncated mesh array."));
    }
    let mut out = Vec::with_capacity(count);
    for chunk in buf[*pos..*pos + byte_len].chunks_exact(12) {
        out.push([
            f32::from_le_bytes(chunk[0..4].try_into().unwrap()),
            f32::from_le_bytes(chunk[4..8].try_into().unwrap()),
            f32::from_le_bytes(chunk[8..12].try_into().unwrap()),
        ]);
    }
    *pos += byte_len;
    Ok(out)
}

fn read_vec3_u32(buf: &[u8], pos: &mut usize, count: usize) -> Result<Vec<[u32; 3]>> {
    let byte_len = count
        .checked_mul(12)
        .ok_or_else(|| JawShiftError::validation("Oversized face array."))?;
    if *pos + byte_len > buf.len() {
        return Err(JawShiftError::validation("Truncated face array."));
    }
    let mut out = Vec::with_capacity(count);
    for chunk in buf[*pos..*pos + byte_len].chunks_exact(12) {
        out.push([
            u32::from_le_bytes(chunk[0..4].try_into().unwrap()),
            u32::from_le_bytes(chunk[4..8].try_into().unwrap()),
            u32::from_le_bytes(chunk[8..12].try_into().unwrap()),
        ]);
    }
    *pos += byte_len;
    Ok(out)
}

fn prune_cache(dir: &Path, limit: u64) {
    let Ok(entries) = fs::read_dir(dir) else {
        return;
    };
    let mut files: Vec<(SystemTime, u64, PathBuf)> = Vec::new();
    for entry in entries.flatten() {
        let path = entry.path();
        let Ok(meta) = fs::symlink_metadata(&path) else {
            continue;
        };
        if !meta.is_file() {
            continue;
        }
        let name = entry.file_name();
        let name = name.to_string_lossy();
        if let Some(stem) = name.strip_suffix(".jaws")
            && is_valid_sha256_hex(stem)
        {
            let mtime = meta.modified().unwrap_or(SystemTime::UNIX_EPOCH);
            files.push((mtime, meta.len(), path));
        }
    }
    files.sort_by_key(|(mtime, _, _)| *mtime);
    let mut total: u64 = files.iter().map(|(_, len, _)| *len).sum();
    for (_, len, path) in files {
        if total <= limit {
            break;
        }
        if fs::remove_file(&path).is_ok() {
            total = total.saturating_sub(len);
        }
    }
}

/// Reuses cached display meshes when content and algorithm match; cache failures are non-fatal.
pub fn cached_surfaces(
    labels: &[u8],
    geometry: &Geometry,
    progress: Progress<'_>,
    cancel: &CancellationToken,
) -> Result<BTreeMap<u8, Mesh>> {
    let cache_path = surfaces_dir()
        .ok()
        .map(|dir| dir.join(format!("{}.jaws", surface_cache_key(labels, geometry))));

    if let Some(path) = &cache_path {
        report(progress, 0.0, "Checking local display cache");
        if let Ok(meta) = fs::symlink_metadata(path)
            && meta.is_file()
            && meta.len() <= CACHE_BYTES
            && let Ok(file) = File::open(path)
            && let Ok(meshes) = read_meshes_binary(BufReader::new(file), CACHE_BYTES)
        {
            report(progress, 1.0, "Loaded local display cache");
            return Ok(meshes);
        }
    }

    let meshes = surfaces::make_surfaces(labels, geometry, progress, cancel)?;

    if let Some(path) = &cache_path
        && let Some(parent) = path.parent()
    {
        prune_cache(parent, CACHE_BYTES);
        if let Ok(mut tmp) = NamedTempFile::new_in(parent) {
            let write_ok = {
                let mut writer = BufWriter::new(&mut tmp);
                write_meshes_binary(&mut writer, &meshes)
                    .and_then(|()| writer.flush().map_err(JawShiftError::from))
            };
            if write_ok.is_ok() && tmp.persist(path).is_ok() {
                prune_cache(parent, CACHE_BYTES);
            }
        }
    }

    Ok(meshes)
}
