//! Immutable compact cut masks and prepared anatomical geometry (native Rust binary format).

use std::{
    collections::{BTreeMap, BTreeSet},
    fs::{self, File},
    io::{BufReader, BufWriter, Read, Write},
    path::{Path, PathBuf},
    sync::Arc,
};

use flate2::{Compression, read::GzDecoder, write::GzEncoder};
use glam::DVec3;
use rayon::prelude::*;
use sha2::{Digest, Sha256};
use tempfile::NamedTempFile;

use crate::{
    engine::{
        CUT_SLAB_VOXELS, CompiledCut, anatomy_to_base_fragment, assert_partition, check_memory,
    },
    error::{CancellationToken, JawShiftError, Progress, Result, report},
    geometry::Geometry,
    model::{ArtifactKind, ArtifactRef, CutId, CutKind, Document, hex_encode, is_valid_sha256_hex},
    surface_cache::{
        cache_base_dir, cached_surfaces, ensure_private_dir, read_meshes_binary,
        write_meshes_binary,
    },
    surfaces::Mesh,
};

pub const MAX_ARTIFACT_BYTES: u64 = 1024 * 1024 * 1024;
const MAGIC: &[u8; 5] = b"JAWA\x01";

#[derive(Clone, Debug)]
pub struct PreparedGeometry {
    pub fragments: Arc<Vec<u8>>,
    pub surfaces: BTreeMap<u8, Mesh>,
    pub fragment_counts: Vec<u64>,
    pub anatomy_counts: Vec<u64>,
    pub configuration_key: String,
    pub document_id: String,
    pub artifacts: BTreeMap<String, ArtifactRef>,
    pub anatomy_revision: u64,
    pub anatomy_digest: String,
}

#[derive(Clone, Debug)]
pub struct LoadOptions {
    pub refs: BTreeMap<String, ArtifactRef>,
    pub key: String,
    pub geometry: Geometry,
    pub expected: (String, String, String),
    pub upper_labels: BTreeSet<u8>,
    pub document_id: String,
}

enum ArtifactPayload {
    Basis {
        indices: Vec<u32>,
        parents: Vec<u8>,
        meshes: BTreeMap<u8, Mesh>,
    },
    Cut {
        masks: BTreeMap<String, Vec<u8>>,
        bit_len: usize,
    },
    Subsystem {
        labels: Vec<u8>,
        meshes: BTreeMap<u8, Mesh>,
    },
    Scene {
        basis: String,
        upper: String,
        lower: String,
    },
}

fn kind_tag(kind: ArtifactKind) -> u8 {
    match kind {
        ArtifactKind::Basis => 0,
        ArtifactKind::Cut => 1,
        ArtifactKind::Upper => 2,
        ArtifactKind::Lower => 3,
        ArtifactKind::Scene => 4,
    }
}

pub fn prepared_dir() -> Result<PathBuf> {
    let dir = cache_base_dir()?.join("prepared");
    ensure_private_dir(&dir)?;
    Ok(dir)
}

pub fn artifact_path(key: &str) -> Result<PathBuf> {
    if !is_valid_sha256_hex(key) {
        return Err(JawShiftError::validation(
            "Invalid prepared geometry identity.",
        ));
    }
    Ok(prepared_dir()?.join(format!("{key}.bin.gz")))
}

pub fn file_digest(path: &Path) -> Result<String> {
    let mut file = File::open(path)?;
    let mut hasher = Sha256::new();
    let mut buf = vec![0u8; 4 * 1024 * 1024];
    loop {
        let n = file.read(&mut buf)?;
        if n == 0 {
            break;
        }
        hasher.update(&buf[..n]);
    }
    Ok(hex_encode(&hasher.finalize()))
}

fn read_u32(buf: &[u8], pos: &mut usize) -> Result<u32> {
    if *pos + 4 > buf.len() {
        return Err(JawShiftError::validation("Prepared geometry is truncated."));
    }
    let val = u32::from_le_bytes(buf[*pos..*pos + 4].try_into().unwrap());
    *pos += 4;
    Ok(val)
}

fn write_artifact(
    doc: &mut Document,
    key: &str,
    kind: ArtifactKind,
    payload: &ArtifactPayload,
) -> Result<()> {
    let path = artifact_path(key)?;
    let parent = path
        .parent()
        .ok_or_else(|| JawShiftError::validation("Invalid artifact cache path."))?;
    let mut raw = Vec::new();
    raw.extend_from_slice(MAGIC);
    raw.push(kind_tag(kind));
    match payload {
        ArtifactPayload::Basis {
            indices,
            parents,
            meshes,
        } => {
            raw.extend_from_slice(&(indices.len() as u32).to_le_bytes());
            for &i in indices {
                raw.extend_from_slice(&i.to_le_bytes());
            }
            raw.extend_from_slice(parents);
            write_meshes_binary(&mut raw, meshes)?;
        }
        ArtifactPayload::Cut { masks, bit_len } => {
            raw.extend_from_slice(&(masks.len() as u32).to_le_bytes());
            raw.extend_from_slice(&(*bit_len as u32).to_le_bytes());
            for (name, packed) in masks {
                let nb = name.as_bytes();
                raw.push(nb.len() as u8);
                raw.extend_from_slice(nb);
                raw.extend_from_slice(&(packed.len() as u32).to_le_bytes());
                raw.extend_from_slice(packed);
            }
        }
        ArtifactPayload::Subsystem { labels, meshes } => {
            raw.extend_from_slice(&(labels.len() as u32).to_le_bytes());
            raw.extend_from_slice(labels);
            write_meshes_binary(&mut raw, meshes)?;
        }
        ArtifactPayload::Scene {
            basis,
            upper,
            lower,
        } => {
            raw.extend_from_slice(basis.as_bytes());
            raw.extend_from_slice(upper.as_bytes());
            raw.extend_from_slice(lower.as_bytes());
        }
    }
    if raw.len() as u64 > MAX_ARTIFACT_BYTES - 1024 * 1024 {
        return Err(JawShiftError::validation(
            "Prepared geometry exceeds the 1 GiB artifact limit; crop the input volume.",
        ));
    }

    let mut tmp = NamedTempFile::new_in(parent)?;
    {
        let mut gz = GzEncoder::new(BufWriter::new(&mut tmp), Compression::fast());
        gz.write_all(&raw)?;
        let mut inner = gz.finish()?;
        inner.flush()?;
    }
    tmp.as_file().sync_all()?;
    if tmp.as_file().metadata()?.len() > MAX_ARTIFACT_BYTES {
        return Err(JawShiftError::validation(
            "Prepared geometry exceeds the 1 GiB artifact limit.",
        ));
    }
    let digest = file_digest(tmp.path())?;
    tmp.persist(&path).map_err(|e| JawShiftError::Io(e.error))?;
    doc.artifacts.insert(
        key.to_string(),
        ArtifactRef {
            kind,
            digest,
            path: path.to_string_lossy().into_owned(),
        },
    );
    Ok(())
}

pub fn read_artifact_verified(art: &ArtifactRef, expected_kind: ArtifactKind) -> Result<()> {
    let _ = read_artifact(art, expected_kind)?;
    Ok(())
}

fn read_artifact(art: &ArtifactRef, expected_kind: ArtifactKind) -> Result<ArtifactPayload> {
    let path = Path::new(&art.path);
    let meta = fs::symlink_metadata(path).map_err(|_| {
        JawShiftError::validation("Prepared geometry is missing or has the wrong type.")
    })?;
    if art.kind != expected_kind || meta.file_type().is_symlink() || !meta.is_file() {
        return Err(JawShiftError::validation(
            "Prepared geometry is missing or has the wrong type.",
        ));
    }
    if meta.len() > MAX_ARTIFACT_BYTES || file_digest(path)? != art.digest {
        return Err(JawShiftError::validation(
            "Prepared geometry failed its integrity check.",
        ));
    }
    let file = BufReader::new(File::open(path)?);
    let decoder = GzDecoder::new(file);
    let mut raw = Vec::new();
    decoder.take(MAX_ARTIFACT_BYTES + 1).read_to_end(&mut raw)?;
    if raw.len() as u64 > MAX_ARTIFACT_BYTES || raw.len() < MAGIC.len() + 1 {
        return Err(JawShiftError::validation(
            "Prepared geometry is too large or malformed.",
        ));
    }
    if &raw[..MAGIC.len()] != MAGIC || raw[MAGIC.len()] != kind_tag(expected_kind) {
        return Err(JawShiftError::validation(
            "Prepared geometry header is invalid.",
        ));
    }
    let mut pos = MAGIC.len() + 1;
    match expected_kind {
        ArtifactKind::Basis => {
            let n = read_u32(&raw, &mut pos)? as usize;
            let idx_bytes = n
                .checked_mul(4)
                .ok_or_else(|| JawShiftError::validation("Oversized basis indices."))?;
            if pos + idx_bytes + n > raw.len() {
                return Err(JawShiftError::validation("Truncated basis artifact."));
            }
            let mut indices = Vec::with_capacity(n);
            for chunk in raw[pos..pos + idx_bytes].chunks_exact(4) {
                indices.push(u32::from_le_bytes(chunk.try_into().unwrap()));
            }
            pos += idx_bytes;
            let parents = raw[pos..pos + n].to_vec();
            pos += n;
            let meshes = read_meshes_binary(&raw[pos..], MAX_ARTIFACT_BYTES)?;
            Ok(ArtifactPayload::Basis {
                indices,
                parents,
                meshes,
            })
        }
        ArtifactKind::Cut => {
            let count = read_u32(&raw, &mut pos)? as usize;
            let bit_len = read_u32(&raw, &mut pos)? as usize;
            if count > 4 {
                return Err(JawShiftError::validation("Invalid cut artifact masks."));
            }
            let mut masks = BTreeMap::new();
            for _ in 0..count {
                if pos >= raw.len() {
                    return Err(JawShiftError::validation("Truncated cut artifact."));
                }
                let name_len = raw[pos] as usize;
                pos += 1;
                if pos + name_len > raw.len() {
                    return Err(JawShiftError::validation("Truncated cut mask name."));
                }
                let name = String::from_utf8(raw[pos..pos + name_len].to_vec())
                    .map_err(|_| JawShiftError::validation("Invalid cut mask name."))?;
                pos += name_len;
                let packed_len = read_u32(&raw, &mut pos)? as usize;
                if pos + packed_len > raw.len() || packed_len != bit_len.div_ceil(8) {
                    return Err(JawShiftError::validation(
                        "Prepared cut mask has unexpected dimensions.",
                    ));
                }
                let packed = raw[pos..pos + packed_len].to_vec();
                pos += packed_len;
                masks.insert(name, packed);
            }
            if pos != raw.len() {
                return Err(JawShiftError::validation("Trailing bytes in cut artifact."));
            }
            Ok(ArtifactPayload::Cut { masks, bit_len })
        }
        ArtifactKind::Upper | ArtifactKind::Lower => {
            let n = read_u32(&raw, &mut pos)? as usize;
            if pos + n > raw.len() {
                return Err(JawShiftError::validation("Truncated subsystem artifact."));
            }
            let labels = raw[pos..pos + n].to_vec();
            pos += n;
            let meshes = read_meshes_binary(&raw[pos..], MAX_ARTIFACT_BYTES)?;
            Ok(ArtifactPayload::Subsystem { labels, meshes })
        }
        ArtifactKind::Scene => {
            if pos + 64 * 3 != raw.len() {
                return Err(JawShiftError::validation("Malformed scene artifact."));
            }
            let basis = String::from_utf8(raw[pos..pos + 64].to_vec())
                .map_err(|_| JawShiftError::validation("Invalid scene basis key."))?;
            let upper = String::from_utf8(raw[pos + 64..pos + 128].to_vec())
                .map_err(|_| JawShiftError::validation("Invalid scene upper key."))?;
            let lower = String::from_utf8(raw[pos + 128..pos + 192].to_vec())
                .map_err(|_| JawShiftError::validation("Invalid scene lower key."))?;
            if !is_valid_sha256_hex(&basis)
                || !is_valid_sha256_hex(&upper)
                || !is_valid_sha256_hex(&lower)
            {
                return Err(JawShiftError::validation(
                    "Prepared geometry dependency is invalid.",
                ));
            }
            Ok(ArtifactPayload::Scene {
                basis,
                upper,
                lower,
            })
        }
    }
}

fn validate_basis(
    indices: &[u32],
    parents: &[u8],
    meshes: &BTreeMap<u8, Mesh>,
    geometry: &Geometry,
) -> Result<()> {
    let total = geometry.voxel_count();
    if indices.is_empty()
        || parents.len() != indices.len()
        || (*indices.last().unwrap() as usize) >= total
        || indices.windows(2).any(|w| w[1] <= w[0])
        || parents.iter().any(|&p| !(1..=4).contains(&p))
    {
        return Err(JawShiftError::validation(
            "Prepared bone indexing does not match the volume geometry.",
        ));
    }
    if meshes.keys().any(|&k| !(1..=4).contains(&k)) {
        return Err(JawShiftError::validation(
            "Prepared geometry contains unknown meshes.",
        ));
    }
    Ok(())
}

fn validate_subsystem(
    labels: &[u8],
    meshes: &BTreeMap<u8, Mesh>,
    expected_count: usize,
    allowed: &BTreeSet<u8>,
) -> Result<()> {
    if labels.len() != expected_count || labels.iter().any(|l| !allowed.contains(l)) {
        return Err(JawShiftError::validation(
            "Prepared fragment assignments are invalid.",
        ));
    }
    let present: BTreeSet<u8> = labels.iter().copied().collect();
    let mesh_keys: BTreeSet<u8> = meshes.keys().copied().collect();
    if mesh_keys != present {
        return Err(JawShiftError::validation(
            "Prepared fragment meshes do not match their assignments.",
        ));
    }
    Ok(())
}

fn pack_bits(bits: &[bool]) -> Vec<u8> {
    let mut out = vec![0u8; bits.len().div_ceil(8)];
    for (i, &b) in bits.iter().enumerate() {
        if b {
            out[i / 8] |= 1u8 << (i % 8);
        }
    }
    out
}

fn get_bit(packed: &[u8], index: usize) -> bool {
    (packed[index / 8] & (1u8 << (index % 8))) != 0
}

fn unpack_bits(packed: &[u8], count: usize) -> Vec<bool> {
    (0..count).map(|i| get_bit(packed, i)).collect()
}

type BasisData = (Vec<u32>, Vec<u8>, BTreeMap<u8, Mesh>);

fn get_basis(
    doc: &mut Document,
    progress: Progress<'_>,
    cancel: &CancellationToken,
) -> Result<BasisData> {
    let key = doc.basis_key();
    if let Some(art) = doc.artifacts.get(&key).cloned() {
        if let Ok(ArtifactPayload::Basis {
            indices,
            parents,
            meshes,
        }) = read_artifact(&art, ArtifactKind::Basis)
            && validate_basis(&indices, &parents, &meshes, &doc.geometry).is_ok()
        {
            return Ok((indices, parents, meshes));
        }
        doc.artifacts.remove(&key);
    }

    assert_partition(&doc.source, &doc.anatomy, 4)?;
    check_memory(doc, doc.source.len(), 12)?;
    report(progress, 0.0, "Indexing shared anatomy");

    let mut indices = Vec::new();
    let mut parents = Vec::new();
    for (i, &a) in doc.anatomy.iter().enumerate() {
        if a != 0 {
            indices.push(i as u32);
            parents.push(a);
        }
    }
    let meshes = cached_surfaces(&doc.anatomy, &doc.geometry, progress, cancel)?;
    validate_basis(&indices, &parents, &meshes, &doc.geometry)?;
    let payload = ArtifactPayload::Basis {
        indices: indices.clone(),
        parents: parents.clone(),
        meshes: meshes.clone(),
    };
    write_artifact(doc, &key, ArtifactKind::Basis, &payload)?;
    Ok((indices, parents, meshes))
}

/// Returns anatomy display surfaces and voxel counts `[bg, unassigned, skull, mandible, excluded]`.
pub fn anatomy_display(
    doc: &mut Document,
    progress: Progress<'_>,
    cancel: &CancellationToken,
) -> Result<(BTreeMap<u8, Mesh>, Vec<u64>)> {
    let (_, parents, meshes) = get_basis(doc, progress, cancel)?;
    let mut counts = vec![0u64; 5];
    for &p in &parents {
        counts[p as usize] += 1;
    }
    counts[0] = (doc.source.len() - parents.len()) as u64;
    Ok((meshes, counts))
}

fn prepare_cut(
    doc: &mut Document,
    cut_id: CutId,
    basis_indices: &[u32],
    basis_parents: &[u8],
    progress: Progress<'_>,
    cancel: &CancellationToken,
) -> Result<BTreeMap<String, Vec<bool>>> {
    let key = doc.cut_key(cut_id);
    let cut = doc.cuts[&cut_id].clone();
    let parent_code: u8 = if cut.kind == CutKind::Lefort { 2 } else { 3 };
    let parent_indices: Vec<u32> = basis_indices
        .iter()
        .zip(basis_parents.iter())
        .filter(|&(_, &p)| p == parent_code)
        .map(|(&idx, _)| idx)
        .collect();
    let expected_names: &[&str] = if cut.kind == CutKind::Bsso {
        &["left", "right"]
    } else {
        &["inside"]
    };

    if let Some(art) = doc.artifacts.get(&key).cloned() {
        if let Ok(ArtifactPayload::Cut { masks, bit_len }) = read_artifact(&art, ArtifactKind::Cut)
            && bit_len == parent_indices.len()
            && expected_names.iter().all(|&n| masks.contains_key(n))
        {
            let unpacked = expected_names
                .iter()
                .map(|&n| (n.to_string(), unpack_bits(&masks[n], bit_len)))
                .collect();
            return Ok(unpacked);
        }
        doc.artifacts.remove(&key);
    }

    let compiled = CompiledCut::compile(&cut)?;
    let affine = doc.frame * doc.geometry.affine();
    let geometry = doc.geometry.clone();
    let n = parent_indices.len();

    let mut result: BTreeMap<String, Vec<bool>> = BTreeMap::new();
    if cut.kind == CutKind::Bsso {
        let mut left = vec![false; n];
        let mut right = vec![false; n];
        for start in (0..n).step_by(CUT_SLAB_VOXELS) {
            cancel.check()?;
            let stop = (start + CUT_SLAB_VOXELS).min(n);
            let slab = &parent_indices[start..stop];
            let pair: Vec<(bool, bool)> = slab
                .par_iter()
                .map(|&flat| {
                    let (z, y, x) = geometry.unravel(flat as usize);
                    let p = affine.transform_point3(DVec3::new(x as f64, y as f64, z as f64));
                    compiled.bsso_sides(p)
                })
                .collect();
            for (i, (l, r)) in pair.into_iter().enumerate() {
                left[start + i] = l;
                right[start + i] = r;
            }
            report(
                progress,
                stop as f32 / n.max(1) as f32,
                &format!("Preparing {}", cut.name),
            );
        }
        let mut packed = BTreeMap::new();
        packed.insert("left".into(), pack_bits(&left));
        packed.insert("right".into(), pack_bits(&right));
        write_artifact(
            doc,
            &key,
            ArtifactKind::Cut,
            &ArtifactPayload::Cut {
                masks: packed,
                bit_len: n,
            },
        )?;
        result.insert("left".into(), left);
        result.insert("right".into(), right);
    } else {
        let mut inside = vec![false; n];
        for start in (0..n).step_by(CUT_SLAB_VOXELS) {
            cancel.check()?;
            let stop = (start + CUT_SLAB_VOXELS).min(n);
            let slab = &parent_indices[start..stop];
            let flags: Vec<bool> = slab
                .par_iter()
                .map(|&flat| {
                    let (z, y, x) = geometry.unravel(flat as usize);
                    let p = affine.transform_point3(DVec3::new(x as f64, y as f64, z as f64));
                    compiled.contains_inside(p)
                })
                .collect();
            inside[start..stop].copy_from_slice(&flags);
            report(
                progress,
                stop as f32 / n.max(1) as f32,
                &format!("Preparing {}", cut.name),
            );
        }
        let mut packed = BTreeMap::new();
        packed.insert("inside".into(), pack_bits(&inside));
        write_artifact(
            doc,
            &key,
            ArtifactKind::Cut,
            &ArtifactPayload::Cut {
                masks: packed,
                bit_len: n,
            },
        )?;
        result.insert("inside".into(), inside);
    }
    Ok(result)
}

fn prepare_subsystem(
    doc: &mut Document,
    upper: bool,
    basis_indices: &[u32],
    basis_parents: &[u8],
    basis_meshes: &BTreeMap<u8, Mesh>,
    progress: Progress<'_>,
    cancel: &CancellationToken,
) -> Result<(Vec<u8>, BTreeMap<u8, Mesh>)> {
    let kind = if upper {
        ArtifactKind::Upper
    } else {
        ArtifactKind::Lower
    };
    let key = doc.subsystem_key(upper)?;
    let parent_code: u8 = if upper { 2 } else { 3 };
    let count = basis_parents.iter().filter(|&&p| p == parent_code).count();
    let upper_cuts = doc.upper_cuts()?;
    let frag_labels = doc.fragment_labels()?;
    let upper_labels: BTreeSet<u8> = upper_cuts
        .iter()
        .map(|cid| frag_labels[&cid.fragment_id()])
        .collect();
    let allowed: BTreeSet<u8> = if upper {
        let mut s = upper_labels.clone();
        s.insert(1);
        s
    } else {
        [3u8, 4, 5, 6].into_iter().collect()
    };

    if let Some(art) = doc.artifacts.get(&key).cloned() {
        if let Ok(ArtifactPayload::Subsystem { labels, meshes }) = read_artifact(&art, kind)
            && validate_subsystem(&labels, &meshes, count, &allowed).is_ok()
        {
            return Ok((labels, meshes));
        }
        doc.artifacts.remove(&key);
    }

    let mut labels = vec![if upper { 1u8 } else { 5u8 }; count];
    let has_cuts = if upper {
        let mut previous: Option<Vec<bool>> = None;
        let mut memberships: Vec<(u8, Vec<bool>)> = Vec::new();
        for cid in &upper_cuts {
            let mask = prepare_cut(doc, *cid, basis_indices, basis_parents, progress, cancel)?
                .remove("inside")
                .unwrap();
            if let Some(prev) = &previous
                && prev.iter().zip(mask.iter()).any(|(&p, &m)| p && !m)
            {
                return Err(JawShiftError::validation(
                    "The selected Le Fort cuts cross: the lower-level cut must lie inside the higher-level cut.",
                ));
            }
            previous = Some(mask.clone());
            memberships.push((frag_labels[&cid.fragment_id()], mask));
        }
        for (frag_label, mask) in memberships.into_iter().rev() {
            for (dst, m) in labels.iter_mut().zip(mask) {
                if m {
                    *dst = frag_label;
                }
            }
        }
        if upper_cuts.len() > 1 && upper_labels.iter().any(|ul| !labels.contains(ul)) {
            return Err(JawShiftError::validation(
                "The selected nested cuts leave an upper fragment empty; adjust the cut geometry.",
            ));
        }
        !upper_cuts.is_empty()
    } else {
        let selected = doc.scenario().cut_ids.clone();
        if selected.contains(&CutId::Bsso) {
            let masks = prepare_cut(
                doc,
                CutId::Bsso,
                basis_indices,
                basis_parents,
                progress,
                cancel,
            )?;
            for (dst, (&l, &r)) in labels
                .iter_mut()
                .zip(masks["left"].iter().zip(masks["right"].iter()))
            {
                if l {
                    *dst = 3;
                }
                if r {
                    *dst = 4;
                }
            }
        }
        if selected.contains(&CutId::Genio) {
            let inside = prepare_cut(
                doc,
                CutId::Genio,
                basis_indices,
                basis_parents,
                progress,
                cancel,
            )?
            .remove("inside")
            .unwrap();
            for (dst, &m) in labels.iter_mut().zip(inside.iter()) {
                if *dst == 5 && m {
                    *dst = 6;
                }
            }
        }
        selected.contains(&CutId::Bsso) || selected.contains(&CutId::Genio)
    };

    let meshes = if has_cuts {
        let mut dense = vec![0u8; doc.geometry.voxel_count()];
        let mut cursor = 0usize;
        for (&flat, &p) in basis_indices.iter().zip(basis_parents.iter()) {
            if p == parent_code {
                dense[flat as usize] = labels[cursor];
                cursor += 1;
            }
        }
        cached_surfaces(&dense, &doc.geometry, progress, cancel)?
    } else {
        let mut map = BTreeMap::new();
        if let Some(m) = basis_meshes.get(&parent_code) {
            map.insert(if upper { 1 } else { 5 }, m.clone());
        }
        map
    };

    validate_subsystem(&labels, &meshes, count, &allowed)?;
    write_artifact(
        doc,
        &key,
        kind,
        &ArtifactPayload::Subsystem {
            labels: labels.clone(),
            meshes: meshes.clone(),
        },
    )?;
    Ok((labels, meshes))
}

pub fn load_options(doc: &mut Document) -> Result<LoadOptions> {
    let basis = doc.basis_key();
    let upper = doc.subsystem_key(true)?;
    let lower = doc.subsystem_key(false)?;
    let key = doc.configuration_key()?;
    let labels = doc.fragment_labels()?;
    let upper_labels = doc
        .upper_cuts()?
        .into_iter()
        .map(|cid| labels[&cid.fragment_id()])
        .collect();
    Ok(LoadOptions {
        refs: doc.artifacts.clone(),
        key,
        geometry: doc.geometry.clone(),
        expected: (basis, upper, lower),
        upper_labels,
        document_id: doc.identity.clone(),
    })
}

/// Cache-hit loader requiring only artifact references and geometry, never source arrays.
pub fn load_geometry(options: &LoadOptions) -> Result<PreparedGeometry> {
    let scene_ref = options
        .refs
        .get(&options.key)
        .ok_or_else(|| JawShiftError::validation("Prepared scene artifact is missing."))?;
    let ArtifactPayload::Scene {
        basis,
        upper,
        lower,
    } = read_artifact(scene_ref, ArtifactKind::Scene)?
    else {
        return Err(JawShiftError::validation("Invalid scene artifact."));
    };
    if (basis.clone(), upper.clone(), lower.clone()) != options.expected {
        return Err(JawShiftError::validation(
            "Prepared geometry belongs to different cuts or anatomy.",
        ));
    }

    let basis_ref = options
        .refs
        .get(&basis)
        .ok_or_else(|| JawShiftError::validation("Prepared basis artifact is missing."))?;
    let ArtifactPayload::Basis {
        indices,
        parents,
        meshes: anatomy_meshes,
    } = read_artifact(basis_ref, ArtifactKind::Basis)?
    else {
        return Err(JawShiftError::validation("Invalid basis artifact."));
    };
    validate_basis(&indices, &parents, &anatomy_meshes, &options.geometry)?;

    let upper_ref = options
        .refs
        .get(&upper)
        .ok_or_else(|| JawShiftError::validation("Prepared upper artifact is missing."))?;
    let ArtifactPayload::Subsystem {
        labels: upper_lbls,
        meshes: upper_meshes,
    } = read_artifact(upper_ref, ArtifactKind::Upper)?
    else {
        return Err(JawShiftError::validation("Invalid upper artifact."));
    };
    let lower_ref = options
        .refs
        .get(&lower)
        .ok_or_else(|| JawShiftError::validation("Prepared lower artifact is missing."))?;
    let ArtifactPayload::Subsystem {
        labels: lower_lbls,
        meshes: lower_meshes,
    } = read_artifact(lower_ref, ArtifactKind::Lower)?
    else {
        return Err(JawShiftError::validation("Invalid lower artifact."));
    };

    let upper_count = parents.iter().filter(|&&p| p == 2).count();
    let lower_count = parents.iter().filter(|&&p| p == 3).count();
    let mut allowed_upper = options.upper_labels.clone();
    allowed_upper.insert(1);
    let allowed_lower: BTreeSet<u8> = [3u8, 4, 5, 6].into_iter().collect();
    validate_subsystem(&upper_lbls, &upper_meshes, upper_count, &allowed_upper)?;
    validate_subsystem(&lower_lbls, &lower_meshes, lower_count, &allowed_lower)?;

    let total = options.geometry.voxel_count();
    let mut fragments = vec![0u8; total];
    let max_label = options
        .upper_labels
        .iter()
        .copied()
        .max()
        .unwrap_or(8)
        .max(8) as usize;
    let mut fragment_counts = vec![0u64; max_label + 1];
    let mut anatomy_counts = vec![0u64; 5];

    let mut ui = 0usize;
    let mut li = 0usize;
    for (&flat, &p) in indices.iter().zip(parents.iter()) {
        anatomy_counts[p as usize] += 1;
        let label = match p {
            2 => {
                let v = upper_lbls[ui];
                ui += 1;
                v
            }
            3 => {
                let v = lower_lbls[li];
                li += 1;
                v
            }
            other => anatomy_to_base_fragment(other),
        };
        fragments[flat as usize] = label;
        fragment_counts[label as usize] += 1;
    }
    let bg = (total - indices.len()) as u64;
    fragment_counts[0] = bg;
    anatomy_counts[0] = bg;

    let mut surfaces = BTreeMap::new();
    for (k, m) in upper_meshes {
        surfaces.insert(k, m);
    }
    for (k, m) in lower_meshes {
        surfaces.insert(k, m);
    }
    if let Some(m) = anatomy_meshes.get(&1) {
        surfaces.insert(8, m.clone());
    }
    if let Some(m) = anatomy_meshes.get(&4) {
        surfaces.insert(7, m.clone());
    }

    Ok(PreparedGeometry {
        fragments: Arc::new(fragments),
        surfaces,
        fragment_counts,
        anatomy_counts,
        configuration_key: options.key.clone(),
        document_id: options.document_id.clone(),
        artifacts: options.refs.clone(),
        anatomy_revision: 0,
        anatomy_digest: String::new(),
    })
}

/// Loads or builds prepared fragments and display surfaces for the active scenario.
pub fn prepare_geometry(
    doc: &mut Document,
    progress: Progress<'_>,
    cancel: &CancellationToken,
) -> Result<PreparedGeometry> {
    let options = load_options(doc)?;
    if let Ok(mut result) = load_geometry(&options) {
        report(progress, 1.0, "Loaded prepared fragments");
        result.artifacts = doc.artifacts.clone();
        result.anatomy_revision = doc.anatomy_revision;
        result.anatomy_digest = doc.anatomy_digest();
        return Ok(result);
    }

    let (indices, parents, basis_meshes) = get_basis(doc, progress, cancel)?;
    prepare_subsystem(
        doc,
        true,
        &indices,
        &parents,
        &basis_meshes,
        progress,
        cancel,
    )?;
    prepare_subsystem(
        doc,
        false,
        &indices,
        &parents,
        &basis_meshes,
        progress,
        cancel,
    )?;

    let config_key = doc.configuration_key()?;
    let basis_key = doc.basis_key();
    let upper_key = doc.subsystem_key(true)?;
    let lower_key = doc.subsystem_key(false)?;
    write_artifact(
        doc,
        &config_key,
        ArtifactKind::Scene,
        &ArtifactPayload::Scene {
            basis: basis_key,
            upper: upper_key,
            lower: lower_key,
        },
    )?;

    let mut result = load_geometry(&load_options(doc)?)?;
    result.artifacts = doc.artifacts.clone();
    result.anatomy_revision = doc.anatomy_revision;
    result.anatomy_digest = doc.anatomy_digest();
    report(progress, 1.0, "Prepared fragments ready");
    Ok(result)
}

/// Retains only artifact references used by current cuts and scenarios.
pub fn prune_references(doc: &mut Document) -> Result<()> {
    let mut keep = BTreeSet::new();
    keep.insert(doc.basis_key());
    for cid in CutId::ALL {
        if doc.cuts.contains_key(&cid) {
            keep.insert(doc.cut_key(cid));
        }
    }
    let active = doc.active_scenario.clone();
    let names: Vec<String> = doc.scenarios.keys().map(String::from).collect();
    for name in names {
        doc.active_scenario = name;
        keep.insert(doc.configuration_key()?);
        keep.insert(doc.subsystem_key(true)?);
        keep.insert(doc.subsystem_key(false)?);
    }
    doc.active_scenario = active;
    doc.artifacts.retain(|k, _| keep.contains(k));
    Ok(())
}

/// Validates review sample points directly from saved compact assignments without expanding full volumes.
pub fn sample_labels(doc: &mut Document, points: &[[f64; 3]]) -> Result<Vec<u8>> {
    let options = load_options(doc)?;
    let scene_ref = doc
        .artifacts
        .get(&options.key)
        .ok_or_else(|| JawShiftError::validation("Missing prepared scene artifact."))?;
    let ArtifactPayload::Scene {
        basis,
        upper,
        lower,
    } = read_artifact(scene_ref, ArtifactKind::Scene)?
    else {
        return Err(JawShiftError::validation("Invalid scene artifact."));
    };
    if (basis.clone(), upper.clone(), lower.clone()) != options.expected {
        return Err(JawShiftError::validation(
            "Prepared review belongs to different cuts or anatomy.",
        ));
    }
    let ArtifactPayload::Basis {
        indices,
        parents,
        meshes,
    } = read_artifact(
        doc.artifacts
            .get(&basis)
            .ok_or_else(|| JawShiftError::validation("Missing basis artifact."))?,
        ArtifactKind::Basis,
    )?
    else {
        return Err(JawShiftError::validation("Invalid basis artifact."));
    };
    validate_basis(&indices, &parents, &meshes, &doc.geometry)?;
    let ArtifactPayload::Subsystem {
        labels: upper_lbls, ..
    } = read_artifact(
        doc.artifacts
            .get(&upper)
            .ok_or_else(|| JawShiftError::validation("Missing upper artifact."))?,
        ArtifactKind::Upper,
    )?
    else {
        return Err(JawShiftError::validation("Invalid upper artifact."));
    };
    let ArtifactPayload::Subsystem {
        labels: lower_lbls, ..
    } = read_artifact(
        doc.artifacts
            .get(&lower)
            .ok_or_else(|| JawShiftError::validation("Missing lower artifact."))?,
        ArtifactKind::Lower,
    )?
    else {
        return Err(JawShiftError::validation("Invalid lower artifact."));
    };

    let [nz, ny, nx] = doc.geometry.shape;
    let mut out = vec![0u8; points.len()];
    for (dst, &pt) in out.iter_mut().zip(points.iter()) {
        let xyz = doc
            .geometry
            .world_to_index(doc.plan_to_world(DVec3::from_array(pt)));
        let ix = xyz.x.round() as isize;
        let iy = xyz.y.round() as isize;
        let iz = xyz.z.round() as isize;
        if ix < 0 || iy < 0 || iz < 0 || ix >= nx as isize || iy >= ny as isize || iz >= nz as isize
        {
            continue;
        }
        let flat = doc
            .geometry
            .flat_index(iz as usize, iy as usize, ix as usize) as u32;
        if let Ok(pos) = indices.binary_search(&flat) {
            let p = parents[pos];
            let rank = parents[..pos].iter().filter(|&&v| v == p).count();
            *dst = match p {
                2 => *upper_lbls.get(rank).unwrap_or(&0),
                3 => *lower_lbls.get(rank).unwrap_or(&0),
                other => anatomy_to_base_fragment(other),
            };
        }
    }
    Ok(out)
}

/// Validates shared cut confirmation samples from saved bitpacked cut masks.
pub fn sample_cut_labels(
    doc: &mut Document,
    cut_id: CutId,
    points: &[[f64; 3]],
) -> Result<Vec<u8>> {
    let basis_k = doc.basis_key();
    let ArtifactPayload::Basis {
        indices,
        parents,
        meshes,
    } = read_artifact(
        doc.artifacts
            .get(&basis_k)
            .ok_or_else(|| JawShiftError::validation("Missing basis artifact."))?,
        ArtifactKind::Basis,
    )?
    else {
        return Err(JawShiftError::validation("Invalid basis artifact."));
    };
    validate_basis(&indices, &parents, &meshes, &doc.geometry)?;
    let cut_k = doc.cut_key(cut_id);
    let ArtifactPayload::Cut { masks, bit_len } = read_artifact(
        doc.artifacts
            .get(&cut_k)
            .ok_or_else(|| JawShiftError::validation("Missing cut artifact."))?,
        ArtifactKind::Cut,
    )?
    else {
        return Err(JawShiftError::validation("Invalid cut artifact."));
    };
    let parent_code: u8 = if cut_id.kind() == CutKind::Lefort {
        2
    } else {
        3
    };
    let parent_indices: Vec<u32> = indices
        .iter()
        .zip(parents.iter())
        .filter(|&(_, &p)| p == parent_code)
        .map(|(&idx, _)| idx)
        .collect();
    if bit_len != parent_indices.len() {
        return Err(JawShiftError::validation(
            "Prepared cut mask has unexpected dimensions.",
        ));
    }

    let [nz, ny, nx] = doc.geometry.shape;
    let mut out = vec![0u8; points.len()];
    for (dst, &pt) in out.iter_mut().zip(points.iter()) {
        let xyz = doc
            .geometry
            .world_to_index(doc.plan_to_world(DVec3::from_array(pt)));
        let ix = xyz.x.round() as isize;
        let iy = xyz.y.round() as isize;
        let iz = xyz.z.round() as isize;
        if ix < 0 || iy < 0 || iz < 0 || ix >= nx as isize || iy >= ny as isize || iz >= nz as isize
        {
            continue;
        }
        let flat = doc
            .geometry
            .flat_index(iz as usize, iy as usize, ix as usize);
        *dst = anatomy_to_base_fragment(doc.anatomy[flat]);
        if let Ok(pos) = parent_indices.binary_search(&(flat as u32)) {
            if cut_id.kind() == CutKind::Bsso {
                if get_bit(&masks["left"], pos) {
                    *dst = 3;
                }
                if get_bit(&masks["right"], pos) {
                    *dst = 4;
                }
            } else if get_bit(&masks["inside"], pos) {
                *dst = if parent_code == 2 { 2 } else { 6 };
            }
        }
    }
    Ok(out)
}
