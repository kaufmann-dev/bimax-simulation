//! Error types, bounded memory helpers, and cooperative cancellation.

use std::sync::{
    Arc,
    atomic::{AtomicBool, Ordering},
};

use thiserror::Error;

/// Maximum working memory budget for full-volume operations (16 GiB).
pub const MEMORY_BUDGET: u64 = 16 * 1024 * 1024 * 1024;
/// Maximum number of voxels supported in a single 3D volume.
pub const MAX_VOXELS: usize = i32::MAX as usize;

#[derive(Debug, Error)]
pub enum JawShiftError {
    #[error("{0}")]
    Validation(String),
    #[error("{0}")]
    Conflict(String),
    #[error("Computation cancelled.")]
    Cancelled,
    #[error("{0}")]
    MemoryLimit(String),
    #[error("I/O error: {0}")]
    Io(#[from] std::io::Error),
    #[error("JSON error: {0}")]
    Json(#[from] serde_json::Error),
    #[error("Archive error: {0}")]
    Zip(#[from] zip::result::ZipError),
    #[error("Rendering error: {0}")]
    Render(String),
    #[error("PDF error: {0}")]
    Pdf(String),
}

pub type Result<T> = std::result::Result<T, JawShiftError>;

impl JawShiftError {
    pub fn validation(message: impl Into<String>) -> Self {
        Self::Validation(message.into())
    }

    pub fn conflict(message: impl Into<String>) -> Self {
        Self::Conflict(message.into())
    }

    pub fn memory(message: impl Into<String>) -> Self {
        Self::MemoryLimit(message.into())
    }

    pub fn render(message: impl Into<String>) -> Self {
        Self::Render(message.into())
    }

    pub fn pdf(message: impl Into<String>) -> Self {
        Self::Pdf(message.into())
    }
}

/// Validates 3D dimensions and returns their checked total voxel count.
pub fn checked_voxel_count(shape: [usize; 3]) -> Result<usize> {
    if shape.contains(&0) {
        return Err(JawShiftError::validation(
            "Project volume dimensions must be positive.",
        ));
    }
    let count = shape[0]
        .checked_mul(shape[1])
        .and_then(|v| v.checked_mul(shape[2]))
        .ok_or_else(|| {
            JawShiftError::validation("Project volume dimensions are invalid or too large.")
        })?;
    if count > MAX_VOXELS {
        return Err(JawShiftError::validation(
            "Project volume dimensions are invalid or too large.",
        ));
    }
    Ok(count)
}

/// Cooperative cancellation token shared across background tasks and `rayon` loops.
#[derive(Clone, Debug, Default)]
pub struct CancellationToken(Arc<AtomicBool>);

impl CancellationToken {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn cancel(&self) {
        self.0.store(true, Ordering::Release);
    }

    pub fn is_cancelled(&self) -> bool {
        self.0.load(Ordering::Acquire)
    }

    pub fn check(&self) -> Result<()> {
        if self.is_cancelled() {
            Err(JawShiftError::Cancelled)
        } else {
            Ok(())
        }
    }
}

/// Optional progress reporting callback `(fraction 0..=1, message)`.
pub type Progress<'a> = Option<&'a (dyn Fn(f32, &str) + Sync + Send)>;

pub fn report(progress: Progress<'_>, fraction: f32, message: &str) {
    if let Some(callback) = progress {
        callback(fraction.clamp(0.0, 1.0), message);
    }
}
