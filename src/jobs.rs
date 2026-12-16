//! Cancellable single-slot background worker thread for heavy volume, surface, and I/O jobs.

use std::{
    collections::{BTreeMap, BTreeSet},
    path::PathBuf,
    sync::Arc,
    thread,
};

use crossbeam_channel::{Receiver, Sender, unbounded};

use crate::{
    engine::{
        VoxelRoi, component_indices, default_cuts, label_counts, load_volume, separate,
        validate_fragment_preview,
    },
    error::{CancellationToken, JawShiftError, Result},
    model::{ArtifactRef, Document},
    prepared::{LoadOptions, PreparedGeometry, anatomy_display, load_geometry, prepare_geometry},
    storage::{FileVersion, export_labelmaps, file_version, load_project, save_project},
    surface_cache::cached_surfaces,
    surfaces::Mesh,
};

#[derive(Clone, Debug)]
pub enum JobRequest {
    ImportVolume {
        path: PathBuf,
    },
    OpenProject {
        path: PathBuf,
    },
    Separate {
        doc: Document,
        roi: Option<VoxelRoi>,
    },
    CutsPreview {
        doc: Document,
    },
    PrepareScene {
        doc: Document,
    },
    LoadPrepared {
        options: LoadOptions,
    },
    BuildSurfaces {
        doc: Document,
        anatomy_only: bool,
    },
    SelectComponent {
        doc: Document,
        xyz: [f64; 3],
        label: u8,
    },
    SaveProject {
        doc: Document,
        path: PathBuf,
        expected_version: Option<FileVersion>,
    },
    ExportLabelmaps {
        doc: Document,
        path: PathBuf,
    },
    ExportImages {
        doc: Document,
        meshes: BTreeMap<u8, Mesh>,
        hidden: BTreeSet<u8>,
        out_dir: PathBuf,
    },
    ExportReport {
        doc: Document,
        meshes: BTreeMap<u8, Mesh>,
        hidden: BTreeSet<u8>,
        out_path: PathBuf,
        project_path: Option<PathBuf>,
        dirty: bool,
        patient: String,
        birth_date: String,
        case_id: String,
        surgeon: String,
        notes: String,
    },
}

#[derive(Debug)]
pub enum JobOutput {
    Opened {
        is_import: bool,
        path: PathBuf,
        file_version: Option<FileVersion>,
        document: Box<Document>,
        anatomy_meshes: BTreeMap<u8, Mesh>,
        fragment_meshes: Option<BTreeMap<u8, Mesh>>,
        anatomy_counts: Vec<u64>,
    },
    Separated {
        proposal: Arc<Vec<u8>>,
        surfaces: BTreeMap<u8, Mesh>,
        anatomy_counts: Vec<u64>,
    },
    CutsPreview(PreparedGeometry),
    ScenePrepared(PreparedGeometry),
    NeedsPreparation {
        configuration_key: String,
        document_id: String,
    },
    SurfacesBuilt {
        fragment_mode: bool,
        surfaces: BTreeMap<u8, Mesh>,
        anatomy_counts: Vec<u64>,
        configuration_key: String,
        artifacts: BTreeMap<String, ArtifactRef>,
        anatomy_revision: u64,
        anatomy_digest: String,
        document_id: String,
    },
    ComponentSelected {
        indices: Vec<u32>,
        label: u8,
    },
    Saved {
        path: PathBuf,
        file_version: FileVersion,
        artifacts: BTreeMap<String, ArtifactRef>,
        document_id: String,
    },
    ExportedLabelmaps {
        manifest_path: PathBuf,
        artifacts: BTreeMap<String, ArtifactRef>,
    },
    ExportedImages {
        paths: Vec<PathBuf>,
    },
    ExportedReport {
        path: PathBuf,
    },
}

#[derive(Debug)]
pub enum JobEvent {
    Progress {
        id: u64,
        fraction: f32,
        message: String,
    },
    Finished {
        id: u64,
        revision: Option<u64>,
        result: Result<JobOutput>,
    },
}

/// Manages one cancellable background computation at a time without blocking the UI thread.
pub struct JobRunner {
    next_id: u64,
    active: Option<(u64, CancellationToken)>,
    tx: Sender<JobEvent>,
    rx: Receiver<JobEvent>,
    on_wake: Option<Arc<dyn Fn() + Send + Sync>>,
}

pub type JobCompletion = (Option<u64>, Result<JobOutput>);
pub type PollUpdate = (Option<(f32, String)>, Option<JobCompletion>);

impl Default for JobRunner {
    fn default() -> Self {
        Self::new(None)
    }
}

impl JobRunner {
    pub fn new(on_wake: Option<Arc<dyn Fn() + Send + Sync>>) -> Self {
        let (tx, rx) = unbounded();
        Self {
            next_id: 1,
            active: None,
            tx,
            rx,
            on_wake,
        }
    }

    pub fn is_busy(&self) -> bool {
        self.active.is_some()
    }

    pub fn cancel(&mut self) {
        if let Some((_, token)) = &self.active {
            token.cancel();
        }
    }

    pub fn submit(&mut self, request: JobRequest, revision: Option<u64>) -> Result<u64> {
        if self.is_busy() {
            return Err(JawShiftError::validation(
                "A computation is already running.",
            ));
        }
        let id = self.next_id;
        self.next_id += 1;
        let token = CancellationToken::new();
        self.active = Some((id, token.clone()));

        let tx = self.tx.clone();
        let wake = self.on_wake.clone();
        thread::spawn(move || {
            let progress_tx = tx.clone();
            let progress_wake = wake.clone();
            let progress_cb = move |fraction: f32, message: &str| {
                let _ = progress_tx.send(JobEvent::Progress {
                    id,
                    fraction,
                    message: message.to_string(),
                });
                if let Some(w) = &progress_wake {
                    w();
                }
            };
            let result = execute_job(request, &progress_cb, &token);
            let _ = tx.send(JobEvent::Finished {
                id,
                revision,
                result,
            });
            if let Some(w) = &wake {
                w();
            }
        });

        Ok(id)
    }

    /// Drains pending events; returns `(latest_progress, completed_job)` discarding cancelled results.
    pub fn poll(&mut self) -> PollUpdate {
        let mut latest_progress = None;
        let mut finished = None;
        while let Ok(event) = self.rx.try_recv() {
            match event {
                JobEvent::Progress {
                    id,
                    fraction,
                    message,
                } => {
                    if self
                        .active
                        .as_ref()
                        .is_some_and(|(aid, t)| *aid == id && !t.is_cancelled())
                    {
                        latest_progress = Some((fraction, message));
                    }
                }
                JobEvent::Finished {
                    id,
                    revision,
                    result,
                } => {
                    if let Some((aid, token)) = &self.active
                        && *aid == id
                    {
                        let was_cancelled = token.is_cancelled();
                        self.active = None;
                        if was_cancelled {
                            finished = Some((revision, Err(JawShiftError::Cancelled)));
                        } else {
                            finished = Some((revision, result));
                        }
                    }
                }
            }
        }
        (latest_progress, finished)
    }
}

fn execute_job(
    request: JobRequest,
    progress: &(dyn Fn(f32, &str) + Sync + Send),
    cancel: &CancellationToken,
) -> Result<JobOutput> {
    match request {
        JobRequest::ImportVolume { path } => {
            let version = file_version(&path);
            let mut doc = load_volume(&path, Some(progress), cancel)?;
            let (anatomy_meshes, counts) = anatomy_display(&mut doc, Some(progress), cancel)?;
            if file_version(&path) != version {
                return Err(JawShiftError::conflict(
                    "External file conflict during loading. Retry opening the file.",
                ));
            }
            Ok(JobOutput::Opened {
                is_import: true,
                path,
                file_version: version,
                document: Box::new(doc),
                anatomy_meshes,
                fragment_meshes: None,
                anatomy_counts: counts,
            })
        }
        JobRequest::OpenProject { path } => {
            let version = file_version(&path);
            let mut doc = load_project(&path)?;
            if doc.cuts.is_empty() {
                doc.cuts = default_cuts(&doc)?;
            }
            let (anatomy_meshes, counts) = anatomy_display(&mut doc, Some(progress), cancel)?;
            let mut fragment_meshes = None;
            if doc.cuts_accepted() {
                let prepared = prepare_geometry(&mut doc, Some(progress), cancel)?;
                validate_fragment_preview(
                    &mut doc,
                    &prepared.fragments,
                    &prepared.fragment_counts,
                    &counts,
                )?;
                doc.fragments = Some(prepared.fragments);
                doc.fragments_key = Some(doc.configuration_key()?);
                fragment_meshes = Some(prepared.surfaces);
            }
            if file_version(&path) != version {
                return Err(JawShiftError::conflict(
                    "External file conflict during loading. Retry opening the file.",
                ));
            }
            Ok(JobOutput::Opened {
                is_import: false,
                path,
                file_version: version,
                document: Box::new(doc),
                anatomy_meshes,
                fragment_meshes,
                anatomy_counts: counts,
            })
        }
        JobRequest::Separate { doc, roi } => {
            let proposal = separate(&doc, roi, Some(progress), cancel)?;
            let surfaces = cached_surfaces(&proposal, &doc.geometry, Some(progress), cancel)?;
            let counts = label_counts(&proposal, 4);
            Ok(JobOutput::Separated {
                proposal: Arc::new(proposal),
                surfaces,
                anatomy_counts: counts,
            })
        }
        JobRequest::CutsPreview { mut doc } => {
            let prepared = prepare_geometry(&mut doc, Some(progress), cancel)?;
            Ok(JobOutput::CutsPreview(prepared))
        }
        JobRequest::PrepareScene { mut doc } => {
            if !doc.cuts_accepted() {
                return Err(JawShiftError::validation(
                    "Preview and accept the selected cuts before movement.",
                ));
            }
            let prepared = prepare_geometry(&mut doc, Some(progress), cancel)?;
            validate_fragment_preview(
                &mut doc,
                &prepared.fragments,
                &prepared.fragment_counts,
                &prepared.anatomy_counts,
            )?;
            Ok(JobOutput::ScenePrepared(prepared))
        }
        JobRequest::LoadPrepared { options } => match load_geometry(&options) {
            Ok(prepared) => Ok(JobOutput::ScenePrepared(prepared)),
            Err(_) => Ok(JobOutput::NeedsPreparation {
                configuration_key: options.key,
                document_id: options.document_id,
            }),
        },
        JobRequest::BuildSurfaces {
            mut doc,
            anatomy_only,
        } => {
            let fragment_mode = doc.fragments.is_some() && !anatomy_only;
            let config_key = doc.configuration_key()?;
            if fragment_mode {
                let prepared = prepare_geometry(&mut doc, Some(progress), cancel)?;
                let digest = doc.anatomy_digest();
                Ok(JobOutput::SurfacesBuilt {
                    fragment_mode: true,
                    surfaces: prepared.surfaces,
                    anatomy_counts: prepared.anatomy_counts,
                    configuration_key: config_key,
                    artifacts: doc.artifacts,
                    anatomy_revision: doc.anatomy_revision,
                    anatomy_digest: digest,
                    document_id: doc.identity,
                })
            } else {
                let (surfaces, counts) = anatomy_display(&mut doc, Some(progress), cancel)?;
                let digest = doc.anatomy_digest();
                Ok(JobOutput::SurfacesBuilt {
                    fragment_mode: false,
                    surfaces,
                    anatomy_counts: counts,
                    configuration_key: config_key,
                    artifacts: doc.artifacts,
                    anatomy_revision: doc.anatomy_revision,
                    anatomy_digest: digest,
                    document_id: doc.identity,
                })
            }
        }
        JobRequest::SelectComponent { doc, xyz, label } => {
            let indices = component_indices(&doc, xyz)?;
            Ok(JobOutput::ComponentSelected { indices, label })
        }
        JobRequest::SaveProject {
            mut doc,
            path,
            expected_version,
        } => {
            if !doc.cuts_accepted() {
                doc.fragments = None;
                doc.fragments_key = None;
            }
            let new_ver = save_project(
                &mut doc,
                &path,
                Some(expected_version),
                true,
                Some(progress),
                cancel,
            )?;
            Ok(JobOutput::Saved {
                path,
                file_version: new_ver,
                artifacts: doc.artifacts,
                document_id: doc.identity,
            })
        }
        JobRequest::ExportLabelmaps { mut doc, path } => {
            let manifest_path = export_labelmaps(&mut doc, &path, Some(progress), cancel)?;
            Ok(JobOutput::ExportedLabelmaps {
                manifest_path,
                artifacts: doc.artifacts,
            })
        }
        JobRequest::ExportImages {
            doc,
            meshes,
            hidden,
            out_dir,
        } => {
            progress(0.1, "Rendering standardized scenario views…");
            let scene = crate::scene::Scene::new_headless(doc, meshes, hidden)?;
            let paths = scene.export_scenario_images(&out_dir)?;
            Ok(JobOutput::ExportedImages { paths })
        }
        JobRequest::ExportReport {
            doc,
            meshes,
            hidden,
            out_path,
            project_path,
            dirty,
            patient,
            birth_date,
            case_id,
            surgeon,
            notes,
        } => {
            progress(0.1, "Rendering pre-op and planned views for the report…");
            let case = crate::report::CaseInfo {
                patient,
                birth_date,
                case_id,
                surgeon,
                notes,
            };
            let scene = crate::scene::Scene::new_headless(doc.clone(), meshes, hidden)?;
            let exported = crate::report::export_report(
                &scene,
                &doc,
                &out_path,
                project_path.as_deref(),
                dirty,
                &case,
            )?;
            Ok(JobOutput::ExportedReport { path: exported })
        }
    }
}
