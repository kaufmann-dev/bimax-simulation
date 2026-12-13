//! Bounded sparse volume patches and metadata snapshots for undo/redo.

use std::{collections::BTreeMap, sync::Arc};

use glam::DMat4;

use crate::model::{Cut, CutId, Document, Review, ScenarioMap};

const MAX_HISTORY_BYTES: usize = 512 * 1024 * 1024;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum VolumeField {
    Anatomy,
    Seeds,
    Barriers,
}

#[derive(Clone, Debug)]
pub struct SparsePatch {
    pub field: VolumeField,
    pub indices: Vec<u32>,
    pub before: Vec<u8>,
    pub after: Vec<u8>,
}

impl SparsePatch {
    pub fn byte_size(&self) -> usize {
        self.indices.len() * size_of::<u32>() + self.before.len() + self.after.len()
    }
}

#[derive(Clone, Debug, Default)]
pub struct MetadataState {
    pub anatomy: Option<Arc<Vec<u8>>>,
    pub frame: Option<DMat4>,
    pub scenarios: Option<ScenarioMap>,
    pub active_scenario: Option<String>,
    pub cuts: Option<BTreeMap<CutId, Cut>>,
    pub reviews: Option<BTreeMap<String, Review>>,
    pub view_angles: Option<[f64; 3]>,
    pub symmetry_right: Option<Option<f64>>,
}

impl MetadataState {
    pub fn is_empty(&self) -> bool {
        self.anatomy.is_none()
            && self.frame.is_none()
            && self.scenarios.is_none()
            && self.active_scenario.is_none()
            && self.cuts.is_none()
            && self.reviews.is_none()
            && self.view_angles.is_none()
            && self.symmetry_right.is_none()
    }

    pub fn byte_size(&self) -> usize {
        self.anatomy.as_ref().map_or(0, |a| a.len())
    }
}

#[derive(Clone, Debug)]
pub struct Edit {
    pub name: String,
    pub patches: Vec<SparsePatch>,
    pub before: MetadataState,
    pub after: MetadataState,
}

impl Edit {
    pub fn byte_size(&self) -> usize {
        self.before.byte_size()
            + self.after.byte_size()
            + self
                .patches
                .iter()
                .map(SparsePatch::byte_size)
                .sum::<usize>()
    }

    pub fn changes_anatomy(&self) -> bool {
        self.before.anatomy.is_some()
            || self.before.frame.is_some()
            || self.patches.iter().any(|p| p.field == VolumeField::Anatomy)
    }

    pub fn is_orientation_only(&self) -> bool {
        self.patches.is_empty()
            && self.before.view_angles.is_some()
            && self.before.anatomy.is_none()
            && self.before.frame.is_none()
            && self.before.scenarios.is_none()
            && self.before.cuts.is_none()
            && self.before.reviews.is_none()
            && self.before.symmetry_right.is_none()
    }
}

#[derive(Clone, Debug, Default)]
pub struct History {
    pub undo_stack: Vec<Edit>,
    pub redo_stack: Vec<Edit>,
}

impl History {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn clear(&mut self) {
        self.undo_stack.clear();
        self.redo_stack.clear();
    }

    pub fn can_undo(&self) -> bool {
        !self.undo_stack.is_empty()
    }

    pub fn can_redo(&self) -> bool {
        !self.redo_stack.is_empty()
    }

    pub fn push(&mut self, edit: Edit) {
        if edit.patches.is_empty() && edit.before.is_empty() && edit.after.is_empty() {
            return;
        }
        self.undo_stack.push(edit);
        self.redo_stack.clear();
        while self.undo_stack.len() > 1
            && self.undo_stack.iter().map(Edit::byte_size).sum::<usize>() > MAX_HISTORY_BYTES
        {
            self.undo_stack.remove(0);
        }
    }

    pub fn peek(&self, forward: bool) -> Option<&Edit> {
        if forward {
            self.redo_stack.last()
        } else {
            self.undo_stack.last()
        }
    }

    pub fn apply(&mut self, doc: &mut Document, forward: bool) -> bool {
        let edit = if forward {
            self.redo_stack.pop()
        } else {
            self.undo_stack.pop()
        };
        let Some(edit) = edit else {
            return false;
        };

        let old_key = doc.configuration_key().ok();

        for patch in &edit.patches {
            let values = if forward { &patch.after } else { &patch.before };
            match patch.field {
                VolumeField::Anatomy => {
                    let target = Arc::make_mut(&mut doc.anatomy);
                    for (&idx, &val) in patch.indices.iter().zip(values.iter()) {
                        target[idx as usize] = val;
                    }
                }
                VolumeField::Seeds => {
                    for (&idx, &val) in patch.indices.iter().zip(values.iter()) {
                        doc.seeds[idx as usize] = val;
                    }
                }
                VolumeField::Barriers => {
                    for (&idx, &val) in patch.indices.iter().zip(values.iter()) {
                        doc.barriers[idx as usize] = val;
                    }
                }
            }
        }

        let state = if forward { &edit.after } else { &edit.before };
        if let Some(anatomy) = &state.anatomy {
            doc.anatomy = Arc::clone(anatomy);
        }
        if let Some(frame) = state.frame {
            doc.frame = frame;
        }
        if let Some(scenarios) = &state.scenarios {
            doc.scenarios = scenarios.clone();
        }
        if let Some(active) = &state.active_scenario {
            doc.active_scenario = active.clone();
        }
        if let Some(cuts) = &state.cuts {
            doc.cuts = cuts.clone();
        }
        if let Some(reviews) = &state.reviews {
            doc.reviews = reviews.clone();
        }
        if let Some(view_angles) = state.view_angles {
            doc.view_angles = view_angles;
        }
        if let Some(symmetry_right) = state.symmetry_right {
            doc.symmetry_right = symmetry_right;
        }

        if !doc.scenarios.contains_key(&doc.active_scenario)
            && let Some(first) = doc.scenarios.first_key()
        {
            doc.active_scenario = first.to_string();
        }

        let anatomy_changed = edit.changes_anatomy();
        if anatomy_changed {
            doc.anatomy_revision += 1;
            doc.reviews.clear();
            for cut in doc.cuts.values_mut() {
                cut.accepted = false;
                cut.confirmations.clear();
            }
        }
        let new_key = doc.configuration_key().ok();
        if anatomy_changed || old_key != new_key {
            doc.fragments = None;
            doc.fragments_key = None;
        }
        doc.revision += 1;

        if forward {
            self.undo_stack.push(edit);
        } else {
            self.redo_stack.push(edit);
        }
        true
    }
}
