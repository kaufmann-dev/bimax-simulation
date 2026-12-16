# AGENTS.md

## Overview

Pure-Rust cross-platform surgical bone movement simulator (`jawshift` GUI + `jawshift-cli` headless CLI). Crate-wide
`unsafe_code = "forbid"` in `Cargo.toml`; Rust toolchain pinned in `rust-toolchain.toml`.

## Commands

Ensure `$HOME/.cargo/bin` is on `PATH` if `cargo` is not found by default.

```sh
cargo fmt --check
cargo check --locked --all-targets
cargo clippy --locked --all-targets -- -D warnings
cargo test --locked
cargo build --locked --release --bins --examples
```

Regenerate third-party license notices when dependencies change:

```sh
cargo about generate -c packaging/about.toml packaging/about.hbs -o packaging/third-party-licenses.txt
```

Validate Linux packaging metadata:

```sh
xmllint --noout packaging/jawshift.xml
```

`.cargo/config.toml` sets `RUST_TEST_THREADS = "1"`. Headless `wgpu` rendering and `egui_kittest` UI tests run directly
against a GPU or software Vulkan (Mesa Lavapipe).

## Architecture

- `src/geometry.rs`, `src/nifti.rs`, `src/model.rs`, `src/history.rs`: 3D geometry, pure-Rust NIfTI-1/2 I/O, canonical
  document model, 512 MiB bounded sparse-patch undo/redo.
- `src/engine.rs`, `src/surfaces.rs`, `src/bvh.rs`, `src/surface_cache.rs`: 3D EDT + watershed separation, slabbed
  osteotomy cutting, parallel Discrete Surface Nets + QEM decimation, BVH ray picking, private local mesh cache
  (`JAWS\x01`).
- `src/storage.rs`, `src/prepared.rs`, `src/symmetry.rs`, `src/aligners.rs`: `.jawshift` v6 ZIP archive & optimistic
  file versioning, gzipped binary artifacts (`JAWA\x01`), planning-frame symmetry metrics, `opensource-aligners` TOML
  export.
- `src/commands.rs`, `src/jobs.rs`, `src/cli.rs`: Atomic transactional command execution shared by GUI and CLI,
  single-slot cancellable background worker, `jawshift-cli` JSON interface.
- `src/render.rs`, `src/scene.rs`, `src/report.rs`, `src/views.rs`, `src/app.rs`, `src/ui.rs`, `src/theme.rs`: Shared
  `wgpu` 30 mesh/wireframe/gizmo renderer, offscreen views & contact sheets, `krilla` A4 landscape PDF reports, and
  `eframe`/`egui` 4-pane desktop UI.

## Critical Invariants

- **Coordinates:** Volume buffers are ZYX-indexed; world space is LPS+. NIfTI headers use RAS+ (`diag(-1, -1, 1)`
  conversion on read/write). Planning space is Right/Anterior/Superior (`doc.frame` defaults to `diag(-1, -1, 1, 1)`).
- **Rotations:** Extrinsic XYZ `Rz(yaw) * Ry(roll) * Rx(pitch)` in degrees about the pivot; proximal BSSO segments
  rotate around fixed condyle pivots without translation or parent inheritance.
- **Project format:** Clean-break `.jawshift` v6 only (`"format": "jawshift"`, `"version": 6`, `JAWA\x01` artifacts).
  Do not add compatibility shims for older formats or `.bimax` projects. Keep `Cargo.lock` committed.
- **Releases:** `Cargo.toml` `version` must match the `v*` git tag enforced by `.github/workflows/ci.yml`.
