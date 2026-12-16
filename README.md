# JawShift

[Install](#install) · [Workflow](#workflow) · [Controls](#controls) · [Command line](#command-line) ·
[Exports](#exports) · [Development](#development)

Explore jaw movements in 3D from a binary bone volume on Windows, macOS and Linux. JawShift separates the skull and
mandible, defines reusable geometric osteotomies, and compares movement scenarios in linked slice and 3D views. The
headless `jawshift-cli` lets scripts and AI agents inspect, edit, preview and export from the same `.jawshift`
projects.

> **Not a medical device.** JawShift is a geometric exploration tool. Bone-interference detection, occlusion, condylar
> seating, soft-tissue prediction and clinical feasibility are outside its scope.

## Install

Installers bundle both `jawshift` and `jawshift-cli`. Because they are not signed with a paid certificate,
downloading them from a terminal avoids browser SmartScreen/Gatekeeper warnings.

**Windows** (PowerShell):

```powershell
curl.exe -fLO https://github.com/kaufmann-dev/jawshift/releases/latest/download/jawshift-windows-x64-setup.exe
.\jawshift-windows-x64-setup.exe
```

**macOS** 11 or newer, Apple Silicon and Intel (then drag JawShift into Applications):

```sh
curl -fLO https://github.com/kaufmann-dev/jawshift/releases/latest/download/jawshift-macos-universal.dmg
open jawshift-macos-universal.dmg
```

**Fedora:**

```sh
sudo dnf install https://github.com/kaufmann-dev/jawshift/releases/latest/download/jawshift-linux-x86_64.rpm
```

**Debian and Ubuntu:**

```sh
curl -fLO https://github.com/kaufmann-dev/jawshift/releases/latest/download/jawshift-linux-amd64.deb
sudo apt install ./jawshift-linux-amd64.deb
```

**Other Linux:** download [`jawshift-linux-x86_64.AppImage`][appimage], run `chmod +x` on it and start it.

If you used a browser and see a warning:

- **Windows:** choose **More info**, then **Run anyway**.
- **macOS:** open **System Settings**, **Privacy & Security**, and choose **Open Anyway**.

## Workflow

Open a 3D binary NIfTI bone mask (`.nii` or `.nii.gz`, values `0` and `1`) or an existing `.jawshift` project from the
window, by drag-and-drop, or via `jawshift <file>`.

1. **Orient:** align the whole skull with display pitch, roll and yaw (shared across scenarios and image exports) and
   set the head reference frame before placing cuts or pivots.
2. **Separate:** split the skull from the mandible using seed painting, watershed preview, assignment/barrier brushes,
   polygon edits and connected-component reassignment.
3. **Cut:** enable reusable shared cuts for the active scenario — Le Fort I, II, III, Modified II/III, BSSO and
   genioplasty, including nested upper-jaw combinations such as Le Fort III + I — edit planes interactively in 3D or
   numerically, confirm pieces and accept.
4. **Move:** adjust linked jaws, upper-jaw fragments, distal mandible and chin with parent-relative inheritance, rotate
   BSSO proximal segments independently about fixed condyle pivots, define symmetry landmarks/measurements in the
   planning frame, and duplicate scenarios to compare plans.

Projects save atomically in `.jawshift` format version 6 (ZIP archive with NIfTI masks and native prepared artifacts).
Desktop overwrites keep a timestamped `.backup-` copy and detect external file changes; earlier Python v5 project files
are not opened.

## Controls

| Action                          | Slice views            | 3D view                  |
| ------------------------------- | ---------------------- | ------------------------ |
| Drag                            | Move crosshair / paint | Upright orbit / cut drag |
| Wheel                           | Change slice           | Zoom                     |
| Middle drag or Shift + drag     | Pan                    | Pan                      |
| Ctrl/Cmd + I / O / S / Shift+S  | Import / Open / Save   | Import / Open / Save     |
| Ctrl/Cmd + Z / Ctrl/Cmd+Shift+Z | Undo / Redo            | Undo / Redo              |
| 1                               | —                      | Right-profile view       |
| F11 / Esc                       | —                      | Expand / restore 3D      |

## Command line

`jawshift-cli` runs without a display server and prints one JSON object on stdout (or `{"error": "..."}` with exit
code 1). List commands with `jawshift-cli --help`.

- **Inspect:** `inspect`, `measurements`
- **Edit (in-place atomic save, no backup):** `create-scenario`, `select-scenario`, `select-cuts`, `replace-cut`,
  `set-movement`, `reset-pivot`, `set-proximal`, `reset-proximal`, `set-symmetry`, `set-measurement`,
  `remove-measurement`, `set-orientation`, `set-landmark`, `remove-landmark`, `confirm-fragment`, and atomic `batch`
- **Review:** `prepare`, `preview` (contact sheet, 3D views, or axial/coronal/sagittal slices), `pick`, `accept`
- **Export:** `export-labelmaps`, `export-images`, `export-report`, `export-aligners`

Points use baseline planning Right/Anterior/Superior millimetres; rotations use pitch, roll and yaw in degrees applied
as `Rz(yaw) Ry(roll) Rx(pitch)` about the pivot.

## Exports

- **Fragment labelmaps:** per-fragment binary `.nii.gz` masks on a shared physical grid plus `manifest.json`.
- **Scenario images:** right, left, front and 40° bird's-eye PNGs plus a labeled contact sheet.
- **Surgeon report (PDF):** landscape A4 before/after comparison views, movement hierarchy table, landmarks and symmetry
  measurements. Optional case details are never saved in the project.
- **Aligner movements:** `movements.toml` (`forward_mm`, `up_mm`, `left_mm`) from an
  [opensource-aligners](https://github.com/kaufmann-dev/opensource-aligners) `landmarks.json`.

## Development

JawShift is written in pure Rust (`unsafe_code = "forbid"`). [rustup](https://rustup.rs) installs the toolchain pinned
in `rust-toolchain.toml` automatically.

```sh
cargo run --release --example phantom -- /tmp/phantom.nii.gz 64   # write a synthetic bone mask
cargo run --release --bin jawshift -- /tmp/phantom.nii.gz
cargo test --locked
```

Headless rendering and UI tests require a graphics driver (software Vulkan such as Mesa Lavapipe is sufficient).

To release, update `version` in `Cargo.toml`, commit on `main`, and push a matching tag such as `v0.3.0`. GitHub Actions
builds and publishes all platform installers.

[appimage]: https://github.com/kaufmann-dev/jawshift/releases/latest/download/jawshift-linux-x86_64.AppImage
