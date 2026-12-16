//! Landscape A4 surgeon plan summary PDF generator using `krilla` and bundled Inter fonts.

use std::{
    collections::BTreeMap,
    fs,
    io::{Cursor, Write},
    path::{Path, PathBuf},
    sync::Arc,
};

use ab_glyph::{Font as AbFont, FontRef, PxScale, ScaleFont};
use image::{ImageFormat, RgbaImage};
use jiff::ZonedDateTime;
use krilla::{
    Document as PdfDocument,
    color::rgb,
    geom::{PathBuilder, Point, Size, Transform},
    image::Image as PdfImage,
    num::NormalizedF32,
    page::PageSettings,
    paint::{Fill, Stroke},
    surface::Surface,
    text::{Font as PdfFont, TextDirection},
};
use serde::Serialize;
use tempfile::NamedTempFile;

use crate::{
    error::{JawShiftError, Result},
    model::{CutId, Document, MotionTarget, ProximalId},
    scene::{REPORT_IMAGE_SIZE, REPORT_VIEWS, Scene},
    symmetry::{landmark_results, measurement_results},
};

const SCOPE: &str = "Geometric bone simulation from a CT-derived bone volume. Occlusion, interferences, condylar seating and soft tissue are not modelled. For planning discussion only.";
const PAGE_W: f64 = 297.0;
const PAGE_H: f64 = 210.0;
const MARGIN: f64 = 14.0;
const BODY_TOP: f64 = 34.0;
const BODY_BOTTOM: f64 = 194.0;
const GUTTER: f64 = 9.0;
const TABLE_HEADER: f64 = 7.0;
const SECTION_HEIGHT: f64 = 5.0;
const BLOCK_GAP: f64 = 5.5;
const VIEWS_PER_PAGE: usize = 3;
const MM_TO_PT: f64 = 72.0 / 25.4;

const INK_PAGE: (u8, u8, u8) = (0x00, 0x00, 0x00);
const INK_TITLE: (u8, u8, u8) = (0xf4, 0xf4, 0xf6);
const INK_TEXT: (u8, u8, u8) = (0xe3, 0xe3, 0xe7);
const INK_MUTED: (u8, u8, u8) = (0x9b, 0x9b, 0xa3);
const INK_FAINT: (u8, u8, u8) = (0x60, 0x60, 0x67);
const INK_RULE: (u8, u8, u8) = (0x2b, 0x2b, 0x30);
const INK_LINE: (u8, u8, u8) = (0x1c, 0x1c, 0x20);
const INK_ACCENT: (u8, u8, u8) = (0x8a, 0xb4, 0xff);

const INTER_REGULAR: &[u8] = include_bytes!("../assets/fonts/Inter-Regular.ttf");
const INTER_SEMIBOLD: &[u8] = include_bytes!("../assets/fonts/Inter-SemiBold.ttf");
const INTER_BOLD: &[u8] = include_bytes!("../assets/fonts/Inter-Bold.ttf");

#[derive(Clone, Debug, Default, Serialize)]
pub struct CaseInfo {
    pub patient: String,
    pub birth_date: String,
    pub case_id: String,
    pub surgeon: String,
    pub notes: String,
}

#[derive(Clone, Debug, Serialize)]
pub struct ReportMovement {
    pub key: String,
    pub name: String,
    pub detail: String,
    pub level: usize,
    pub values: [Option<f64>; 6],
}

#[derive(Clone, Debug, Serialize)]
pub struct ReportLandmark {
    pub name: String,
    pub segment: String,
    pub values: [f64; 3],
    pub distance_mm: f64,
}

#[derive(Clone, Debug, Serialize)]
pub struct ReportMeasurementValue {
    pub label: String,
    pub unit: &'static str,
    pub before: f64,
    pub after: f64,
    pub change: f64,
}

#[derive(Clone, Debug, Serialize)]
pub struct ReportMeasurement {
    pub name: String,
    pub values: Vec<ReportMeasurementValue>,
}

#[derive(Clone, Debug, Serialize)]
pub struct ReportData {
    pub case: CaseInfo,
    pub generated: String,
    pub version: String,
    pub project: Option<String>,
    pub dirty: bool,
    pub scenario: String,
    pub operations: Vec<String>,
    pub hidden: Vec<String>,
    pub movements: Vec<ReportMovement>,
    pub landmarks: Vec<ReportLandmark>,
    pub measurements: Vec<ReportMeasurement>,
}

/// Planning R/A/S movement as AP (+ forward), vertical (+ down), transverse (+ right), angles.
pub fn clinical_values(translation: [f64; 3], angles: [f64; 3]) -> [f64; 6] {
    [
        translation[1],
        -translation[2],
        translation[0],
        angles[0],
        angles[1],
        angles[2],
    ]
}

fn measurement_label(key: &str) -> (&'static str, &'static str) {
    match key {
        "signed_lateral_mm" => ("Offset from midline, + right", "mm"),
        "height_difference_mm" => ("Height difference, L − R", "mm"),
        "anterior_difference_mm" => ("Anterior difference, L − R", "mm"),
        "lateral_distance_difference_mm" => ("Lateral distance difference, L − R", "mm"),
        "left_frontal_deg" => ("Left ramus, frontal inclination", "°"),
        "right_frontal_deg" => ("Right ramus, frontal inclination", "°"),
        "frontal_difference_deg" => ("Frontal inclination difference, L − R", "°"),
        "left_sagittal_deg" => ("Left ramus, sagittal inclination", "°"),
        "right_sagittal_deg" => ("Right ramus, sagittal inclination", "°"),
        "sagittal_difference_deg" => ("Sagittal inclination difference, L − R", "°"),
        _ => ("Measurement", ""),
    }
}

/// Collects the plan overview without scanning any full voxel array.
pub fn report_data(
    doc: &Document,
    project_path: Option<&Path>,
    dirty: bool,
    case: &CaseInfo,
    hidden: &[String],
) -> Result<ReportData> {
    let descriptors = doc.fragment_descriptors()?;
    let names = doc.fragment_names()?;
    let labels = doc.fragment_labels()?;
    let identities: BTreeMap<String, String> = descriptors
        .values()
        .map(|f| (f.id.clone(), f.name.clone()))
        .collect();

    let upper_cuts = doc.upper_cuts()?;
    let selected = &doc.scenario().cut_ids;
    let bsso = selected.contains(&CutId::Bsso);
    let genio = selected.contains(&CutId::Genio);

    let mut movements = Vec::new();
    let linked_m = &doc.scenario().motions[&MotionTarget::Linked];
    movements.push(ReportMovement {
        key: "linked".into(),
        name: "Both jaws".into(),
        detail: "Maxillomandibular complex".into(),
        level: 0,
        values: clinical_values(linked_m.translation, linked_m.angles).map(Some),
    });
    for (idx, cid) in upper_cuts.iter().rev().enumerate() {
        let label = labels[&cid.fragment_id()];
        let target = cid.to_motion_target().unwrap();
        let m = &doc.scenario().motions[&target];
        movements.push(ReportMovement {
            key: cid.as_str().into(),
            name: names[&label].clone(),
            detail: doc.cuts[cid].name.clone(),
            level: idx + 1,
            values: clinical_values(m.translation, m.angles).map(Some),
        });
    }
    let mand_m = &doc.scenario().motions[&MotionTarget::Mandible];
    movements.push(ReportMovement {
        key: "mandible".into(),
        name: if bsso { "Distal mandible" } else { "Mandible" }.into(),
        detail: if bsso { "BSSO" } else { "" }.into(),
        level: 1,
        values: clinical_values(mand_m.translation, mand_m.angles).map(Some),
    });
    if genio {
        let chin_m = &doc.scenario().motions[&MotionTarget::Chin];
        movements.push(ReportMovement {
            key: "chin".into(),
            name: "Chin".into(),
            detail: "Genioplasty".into(),
            level: 2,
            values: clinical_values(chin_m.translation, chin_m.angles).map(Some),
        });
    }
    if bsso {
        for (pid, side) in [(ProximalId::Left, "Left"), (ProximalId::Right, "Right")] {
            let a = doc.scenario().proximal_rotations[&pid].angles;
            movements.push(ReportMovement {
                key: pid.as_str().into(),
                name: format!("{side} proximal"),
                detail: "BSSO · condyle pivot".into(),
                level: 0,
                values: [None, None, None, Some(a[0]), Some(a[1]), Some(a[2])],
            });
        }
    }

    let mut landmarks = Vec::new();
    for item in landmark_results(doc)? {
        if item.status == "valid"
            && let (Some(d), Some(dist)) = (item.displacement, item.distance_mm)
        {
            landmarks.push(ReportLandmark {
                name: item.name,
                segment: identities
                    .get(&item.fragment)
                    .cloned()
                    .unwrap_or(item.fragment),
                values: [d[1], -d[2], d[0]],
                distance_mm: dist,
            });
        }
    }

    let mut measurements = Vec::new();
    for (name, entry) in measurement_results(doc)? {
        if entry.status != "valid" {
            continue;
        }
        let (Some(before_map), Some(after_map)) = (entry.baseline, entry.moved) else {
            continue;
        };
        let mut vals = Vec::new();
        for (key, after) in after_map {
            if key == "distance_mm" {
                continue;
            }
            let (label, unit) = measurement_label(&key);
            let before = before_map[&key];
            vals.push(ReportMeasurementValue {
                label: label.into(),
                unit,
                before,
                after,
                change: after - before,
            });
        }
        measurements.push(ReportMeasurement { name, values: vals });
    }

    let mut operations: Vec<String> = upper_cuts
        .iter()
        .rev()
        .map(|cid| doc.cuts[cid].name.clone())
        .collect();
    for cid in [CutId::Bsso, CutId::Genio] {
        if selected.contains(&cid) {
            operations.push(doc.cuts[&cid].name.clone());
        }
    }

    let generated = ZonedDateTime::now().strftime("%d %b %Y").to_string();
    Ok(ReportData {
        case: case.clone(),
        generated,
        version: env!("CARGO_PKG_VERSION").into(),
        project: project_path
            .and_then(|p| p.file_name())
            .and_then(|n| n.to_str())
            .map(String::from),
        dirty,
        scenario: doc.active_scenario.clone(),
        operations,
        hidden: hidden.to_vec(),
        movements,
        landmarks,
        measurements,
    })
}

/// Crops both before/after images to their shared non-black content box (`max(r,g,b) > 8`).
pub fn crop_pair(before: &RgbaImage, after: &RgbaImage, padding: f64) -> (RgbaImage, RgbaImage) {
    let w = before.width().min(after.width());
    let h = before.height().min(after.height());
    let mut min_x = w;
    let mut min_y = h;
    let mut max_x = 0u32;
    let mut max_y = 0u32;
    let mut found = false;

    for img in [before, after] {
        for y in 0..h {
            for x in 0..w {
                let p = img.get_pixel(x, y);
                if p[0].max(p[1]).max(p[2]) > 8 {
                    found = true;
                    min_x = min_x.min(x);
                    min_y = min_y.min(y);
                    max_x = max_x.max(x);
                    max_y = max_y.max(y);
                }
            }
        }
    }
    if !found {
        return (before.clone(), after.clone());
    }
    let pad = (f64::from(w.max(h)) * padding).round() as u32;
    let left = min_x.saturating_sub(pad);
    let top = min_y.saturating_sub(pad);
    let right = (max_x + pad).min(w - 1);
    let bottom = (max_y + pad).min(h - 1);
    let cw = right - left + 1;
    let ch = bottom - top + 1;
    (
        image::imageops::crop_imm(before, left, top, cw, ch).to_image(),
        image::imageops::crop_imm(after, left, top, cw, ch).to_image(),
    )
}

#[derive(Clone, Copy)]
enum FontWeight {
    Regular,
    SemiBold,
    #[allow(dead_code)]
    Bold,
}

#[derive(Clone, Copy)]
enum Align {
    Left,
    Right,
}

struct FontKit {
    pdf_regular: PdfFont,
    pdf_semibold: PdfFont,
    pdf_bold: PdfFont,
    ab_regular: FontRef<'static>,
    ab_semibold: FontRef<'static>,
    ab_bold: FontRef<'static>,
}

impl FontKit {
    fn load() -> Result<Self> {
        let make_pdf = |bytes: &'static [u8]| {
            PdfFont::new(Arc::new(bytes.to_vec()).into(), 0)
                .ok_or_else(|| JawShiftError::pdf("Could not load bundled Inter font for PDF."))
        };
        let make_ab = |bytes: &'static [u8]| {
            FontRef::try_from_slice(bytes)
                .map_err(|_| JawShiftError::pdf("Could not parse bundled Inter metrics."))
        };
        Ok(Self {
            pdf_regular: make_pdf(INTER_REGULAR)?,
            pdf_semibold: make_pdf(INTER_SEMIBOLD)?,
            pdf_bold: make_pdf(INTER_BOLD)?,
            ab_regular: make_ab(INTER_REGULAR)?,
            ab_semibold: make_ab(INTER_SEMIBOLD)?,
            ab_bold: make_ab(INTER_BOLD)?,
        })
    }

    fn pdf(&self, w: FontWeight) -> PdfFont {
        match w {
            FontWeight::Regular => self.pdf_regular.clone(),
            FontWeight::SemiBold => self.pdf_semibold.clone(),
            FontWeight::Bold => self.pdf_bold.clone(),
        }
    }

    fn ab(&self, w: FontWeight) -> &FontRef<'static> {
        match w {
            FontWeight::Regular => &self.ab_regular,
            FontWeight::SemiBold => &self.ab_semibold,
            FontWeight::Bold => &self.ab_bold,
        }
    }

    fn text_width_mm(&self, text: &str, pt_size: f64, weight: FontWeight) -> f64 {
        let font = self.ab(weight);
        // ab_glyph px_scale matches typographic em height in points
        let scaled = font.as_scaled(PxScale::from(pt_size as f32));
        let mut width_pt = 0.0f32;
        let mut prev = None;
        for ch in text.chars() {
            let gid = font.glyph_id(ch);
            if let Some(p) = prev {
                width_pt += scaled.kern(p, gid);
            }
            prev = Some(gid);
            width_pt += scaled.h_advance(gid);
        }
        f64::from(width_pt) / MM_TO_PT
    }

    fn wrap_lines(
        &self,
        text: &str,
        pt_size: f64,
        weight: FontWeight,
        width_mm: f64,
    ) -> Vec<String> {
        let mut lines = Vec::new();
        for paragraph in text.split('\n') {
            let mut line = String::new();
            for word in paragraph.split_whitespace() {
                let candidate = if line.is_empty() {
                    word.to_string()
                } else {
                    format!("{line} {word}")
                };
                if !line.is_empty() && self.text_width_mm(&candidate, pt_size, weight) > width_mm {
                    lines.push(line);
                    line = word.to_string();
                } else {
                    line = candidate;
                }
            }
            lines.push(line);
        }
        lines
    }

    fn elide(&self, text: &str, pt_size: f64, weight: FontWeight, width_mm: f64) -> String {
        if self.text_width_mm(text, pt_size, weight) <= width_mm {
            return text.to_string();
        }
        let mut out = String::new();
        for ch in text.chars() {
            let mut test = out.clone();
            test.push(ch);
            test.push('…');
            if self.text_width_mm(&test, pt_size, weight) > width_mm {
                break;
            }
            out.push(ch);
        }
        out.push('…');
        out
    }
}

struct Column {
    heading: &'static str,
    legend: &'static str,
    width: f64,
    align: Align,
}

enum Cell {
    Text(String),
    Segment {
        name: String,
        detail: String,
        level: usize,
    },
    Group(String),
    SubLabel(String),
}

struct Table {
    title: &'static str,
    columns: Vec<Column>,
    rows: Vec<Vec<Cell>>,
    row_height: f64,
    note: &'static str,
    header: bool,
}

struct Placement {
    table_idx: usize,
    x: f64,
    y: f64,
    width: f64,
    start: usize,
    end: usize,
    continued: bool,
}

struct Region {
    page: usize,
    x: f64,
    top: f64,
    width: f64,
    bottom: f64,
    y: f64,
}

fn signed(value: Option<f64>, digits: usize) -> String {
    let Some(v) = value else {
        return String::new();
    };
    if v.abs() < 0.5 * 10f64.powi(-(digits as i32)) {
        return "–".into();
    }
    format!("{v:+.digits$}").replace('-', "−")
}

fn build_tables(fonts: &FontKit, data: &ReportData, width: f64) -> Vec<Table> {
    let mut tables = Vec::new();
    if !data.case.notes.is_empty() {
        let lines = fonts.wrap_lines(&data.case.notes, 7.4, FontWeight::Regular, width - 2.4);
        tables.push(Table {
            title: "Notes",
            columns: vec![Column {
                heading: "",
                legend: "",
                width: 1.0,
                align: Align::Left,
            }],
            rows: lines.into_iter().map(|l| vec![Cell::Text(l)]).collect(),
            row_height: 4.4,
            note: "",
            header: false,
        });
    }

    let movement_columns = vec![
        Column {
            heading: "Segment",
            legend: "",
            width: 0.37,
            align: Align::Left,
        },
        Column {
            heading: "AP mm",
            legend: "+ forward",
            width: 0.105,
            align: Align::Right,
        },
        Column {
            heading: "Vert mm",
            legend: "+ down",
            width: 0.105,
            align: Align::Right,
        },
        Column {
            heading: "Trans mm",
            legend: "+ right",
            width: 0.105,
            align: Align::Right,
        },
        Column {
            heading: "Pitch °",
            legend: "+ CCW",
            width: 0.105,
            align: Align::Right,
        },
        Column {
            heading: "Roll °",
            legend: "+ R down",
            width: 0.105,
            align: Align::Right,
        },
        Column {
            heading: "Yaw °",
            legend: "+ front L",
            width: 0.105,
            align: Align::Right,
        },
    ];
    let movement_rows = data
        .movements
        .iter()
        .map(|m| {
            let mut row = Vec::with_capacity(7);
            row.push(Cell::Segment {
                name: m.name.clone(),
                detail: m.detail.clone(),
                level: m.level,
            });
            for v in m.values {
                row.push(Cell::Text(signed(v, 1)));
            }
            row
        })
        .collect();
    tables.push(Table {
        title: "Planned movements",
        columns: movement_columns,
        rows: movement_rows,
        row_height: 6.6,
        note: "Patient perspective. Indented segments move relative to the segment above them; proximal segments rotate only, about the condyle. Rotations are about the planned pivot.",
        header: true,
    });

    if !data.landmarks.is_empty() {
        let columns = vec![
            Column {
                heading: "Landmark",
                legend: "",
                width: 0.27,
                align: Align::Left,
            },
            Column {
                heading: "Segment",
                legend: "",
                width: 0.22,
                align: Align::Left,
            },
            Column {
                heading: "AP mm",
                legend: "+ forward",
                width: 0.1275,
                align: Align::Right,
            },
            Column {
                heading: "Vert mm",
                legend: "+ down",
                width: 0.1275,
                align: Align::Right,
            },
            Column {
                heading: "Trans mm",
                legend: "+ right",
                width: 0.1275,
                align: Align::Right,
            },
            Column {
                heading: "Total mm",
                legend: "",
                width: 0.1275,
                align: Align::Right,
            },
        ];
        let rows = data
            .landmarks
            .iter()
            .map(|l| {
                vec![
                    Cell::Text(l.name.clone()),
                    Cell::Text(l.segment.clone()),
                    Cell::Text(signed(Some(l.values[0]), 1)),
                    Cell::Text(signed(Some(l.values[1]), 1)),
                    Cell::Text(signed(Some(l.values[2]), 1)),
                    Cell::Text(format!("{:.1}", l.distance_mm)),
                ]
            })
            .collect();
        tables.push(Table {
            title: "Landmark movement",
            columns,
            rows,
            row_height: 4.9,
            note: "",
            header: true,
        });
    }

    if !data.measurements.is_empty() {
        let columns = vec![
            Column {
                heading: "Measurement",
                legend: "",
                width: 0.52,
                align: Align::Left,
            },
            Column {
                heading: "Before",
                legend: "",
                width: 0.16,
                align: Align::Right,
            },
            Column {
                heading: "After",
                legend: "",
                width: 0.16,
                align: Align::Right,
            },
            Column {
                heading: "Change",
                legend: "",
                width: 0.16,
                align: Align::Right,
            },
        ];
        let mut rows = Vec::new();
        for m in &data.measurements {
            rows.push(vec![Cell::Group(m.name.clone())]);
            for v in &m.values {
                let unit_suffix = if v.unit == "mm" {
                    " mm".to_string()
                } else {
                    v.unit.to_string()
                };
                let fmt = |val: f64| {
                    let s = signed(Some(val), 1);
                    if s == "–" {
                        s
                    } else {
                        format!("{s}{unit_suffix}")
                    }
                };
                rows.push(vec![
                    Cell::SubLabel(v.label.clone()),
                    Cell::Text(fmt(v.before)),
                    Cell::Text(fmt(v.after)),
                    Cell::Text(fmt(v.change)),
                ]);
            }
        }
        tables.push(Table {
            title: "Symmetry",
            columns,
            rows,
            row_height: 4.9,
            note: "",
            header: true,
        });
    }

    tables
}

fn note_height_mm(fonts: &FontKit, note: &str, width: f64) -> f64 {
    if note.is_empty() {
        return 0.0;
    }
    let lines = fonts.wrap_lines(note, 6.2, FontWeight::Regular, width);
    lines.len() as f64 * (6.2 * 1.35 / MM_TO_PT) + 2.0
}

fn flow_tables(fonts: &FontKit, tables: &[Table], first: Region) -> Vec<Vec<Placement>> {
    let mut pages: Vec<Vec<Placement>> = vec![Vec::new()];
    let mut queue: Vec<Region> = vec![first];

    let next_region = |queue: &mut Vec<Region>, pages: &mut Vec<Vec<Placement>>| {
        queue.remove(0);
        if queue.is_empty() {
            pages.push(Vec::new());
            let page_idx = pages.len() - 1;
            let width = (PAGE_W - 2.0 * MARGIN - GUTTER) / 2.0;
            for col in 0..2 {
                queue.push(Region {
                    page: page_idx,
                    x: MARGIN + col as f64 * (width + GUTTER),
                    top: BODY_TOP,
                    width,
                    bottom: BODY_BOTTOM,
                    y: BODY_TOP,
                });
            }
        }
    };

    for (table_idx, table) in tables.iter().enumerate() {
        let mut start = 0usize;
        let mut continued = false;
        let fixed = SECTION_HEIGHT + if table.header { TABLE_HEADER } else { 0.0 };
        while start < table.rows.len() {
            let remaining = table.rows.len() - start;
            let whole = fixed
                + remaining as f64 * table.row_height
                + note_height_mm(fonts, table.note, queue[0].width);
            if queue[0].y + whole <= queue[0].bottom {
                let r = &mut queue[0];
                pages[r.page].push(Placement {
                    table_idx,
                    x: r.x,
                    y: r.y,
                    width: r.width,
                    start,
                    end: table.rows.len(),
                    continued,
                });
                r.y += whole + BLOCK_GAP;
                break;
            }
            let available =
                ((queue[0].bottom - queue[0].y - fixed) / table.row_height).floor() as isize;
            if queue[0].y > queue[0].top
                && (whole <= queue[0].bottom - queue[0].top || available < 3)
            {
                next_region(&mut queue, &mut pages);
                continue;
            }
            let count = (available.max(1) as usize).min(remaining.saturating_sub(1).max(1));
            let r = &queue[0];
            pages[r.page].push(Placement {
                table_idx,
                x: r.x,
                y: r.y,
                width: r.width,
                start,
                end: start + count,
                continued,
            });
            start += count;
            next_region(&mut queue, &mut pages);
            continued = true;
        }
    }
    pages
}

fn pt(mm: f64) -> f32 {
    (mm * MM_TO_PT) as f32
}

fn fill_color(c: (u8, u8, u8)) -> Fill {
    Fill {
        paint: rgb::Color::new(c.0, c.1, c.2).into(),
        opacity: NormalizedF32::ONE,
        rule: Default::default(),
    }
}

fn stroke_color(c: (u8, u8, u8), width_mm: f64) -> Stroke {
    Stroke {
        paint: rgb::Color::new(c.0, c.1, c.2).into(),
        width: pt(width_mm),
        ..Default::default()
    }
}

fn draw_rect(surface: &mut Surface<'_>, x: f64, y: f64, w: f64, h: f64, color: (u8, u8, u8)) {
    let mut pb = PathBuilder::new();
    pb.move_to(pt(x), pt(y));
    pb.line_to(pt(x + w), pt(y));
    pb.line_to(pt(x + w), pt(y + h));
    pb.line_to(pt(x), pt(y + h));
    pb.close();
    if let Some(path) = pb.finish() {
        surface.set_fill(Some(fill_color(color)));
        surface.set_stroke(None);
        surface.draw_path(&path);
    }
}

fn draw_line(
    surface: &mut Surface<'_>,
    x1: f64,
    y1: f64,
    x2: f64,
    y2: f64,
    color: (u8, u8, u8),
    width_mm: f64,
) {
    let mut pb = PathBuilder::new();
    pb.move_to(pt(x1), pt(y1));
    pb.line_to(pt(x2), pt(y2));
    if let Some(path) = pb.finish() {
        surface.set_fill(None);
        surface.set_stroke(Some(stroke_color(color, width_mm)));
        surface.draw_path(&path);
    }
}

#[allow(clippy::too_many_arguments)]
fn draw_single_text(
    surface: &mut Surface<'_>,
    fonts: &FontKit,
    x: f64,
    y: f64,
    w: f64,
    h: f64,
    text: &str,
    pt_size: f64,
    weight: FontWeight,
    caps: bool,
    color: (u8, u8, u8),
    align: Align,
) {
    let display = if caps {
        text.to_uppercase()
    } else {
        text.to_string()
    };
    let elided = fonts.elide(&display, pt_size, weight, w);
    let tw = fonts.text_width_mm(&elided, pt_size, weight);
    let tx = match align {
        Align::Left => x,
        Align::Right => x + (w - tw).max(0.0),
    };
    let baseline_y = y + h * 0.5 + (pt_size * 0.34 / MM_TO_PT);
    surface.set_fill(Some(fill_color(color)));
    surface.set_stroke(None);
    surface.draw_text(
        Point::from_xy(pt(tx), pt(baseline_y)),
        fonts.pdf(weight),
        pt_size as f32,
        &elided,
        false,
        TextDirection::Auto,
    );
}

#[allow(clippy::too_many_arguments)]
fn draw_wrapped_text(
    surface: &mut Surface<'_>,
    fonts: &FontKit,
    x: f64,
    y: f64,
    w: f64,
    text: &str,
    pt_size: f64,
    weight: FontWeight,
    color: (u8, u8, u8),
) {
    let lines = fonts.wrap_lines(text, pt_size, weight, w);
    let line_h = pt_size * 1.35 / MM_TO_PT;
    surface.set_fill(Some(fill_color(color)));
    surface.set_stroke(None);
    for (i, line) in lines.iter().enumerate() {
        let baseline_y = y + (i as f64 + 0.8) * line_h;
        surface.draw_text(
            Point::from_xy(pt(x), pt(baseline_y)),
            fonts.pdf(weight),
            pt_size as f32,
            line,
            false,
            TextDirection::Auto,
        );
    }
}

fn encode_pdf_image(img: &RgbaImage) -> Result<PdfImage> {
    let mut png_bytes = Vec::new();
    img.write_to(&mut Cursor::new(&mut png_bytes), ImageFormat::Png)
        .map_err(|e| JawShiftError::pdf(format!("Could not encode report PNG: {e}")))?;
    PdfImage::from_png(Arc::new(png_bytes).into(), true)
        .map_err(|e| JawShiftError::pdf(format!("Could not embed report PNG into PDF: {e}")))
}

fn draw_image_fit(surface: &mut Surface<'_>, img: &PdfImage, x: f64, y: f64, w: f64, h: f64) {
    let (iw, ih) = img.size();
    let iw = f64::from(iw);
    let ih = f64::from(ih);
    let scale = (w / iw).min(h / ih);
    let dw = iw * scale;
    let dh = ih * scale;
    let dx = x + (w - dw) * 0.5;
    let dy = y + (h - dh) * 0.5;
    surface.push_transform(&Transform::from_translate(pt(dx), pt(dy)));
    if let Some(size) = Size::from_wh(pt(dw), pt(dh)) {
        surface.draw_image(img.clone(), size);
    }
    surface.pop();
}

fn draw_header(
    surface: &mut Surface<'_>,
    fonts: &FontKit,
    data: &ReportData,
    label: &str,
    title: &str,
    subtitle: &str,
) {
    let left_w = PAGE_W - 2.0 * MARGIN - 95.0;
    draw_single_text(
        surface,
        fonts,
        MARGIN,
        11.5,
        left_w,
        4.0,
        label,
        6.5,
        FontWeight::SemiBold,
        true,
        INK_ACCENT,
        Align::Left,
    );
    draw_single_text(
        surface,
        fonts,
        MARGIN,
        15.6,
        left_w,
        7.0,
        title,
        13.5,
        FontWeight::SemiBold,
        false,
        INK_TITLE,
        Align::Left,
    );
    draw_single_text(
        surface,
        fonts,
        MARGIN,
        23.0,
        left_w,
        4.0,
        subtitle,
        7.2,
        FontWeight::Regular,
        false,
        INK_MUTED,
        Align::Left,
    );

    let mut details_parts = Vec::new();
    if !data.case.birth_date.is_empty() {
        details_parts.push(format!("Born {}", data.case.birth_date));
    }
    if !data.case.case_id.is_empty() {
        details_parts.push(format!("Case {}", data.case.case_id));
    }
    if !data.case.surgeon.is_empty() {
        details_parts.push(data.case.surgeon.clone());
    }
    details_parts.push(data.generated.clone());
    let details = details_parts.join(" · ");

    let right_x = PAGE_W - MARGIN - 95.0;
    if !data.case.patient.is_empty() {
        draw_single_text(
            surface,
            fonts,
            right_x,
            15.6,
            95.0,
            7.0,
            &data.case.patient,
            10.0,
            FontWeight::SemiBold,
            false,
            INK_TITLE,
            Align::Right,
        );
    }
    draw_single_text(
        surface,
        fonts,
        right_x,
        23.0,
        95.0,
        4.0,
        &details,
        7.2,
        FontWeight::Regular,
        false,
        INK_MUTED,
        Align::Right,
    );
    draw_line(surface, MARGIN, 28.6, PAGE_W - MARGIN, 28.6, INK_RULE, 0.25);
}

fn draw_footer(
    surface: &mut Surface<'_>,
    fonts: &FontKit,
    data: &ReportData,
    page: usize,
    pages: usize,
) {
    draw_line(
        surface,
        MARGIN,
        198.6,
        PAGE_W - MARGIN,
        198.6,
        INK_RULE,
        0.25,
    );
    draw_single_text(
        surface,
        fonts,
        MARGIN,
        199.6,
        200.0,
        4.0,
        SCOPE,
        5.8,
        FontWeight::Regular,
        false,
        INK_FAINT,
        Align::Left,
    );
    let status = if data.dirty {
        "Unsaved project changes · "
    } else {
        ""
    };
    let right_text = format!("{status}JawShift {} · Page {page} of {pages}", data.version);
    draw_single_text(
        surface,
        fonts,
        PAGE_W - MARGIN - 70.0,
        199.6,
        70.0,
        4.0,
        &right_text,
        5.8,
        FontWeight::Regular,
        false,
        INK_FAINT,
        Align::Right,
    );
}

fn draw_comparison(
    surface: &mut Surface<'_>,
    fonts: &FontKit,
    images: &BTreeMap<String, (PdfImage, PdfImage)>,
    views: &[String],
    x: f64,
    w: f64,
    gap: f64,
) {
    if views.is_empty() {
        return;
    }
    let width = (w - gap * (views.len() - 1) as f64) / views.len() as f64;
    let image_top = BODY_TOP + 5.2;
    let row_gap = 3.0;
    let height = (BODY_BOTTOM - image_top - row_gap) / 2.0;

    for (index, view) in views.iter().enumerate() {
        let left = x + index as f64 * (width + gap);
        draw_single_text(
            surface,
            fonts,
            left,
            BODY_TOP,
            width,
            4.0,
            view,
            7.6,
            FontWeight::SemiBold,
            false,
            INK_TITLE,
            Align::Left,
        );
        if let Some((pre, post)) = images.get(view) {
            for (row, (label, img)) in [("Before", pre), ("After", post)].into_iter().enumerate() {
                let top = image_top + row as f64 * (height + row_gap);
                draw_image_fit(surface, img, left, top, width, height);
                draw_single_text(
                    surface,
                    fonts,
                    left,
                    top,
                    width,
                    3.5,
                    label,
                    5.8,
                    FontWeight::SemiBold,
                    true,
                    INK_MUTED,
                    Align::Left,
                );
            }
        }
        draw_line(
            surface,
            left,
            image_top + height + row_gap * 0.5,
            left + width,
            image_top + height + row_gap * 0.5,
            INK_LINE,
            0.18,
        );
    }
}

fn draw_table(surface: &mut Surface<'_>, fonts: &FontKit, table: &Table, placement: &Placement) {
    let x = placement.x;
    let w = placement.width;
    let mut y = placement.y;
    let heading = if placement.continued {
        format!("{} (continued)", table.title)
    } else {
        table.title.to_string()
    };
    draw_single_text(
        surface,
        fonts,
        x,
        y,
        w,
        4.0,
        &heading,
        6.5,
        FontWeight::SemiBold,
        true,
        INK_ACCENT,
        Align::Left,
    );
    y += SECTION_HEIGHT;

    if table.header {
        let mut pos = x;
        for col in &table.columns {
            let cw = col.width * w;
            let inset = matches!(col.align, Align::Left) as u8 as f64 * 1.2;
            draw_single_text(
                surface,
                fonts,
                pos + inset,
                y,
                cw - 1.2,
                3.4,
                col.heading,
                6.2,
                FontWeight::SemiBold,
                false,
                INK_MUTED,
                col.align,
            );
            if !col.legend.is_empty() {
                draw_single_text(
                    surface,
                    fonts,
                    pos + inset,
                    y + 3.2,
                    cw - 1.2,
                    3.0,
                    col.legend,
                    5.6,
                    FontWeight::Regular,
                    false,
                    INK_FAINT,
                    col.align,
                );
            }
            pos += cw;
        }
        y += TABLE_HEADER - 0.6;
        draw_line(surface, x, y, x + w, y, INK_RULE, 0.25);
    }

    for row in &table.rows[placement.start..placement.end] {
        let h = table.row_height;
        if let Some(Cell::Group(group)) = row.first() {
            draw_single_text(
                surface,
                fonts,
                x + 1.2,
                y,
                w - 2.4,
                h,
                group,
                7.4,
                FontWeight::SemiBold,
                false,
                INK_TITLE,
                Align::Left,
            );
        } else {
            let mut pos = x;
            for (col, cell) in table.columns.iter().zip(row.iter()) {
                let cw = col.width * w;
                match cell {
                    Cell::Segment {
                        name,
                        detail,
                        level,
                    } => {
                        let indent = 1.2 + 3.6 * (*level as f64);
                        if *level > 0 {
                            let elbow = pos + indent - 2.4;
                            draw_line(
                                surface,
                                elbow,
                                y + 0.4,
                                elbow,
                                y + h * 0.34,
                                INK_FAINT,
                                0.18,
                            );
                            draw_line(
                                surface,
                                elbow,
                                y + h * 0.34,
                                elbow + 1.5,
                                y + h * 0.34,
                                INK_FAINT,
                                0.18,
                            );
                        }
                        draw_single_text(
                            surface,
                            fonts,
                            pos + indent,
                            y + h * 0.16,
                            cw - indent,
                            h * 0.4,
                            name,
                            7.4,
                            FontWeight::SemiBold,
                            false,
                            INK_TITLE,
                            Align::Left,
                        );
                        draw_single_text(
                            surface,
                            fonts,
                            pos + indent,
                            y + h * 0.52,
                            cw - indent,
                            h * 0.34,
                            detail,
                            6.0,
                            FontWeight::Regular,
                            false,
                            INK_MUTED,
                            Align::Left,
                        );
                    }
                    Cell::SubLabel(label) => {
                        draw_single_text(
                            surface,
                            fonts,
                            pos + 4.0,
                            y,
                            cw - 4.0,
                            h,
                            label,
                            7.4,
                            FontWeight::Regular,
                            false,
                            INK_MUTED,
                            Align::Left,
                        );
                    }
                    Cell::Text(text) => {
                        let color = if text == "–" { INK_FAINT } else { INK_TEXT };
                        let inset = matches!(col.align, Align::Left) as u8 as f64 * 1.2;
                        draw_single_text(
                            surface,
                            fonts,
                            pos + inset,
                            y,
                            cw - 1.2 - inset,
                            h,
                            text,
                            7.4,
                            FontWeight::Regular,
                            false,
                            color,
                            col.align,
                        );
                    }
                    Cell::Group(_) => {}
                }
                pos += cw;
            }
        }
        y += h;
        if table.header {
            draw_line(surface, x, y, x + w, y, INK_LINE, 0.18);
        }
    }

    if !table.note.is_empty() && placement.end == table.rows.len() {
        draw_wrapped_text(
            surface,
            fonts,
            x,
            y + 1.6,
            w,
            table.note,
            6.2,
            FontWeight::Regular,
            INK_FAINT,
        );
    }
}

/// Renders the landscape A4 PDF report and writes it atomically to `path`.
pub fn write_report_pdf(
    path: &Path,
    data: &ReportData,
    images: &[(String, (RgbaImage, RgbaImage))],
) -> Result<PathBuf> {
    let destination = if path.is_absolute() {
        path.to_path_buf()
    } else {
        std::env::current_dir()?.join(path)
    };
    if let Ok(meta) = fs::symlink_metadata(&destination)
        && (meta.file_type().is_symlink() || meta.is_dir())
    {
        return Err(JawShiftError::validation(
            "Report destination must be a regular file path.",
        ));
    }
    let parent = destination
        .parent()
        .ok_or_else(|| JawShiftError::validation("Invalid report destination."))?;
    fs::create_dir_all(parent)?;

    let fonts = FontKit::load()?;
    let mut pdf_images = BTreeMap::new();
    let mut view_order = Vec::with_capacity(images.len());
    for (label, (pre, post)) in images {
        pdf_images.insert(
            label.clone(),
            (encode_pdf_image(pre)?, encode_pdf_image(post)?),
        );
        view_order.push(label.clone());
    }

    let overview: Vec<String> = ["Right", "Front"]
        .into_iter()
        .filter(|&v| pdf_images.contains_key(v))
        .map(String::from)
        .collect();
    let grid_width = if overview.is_empty() { 0.0 } else { 140.0 };
    let column_x = MARGIN + grid_width + if overview.is_empty() { 0.0 } else { GUTTER };
    let column_width = PAGE_W - MARGIN - column_x;

    let tables = build_tables(&fonts, data, column_width);
    let flow = flow_tables(
        &fonts,
        &tables,
        Region {
            page: 0,
            x: column_x,
            top: BODY_TOP,
            width: column_width,
            bottom: BODY_BOTTOM,
            y: BODY_TOP,
        },
    );
    let view_pages: Vec<&[String]> = view_order.chunks(VIEWS_PER_PAGE).collect();
    let total_pages = flow.len() + view_pages.len();

    let operations = if data.operations.is_empty() {
        "No osteotomies selected".to_string()
    } else {
        data.operations.join(" · ")
    };
    let hidden_note = if data.hidden.is_empty() {
        String::new()
    } else {
        format!(" Not shown: {}.", data.hidden.join(", "))
    };

    let mut pdf = PdfDocument::new();
    let page_settings = PageSettings::from_wh(pt(PAGE_W), pt(PAGE_H))
        .ok_or_else(|| JawShiftError::pdf("Invalid A4 landscape page size."))?;

    for page_num in 1..=total_pages {
        let mut page = pdf.start_page_with(page_settings.clone());
        let mut surface = page.surface();
        draw_rect(&mut surface, 0.0, 0.0, PAGE_W, PAGE_H, INK_PAGE);

        if page_num == 1 {
            draw_header(
                &mut surface,
                &fonts,
                data,
                "Surgical plan summary",
                &data.scenario,
                &operations,
            );
            if !overview.is_empty() {
                draw_comparison(
                    &mut surface,
                    &fonts,
                    &pdf_images,
                    &overview,
                    MARGIN,
                    grid_width,
                    5.0,
                );
            }
        } else if page_num <= flow.len() {
            draw_header(
                &mut surface,
                &fonts,
                data,
                "Surgical plan summary",
                "Measurements",
                &operations,
            );
        } else {
            let group = view_pages[page_num - flow.len() - 1];
            let title = group.join(" · ");
            let subtitle = format!(
                "Same camera, scale and crop before and after. Bone surfaces only.{hidden_note}"
            );
            draw_header(
                &mut surface,
                &fonts,
                data,
                "Before and after",
                &title,
                &subtitle,
            );
            draw_comparison(
                &mut surface,
                &fonts,
                &pdf_images,
                group,
                MARGIN,
                PAGE_W - 2.0 * MARGIN,
                7.0,
            );
        }

        if page_num <= flow.len() {
            for placement in &flow[page_num - 1] {
                draw_table(
                    &mut surface,
                    &fonts,
                    &tables[placement.table_idx],
                    placement,
                );
            }
        }

        draw_footer(&mut surface, &fonts, data, page_num, total_pages);
        surface.finish();
        page.finish();
    }

    let bytes = pdf
        .finish()
        .map_err(|e| JawShiftError::pdf(format!("Could not finalize PDF document: {e:?}")))?;
    if bytes.is_empty() {
        return Err(JawShiftError::pdf("The PDF writer produced an empty file."));
    }

    let mut tmp = NamedTempFile::new_in(parent)?;
    tmp.write_all(&bytes)?;
    tmp.as_file().sync_all()?;
    tmp.persist(&destination)
        .map_err(|e| JawShiftError::Io(e.error))?;
    Ok(destination)
}

/// Renders before/after views of `scene` with shared framing and writes the PDF report.
pub fn export_report(
    scene: &Scene,
    doc: &Document,
    path: &Path,
    project_path: Option<&Path>,
    dirty: bool,
    case: &CaseInfo,
) -> Result<PathBuf> {
    export_report_with_size(
        scene,
        doc,
        path,
        project_path,
        dirty,
        case,
        REPORT_IMAGE_SIZE,
    )
}

pub fn export_report_with_size(
    scene: &Scene,
    doc: &Document,
    path: &Path,
    project_path: Option<&Path>,
    dirty: bool,
    case: &CaseInfo,
    image_size: u32,
) -> Result<PathBuf> {
    let mut doc_check = doc.clone();
    if doc.fragments.is_none() || !doc_check.cuts_accepted() {
        return Err(JawShiftError::validation(
            "Review and accept the active cut combination before exporting a report.",
        ));
    }
    let names = doc.fragment_names()?;
    let hidden: Vec<String> = scene
        .meshes
        .keys()
        .filter(|&&l| !scene.is_visible(l))
        .filter_map(|l| names.get(l).cloned())
        .collect();
    let data = report_data(doc, project_path, dirty, case, &hidden)?;
    let bounds = scene.comparison_bounds()?;
    let pre = scene.render_views(&REPORT_VIEWS, image_size, true, Some(bounds))?;
    let post = scene.render_views(&REPORT_VIEWS, image_size, false, Some(bounds))?;
    let pairs: Vec<(String, (RgbaImage, RgbaImage))> = pre
        .into_iter()
        .zip(post)
        .map(|((label, pre_img), (_, post_img))| (label, crop_pair(&pre_img, &post_img, 0.03)))
        .collect();
    write_report_pdf(path, &data, &pairs)
}
