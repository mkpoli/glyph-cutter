//! Content labels for character candidates on vertical book pages.

use std::collections::HashMap;

use crate::raster::Gray;
use crate::schema::{PageLayout, Rect};

/// A half-open part of a page, clipped to the mask.
struct Patch {
    x0: usize,
    y0: usize,
    x1: usize,
    y1: usize,
}

impl Patch {
    fn rounded(rect: &Rect, ink: &Gray) -> Self {
        let [x, y, w, h] = rect.rounded();
        Self {
            x0: (x.max(0) as usize).min(ink.width),
            y0: (y.max(0) as usize).min(ink.height),
            x1: ((x + w).max(0) as usize).min(ink.width),
            y1: ((y + h).max(0) as usize).min(ink.height),
        }
    }

    fn within(inner: &Rect, ink: &Gray, x0: f64, y0: f64, x1: f64, y1: f64) -> Self {
        let x1 = (x1.min(inner.x2()) as usize).min(ink.width);
        let y1 = (y1.min(inner.y2()) as usize).min(ink.height);
        Self { x0: (x0.max(inner.x) as usize).min(x1), y0: (y0.max(inner.y) as usize).min(y1), x1, y1 }
    }

    fn area(&self) -> f64 {
        ((self.x1 - self.x0) * (self.y1 - self.y0)) as f64
    }

    fn count(&self, image: &Gray) -> f64 {
        (self.y0..self.y1)
            .map(|y| image.row(y)[self.x0..self.x1].iter().filter(|&&p| p != 0).count())
            .sum::<usize>() as f64
    }
}

/// Check for drawing ink both around the candidate and in its own row.
fn graphic(
    ink: &Gray,
    uncovered: &Gray,
    inner: &Rect,
    rect: &Rect,
    size: f64,
    dense: bool,
    map_like: bool,
) -> bool {
    let (x, y) = rect.centre();
    let band =
        |radius: f64| Patch::within(inner, ink, x - 4.0 * size, y - radius, x + 4.0 * size, y + radius);
    let patch = band(4.0 * size);
    let total = patch.count(ink);
    let minimum = if dense { 0.08 } else { 0.025 };
    if total <= minimum * patch.area() {
        return false;
    }
    // Place names can cluster on maps. Near the edge of a drawing some ink belongs to text.
    let cutoff = if map_like {
        0.35
    } else if !dense && total > 0.075 * patch.area() {
        0.45
    } else {
        0.68
    };
    if patch.count(uncovered) <= cutoff * total {
        return false;
    }
    // A caption can sit on clean paper just above a drawing.
    let strip = band(size);
    let free = strip.count(uncovered);
    if map_like {
        return free > 0.005 * strip.area();
    }
    free > 0.3 * strip.count(ink) && free > 0.025 * strip.area()
}

/// Signed horizontal displacement, vertical distance and width in type sizes.
struct Neighbour {
    index: usize,
    x: f64,
    y: f64,
    width: f64,
}

/// Repeated horizontal and vertical alignment with room between the cells.
fn table(offsets: &[Neighbour]) -> bool {
    let mut row = f64::INFINITY;
    let mut col = f64::INFINITY;
    let mut diagonal = 0;
    for n in offsets {
        let (dx, dy) = (n.x.abs(), n.y);
        if dy < 0.3 && dx >= 0.6 {
            row = row.min(dx);
        }
        if dx < 0.3 && dy >= 0.6 {
            col = col.min(dy);
        }
        if (1.4..4.2).contains(&dx) && (1.4..4.2).contains(&dy) {
            diagonal += 1;
        }
    }
    (1.4..4.2).contains(&row) && (1.4..4.2).contains(&col) && diagonal >= 2
}

/// Look for a narrow column with another narrow column beside it.
fn note(width: f64, height: f64, offsets: &[Neighbour]) -> &'static str {
    if !(0.25..=0.85).contains(&width) || height < 0.3 {
        return "body";
    }
    let aligned = offsets.iter().any(|n| n.x.abs() < 0.22 && (0.3..=1.8).contains(&n.y) && n.width <= 0.85);
    let paired = offsets.iter().any(|n| {
        (0.5 * width..=0.92f64.min(1.7 * width)).contains(&n.x.abs())
            && n.y <= 0.8
            && (0.65 * width..=0.85f64.min(1.5 * width)).contains(&n.width)
    });
    if paired && aligned {
        if width < 0.45 && height < 0.5 {
            return "nested_commentary";
        }
        if height >= 0.4 {
            return "commentary";
        }
    }
    "body"
}

/// A missed companion column leaves a strip of ink beside a sustained narrow run.
fn missing_twin(rect: &Rect, inner: &Rect, size: f64, offsets: &[Neighbour], uncovered: &Gray) -> bool {
    if !(0.45..=0.78).contains(&(rect.w / size)) || !(0.45..=1.1).contains(&(rect.h / size)) {
        return false;
    }
    let run = offsets
        .iter()
        .filter(|n| n.x.abs() < 0.15 && (0.5..=3.5).contains(&n.y) && (0.45..=0.78).contains(&n.width))
        .count();
    if run < 3 {
        return false;
    }
    let (x, y) = rect.centre();
    [(-1.0, -0.4), (0.4, 1.0)].into_iter().any(|(left, right)| {
        let patch = Patch::within(inner, uncovered, x + left * size, y - size, x + right * size, y + size);
        // Discount continuous rules and require strokes across the strip.
        let mut span = 0;
        let mut strokes = 0;
        for col in patch.x0..patch.x1 {
            let count = (patch.y0..patch.y1).filter(|&row| uncovered.row(row)[col] != 0).count();
            if count > 0 && (count as f64) < 0.9 * (patch.y1 - patch.y0) as f64 {
                span += 1;
                strokes += count;
            }
        }
        span as f64 >= 0.25 * size && strokes as f64 > 0.1 * size * size
    })
}

/// Use a fixed snapshot so inferred labels cannot spread into the next column.
fn refine(rect: &Rect, seed: &'static str, offsets: &[Neighbour], seeds: &[&str], size: f64) -> &'static str {
    if seed == "nested_commentary" {
        let larger = offsets
            .iter()
            .any(|n| seeds[n.index] == "commentary" && n.x.abs() < 1.6 && n.y < 2.0 && n.width >= 0.5);
        let pair = offsets
            .iter()
            .any(|n| seeds[n.index] == "nested_commentary" && (0.2..=0.7).contains(&n.x.abs()) && n.y < 0.5);
        let aligned = offsets
            .iter()
            .any(|n| seeds[n.index] == "nested_commentary" && n.x.abs() < 0.2 && n.y > 0.25 && n.y < 0.8);
        return match (larger, pair && aligned) {
            (true, true) => "nested_commentary",
            (false, false) => "body",
            _ => "commentary",
        };
    }

    let mut grid = 0;
    let (mut row, mut left, mut right) = (false, false, false);
    let mut col = 0;
    let mut tight = 0;
    let mut track = 0;
    let mut adjacent = false;
    for n in offsets {
        let dx = n.x.abs();
        if dx < 0.3 && (0.6..1.25).contains(&n.y) {
            tight += 1;
        }
        match seeds[n.index] {
            "table" if dx.max(n.y) < 5.0 => {
                grid += 1;
                row |= n.y < 0.4;
                if dx < 0.4 {
                    col += 1;
                }
                left |= n.x < -1.0;
                right |= n.x > 1.0;
            }
            "commentary" if n.y < 2.5 => {
                if dx < 0.18 {
                    track += 1;
                }
                adjacent |= dx > 0.48 && dx < 0.9;
            }
            _ => {}
        }
    }
    if seed == "table" {
        return if grid >= 3 || (row && col > 0) { "table" } else { "body" };
    }
    // Tightly set prose can run beside a table. Require stronger support there.
    let inside = left && right;
    if (grid >= 3 || col >= 2)
        && (col > 0 || inside)
        && (tight == 0 || (tight == 1 && row) || (inside && col > 0))
    {
        return "table";
    }
    if seed == "commentary" {
        return if track > 0 || adjacent { seed } else { "body" };
    }
    if (0.35..=0.88).contains(&(rect.w / size))
        && (0.45..=1.1).contains(&(rect.h / size))
        && (track >= 2 || (track > 0 && adjacent))
    {
        return "commentary";
    }
    "body"
}

/// One content label per candidate. Keep tentative labels separate from cut decisions.
pub fn label_zones(ink: &Gray, layout: &PageLayout, boxes: &[Rect]) -> Vec<&'static str> {
    let mut zones: Vec<_> = boxes
        .iter()
        .map(|rect| match layout.classify_box(rect, 0.5) {
            "head" | "foot" | "margin" => "marginalia",
            zone => zone,
        })
        .collect();
    // A side note can touch a rule if its centre lies off the rule and it
    // continues a vertical run of margin characters.
    let margins: Vec<_> = boxes
        .iter()
        .zip(&zones)
        .filter(|(_, zone)| **zone == "marginalia")
        .map(|(b, _)| b.centre())
        .collect();
    for (rect, zone) in boxes.iter().zip(&mut zones) {
        let (x, y) = rect.centre();
        if *zone == "border"
            && !layout.border_boxes.iter().any(|rule| rule.contains((x, y)))
            && (0.5 * rect.h..=2.0 * rect.h).contains(&rect.w)
            && margins.iter().any(|&(u, v)| (x - u).abs() < 0.5 * rect.w && (y - v).abs() < 2.0 * rect.h)
        {
            *zone = "marginalia";
        }
    }
    let mut uncovered = ink.clone();
    for rect in boxes {
        let patch = Patch::rounded(rect, ink);
        for y in patch.y0..patch.y1 {
            uncovered.row_mut(y)[patch.x0..patch.x1].fill(0);
        }
    }

    let areas = if layout.inner_areas.is_empty() {
        std::slice::from_ref(&layout.page_box)
    } else {
        &layout.inner_areas
    };
    for inner in areas {
        let indices: Vec<_> = boxes
            .iter()
            .enumerate()
            .filter_map(|(i, b)| (zones[i] == "inner" && inner.contains(b.centre())).then_some(i))
            .collect();
        if indices.is_empty() {
            continue;
        }
        // Use the larger type on note-heavy pages, capping outliers from merged boxes.
        let mut sizes: Vec<_> = indices.iter().map(|&i| boxes[i].w.min(boxes[i].h)).collect();
        sizes.sort_by(f64::total_cmp);
        let size = sizes[9 * sizes.len() / 10].min(1.7 * sizes[3 * sizes.len() / 4]).max(1.0);
        let region = Patch::rounded(inner, ink);
        let map_like = region.count(&uncovered) > 0.8 * region.count(ink);
        let span = 6.0 * size;
        let mut cells: HashMap<(i64, i64), Vec<usize>> = HashMap::new();
        let cell = |(x, y): (f64, f64)| ((x / span).floor() as i64, (y / span).floor() as i64);
        for &i in &indices {
            cells.entry(cell(boxes[i].centre())).or_default().push(i);
        }
        let neighbours = |i: usize, offsets: &mut Vec<Neighbour>| {
            offsets.clear();
            let (x, y) = boxes[i].centre();
            let (col, row) = cell((x, y));
            for a in col - 1..=col + 1 {
                for b in row - 1..=row + 1 {
                    for &j in cells.get(&(a, b)).into_iter().flatten() {
                        let (u, v) = boxes[j].centre();
                        if i != j && (x - u).abs() <= span && (y - v).abs() <= span {
                            offsets.push(Neighbour {
                                index: j,
                                x: (u - x) / size,
                                y: (y - v).abs() / size,
                                width: boxes[j].w / size,
                            });
                        }
                    }
                }
            }
        };
        let mut offsets = Vec::new();
        for &i in &indices {
            let rect = &boxes[i];
            neighbours(i, &mut offsets);
            let nearby = offsets.iter().filter(|n| n.x.abs() < 3.0 && n.y < 3.0).count();
            zones[i] = if graphic(ink, &uncovered, inner, rect, size, nearby >= 7, map_like) {
                "illustration"
            } else if nearby <= 12 && table(&offsets) {
                "table"
            } else {
                let label = note(rect.w / size, rect.h / size, &offsets);
                if label == "body" && missing_twin(rect, inner, size, &offsets, &uncovered) {
                    "commentary"
                } else {
                    label
                }
            };
        }
        let refined: Vec<_> = indices
            .iter()
            .map(|&i| {
                if zones[i] == "illustration" {
                    return zones[i];
                }
                neighbours(i, &mut offsets);
                refine(&boxes[i], zones[i], &offsets, &zones, size)
            })
            .collect();
        for (i, label) in indices.into_iter().zip(refined) {
            zones[i] = label;
        }
    }
    for zone in &mut zones {
        if *zone == "inner" {
            *zone = "body";
        }
    }
    zones
}

#[cfg(test)]
mod tests {
    use super::*;

    fn layout() -> PageLayout {
        PageLayout {
            page_size: (200, 200),
            page_box: Rect::new(10.0, 10.0, 180.0, 180.0),
            inner_areas: vec![Rect::new(30.0, 30.0, 140.0, 140.0)],
            border_boxes: vec![Rect::new(25.0, 25.0, 3.0, 150.0)],
            gutter_box: Some(Rect::new(175.0, 30.0, 10.0, 140.0)),
            is_spread: false,
            has_border: true,
            page_abstained: false,
        }
    }

    #[test]
    fn layout_labels() {
        let boxes = [
            Rect::new(60.0, 60.0, 10.0, 10.0),
            Rect::new(60.0, 15.0, 10.0, 10.0),
            Rect::new(60.0, 175.0, 10.0, 10.0),
            Rect::new(15.0, 60.0, 10.0, 10.0),
            Rect::new(175.0, 60.0, 10.0, 10.0),
            Rect::new(25.0, 60.0, 3.0, 10.0),
            Rect::new(0.0, 0.0, 5.0, 5.0),
        ];
        let ink = Gray::new(200, 200, [0]);
        assert_eq!(
            label_zones(&ink, &layout(), &boxes),
            ["body", "marginalia", "marginalia", "marginalia", "gutter", "border", "outside"]
        );
        let mut empty = layout();
        empty.inner_areas.clear();
        assert_eq!(
            label_zones(&ink, &empty, &boxes),
            ["body", "body", "body", "body", "gutter", "border", "outside"]
        );
    }

    #[test]
    fn note_heavy_mixed_page() {
        let page = Rect::new(0.0, 0.0, 300.0, 300.0);
        let layout = PageLayout {
            page_size: (300, 300),
            page_box: page,
            inner_areas: vec![page],
            border_boxes: vec![],
            gutter_box: None,
            ..layout()
        };
        let ink = Gray::new(300, 300, [0]);
        let mut boxes = Vec::new();
        for y in [10.0, 42.0, 74.0, 106.0] {
            boxes.push(Rect::new(250.0, y, 30.0, 30.0));
        }
        for x in [80.0, 100.0] {
            for y in [60.0, 80.0, 100.0, 120.0, 140.0, 160.0] {
                boxes.push(Rect::new(x, y, 18.0, 18.0));
            }
        }
        for x in [56.0, 68.0] {
            for y in [60.0, 72.0] {
                boxes.push(Rect::new(x, y, 10.0, 10.0));
            }
        }
        let mut expected = vec!["body"; 4];
        expected.extend(["commentary"; 12]);
        expected.extend(["nested_commentary"; 4]);
        assert_eq!(label_zones(&ink, &layout, &boxes), expected);
        let mut no_inner = layout.clone();
        no_inner.inner_areas.clear();
        assert_eq!(label_zones(&ink, &no_inner, &boxes), expected);
        let boxes_without_notes: Vec<_> = boxes[..4].iter().chain(&boxes[16..]).copied().collect();
        assert_eq!(
            label_zones(&ink, &layout, &boxes_without_notes),
            ["body"; 4].into_iter().chain(["commentary"; 4]).collect::<Vec<_>>()
        );
    }

    #[test]
    fn content_labels() {
        let ink = Gray::new(200, 200, [0]);
        let layout = layout();
        let mut boxes = Vec::new();
        for x in [50.0, 70.0, 90.0] {
            for y in [50.0, 70.0, 90.0] {
                boxes.push(Rect::new(x, y, 10.0, 10.0));
            }
        }
        assert_eq!(label_zones(&ink, &layout, &boxes), vec!["table"; 9]);
        let mut drawing = ink.clone();
        for y in 30..110 {
            drawing.row_mut(y)[30..110].fill(1);
        }
        assert_eq!(label_zones(&drawing, &layout, &boxes[..1]), ["illustration"]);
        assert_eq!(label_zones(&drawing, &layout, &boxes)[4], "illustration");
        let mut tightly_cropped = layout.clone();
        tightly_cropped.inner_areas = vec![Rect::new(40.0, 40.0, 70.0, 70.0)];
        assert_eq!(label_zones(&drawing, &tightly_cropped, &boxes)[4], "illustration");
        let mut frame = ink.clone();
        for y in 30..110 {
            frame.row_mut(y)[30..40].fill(1);
        }
        assert_eq!(label_zones(&frame, &tightly_cropped, &boxes), vec!["table"; 9]);
    }

    #[test]
    fn paired_runs_at_two_scales() {
        let neighbour = |x, y, width| Neighbour { index: 0, x, y, width };
        let notes = [neighbour(0.6, 0.0, 0.6), neighbour(0.0, 0.6, 0.6)];
        let nested = [neighbour(0.4, 0.0, 0.4), neighbour(0.0, 0.4, 0.4), neighbour(1.0, 1.0, 0.6)];
        assert_eq!(note(0.6, 0.6, &notes), "commentary");
        assert_eq!(note(0.4, 0.4, &nested), "nested_commentary");
    }

    fn full_page(side: usize) -> PageLayout {
        let page = Rect::new(0.0, 0.0, side as f64, side as f64);
        PageLayout {
            page_size: (side, side),
            page_box: page,
            inner_areas: vec![page],
            border_boxes: vec![],
            gutter_box: None,
            has_border: false,
            ..layout()
        }
    }

    #[test]
    fn side_note_touching_a_rule_needs_an_aligned_margin_character() {
        let rule = Rect::new(35.0, 10.0, 5.0, 180.0);
        let layout = PageLayout {
            inner_areas: vec![Rect::new(40.0, 10.0, 150.0, 180.0)],
            border_boxes: vec![rule],
            has_border: true,
            ..full_page(200)
        };
        let note = Rect::new(23.0, 60.0, 17.0, 22.0);
        let above = Rect::new(23.0, 35.0, 12.0, 20.0);
        let ink = Gray::new(200, 200, [0]);
        assert_eq!(label_zones(&ink, &layout, &[note]), ["border"]);
        assert_eq!(label_zones(&ink, &layout, &[note, above, rule]), ["marginalia", "marginalia", "border"]);
    }

    #[test]
    fn missing_companion_column_requires_ink_beside_the_run() {
        let layout = full_page(300);
        let mut ink = Gray::new(300, 300, [0]);
        let mut boxes = Vec::new();
        for y in (20..260).step_by(30) {
            boxes.push(Rect::new(220.0, y as f64, 30.0, 30.0));
            for row in y..y + 30 {
                ink.row_mut(row)[220..250].fill(1);
            }
        }
        for y in (60..180).step_by(30) {
            boxes.push(Rect::new(80.0, y as f64, 18.0, 20.0));
            for row in y..y + 20 {
                ink.row_mut(row)[80..98].fill(1);
            }
        }
        assert_eq!(label_zones(&ink, &layout, &boxes), ["body"; 12]);
        let mut ruled = ink.clone();
        for row in 0..300 {
            ruled.row_mut(row)[65..67].fill(1);
        }
        assert_eq!(label_zones(&ruled, &layout, &boxes), ["body"; 12]);
        for y in (60..180).step_by(30) {
            for row in y..y + 20 {
                ink.row_mut(row)[60..74].fill(1);
            }
        }
        let labels = label_zones(&ink, &layout, &boxes);
        assert_eq!(labels[..8], ["body"; 8]);
        assert_eq!(labels[8..], ["commentary"; 4]);
    }

    #[test]
    fn grid_support_ends_at_adjacent_tightly_set_prose() {
        let layout = full_page(240);
        let ink = Gray::new(240, 240, [0]);
        let mut boxes = Vec::new();
        for x in (40..140).step_by(20) {
            for y in (40..140).step_by(20) {
                if !matches!((x, y), (60, 40) | (40, 60)) {
                    boxes.push(Rect::new(x as f64, y as f64, 10.0, 10.0));
                }
            }
        }
        let mut expected = vec!["table"; boxes.len()];
        for y in (20..160).step_by(10) {
            boxes.push(Rect::new(140.0, y as f64, 10.0, 10.0));
            expected.push("body");
        }
        assert_eq!(label_zones(&ink, &layout, &boxes), expected);
        boxes.reverse();
        expected.reverse();
        assert_eq!(label_zones(&ink, &layout, &boxes), expected);
    }

    #[test]
    fn clean_caption_above_a_drawing() {
        let mut ink = Gray::new(200, 200, [0]);
        for y in 70..130 {
            ink.row_mut(y)[30..170].fill(1);
        }
        for y in 40..50 {
            ink.row_mut(y)[90..100].fill(1);
        }
        let boxes = [Rect::new(90.0, 40.0, 10.0, 10.0), Rect::new(90.0, 90.0, 10.0, 10.0)];
        assert_eq!(label_zones(&ink, &full_page(200), &boxes), ["body", "illustration"]);
    }
}
