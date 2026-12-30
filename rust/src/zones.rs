//! Content labels for character candidates on vertical book pages.

use std::collections::HashMap;

use crate::raster::Gray;
use crate::schema::{PageLayout, Rect};

/// Maps and drawings have substantial ink outside the putative characters.
fn graphic(ink: &Gray, uncovered: &Gray, inner: &Rect, rect: &Rect, size: f64, dense: bool) -> bool {
    let (x, y) = rect.centre();
    let radius = 4.0 * size;
    let (x0, x1) = (
        ((x - radius) as usize).max(inner.x as usize),
        ((x + radius) as usize).min(inner.x2() as usize).min(ink.width),
    );
    let (y0, y1) = (
        ((y - radius) as usize).max(inner.y as usize),
        ((y + radius) as usize).min(inner.y2() as usize).min(ink.height),
    );
    if x0 >= x1 || y0 >= y1 {
        return false;
    }
    let count = |image: &Gray| {
        (y0..y1).map(|y| image.row(y)[x0..x1].iter().filter(|&&p| p != 0).count()).sum::<usize>()
    };
    let total = count(ink) as f64;
    let minimum = if dense { 0.08 } else { 0.025 };
    total > minimum * ((x1 - x0) * (y1 - y0)) as f64 && count(uncovered) as f64 > 0.68 * total
}

/// Repeated horizontal and vertical alignment with room between the cells.
fn table(offsets: &[(f64, f64, f64)]) -> bool {
    let row: Vec<_> = offsets.iter().filter(|&&(dx, dy, _)| dy < 0.3 && dx >= 0.6).map(|v| v.0).collect();
    let col: Vec<_> = offsets.iter().filter(|&&(dx, dy, _)| dx < 0.3 && dy >= 0.6).map(|v| v.1).collect();
    row.len() >= 2
        && col.len() >= 2
        && (1.4..2.6).contains(&row.into_iter().fold(f64::INFINITY, f64::min))
        && (1.4..2.6).contains(&col.into_iter().fold(f64::INFINITY, f64::min))
}

/// Look for two adjacent narrow runs, then for a second scale of paired text.
fn note(width: f64, offsets: &[(f64, f64, f64)]) -> &'static str {
    if (0.15..=0.8).contains(&width) {
        let paired = offsets.iter().any(|&(dx, dy, other)| {
            (0.5 * width..=1.6 * width).contains(&dx)
                && dy <= 0.8
                && (0.65 * width..=0.85f64.min(1.5 * width)).contains(&other)
        });
        let aligned =
            offsets.iter().any(|&(dx, dy, other)| dx < 0.28 && (0.3..=1.8).contains(&dy) && other <= 0.85);
        if paired && aligned {
            if width < 0.45
                && offsets.iter().any(|&(dx, dy, other)| dx < 0.2 && 0.25 < dy && dy < 0.8 && other < 0.45)
            {
                return "nested_commentary";
            }
            return "commentary";
        }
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
    let mut uncovered = ink.clone();
    for rect in boxes {
        let [x, y, w, h] = rect.rounded();
        let (x0, x1) = (x.max(0) as usize, (x + w).max(0) as usize);
        let (y0, y1) = (y.max(0) as usize, (y + h).max(0) as usize);
        let (x0, x1) = (x0.min(ink.width), x1.min(ink.width));
        for y in y0..y1.min(ink.height) {
            uncovered.row_mut(y)[x0..x1].fill(0);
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
        let span = 6.0 * size;
        let mut cells: HashMap<(i64, i64), Vec<usize>> = HashMap::new();
        let cell = |(x, y): (f64, f64)| ((x / span).floor() as i64, (y / span).floor() as i64);
        for &i in &indices {
            cells.entry(cell(boxes[i].centre())).or_default().push(i);
        }
        for &i in &indices {
            let rect = &boxes[i];
            let (x, y) = rect.centre();
            let (col, row) = cell((x, y));
            let mut offsets = Vec::new();
            for a in col - 1..=col + 1 {
                for b in row - 1..=row + 1 {
                    for &j in cells.get(&(a, b)).into_iter().flatten() {
                        let (u, v) = boxes[j].centre();
                        let (dx, dy) = ((x - u).abs(), (y - v).abs());
                        if i != j && dx <= span && dy <= span {
                            offsets.push((dx / size, dy / size, boxes[j].w / size));
                        }
                    }
                }
            }
            let nearby = offsets.iter().filter(|&&(dx, dy, _)| dx < 3.0 && dy < 3.0).count();
            zones[i] = if graphic(ink, &uncovered, inner, rect, size, nearby >= 7) {
                "illustration"
            } else if nearby <= 12 && table(&offsets) {
                "table"
            } else {
                note(rect.w / size, &offsets)
            };
        }
        // Require an actual larger run beside nested text. Fill gaps between
        // table cells only where multiple aligned neighbours support a grid.
        let seeds: HashMap<_, _> = indices.iter().map(|&i| (i, zones[i])).collect();
        for i in indices {
            if !matches!(seeds[&i], "nested_commentary" | "body") {
                continue;
            }
            let (x, y) = boxes[i].centre();
            let (col, row) = cell((x, y));
            let mut has_note = false;
            let mut has_pair = false;
            let mut aligned = 0;
            for a in col - 1..=col + 1 {
                for b in row - 1..=row + 1 {
                    for &j in cells.get(&(a, b)).into_iter().flatten() {
                        if seeds[&j] == "body" {
                            continue;
                        }
                        let (u, v) = boxes[j].centre();
                        let (dx, dy) = ((x - u).abs() / size, (y - v).abs() / size);
                        if seeds[&j] == "commentary" && dx < 1.6 && dy < 2.0 && boxes[j].w >= 0.5 * size {
                            has_note = true;
                        }
                        if seeds[&j] == "nested_commentary"
                            && (0.2..=0.7).contains(&dx)
                            && dy < 0.5
                            && boxes[i].h.max(boxes[j].h) <= 0.5 * size
                        {
                            has_pair = true;
                        }
                        if seeds[&j] == "table" && dx.min(dy) < 0.35 && dx.max(dy) < 4.5 {
                            aligned += 1;
                        }
                    }
                }
            }
            if seeds[&i] == "nested_commentary" && !(has_note && has_pair) {
                zones[i] = "commentary";
            } else if seeds[&i] == "body" && aligned >= 2 {
                zones[i] = "table";
            }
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
        assert_eq!(note(0.6, &[(0.6, 0.0, 0.6), (0.0, 0.6, 0.6)]), "commentary");
        assert_eq!(note(0.4, &[(0.4, 0.0, 0.4), (0.0, 0.4, 0.4), (1.0, 1.0, 0.6)]), "nested_commentary");
    }
}
