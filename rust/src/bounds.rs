//! Tighten character boxes on a page ink mask, in the original reading order.

use crate::ink::Frame;
use crate::raster::Gray;
use crate::schema::Rect;

/// Sweep down the page, retaining overlapping boxes in the same column.
fn neighbours(boxes: &[Rect]) -> Vec<Vec<usize>> {
    let mut near = vec![Vec::new(); boxes.len()];
    let mut active: Vec<usize> = Vec::new();
    let mut order: Vec<usize> = (0..boxes.len()).collect();
    order.sort_by(|&a, &b| boxes[a].y.total_cmp(&boxes[b].y));
    for i in order {
        let rect = &boxes[i];
        active.retain(|&j| boxes[j].y2() > rect.y);
        for &j in &active {
            let other = &boxes[j];
            if rect.x2().min(other.x2()) - rect.x.max(other.x) < 0.7 * rect.w.min(other.w) {
                continue;
            }
            let overlap = rect.y2().min(other.y2()) - rect.y;
            if overlap < 0.7 * rect.h.min(other.h) {
                near[i].push(j);
                near[j].push(i);
            }
        }
        active.push(i);
    }
    near
}

fn continues(row: &[u8], adjacent: &[u8]) -> bool {
    let inked = |(&a, &b): (&u8, &u8)| a != 0 && b != 0;
    row.iter().zip(adjacent).any(inked)
        || row.iter().skip(1).zip(adjacent).any(inked)
        || row.iter().zip(adjacent.iter().skip(1)).any(inked)
}

/// Trim blank edges and separate overlapping vertical neighbours at clear rows.
///
/// Keep a one-pixel halo. Only discard edge ink if it continues out of the box
/// into a neighbouring detection and a full row of paper separates it.
pub fn snap_boxes(ink: &Gray, boxes: &[Rect]) -> Vec<Rect> {
    let frame = Frame { vertical: true, ink };
    let mut result = boxes.to_vec();
    let neighbours = neighbours(boxes);
    for (i, near) in neighbours.iter().enumerate() {
        let rect = &boxes[i];
        let [x, y, w, h] = rect.rounded();
        if [x, y, w, h].map(|n| n as f64) != [rect.x, rect.y, rect.w, rect.h] {
            continue;
        }
        if w.min(h) < 6 || x < 0 || y < 0 || x > ink.width as i64 - w || y > ink.height as i64 - h {
            continue;
        }
        let patch = frame.patch((y, y + h), (x, x + w));
        let rows: Vec<bool> = patch.lines().map(|row| row.iter().any(|&pixel| pixel > 0)).collect();
        let (mut top, mut bottom) = (0, h);
        for &j in near {
            let other = &boxes[j];
            let middle = (rect.y.max(other.y) + rect.y2().min(other.y2())) / 2.0 - y as f64;
            let start = x.max(other.x.ceil() as i64);
            let end = (x + w).min(other.x2() as i64);
            if start >= end {
                continue;
            }
            let span = start as usize..end as usize;
            let crosses = |row: i64, adjacent: i64| {
                continues(&ink.row(row as usize)[span.clone()], &ink.row(adjacent as usize)[span.clone()])
            };
            if middle < h as f64 / 2.0
                && y > 0
                && crosses(y, y - 1)
                && let Some(row) = (1..=(middle.ceil() as i64).min(h / 5)).find(|&r| !rows[r as usize])
            {
                top = top.max(row);
            }
            if middle > h as f64 / 2.0
                && y + h < ink.height as i64
                && crosses(y + h - 1, y + h)
                && let Some(row) =
                    ((middle as i64).max(h - 1 - h / 5)..h - 1).rev().find(|&r| !rows[r as usize])
            {
                bottom = bottom.min(row + 1);
            }
        }
        let Some(((first, last), (left, right))) = frame.tight((y + top, y + bottom), (x, x + w)) else {
            continue;
        };
        let left = x.max(left - 1);
        let right = (x + w).min(right + 1);
        let first = (y + top).max(first - 1);
        let last = (y + bottom).min(last + 1);
        if ((right - left) * (last - first)) as f64 >= 0.2 * w as f64 * h as f64 {
            result[i] = frame.rect((first, last), (left, right));
        }
    }
    // Check both proposals together. A thin stroke can belong to neither box
    // after two independent trims, especially when the column leans.
    let mut keep = result.clone();
    for (i, near) in neighbours.iter().enumerate() {
        if near.is_empty() || result[i] == boxes[i] {
            continue;
        }
        let [x, y, w, h] = boxes[i].rounded();
        let mut missed = ink.crop(x as usize, y as usize, (x + w) as usize, (y + h) as usize);
        for &j in std::iter::once(&i).chain(near) {
            let [u, v, a, b] = result[j].rounded();
            let left = u.saturating_sub(x).clamp(0, w) as usize;
            let right = u.saturating_add(a).saturating_sub(x).clamp(0, w) as usize;
            let top = v.saturating_sub(y).clamp(0, h) as usize;
            let bottom = v.saturating_add(b).saturating_sub(y).clamp(0, h) as usize;
            for row in top..bottom {
                missed.row_mut(row)[left..right].fill(0);
            }
        }
        if missed.data.iter().any(|&pixel| pixel > 0) {
            keep[i] = boxes[i];
        }
    }
    keep
}

#[cfg(test)]
mod tests {
    use super::*;

    fn fill(ink: &mut Gray, rect: Rect) {
        let [x, y, w, h] = rect.rounded().map(|n| n as usize);
        for row in y..y + h {
            ink.row_mut(row)[x..x + w].fill(1);
        }
    }

    #[test]
    fn trims_blank_edges_with_a_one_pixel_halo() {
        let mut ink = Gray::new(50, 50, [0]);
        fill(&mut ink, Rect::new(13.0, 14.0, 12.0, 10.0));
        let original = Rect::new(10.0, 10.0, 20.0, 20.0);
        assert_eq!(snap_boxes(&ink, &[original]), vec![Rect::new(12.0, 13.0, 14.0, 12.0)]);
    }

    #[test]
    fn separates_ink_from_vertically_overlapping_boxes() {
        let mut ink = Gray::new(60, 60, [0]);
        fill(&mut ink, Rect::new(12.0, 9.0, 16.0, 18.0));
        fill(&mut ink, Rect::new(12.0, 30.0, 16.0, 18.0));
        let upper = Rect::new(10.0, 8.0, 20.0, 24.0);
        let lower = Rect::new(10.0, 25.0, 20.0, 24.0);
        assert_eq!(
            snap_boxes(&ink, &[lower, upper]),
            vec![Rect::new(11.0, 29.0, 18.0, 20.0), Rect::new(11.0, 8.0, 18.0, 20.0)]
        );
    }

    #[test]
    fn keeps_edge_ink_without_a_neighbour() {
        let mut ink = Gray::new(60, 60, [0]);
        fill(&mut ink, Rect::new(12.0, 9.0, 16.0, 18.0));
        fill(&mut ink, Rect::new(12.0, 30.0, 16.0, 18.0));
        let lower = Rect::new(10.0, 25.0, 20.0, 24.0);
        assert_eq!(snap_boxes(&ink, &[lower]), vec![Rect::new(11.0, 25.0, 18.0, 24.0)]);
    }

    #[test]
    fn preserves_detached_strokes_after_the_first_separator() {
        let mut ink = Gray::new(60, 60, [0]);
        fill(&mut ink, Rect::new(12.0, 9.0, 16.0, 18.0));
        fill(&mut ink, Rect::new(18.0, 28.0, 4.0, 1.0));
        fill(&mut ink, Rect::new(12.0, 30.0, 16.0, 18.0));
        let upper = Rect::new(10.0, 8.0, 20.0, 24.0);
        let lower = Rect::new(10.0, 25.0, 20.0, 24.0);
        assert_eq!(snap_boxes(&ink, &[lower, upper])[0], Rect::new(11.0, 27.0, 18.0, 22.0));
    }

    #[test]
    fn preserves_ink_uncovered_by_offset_neighbours() {
        let mut ink = Gray::new(60, 60, [0]);
        fill(&mut ink, Rect::new(12.0, 9.0, 16.0, 18.0));
        fill(&mut ink, Rect::new(30.0, 24.0, 2.0, 3.0));
        fill(&mut ink, Rect::new(16.0, 30.0, 16.0, 18.0));
        let upper = Rect::new(10.0, 8.0, 20.0, 24.0);
        let lower = Rect::new(14.0, 25.0, 20.0, 24.0);
        let snapped = Rect::new(11.0, 8.0, 18.0, 20.0);
        assert_eq!(snap_boxes(&ink, &[lower, upper]), vec![lower, snapped]);
        assert_eq!(snap_boxes(&ink, &[upper, lower]), vec![snapped, lower]);
    }

    #[test]
    fn preserves_connected_strokes() {
        let mut ink = Gray::new(60, 60, [0]);
        fill(&mut ink, Rect::new(12.0, 9.0, 16.0, 39.0));
        let upper = Rect::new(10.0, 8.0, 20.0, 24.0);
        let lower = Rect::new(10.0, 25.0, 20.0, 24.0);
        let result = snap_boxes(&ink, &[upper, lower]);
        assert_eq!(result[0].y2(), upper.y2());
        assert_eq!(result[1].y, lower.y);
    }

    #[test]
    fn detects_diagonal_continuation_across_the_box_edge() {
        let mut ink = Gray::new(60, 60, [0]);
        fill(&mut ink, Rect::new(12.0, 9.0, 16.0, 15.0));
        for (x, y) in [(13, 24), (14, 25), (15, 26)] {
            ink.row_mut(y)[x] = 1;
        }
        fill(&mut ink, Rect::new(12.0, 30.0, 16.0, 18.0));
        let upper = Rect::new(10.0, 8.0, 20.0, 24.0);
        let lower = Rect::new(10.0, 25.0, 20.0, 24.0);
        assert_eq!(snap_boxes(&ink, &[upper, lower])[1], Rect::new(11.0, 29.0, 18.0, 20.0));
    }

    #[test]
    fn keeps_fractional_boxes() {
        let mut ink = Gray::new(50, 50, [0]);
        fill(&mut ink, Rect::new(13.0, 14.0, 12.0, 10.0));
        let original = Rect::new(10.2, 10.2, 20.2, 20.2);
        assert_eq!(snap_boxes(&ink, &[original]), vec![original]);
    }

    #[test]
    fn keeps_empty_small_outside_and_very_sparse_boxes() {
        let mut ink = Gray::new(100, 50, [0]);
        fill(&mut ink, Rect::new(42.0, 12.0, 1.0, 1.0));
        let boxes = [
            Rect::new(10.0, 10.0, 20.0, 20.0),
            Rect::new(20.0, 25.0, 4.0, 5.0),
            Rect::new(80.0, 40.0, 30.0, 20.0),
            Rect::new(40.0, 10.0, 20.0, 20.0),
        ];
        assert_eq!(snap_boxes(&ink, &boxes), boxes);
        assert!(snap_boxes(&ink, &[]).is_empty());
    }
}
