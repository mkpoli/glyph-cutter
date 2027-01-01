//! Tighten character boxes on a page ink mask, in the original reading order.

use crate::ink::Frame;
use crate::raster::Gray;
use crate::schema::Rect;

fn side_by_side(a: &Rect, b: &Rect) -> bool {
    (a.centre().0 - b.centre().0).abs() >= 0.35 * a.w.max(b.w)
}

/// Sweep down the page, retaining overlaps along either axis.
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
            let dx = rect.x2().min(other.x2()) - rect.x.max(other.x);
            let dy = rect.y2().min(other.y2()) - rect.y;
            if dx <= 0.0 {
                continue;
            }
            let eligible = if side_by_side(rect, other) {
                dy >= 0.5 * rect.h.min(other.h)
            } else {
                dx >= 0.7 * rect.w.min(other.w) && dy < 0.7 * rect.h.min(other.h)
            };
            if eligible {
                near[i].push(j);
                near[j].push(i);
            }
        }
        active.push(i);
    }
    near
}

fn continues(row: impl Iterator<Item = u8> + Clone, adjacent: impl Iterator<Item = u8> + Clone) -> bool {
    let inked = |(a, b): (u8, u8)| a != 0 && b != 0;
    row.clone().zip(adjacent.clone()).any(inked)
        || row.clone().skip(1).zip(adjacent.clone()).any(inked)
        || row.zip(adjacent.skip(1)).any(inked)
}

/// Stop at the first paper column after the neighbouring run of ink.
fn side_gap(columns: impl ExactSizeIterator<Item = u8>, overlap: f64) -> i64 {
    let limit = (overlap.ceil() as usize).min(columns.len() / 3 + 1);
    let mut inked = false;
    for (i, column) in columns.take(limit).enumerate() {
        if inked && column == 0 {
            return i as i64;
        }
        inked = column != 0;
    }
    0
}

/// Every separate run of side ink must continue outside the candidate.
fn crossing_runs(ink: &Gray, rows: std::ops::Range<i64>, edge: i64, outside: i64, gap: i64) -> bool {
    if gap == 0 {
        return false;
    }
    let strip = if edge > outside { edge..edge + gap } else { edge + 1 - gap..edge + 1 };
    let mut start = None;
    for y in rows.start..=rows.end {
        if y < rows.end
            && ink.row(y as usize)[strip.start as usize..strip.end as usize].iter().any(|&v| v != 0)
        {
            start.get_or_insert(y);
        } else if let Some(a) = start.take() {
            let column = |x: i64| (a..y).map(move |r| ink.row(r as usize)[x as usize]);
            if !continues(column(edge), column(outside)) {
                return false;
            }
        }
    }
    true
}

/// Separate overlaps at clear gaps, keeping every detected stroke covered.
///
/// Resolve side notes first. Their ink can obscure the paper between rows
/// of the main column. An uncertain split stays with the original candidate.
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
        let columns = frame.patch((y, y + h), (x, x + w)).column_any();
        let (mut left, mut right) = (0, w);
        for &j in near {
            let other = &boxes[j];
            if !side_by_side(rect, other) {
                continue;
            }
            let shared = y.max(other.y.ceil() as i64)..(y + h).min(other.y2() as i64);
            let column = |col: i64| shared.clone().map(move |row| ink.row(row as usize)[col as usize]);
            if other.x < x as f64 && x > 0 && continues(column(x), column(x - 1)) {
                let gap = side_gap(columns.iter().copied(), other.x2() - x as f64);
                if crossing_runs(ink, y..y + h, x, x - 1, gap) {
                    left = left.max(gap);
                }
            }
            if other.x2() > (x + w) as f64
                && x + w < ink.width as i64
                && continues(column(x + w - 1), column(x + w))
            {
                let gap = side_gap(columns.iter().rev().copied(), (x + w) as f64 - other.x);
                if crossing_runs(ink, y..y + h, x + w - 1, x + w, gap) {
                    right = right.min(w - gap);
                }
            }
        }
        let patch = frame.patch((y, y + h), (x + left, x + right));
        let rows: Vec<bool> = patch.lines().map(|row| row.iter().any(|&pixel| pixel > 0)).collect();
        let (mut top, mut bottom) = (0, h);
        for &j in near {
            let other = &boxes[j];
            if side_by_side(rect, other) {
                continue;
            }
            let middle = (rect.y.max(other.y) + rect.y2().min(other.y2())) / 2.0 - y as f64;
            let start = (x + left).max(other.x.ceil() as i64);
            let end = (x + right).min(other.x2() as i64);
            if start >= end {
                continue;
            }
            let span = start as usize..end as usize;
            let crosses = |row: i64, adjacent: i64| {
                continues(
                    ink.row(row as usize)[span.clone()].iter().copied(),
                    ink.row(adjacent as usize)[span.clone()].iter().copied(),
                )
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
        let Some(((first, last), (left, right))) = frame.tight((y + top, y + bottom), (x + left, x + right))
        else {
            continue;
        };
        if (right - left).min(last - first) >= 2
            && ((right - left) * (last - first)) as f64 >= 0.15 * w as f64 * h as f64
        {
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
        let missed_frame = Frame { vertical: true, ink: &missed };
        if let Some(((first, last), (left, right))) = missed_frame.tight((0, h), (0, w)) {
            // Reject only the unsafe edges. Reverting every edge also restores
            // paper and unrelated neighbouring characters on the other sides.
            let [u, v, a, b] = result[i].rounded();
            let ((ink_top, ink_bottom), (ink_left, ink_right)) =
                frame.tight((y, y + h), (x, x + w)).expect("the missed patch holds ink");
            let left = if x + left < u { ink_left } else { u };
            let right = if x + right > u + a { ink_right } else { u + a };
            let top = if y + first < v { ink_top } else { v };
            let bottom = if y + last > v + b { ink_bottom } else { v + b };
            keep[i] = frame.rect((top, bottom), (left, right));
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
    fn trims_to_exact_ink_bounds() {
        let mut ink = Gray::new(50, 50, [0]);
        fill(&mut ink, Rect::new(13.0, 14.0, 12.0, 10.0));
        let original = Rect::new(10.0, 10.0, 20.0, 20.0);
        assert_eq!(snap_boxes(&ink, &[original]), vec![Rect::new(13.0, 14.0, 12.0, 10.0)]);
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
            vec![Rect::new(12.0, 30.0, 16.0, 18.0), Rect::new(12.0, 9.0, 16.0, 18.0)]
        );
    }

    #[test]
    fn keeps_edge_ink_without_a_neighbour() {
        let mut ink = Gray::new(60, 60, [0]);
        fill(&mut ink, Rect::new(12.0, 9.0, 16.0, 18.0));
        fill(&mut ink, Rect::new(12.0, 30.0, 16.0, 18.0));
        let lower = Rect::new(10.0, 25.0, 20.0, 24.0);
        assert_eq!(snap_boxes(&ink, &[lower]), vec![Rect::new(12.0, 25.0, 16.0, 23.0)]);
    }

    #[test]
    fn preserves_detached_strokes_after_the_first_separator() {
        let mut ink = Gray::new(60, 60, [0]);
        fill(&mut ink, Rect::new(12.0, 9.0, 16.0, 18.0));
        fill(&mut ink, Rect::new(18.0, 28.0, 4.0, 1.0));
        fill(&mut ink, Rect::new(12.0, 30.0, 16.0, 18.0));
        let upper = Rect::new(10.0, 8.0, 20.0, 24.0);
        let lower = Rect::new(10.0, 25.0, 20.0, 24.0);
        assert_eq!(snap_boxes(&ink, &[lower, upper])[0], Rect::new(12.0, 28.0, 16.0, 20.0));
    }

    #[test]
    fn preserves_ink_uncovered_by_offset_neighbours() {
        let mut ink = Gray::new(60, 60, [0]);
        fill(&mut ink, Rect::new(12.0, 9.0, 16.0, 18.0));
        fill(&mut ink, Rect::new(30.0, 26.0, 2.0, 1.0));
        fill(&mut ink, Rect::new(16.0, 30.0, 16.0, 18.0));
        let upper = Rect::new(10.0, 8.0, 20.0, 24.0);
        let lower = Rect::new(14.0, 25.0, 20.0, 24.0);
        // The missed stroke is at y=26; restoring the top edge must retain
        // the whole ink run from y=25, while retaining the safe side trims.
        let snapped_upper = Rect::new(12.0, 9.0, 16.0, 18.0);
        let snapped_lower = Rect::new(16.0, 25.0, 16.0, 23.0);
        assert_eq!(snap_boxes(&ink, &[lower, upper]), vec![snapped_lower, snapped_upper]);
        assert_eq!(snap_boxes(&ink, &[upper, lower]), vec![snapped_upper, snapped_lower]);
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
        assert_eq!(snap_boxes(&ink, &[upper, lower])[1], Rect::new(12.0, 30.0, 16.0, 18.0));
    }

    #[test]
    fn separates_side_ink_before_searching_for_clear_rows() {
        let mut ink = Gray::new(60, 60, [0]);
        fill(&mut ink, Rect::new(12.0, 9.0, 13.0, 18.0));
        fill(&mut ink, Rect::new(12.0, 30.0, 13.0, 18.0));
        fill(&mut ink, Rect::new(27.0, 20.0, 9.0, 24.0));
        let upper = Rect::new(10.0, 8.0, 20.0, 24.0);
        let lower = Rect::new(10.0, 25.0, 20.0, 24.0);
        let note = Rect::new(26.0, 20.0, 12.0, 24.0);
        assert_eq!(
            snap_boxes(&ink, &[note, lower, upper]),
            vec![
                Rect::new(27.0, 20.0, 9.0, 24.0),
                Rect::new(12.0, 30.0, 13.0, 18.0),
                Rect::new(12.0, 9.0, 13.0, 18.0),
            ]
        );
    }

    #[test]
    fn keeps_detached_side_strokes_that_do_not_continue_past_the_edge() {
        let mut ink = Gray::new(60, 60, [0]);
        fill(&mut ink, Rect::new(12.0, 13.0, 12.0, 17.0));
        fill(&mut ink, Rect::new(28.0, 15.0, 2.0, 3.0));
        fill(&mut ink, Rect::new(32.0, 19.0, 4.0, 10.0));
        let main = Rect::new(10.0, 10.0, 20.0, 24.0);
        let note = Rect::new(26.0, 10.0, 12.0, 24.0);
        assert_eq!(snap_boxes(&ink, &[main, note])[0], Rect::new(12.0, 13.0, 18.0, 17.0));
    }

    #[test]
    fn separates_a_narrow_note_even_when_most_of_its_box_overlaps() {
        let mut ink = Gray::new(60, 60, [0]);
        fill(&mut ink, Rect::new(8.0, 8.0, 16.0, 14.0));
        fill(&mut ink, Rect::new(8.0, 25.0, 16.0, 15.0));
        fill(&mut ink, Rect::new(29.0, 10.0, 2.0, 28.0));
        let boxes = [
            Rect::new(5.0, 5.0, 25.0, 22.0),
            Rect::new(5.0, 19.0, 25.0, 24.0),
            Rect::new(25.0, 8.0, 6.0, 32.0),
        ];
        assert_eq!(
            snap_boxes(&ink, &boxes),
            vec![
                Rect::new(8.0, 8.0, 16.0, 14.0),
                Rect::new(8.0, 25.0, 16.0, 15.0),
                Rect::new(29.0, 10.0, 2.0, 28.0),
            ]
        );
    }

    #[test]
    fn finds_side_gaps_at_the_limit_of_the_search() {
        let mut ink = Gray::new(40, 40, [0]);
        fill(&mut ink, Rect::new(10.0, 12.0, 2.0, 10.0));
        fill(&mut ink, Rect::new(14.0, 12.0, 4.0, 10.0));
        let main = Rect::new(10.0, 10.0, 6.0, 16.0);
        let note = Rect::new(13.0, 10.0, 8.0, 16.0);
        assert_eq!(
            snap_boxes(&ink, &[main, note]),
            vec![Rect::new(10.0, 12.0, 2.0, 10.0), Rect::new(14.0, 12.0, 4.0, 10.0)]
        );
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
