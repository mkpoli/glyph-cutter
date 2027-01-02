"""Tighten character boxes on a page ink mask, in the original reading order."""

from collections.abc import Sequence
from math import ceil

import numpy as np

from .layout import COLUMN_ASPECT
from .schema import Box


def _side_by_side(a: Box, b: Box) -> bool:
    return abs(a.centre[0] - b.centre[0]) >= 0.35 * max(a.w, b.w)


def _neighbours(boxes: Sequence[Box]) -> list[list[int]]:
    """Sweep down the page, retaining overlaps along either axis."""
    near = [[] for _ in boxes]
    active: list[int] = []
    for i in sorted(range(len(boxes)), key=lambda i: boxes[i].y):
        box = boxes[i]
        active = [j for j in active if boxes[j].y2 > box.y]
        for j in active:
            other = boxes[j]
            dx = min(box.x2, other.x2) - max(box.x, other.x)
            dy = min(box.y2, other.y2) - box.y
            if dx <= 0:
                continue
            if _side_by_side(box, other):
                eligible = dy >= 0.5 * min(box.h, other.h)
            else:
                eligible = dx >= 0.7 * min(box.w, other.w) and dy < 0.7 * min(box.h, other.h)
            if eligible:
                near[i].append(j)
                near[j].append(i)
        active.append(i)
    return near


def _continues(row: np.ndarray, adjacent: np.ndarray) -> bool:
    return bool(
        np.logical_and(row, adjacent).any()
        or np.logical_and(row[1:], adjacent[:-1]).any()
        or np.logical_and(row[:-1], adjacent[1:]).any()
    )


def _side_gap(columns: np.ndarray, overlap: float) -> int:
    """Stop at the first paper column after the neighbouring run of ink."""
    edge = columns[: min(ceil(overlap), len(columns) // 3 + 1)]
    for i in range(1, len(edge)):
        if edge[i - 1] and not edge[i]:
            return i
    return 0


def _crossing_runs(strip: np.ndarray, outside: np.ndarray) -> bool:
    """Every separate run of side ink must continue outside the candidate."""
    if not strip.size:
        return False
    occupied = strip.any(axis=1)
    edges = np.flatnonzero(np.diff(occupied, prepend=False, append=False))
    return all(_continues(strip[a:b, 0], outside[a:b]) for a, b in edges.reshape(-1, 2))


def snap_boxes(ink: np.ndarray, boxes: Sequence[Box]) -> list[Box]:
    """Separate overlaps at clear gaps, keeping every detected stroke covered.

    Resolve side notes first. Their ink can obscure the paper between rows
    of the main column. An uncertain split stays with the original candidate.
    """
    height, width = ink.shape
    result = list(boxes)
    neighbours = _neighbours(boxes)
    for i, near in enumerate(neighbours):
        box = boxes[i]
        x, y, w, h = box.rounded()
        if (x, y, w, h) != (box.x, box.y, box.w, box.h):
            continue
        if min(w, h) < 6 or x < 0 or y < 0 or x + w > width or y + h > height:
            continue
        patch = ink[y : y + h, x : x + w]
        columns = patch.any(axis=0)
        left, right = 0, w
        for j in near:
            other = boxes[j]
            if not _side_by_side(box, other):
                continue
            shared = slice(max(y, ceil(other.y)), min(y + h, int(other.y2)))
            if other.x < x and x and _continues(ink[shared, x], ink[shared, x - 1]):
                gap = _side_gap(columns, other.x2 - x)
                if _crossing_runs(patch[:, :gap], ink[y : y + h, x - 1]):
                    left = max(left, gap)
            if other.x2 > x + w and x + w < width and _continues(ink[shared, x + w - 1], ink[shared, x + w]):
                gap = _side_gap(columns[::-1], x + w - other.x)
                if _crossing_runs(patch[:, ::-1][:, :gap], ink[y : y + h, x + w]):
                    right = min(right, w - gap)
        rows = patch[:, left:right].any(axis=1)
        top, bottom = 0, h
        for j in near:
            other = boxes[j]
            if _side_by_side(box, other):
                continue
            middle = (max(box.y, other.y) + min(box.y2, other.y2)) / 2 - y
            span = slice(max(x + left, ceil(other.x)), min(x + right, int(other.x2)))
            if middle < h / 2 and y and _continues(ink[y, span], ink[y - 1, span]):
                for r in range(1, min(ceil(middle), h // 5) + 1):
                    if not rows[r]:
                        top = max(top, r)
                        break
            if middle > h / 2 and y + h < height and _continues(ink[y + h - 1, span], ink[y + h, span]):
                for r in range(h - 2, max(int(middle), h - 1 - h // 5) - 1, -1):
                    if not rows[r]:
                        bottom = min(bottom, r + 1)
                        break
        ys = np.flatnonzero(rows[top:bottom]) + top
        if not len(ys):
            continue
        xs = np.flatnonzero(patch[top:bottom, left:right].any(axis=0)) + left
        left, right = int(xs[0]), int(xs[-1]) + 1
        first, last = int(ys[0]), int(ys[-1]) + 1
        if min(right - left, last - first) >= 2 and (right - left) * (last - first) >= 0.15 * w * h:
            result[i] = Box(x + left, y + first, right - left, last - first)
    # Check both proposals together. A thin stroke can belong to neither box
    # after two independent trims, especially when the column leans.
    keep = result.copy()
    for i, near in enumerate(neighbours):
        if not near or result[i] == boxes[i]:
            continue
        x, y, w, h = boxes[i].rounded()
        missed = ink[y : y + h, x : x + w].copy()
        for j in (i, *near):
            u, v, a, b = result[j].rounded()
            missed[max(0, v - y) : max(0, v + b - y), max(0, u - x) : max(0, u + a - x)] = False
        if missed.any():
            # Reject only the unsafe edges. Reverting every edge also restores
            # paper and unrelated neighbouring characters on the other sides.
            b = result[i]
            patch = ink[y : y + h, x : x + w]
            ys, xs = np.nonzero(patch)
            keep[i] = Box.from_xyxy(
                x + int(xs.min()) if missed[:, : b.x - x].any() else b.x,
                y + int(ys.min()) if missed[: b.y - y].any() else b.y,
                x + int(xs.max()) + 1 if missed[:, b.x2 - x :].any() else b.x2,
                y + int(ys.max()) + 1 if missed[b.y2 - y :].any() else b.y2,
            )
    return keep


def _seam(first: int, end: int, height: int) -> int:
    # Keep the faint fringe when only one cell reaches this side.
    return first if first == 0 else end if end == height else (first + end) // 2


def _step(band: np.ndarray, above: np.ndarray, below: np.ndarray) -> tuple[int, int, int] | None:
    """A paper path across two interlocking strokes, with one vertical step.

    Each side has at most one paper interval. A stroke touching a band edge
    must continue into its own cell. A bridge between the two blocks a cut.
    """
    columns = band.any(axis=0)
    for x in np.flatnonzero(columns[:-1] & ~columns[1:]) + 1:
        if not columns[x + 1 :].any():
            break
        gaps = []
        for side in (slice(None, x), slice(x, None)):
            part = band[:, side]
            blank = np.flatnonzero(~part.any(axis=1))
            up = _continues(part[0], above[side])
            down = _continues(part[-1], below[side])
            if not len(blank):
                if up == down:
                    break
                edge = len(part) if up else 0
                gaps.append((edge, edge))
            elif (
                blank[-1] - blank[0] + 1 != len(blank)
                or (blank[0] and not up)
                or (blank[-1] + 1 < len(part) and not down)
            ):
                break
            else:
                gaps.append((int(blank[0]), int(blank[-1]) + 1))
        if len(gaps) == 2:
            (a, b), (c, d) = gaps
            if (a < b or c < d) and (b < c or d < a):
                return int(x), _seam(a, b, len(band)), _seam(c, d, len(band))
    return None


def snap_crops(ink: np.ndarray, boxes: Sequence[Box]) -> tuple[list[Box], list[list[Box]]]:
    """Return tight rectangles and the corners to fill with paper in each crop."""
    result = snap_boxes(ink, boxes)
    corners: list[list[Box]] = [[] for _ in boxes]
    height, width = ink.shape
    if height < COLUMN_ASPECT * width:
        return result, corners
    order = sorted(range(len(result)), key=lambda i: result[i].y)
    padding = []
    # Each cell has at most one neighbour on either end, even beside a small note.
    paired = set()
    for pos, i in enumerate(order):
        upper = result[i]
        for j in order[pos + 1 :]:
            lower = result[j]
            left, right = max(upper.x, lower.x), min(upper.x2, lower.x2)
            if right > left and right - left >= 0.7 * max(upper.w, lower.w):
                break
        else:
            continue
        if j in paired:
            continue
        paired.add(j)
        if any(
            box.x < 0
            or box.y < 0
            or box.x2 > width
            or box.y2 > height
            or box.rounded() != (box.x, box.y, box.w, box.h)
            for box in (upper, lower)
        ):
            continue
        top, bottom = lower.y, upper.y2
        x0, x1, t, b = map(int, (left, right, top, bottom))
        if t > b:
            # An unchanged detection normally takes padding from the scan.
            # Across a paper gap that padding belongs to the next cell.
            if not ink[b:t, x0:x1].any(axis=1).all():
                if boxes[i] == upper:
                    padding.append((i, lower))
                if boxes[j] == lower:
                    padding.append((j, upper))
            continue
        if not 0 < t < b < height or b - t > min(upper.h, lower.h) / 3:
            continue
        band = ink[t:b, x0:x1]
        step = _step(band, ink[t - 1, x0:x1], ink[b, x0:x1])
        if step is None:
            continue
        x, a, c = step
        for start, end, cut in ((x0, x0 + x, t + a), (x0 + x, x1, t + c)):
            corners[i].append(Box.from_xyxy(start, cut, end, b + 1))
            corners[j].append(Box.from_xyxy(start, t - 1, end, cut))
    for i, masks in enumerate(corners):
        if not masks:
            continue
        x, y, w, h = result[i].rounded()
        patch = ink[y : y + h, x : x + w].copy()
        for mask in masks:
            u, v, a, b = mask.rounded()
            patch[max(0, v - y) : v + b - y, u - x : u + a - x] = False
        rows = np.flatnonzero(patch.any(axis=1))
        if len(rows):
            cols = np.flatnonzero(patch.any(axis=0))
            result[i] = Box.from_xyxy(
                x + int(cols[0]), y + int(rows[0]), x + int(cols[-1]) + 1, y + int(rows[-1]) + 1
            )
    for i, neighbour in padding:
        if result[i] == boxes[i]:
            corners[i].append(neighbour)
    return result, corners
