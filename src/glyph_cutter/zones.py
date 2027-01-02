"""Content labels for character candidates on vertical book pages."""

from collections import defaultdict
from collections.abc import Iterator, Sequence

import numpy as np

from .schema import Box, PageLayout


def _graphic(
    ink: np.ndarray, uncovered: np.ndarray, inner: Box, box: Box, size: float, dense: bool, map_like: bool
) -> bool:
    """Check for drawing ink both around the candidate and in its own row."""
    x, y = box.centre
    cols = slice(max(0, int(inner.x), int(x - 4 * size)), min(int(inner.x2), int(x + 4 * size)))

    def coverage(radius: float) -> tuple[int, int, int]:
        rows = slice(max(0, int(inner.y), int(y - radius)), min(int(inner.y2), int(y + radius)))
        area = ink[rows, cols]
        return np.count_nonzero(area), np.count_nonzero(uncovered[rows, cols]), area.size

    total, free, area = coverage(4 * size)
    if total <= (0.08 if dense else 0.025) * area:
        return False
    # Maps may have clusters of recognised place names. Near the edge of
    # a drawing the surrounding text also accounts for some of the ink.
    cutoff = 0.68
    if map_like:
        cutoff = 0.35
    elif not dense and total > 0.075 * area:
        cutoff = 0.45
    if free <= cutoff * total:
        return False
    # A caption can share a neighbourhood with a drawing while sitting on clean paper.
    total, free, area = coverage(size)
    if map_like:
        return free > 0.005 * area
    return free > 0.3 * total and free > 0.025 * area


def _table(offsets: list[tuple[float, float, float]]) -> bool:
    """Repeated horizontal and vertical alignment with room between the cells."""
    row = [dx for dx, dy, _ in offsets if dy < 0.3 and dx >= 0.6]
    col = [dy for dx, dy, _ in offsets if dx < 0.3 and dy >= 0.6]
    return bool(
        row
        and col
        and 1.4 <= min(row) < 4.2
        and 1.4 <= min(col) < 4.2
        and sum(1.4 <= dx < 4.2 and 1.4 <= dy < 4.2 for dx, dy, _ in offsets) >= 2
    )


def _note(width: float, height: float, offsets: list[tuple[float, float, float]]) -> str:
    """Look for a narrow column with another narrow column beside it."""
    if not (0.25 <= width <= 0.85 and height >= 0.3):
        return "body"
    aligned = any(dx < 0.22 and 0.3 <= dy <= 1.8 and other <= 0.85 for dx, dy, other in offsets)
    paired = any(
        0.5 * width <= dx <= min(0.92, 1.7 * width)
        and dy <= 0.8
        and 0.65 * width <= other <= min(0.85, 1.5 * width)
        for dx, dy, other in offsets
    )
    if paired and aligned:
        if width < 0.45 and height < 0.5:
            return "nested_commentary"
        if height >= 0.4:
            return "commentary"
    return "body"


def _refine(box: Box, seed: str, neighbours: list[tuple[float, float, float, str]], size: float) -> str:
    """Use a fixed snapshot so that inferred labels cannot spread into the next column."""
    width, height = box.w / size, box.h / size
    if seed == "nested_commentary":
        larger = any(z == "commentary" and abs(x) < 1.6 and y < 2 and w >= 0.5 for x, y, w, z in neighbours)
        pair = any(z == "nested_commentary" and 0.2 <= abs(x) <= 0.7 and y < 0.5 for x, y, w, z in neighbours)
        aligned = any(
            z == "nested_commentary" and abs(x) < 0.2 and 0.25 < y < 0.8 for x, y, _, z in neighbours
        )
        if larger:
            return "nested_commentary" if pair and aligned else "commentary"
        return "commentary" if pair and aligned else "body"

    grid = [(x, y) for x, y, _, z in neighbours if z == "table" and max(abs(x), y) < 5]
    row = any(y < 0.4 for x, y in grid)
    col = sum(abs(x) < 0.4 for x, y in grid)
    if seed == "table":
        return "table" if len(grid) >= 3 or (row and col) else "body"
    if len(grid) >= 3 or col >= 2:
        # A tightly set text column can run right beside a table.
        tight = sum(abs(x) < 0.3 and 0.6 <= y < 1.25 for x, y, _, _ in neighbours)
        inside = any(x < -1 for x, y in grid) and any(x > 1 for x, y in grid)
        if (col or inside) and (not tight or (tight == 1 and row) or (inside and col)):
            return "table"

    # Fill a missed note between aligned detections. One isolated pair
    # without neighbours along the column can be two parts of a body glyph.
    notes = [abs(x) for x, y, _, z in neighbours if z == "commentary" and y < 2.5]
    track = sum(x < 0.18 for x in notes)
    adjacent = any(0.48 < x < 0.9 for x in notes)
    if seed == "commentary":
        return seed if track or adjacent else "body"
    if 0.35 <= width <= 0.88 and 0.45 <= height <= 1.1 and (track >= 2 or (track and adjacent)):
        return "commentary"
    return "body"


def _frame_zones(layout: PageLayout, boxes: Sequence[Box]) -> list[str]:
    zones = [layout.classify_box(b) for b in boxes]
    zones = ["marginalia" if z in ("head", "foot", "margin") else z for z in zones]
    # A side note can touch the frame. Its centre must be off the rule and
    # another margin character must continue the same vertical run.
    margins = [b for b, z in zip(boxes, zones, strict=True) if z == "marginalia"]
    for i, box in enumerate(boxes):
        if zones[i] == "border" and not any(rule.contains(box.centre) for rule in layout.border_boxes):
            x, y = box.centre
            if 0.5 * box.h <= box.w <= 2 * box.h and any(
                abs(x - b.centre[0]) < 0.5 * box.w and abs(y - b.centre[1]) < 2 * box.h for b in margins
            ):
                zones[i] = "marginalia"
    return zones


def _neighbours(
    i: int, boxes: Sequence[Box], cells: dict[tuple[int, int], list[int]], size: float
) -> Iterator[tuple[int, float, float, float]]:
    """Horizontal displacement, vertical distance and neighbour width in type sizes."""
    span = 6 * size
    x, y = boxes[i].centre
    col, row = int(x // span), int(y // span)
    for a in range(col - 1, col + 2):
        for b in range(row - 1, row + 2):
            for j in cells.get((a, b), ()):
                u, v = boxes[j].centre
                if i != j and abs(x - u) <= span and abs(y - v) <= span:
                    yield j, (u - x) / size, abs(y - v) / size, boxes[j].w / size


def _missing_twin(
    box: Box, inner: Box, size: float, offsets: list[tuple[float, float, float]], uncovered: np.ndarray
) -> bool:
    """A missed companion column leaves a strip of ink beside a sustained narrow run."""
    if not (0.45 <= box.w / size <= 0.78 and 0.45 <= box.h / size <= 1.1):
        return False
    run = sum(dx < 0.15 and 0.5 <= dy <= 3.5 and 0.45 <= w <= 0.78 for dx, dy, w in offsets)
    if run < 3:
        return False
    x, y = box.centre
    rows = slice(max(0, int(inner.y), int(y - size)), min(int(inner.y2), int(y + size)))
    for left, right in ((-1.0, -0.4), (0.4, 1.0)):
        x0 = max(0, int(inner.x), int(x + left * size))
        x1 = min(int(inner.x2), int(x + right * size))
        # Discount continuous column rules. The remaining ink must span
        # enough of the strip to suggest printed characters.
        strip = uncovered[rows, x0:x1]
        columns = np.count_nonzero(strip, axis=0)
        strokes = columns[(columns > 0) & (columns < 0.9 * strip.shape[0])]
        if strokes.size >= 0.25 * size and strokes.sum() > 0.1 * size * size:
            return True
    return False


def label_zones(ink: np.ndarray, layout: PageLayout, boxes: Sequence[Box]) -> list[str]:
    """One content label per candidate. Keep tentative labels separate from cut decisions."""
    zones = _frame_zones(layout, boxes)
    uncovered = ink.copy()
    for box in boxes:
        x, y, w, h = box.rounded()
        uncovered[max(0, y) : max(0, y + h), max(0, x) : max(0, x + w)] = False

    for inner in layout.inner_areas or (layout.page_box,):
        indices = [i for i, b in enumerate(boxes) if zones[i] == "inner" and inner.contains(b.centre)]
        if not indices:
            continue
        # Use the larger type on note-heavy pages, capping outliers from merged boxes.
        sizes = sorted(min(boxes[i].w, boxes[i].h) for i in indices)
        size = max(1.0, min(sizes[9 * len(sizes) // 10], 1.7 * sizes[3 * len(sizes) // 4]))
        x0, y0, w, h = inner.rounded()
        region = np.s_[max(0, y0) : max(0, y0 + h), max(0, x0) : max(0, x0 + w)]
        map_like = np.count_nonzero(uncovered[region]) > 0.8 * np.count_nonzero(ink[region])
        span = 6 * size
        cells: dict[tuple[int, int], list[int]] = defaultdict(list)
        for i in indices:
            x, y = boxes[i].centre
            cells[int(x // span), int(y // span)].append(i)

        seeds = {}
        for i in indices:
            box = boxes[i]
            offsets = [(abs(x), y, w) for _, x, y, w in _neighbours(i, boxes, cells, size)]
            nearby = sum(dx < 3 and dy < 3 for dx, dy, _ in offsets)
            if _graphic(ink, uncovered, inner, box, size, nearby >= 7, map_like):
                seeds[i] = "illustration"
            elif nearby <= 12 and _table(offsets):
                seeds[i] = "table"
            else:
                seeds[i] = _note(box.w / size, box.h / size, offsets)
                if seeds[i] == "body" and _missing_twin(box, inner, size, offsets, uncovered):
                    seeds[i] = "commentary"

        for i in indices:
            if seeds[i] == "illustration":
                zones[i] = seeds[i]
            else:
                context = [(x, y, w, seeds[j]) for j, x, y, w in _neighbours(i, boxes, cells, size)]
                zones[i] = _refine(boxes[i], seeds[i], context, size)
    return ["body" if zone == "inner" else zone for zone in zones]
