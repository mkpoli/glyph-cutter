"""Content labels for character candidates on vertical book pages."""

from collections import defaultdict
from collections.abc import Sequence

import numpy as np

from .schema import Box, PageLayout


def _graphic(ink: np.ndarray, uncovered: np.ndarray, inner: Box, box: Box, size: float, dense: bool) -> bool:
    """Maps and drawings have substantial ink outside the putative characters."""
    x, y = box.centre
    radius = 4 * size
    rows = slice(max(0, int(inner.y), int(y - radius)), min(int(inner.y2), int(y + radius)))
    cols = slice(max(0, int(inner.x), int(x - radius)), min(int(inner.x2), int(x + radius)))
    patch = ink[rows, cols]
    total = np.count_nonzero(patch)
    return (
        total > (0.08 if dense else 0.025) * patch.size
        and np.count_nonzero(uncovered[rows, cols]) > 0.68 * total
    )


def _table(offsets: list[tuple[float, float, float]]) -> bool:
    """Repeated horizontal and vertical alignment with room between the cells."""
    row = [dx for dx, dy, _ in offsets if dy < 0.3 and dx >= 0.6]
    col = [dy for dx, dy, _ in offsets if dx < 0.3 and dy >= 0.6]
    return len(row) >= 2 and len(col) >= 2 and 1.4 <= min(row) < 2.6 and 1.4 <= min(col) < 2.6


def _note(width: float, offsets: list[tuple[float, float, float]]) -> str:
    """Look for two adjacent narrow runs, then for a second scale of paired text."""
    if 0.15 <= width <= 0.8:
        paired = any(
            0.5 * width <= dx <= 1.6 * width and dy <= 0.8 and 0.65 * width <= other <= min(0.85, 1.5 * width)
            for dx, dy, other in offsets
        )
        aligned = any(dx < 0.28 and 0.3 <= dy <= 1.8 and other <= 0.85 for dx, dy, other in offsets)
        if paired and aligned:
            if width < 0.45 and any(
                dx < 0.2 and 0.25 < dy < 0.8 and other < 0.45 for dx, dy, other in offsets
            ):
                return "nested_commentary"
            return "commentary"
    return "body"


def label_zones(ink: np.ndarray, layout: PageLayout, boxes: Sequence[Box]) -> list[str]:
    """One content label per candidate. Keep tentative labels separate from cut decisions."""
    zones = [layout.classify_box(box) for box in boxes]
    zones = ["marginalia" if zone in ("head", "foot", "margin") else zone for zone in zones]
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
        span = 6 * size
        cells: dict[tuple[int, int], list[int]] = defaultdict(list)
        for i in indices:
            x, y = boxes[i].centre
            cells[int(x // span), int(y // span)].append(i)
        for i in indices:
            box = boxes[i]
            x, y = box.centre
            col, row = int(x // span), int(y // span)
            offsets = []
            for a in range(col - 1, col + 2):
                for b in range(row - 1, row + 2):
                    for j in cells.get((a, b), ()):
                        u, v = boxes[j].centre
                        if i != j and abs(x - u) <= span and abs(y - v) <= span:
                            offsets.append((abs(x - u) / size, abs(y - v) / size, boxes[j].w / size))
            nearby = sum(dx < 3 and dy < 3 for dx, dy, _ in offsets)
            if _graphic(ink, uncovered, inner, box, size, nearby >= 7):
                zones[i] = "illustration"
            else:
                zones[i] = "table" if nearby <= 12 and _table(offsets) else _note(box.w / size, offsets)
        # Require an actual larger run beside nested text. Fill gaps between
        # table cells only where multiple aligned neighbours support a grid.
        seeds = {i: zones[i] for i in indices}
        for i in indices:
            if seeds[i] not in ("nested_commentary", "body"):
                continue
            x, y = boxes[i].centre
            col, row = int(x // span), int(y // span)
            has_note = False
            has_pair = False
            aligned = 0
            for a in range(col - 1, col + 2):
                for b in range(row - 1, row + 2):
                    for j in cells.get((a, b), ()):
                        if seeds[j] == "body":
                            continue
                        u, v = boxes[j].centre
                        dx, dy = abs(x - u) / size, abs(y - v) / size
                        if seeds[j] == "commentary" and dx < 1.6 and dy < 2 and boxes[j].w >= 0.5 * size:
                            has_note = True
                        if (
                            seeds[j] == "nested_commentary"
                            and 0.2 <= dx <= 0.7
                            and dy < 0.5
                            and max(boxes[i].h, boxes[j].h) <= 0.5 * size
                        ):
                            has_pair = True
                        if seeds[j] == "table" and min(dx, dy) < 0.35 and max(dx, dy) < 4.5:
                            aligned += 1
            if seeds[i] == "nested_commentary" and not (has_note and has_pair):
                zones[i] = "commentary"
            elif seeds[i] == "body" and aligned >= 2:
                zones[i] = "table"
    return ["body" if zone == "inner" else zone for zone in zones]
