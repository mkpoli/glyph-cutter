"""Optional whole-page detector for regular print. The native cutter supplies fallback pieces."""

from __future__ import annotations

import statistics
from pathlib import Path

from . import models, segment
from .schema import Box, PageLayout, Piece


class PrintDetector:
    """Load the external checkpoint only on an explicit request."""

    def __init__(self, directory: Path, device: str, *, download: bool = False):
        try:
            from ultralytics import YOLO
        except ImportError as error:
            raise RuntimeError("print choice requires ultralytics==8.4.272") from error
        path = models.ensure_print(directory, download=download)
        self.model = YOLO(str(path))
        self.device = None if device == "auto" else device

    def detect(self, image, *, score: float = 0.02) -> list[Piece]:
        result = self.model.predict(
            image,
            imgsz=640,
            conf=max(0.25, score),
            iou=0.5,
            max_det=1000,
            device=self.device,
            verbose=False,
            save=False,
        )[0]
        return [
            Piece(Box.from_xyxy(round(x), round(y), round(r), round(b)), "box", score, detector="YOLO26m")
            for (x, y, r, b), score in zip(
                result.boxes.xyxy.cpu().tolist(), result.boxes.conf.cpu().tolist(), strict=True
            )
            if round(r) > round(x) and round(b) > round(y)
        ]


def _regular(box: Box) -> bool:
    return 0.67 * box.h <= box.w <= 1.35 * box.h


def _inside(layout: PageLayout, pieces: list[Piece]) -> list[Piece]:
    """Discard scanner targets and incomplete columns before measuring page density."""
    # Layout scales back from a thumbnail. Compare each edge on the detector's
    # pixel grid so a boundary at e.g. 667.8 includes a box ending at 668.
    outline = layout.page_box
    page = Box.from_xyxy(round(outline.x), round(outline.y), round(outline.x2), round(outline.y2))
    width, _ = layout.page_size
    on_paper = [p for p in pieces if p.box.area > 0 and p.box.intersection(page) == p.box.area]
    if outline.x > 0 and outline.x2 < width:
        return [p for p in on_paper if layout.contains_box(p.box, min_overlap=0.9)]

    # Tight spreads can have a full outer column mistaken for a rule. Require a run of
    # aligned detections to extend the text area, never across the binding.
    if len(layout.inner_areas) != 2:
        return [p for p in on_paper if layout.contains_box(p.box)]
    left, right = sorted(layout.inner_areas, key=lambda b: b.x)
    kept = []
    for p in on_paper:
        if layout.contains_box(p.box):
            kept.append(p)
            continue
        x, y = p.box.centre
        if abs(x - (left.x2 + right.x) / 2) < p.box.w / 2 or not min(left.y, right.y) <= y <= max(
            left.y2, right.y2
        ):
            continue
        if sum(abs(q.box.centre[0] - x) < p.box.w / 3 and _regular(q.box) for q in on_paper) >= 4:
            kept.append(p)
    return kept


def select_print(predictions: list[Piece], layout: PageLayout) -> list[Piece]:
    """Require dense, confident runs of near-square characters inside the physical page."""
    inside = _inside(layout, predictions)
    if len(inside) < 32 or sum(p.box.area for p in inside) < 0.20 * layout.page_box.area:
        return []
    if statistics.median(p.probability for p in inside) < 0.70:
        return []
    # A few very wide marks or fragments should not determine the script of a whole page.
    if sum(_regular(p.box) for p in inside) < 0.82 * len(inside):
        return []
    return inside


def _restore(native: list[Piece], printed: list[Piece]) -> list[Piece]:
    """Keep native gaps and replace joins only when the whole group can be recovered."""
    kept: list[Piece] = []
    replacements: dict[int, list[Piece]] = {}
    for piece in sorted(native, key=lambda p: -p.probability):
        box = piece.box
        if piece.probability < 0.8 or not _regular(box):
            continue
        conflicts = []
        for i, other in enumerate(printed):
            b = other.box
            if b.y >= box.y2 or b.y2 <= box.y or b.x >= box.x2 or b.x2 <= box.x:
                continue
            if b.intersection(box) > 0.20 * min(box.area, b.area):
                conflicts.append(i)
        # Two small notes inside one native box can look like a split character.
        if len(conflicts) > 1:
            continue
        if conflicts:
            i = conflicts[0]
            b = printed[i].box
            fragment = not _regular(b) and b.area < 0.6 * box.area and b.intersection(box) >= 0.8 * b.area
            joined = b.area > 1.5 * box.area and b.intersection(box) >= 0.75 * box.area
            if not fragment and not joined:
                continue
            group = replacements.setdefault(i, [])
        else:
            group = kept
        if not any(box.intersection(p.box) > 0.1 * min(box.area, p.box.area) for p in group):
            group.append(piece)

    for i, other in enumerate(printed):
        group = replacements.get(i, [])
        fragment = len(group) == 1 and group[0].box.area > other.box.area
        covered = sum(other.box.intersection(p.box) for p in group)
        if fragment or (len(group) >= 2 and covered >= 0.65 * other.box.area):
            kept.extend(group)
        else:
            kept.append(other)
    return kept


def choose(native: list[Piece], predictions: list[Piece], layout: PageLayout, reading: str) -> list[Piece]:
    """Keep the native reading on uncertain pages, otherwise order each leaf separately."""
    printed = select_print(predictions, layout)
    if not printed:
        return native
    restored = _restore(_inside(layout, native), printed)
    if len(layout.inner_areas) < 2:
        return segment.ordered(restored, reading)
    leaves = {area: [] for area in sorted(layout.inner_areas, key=lambda b: b.x, reverse=reading == "rtl")}
    for p in restored:
        leaf = max(leaves, key=lambda a: (a.intersection(p.box), -abs(a.centre[0] - p.box.centre[0])))
        leaves[leaf].append(p)
    return [p for leaf in leaves.values() for p in segment.ordered(leaf, reading)]
