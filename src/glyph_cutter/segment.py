"""Cut the columns of a page that has no transcription.

`cut` places the tokens of a transcription on a line's cells. A page without one has the cells
alone: the detector's boxes, the parts of a box long enough for two characters, and the ink between
boxes. Nothing says how many characters a column holds, so the framing model decides: it gives every
candidate box the probability that it frames one character, and a column is cut into the candidates
whose odds multiply highest. A box becomes its parts when the parts frame characters better than the
whole does, two boxes become one when their union does, and unboxed ink becomes a box when it is more
likely a character than not.

A column runs down the page, and its cells are cut along it by the size of the column's characters.
A box the column leaves whole is then read alone, by its own shape, down it or across it, so two
small characters in a column of large ones, or two side by side, are cut apart.
"""

from __future__ import annotations

import math
import statistics
from collections.abc import Sequence
from dataclasses import dataclass
from itertools import pairwise
from typing import Any

import numpy as np

from . import cut
from .detect import SMALL
from .ink import TALL, ink_map
from .schema import Box, Detection, Line, PageLayout, Piece

MARGIN = 0.5
MIN_PROBABILITY = 0.0
DROP = 30.0
ALIGN = 0.45
SHORTEST = 1
INNER_PAD = 8

# Regularity threshold separating Kai / regular-print scripts (low aspect-ratio spread) from
# cursive / kuzushiji scripts (wide vertical ligatures and variable character heights).
KAI_AR_STD = 0.43
COLUMN_KAI_AR_STD = 0.35
COLUMN_STYLE_MIN_BOXES = 8
STYLE_DEFAULTS: dict[str, tuple[float, float, int]] = {
    # (margin, min_probability, max_parts)
    "kai": (0.0, 0.0, 6),
    "cursive": (1.0, 0.2, 3),
}


def detect_style(detections: Sequence[Detection | Piece]) -> str:
    """Classify a page's script regularity as `'kai'` (regular/grid) or `'cursive'` (kuzushiji)."""
    log_ar = [
        math.log(det.box.h / det.box.w)
        for det in detections
        if det.box.w > 0 and det.box.h > 0
    ]
    if len(log_ar) < 10:
        return "cursive"
    return "kai" if float(np.std(log_ar)) < KAI_AR_STD else "cursive"


def detect_column_style(
    detections: Sequence[Detection],
    *,
    page_style: str,
    min_boxes: int = COLUMN_STYLE_MIN_BOXES,
    kai_ar_std: float = COLUMN_KAI_AR_STD,
) -> str:
    """Upgrade regular Kai columns on a cursive-majority page while keeping Kai pages OOD-safe.

    On a Kai page, a column containing merged multi-character boxes has high `std(log(h/w))`
    precisely because boxes are merged, not because the script is cursive; downgrading such a
    column to `cursive` (`min_probability=0.2`) would drop out-of-domain Hanzi. On a cursive
    page, however, a column with at least `min_boxes` boxes and very uniform aspect ratios
    (`std(log(h/w)) < kai_ar_std`) is a printed/Kai column (e.g. headwords or headers) and
    routes to `'kai'`.
    """
    if page_style == "kai":
        return "kai"
    log_ar = [
        math.log(det.box.h / det.box.w)
        for det in detections
        if det.box.w > 0 and det.box.h > 0
    ]
    if len(log_ar) < min_boxes:
        return page_style
    return "kai" if float(np.std(log_ar)) < kai_ar_std else page_style


@dataclass
class Column:
    """A run of the page's detections read as one line, down the page or across one box."""

    work: cut.Work
    members: list[int]
    held: dict[int, list[int]]
    style: str = "cursive"


def columns(boxes: Sequence[Box], size: float) -> list[list[Box]]:
    """`boxes` chained top to bottom into columns: each joins the column whose last box is centred
    nearest it, within `ALIGN` of `size`, or starts a column."""
    chains: list[list[Box]] = []
    for box in sorted(boxes, key=lambda box: box.y):
        near = [chain for chain in chains if abs(_centre(chain[-1]) - _centre(box)) < ALIGN * size]
        if near:
            min(near, key=lambda chain: abs(_centre(chain[-1]) - _centre(box))).append(box)
        else:
            chains.append([box])
    return chains


def _centre(box: Box) -> float:
    return box.x + box.w / 2


def columns_of(
    detections: Sequence[Detection],
    image,
    *,
    max_parts: int | None = None,
    style: str = "auto",
) -> list[Column]:
    """The page's detections as columns of cells, then every long or wide box as a line of its own."""
    if not detections:
        return []
    ink = ink_map(image)
    sizes = cut.page_sizes(detections)
    boxes = [detection.box for detection in detections]
    position = {id(box): index for index, box in enumerate(boxes)}
    size = statistics.median(max(box.w, box.h) for box in boxes)
    page_style = detect_style(detections) if style == "auto" else style
    found: list[Column] = []
    member_style: dict[int, str] = {}
    for number, group in enumerate(columns(boxes, size)):
        members = [position[id(box)] for box in group]
        col_dets = [detections[idx] for idx in members]
        col_style = detect_column_style(col_dets, page_style=page_style) if style == "auto" else page_style
        default_parts = STYLE_DEFAULTS.get(col_style, (MARGIN, MIN_PROBABILITY, 3))[2]
        col_max_parts = default_parts if max_parts is None else max_parts
        for idx in members:
            member_style[idx] = col_style
        found.append(
            _column(
                f"column-{number}",
                True,
                members,
                detections,
                ink,
                sizes,
                max_parts=col_max_parts,
                style=col_style,
            )
        )
    inside = {index for column in found for held in column.held.values() for index in held}
    for index, box in enumerate(boxes):
        if index in inside:
            continue
        col_style = member_style.get(index, page_style)
        default_parts = STYLE_DEFAULTS.get(col_style, (MARGIN, MIN_PROBABILITY, 3))[2]
        col_max_parts = default_parts if max_parts is None else max_parts
        for vertical, extent, breadth in ((True, box.h, box.w), (False, box.w, box.h)):
            if extent >= TALL[0] * breadth:
                alone = _column(
                    f"alone-{index}",
                    vertical,
                    [index],
                    detections,
                    ink,
                    (breadth, breadth),
                    max_parts=col_max_parts,
                    style=col_style,
                )
                if len(alone.work.cells) > 1:
                    found.append(alone)
    return found


def _column(
    name: str,
    vertical: bool,
    members: list[int],
    detections: Sequence[Detection],
    ink: np.ndarray,
    sizes: tuple[float, float],
    *,
    max_parts: int = 3,
    style: str = "cursive",
) -> Column:
    line = Line(id=name, text="", vertical=vertical, box=None)
    frame = cut.Frame(vertical, ink)
    own = [detections[index] for index in members]
    cells, line_sizes = cut.cells_of(line, own, frame, sizes, max_parts=max_parts)
    work = cut.Work(
        line_id=name,
        tokens=[],
        cells=cells,
        spans=cut.spans_of(cells, line_sizes),
        costs=np.zeros((0, 0)),
        known=[],
        frame=frame,
        sizes=line_sizes,
    )
    held = {members[outer]: [members[inner] for inner in inners] for outer, inners in cut.nested(own).items()}
    return Column(work=work, members=members, held=held, style=style)


def choose(work: cut.Work, framing: cut.Logistic, *, margin: float = MARGIN) -> list[tuple[cut.Span, float]]:
    """The candidates of a column whose odds of framing a character multiply highest, in order."""
    cells, spans = work.cells, work.spans
    if not spans:
        return []
    framed = framing.probabilities([span.features for span in spans])
    starts: list[list[cut.Span]] = [[] for _ in cells]
    for span in spans:
        starts[span.start].append(span)
    best = [0.0] * (len(cells) + 1)
    taken: list[cut.Span | None] = [None] * len(cells)
    for boundary in range(len(cells) - 1, -1, -1):
        best[boundary] = best[boundary + 1] - (0.0 if cells[boundary].source == "ink" else DROP)
        for span in starts[boundary]:
            p = min(max(float(framed[span.index]), 1e-6), 1 - 1e-6)
            if span.kind not in ("box", "part") and p < 0.5:
                continue
            odds = math.log(p / (1 - p)) - (0.0 if span.kind == "box" else margin) + best[span.end]
            if odds > best[boundary]:
                best[boundary], taken[boundary] = odds, span
    chosen = []
    boundary = 0
    while boundary < len(cells):
        span = taken[boundary]
        if span is None:
            boundary += 1
        else:
            chosen.append((span, float(framed[span.index])))
            boundary = span.end
    return chosen


def cut_page(
    detections: Sequence[Detection],
    image,
    classifier,
    framing: cut.Logistic,
    *,
    refiner: Any = None,
    margin: float | None = None,
    min_probability: float | None = None,
    style: str = "auto",
) -> list[Piece]:
    """The character boxes of a page with no transcription.

    When `style == "auto"`, classifies the page and each column (`detect_style` +
    `detect_column_style`) as `'kai'` (regular/grid) or `'cursive'` (kuzushiji) and selects the
    matching `(margin, min_probability, max_parts)` defaults per column unless explicitly overridden.
    """
    found = columns_of(detections, image, style=style)
    cut.read(
        [column.work for column in found],
        image,
        classifier,
        refiner=refiner,
        neutral=cut.neutral_quality(framing),
    )
    return pieces_of(found, framing, margin=margin, min_probability=min_probability)


def _inside(found: Sequence[tuple[Box, float]], inner: Box, x0: int, y0: int) -> list[Detection]:
    result = []
    for box, score in found:
        mapped = Box(box.x + x0, box.y + y0, box.w, box.h)
        if mapped.area > 0 and mapped.intersection(inner) >= 0.5 * mapped.area:
            result.append(Detection(mapped, float(score)))
    return result


def _paired_notes(pieces: Sequence[Piece], width: float) -> set[int]:
    """Small side-by-side characters sharing a row within one body column."""
    small = [
        (p.box.centre[1], p.box.centre[0], p.box.w, i)
        for i, p in enumerate(pieces)
        if 0.25 * width <= p.box.w <= 0.8 * width
        and 0.3 * width <= p.box.h <= 1.1 * width
        and p.box.h < 2 * p.box.w  # reject tall fragments of a body glyph
    ]
    small.sort()
    paired: set[int] = set()
    for n, (y, x, w, i) in enumerate(small):
        for k in range(n + 1, len(small)):
            other_y, other_x, other_w, j = small[k]
            if other_y - y > 0.3 * width:
                break
            # Allow a little overlap, but reject two boxes on the same glyph.
            if 0.4 * max(width, w + other_w) <= abs(other_x - x) <= 0.85 * width:
                paired.update((i, j))
    return paired


def _mixed_width(pieces: Sequence[Piece]) -> float | None:
    """Estimate body width only where paired notes recur in regular print."""
    if len(pieces) < 10 or detect_style(pieces) != "kai":
        return None
    # Notes can outnumber body text and pull the median down to the note size.
    widths = [p.box.w for p in pieces]
    width = float(np.percentile(widths, 80))
    if width < SMALL:
        # On a note-heavy leaf, require at least four larger boxes to establish body size.
        width = min(float(np.percentile(widths, 90)), sorted(widths)[-4])
    if width >= SMALL and len(_paired_notes(pieces, width)) >= max(8, 0.1 * len(pieces)):
        return width
    return None


def _fill_notes(pieces: list[Piece], enlarged: Sequence[Piece], width: float, area: Box, offset: int) -> None:
    """Append only non-overlapping notes so the ink snap of every original stays intact."""
    paired = _paired_notes(enlarged, width)
    for i, part in enumerate(enlarged):
        box = part.box
        if i not in paired or box.intersection(area) < box.area:
            continue
        if any(box.intersection(p.box) > 0 for p in pieces):
            continue
        indices = tuple(offset + j for j in part.detections)
        pieces.append(Piece(box, part.kind, part.probability, indices))


def cut_inner_areas(
    image,
    detector,
    classifier,
    framing: cut.Logistic,
    page_layout: PageLayout,
    *,
    sized: bool = True,
    reading: str = "rtl",
    refiner: Any = None,
    margin: float | None = None,
    min_probability: float | None = None,
    style: str = "auto",
) -> list[Piece]:
    """Detect and cut characters directly inside each cropped inner text area of `page_layout`.

    Cropping to each inner area before detection keeps ink/paper thresholds and median box sizes
    clean of outside-book scanner beds, woodblock borders and blank opposite leaves, and runs
    roughly 30-40% fewer tiles.
    """

    def read(detections: list[Detection], script: str) -> list[Piece]:
        return cut_page(
            detections,
            image,
            classifier,
            framing,
            refiner=refiner,
            margin=margin,
            min_probability=min_probability,
            style=script,
        )

    ordered_inners = sorted(
        page_layout.inner_areas,
        key=lambda box: -box.x if reading == "rtl" else box.x,
    )
    pieces: list[Piece] = []
    for inner in ordered_inners:
        x0 = max(0, int(inner.x) - INNER_PAD)
        y0 = max(0, int(inner.y) - INNER_PAD)
        x1 = min(image.width, int(inner.x2) + INNER_PAD)
        y1 = min(image.height, int(inner.y2) + INNER_PAD)
        if x1 <= x0 + 4 or y1 <= y0 + 4:
            continue
        crop_img = image.crop((x0, y0, x1, y1))
        if sized:
            found, scale = detector.boxes_with_scale(crop_img)
        else:
            found, scale = detector.boxes(crop_img), 1.0
        inner_dets = _inside(found, inner, x0, y0)
        if not inner_dets:
            continue
        area_pieces = read(inner_dets, style)
        # Keep the established print style even when the enlarged reading is sparse.
        probe = sized and scale < 2.0 and style in ("auto", "kai")
        if probe and (width := _mixed_width(area_pieces)) is not None:
            enlarged = _inside(detector.boxes_resized(crop_img, 2.0), inner, x0, y0)
            if enlarged:
                _fill_notes(area_pieces, read(enlarged, "kai"), width, inner, len(inner_dets))
        pieces.extend(ordered(area_pieces, reading))
    return pieces


def pieces_of(
    found: Sequence[Column],
    framing: cut.Logistic,
    *,
    margin: float | None = None,
    min_probability: float | None = None,
) -> list[Piece]:
    """The boxes chosen in columns the models have read."""
    alone = {column.members[0]: column for column in found if column.work.line_id.startswith("alone-")}
    pieces = []
    for column in found:
        if column.work.line_id.startswith("alone-"):
            continue
        col_margin, col_min_prob, _ = STYLE_DEFAULTS.get(column.style, (MARGIN, MIN_PROBABILITY, 3))
        eff_margin = col_margin if margin is None else margin
        eff_min_prob = col_min_prob if min_probability is None else min_probability
        col_pieces: list[Piece] = []
        for piece in _pieces(column, framing, eff_margin):
            own = alone.get(piece.detections[0]) if piece.kind == "box" and piece.detections else None
            # An `alone-*` box already passed the aspect-ratio gate (`extent >= TALL[0] * breadth`),
            # so split it without the column-level margin penalty to preserve multi-char splits on
            # out-of-domain scripts (e.g. Kyujanggak land registers).
            parts = _pieces(own, framing, 0.0) if own is not None else []
            col_pieces += parts if len(parts) > 1 else [piece]
        if eff_min_prob > 0:
            col_pieces = [piece for piece in col_pieces if piece.probability >= eff_min_prob]
        pieces.extend(col_pieces)
    return pieces


def _pieces(column: Column, framing: cut.Logistic, margin: float) -> list[Piece]:
    work = column.work
    pieces = []
    for span, probability in choose(work, framing, margin=margin):
        made = []
        for cell in work.cells[span.start : span.end]:
            if cell.detection is not None and column.members[cell.detection] not in made:
                member = column.members[cell.detection]
                made += [member, *column.held.get(member, ())]
        pieces.append(
            Piece(
                box=work.frame.box(span.along, span.across),
                kind=span.kind,
                probability=probability,
                detections=tuple(made),
            )
        )
    return pieces


def ordered(pieces: Sequence[Piece], reading: str = "rtl") -> list[Piece]:
    """Pieces in reading order.

    `rtl` reads columns right to left and each column top to bottom, the order of a classical
    Chinese, Japanese or Korean book. `ltr` reads a horizontal page left to right and each line top
    to bottom. `none` leaves the detection order alone, which is useful for debugging.
    """
    if reading == "none" or not pieces:
        return list(pieces)
    width = statistics.median(max(piece.box.w, piece.box.h) for piece in pieces)
    if reading == "ltr":
        return sorted(pieces, key=lambda piece: (piece.box.y, piece.box.x))
    # Group by x, right column first; a column may drift a little without splitting in two.
    columns: list[list[Piece]] = []
    for piece in sorted(pieces, key=lambda piece: -piece.box.centre[0]):
        if columns and abs(columns[-1][-1].box.centre[0] - piece.box.centre[0]) <= 0.5 * width:
            columns[-1].append(piece)
        else:
            columns.append([piece])
    breadth = statistics.median(piece.box.w for piece in pieces)
    return [piece for column in columns for piece in _read_column(column, width, breadth)]


def _read_column(column: list[Piece], size: float, breadth: float) -> list[Piece]:
    """Follow parallel columns when offset characters have linked their centres."""
    by_y = sorted(column, key=lambda piece: piece.box.y)
    if len(column) < 4 or _centre(column[0].box) - _centre(column[-1].box) < breadth:
        return by_y
    # A single leaning column can span several widths. Look for repeated sideways
    # jumps, limiting the influence of tall characters on horizontal distances.
    scale = min(size, 1.25 * breadth)
    steps = [_centre(a.box) - _centre(b.box) for a, b in pairwise(by_y)]
    if max(steps) < 0.75 * scale or min(steps) > -0.75 * scale:
        return by_y

    tracks: list[list[Piece]] = []
    reach = 0.6 * scale
    for piece in by_y:
        box = piece.box
        best = None
        cost = math.inf
        for track in tracks:
            last = track[-1].box
            distance = abs(_centre(box) - _centre(last))
            if distance > reach or box.y - last.y < 0.25 * min(box.h, last.h):
                continue
            # Prefer a continuing column over a closer one that has ended.
            if box.y - last.y2 > size:
                distance += reach
            if distance < cost:
                best, cost = track, distance
        if best is None:
            tracks.append([piece])
        else:
            best.append(piece)

    if sum(len(track) > 1 for track in tracks) < 2:
        return by_y
    # Compare unequal-length columns at a common height on a tilted page.
    slopes = []
    for track in tracks:
        first, last = track[0].box, track[-1].box
        if len(track) >= 3 and last.y > first.y:
            slopes.append((_centre(last) - _centre(first)) / (last.y - first.y))
    slope = statistics.median(slopes) if slopes else 0.0
    tracks.sort(key=lambda track: -statistics.median(_centre(p.box) - slope * p.box.y for p in track))
    return [piece for track in tracks for piece in track]
