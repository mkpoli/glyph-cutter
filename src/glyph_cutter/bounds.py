"""Tighten character boxes on a page ink mask, in the original reading order."""

from collections.abc import Sequence
from math import ceil

import numpy as np

from .schema import Box


def _neighbours(boxes: Sequence[Box]) -> list[list[int]]:
    """Sweep down the page, retaining overlapping boxes in the same column."""
    near = [[] for _ in boxes]
    active: list[int] = []
    for i in sorted(range(len(boxes)), key=lambda i: boxes[i].y):
        box = boxes[i]
        active = [j for j in active if boxes[j].y2 > box.y]
        for j in active:
            other = boxes[j]
            if min(box.x2, other.x2) - max(box.x, other.x) < 0.7 * min(box.w, other.w):
                continue
            overlap = min(box.y2, other.y2) - box.y
            if overlap < 0.7 * min(box.h, other.h):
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


def snap_boxes(ink: np.ndarray, boxes: Sequence[Box]) -> list[Box]:
    """Trim blank edges and separate overlapping vertical neighbours at clear rows.

    Keep a one-pixel halo. Only discard edge ink if it continues out of the
    box into a neighbouring detection and a full row of paper separates it.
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
        rows = patch.any(axis=1)
        top, bottom = 0, h
        for j in near:
            other = boxes[j]
            middle = (max(box.y, other.y) + min(box.y2, other.y2)) / 2 - y
            span = slice(max(x, ceil(other.x)), min(x + w, int(other.x2)))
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
        xs = np.flatnonzero(patch[top:bottom].any(axis=0))
        left, right = max(0, int(xs[0]) - 1), min(w, int(xs[-1]) + 2)
        first, last = max(top, int(ys[0]) - 1), min(bottom, int(ys[-1]) + 2)
        if (right - left) * (last - first) >= 0.2 * w * h:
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
            keep[i] = boxes[i]
    return keep
