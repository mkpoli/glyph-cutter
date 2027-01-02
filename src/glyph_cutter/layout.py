"""Page, book-border (kyokaku) and inner text-area layout analysis.

Separates a scanned book image into a three-tier hierarchy before character cutting:

1. **Outside book vs physical page (`page_box`)**: separates dark scanner beds, grey tables,
   colour calibration bars, rulers and library placards from the paper leaf (or spread).
2. **Double-page spread & central gutter (`gutter_box`)**: when the detected page is landscape
   (`w / h >= 1.08`), checks for a central binding fold/gutter so each leaf's border can be
   detected independently.
3. **Book border (*kyōkaku* 匡郭) vs inner text area (`inner_areas`)**: detects long straight
   horizontal and vertical frame rules (single *tanpen* or double *sōhen*) using directional
   morphological line filtering and projection profiles, returning inner text boxes strictly inside
   the frame (excluding border strokes, outer margins, ownership seals and *hanshin* running titles).
"""

from __future__ import annotations

import cv2
import numpy as np
from PIL import Image, ImageDraw

from .schema import Box, Detection, PageLayout

WORK_MAX_SIDE = 1000
SPREAD_ASPECT = 1.08
COLUMN_ASPECT = 6


def _resize_for_layout(rgb: np.ndarray) -> tuple[np.ndarray, float]:
    h, w = rgb.shape[:2]
    longest = max(h, w)
    if longest <= WORK_MAX_SIDE:
        return rgb, 1.0
    scale = WORK_MAX_SIDE / longest
    small = cv2.resize(
        rgb,
        (max(1, round(w * scale)), max(1, round(h * scale))),
        interpolation=cv2.INTER_AREA,
    )
    return small, scale


def _detect_page_box(rgb: np.ndarray) -> tuple[Box, bool]:
    """Locate the physical paper leaf or spread, returning `(page_box, abstained)`.

    Abstains (returning the full frame) when the outer rims already look like paper (including
    modern white printed monograph pages with photographic plates) or when rim contrast is too weak
    to trust a trim.
    """
    h, w = rgb.shape[:2]
    full = Box(0.0, 0.0, float(w), float(h))
    lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB).astype(np.float32)
    lum = lab[:, :, 0]

    # Sample the 4 outer 3% rims separately so uneven table lighting (e.g. brighter bottom vignette)
    # is captured accurately.
    bw, bh = max(1, w // 33), max(1, h // 33)
    rims = [
        lab[:bh, :, :].reshape(-1, 3),
        lab[-bh:, :, :].reshape(-1, 3),
        lab[:, :bw, :].reshape(-1, 3),
        lab[:, -bw:, :].reshape(-1, 3),
    ]
    border_pixels = np.concatenate(rims, axis=0)
    bg_lab = np.median(border_pixels, axis=0)
    rim_medians = [np.median(r, axis=0) for r in rims]
    rim_stds = [float(np.std(r[:, 0])) for r in rims]

    # Mode A guard: pure-white modern printed monograph/PDF pages (e.g. photographic plates printed
    # on digital white paper) have all 4 rims at pure white (L >= 250, std <= 4) — distinct from
    # real white light-table studio photographs which have softer lighting falloff (L < 248, std > 4).
    white_rims = sum(
        float(rm[0]) >= 250.0
        and float(np.hypot(rm[1] - 128.0, rm[2] - 128.0)) <= 4.0
        and std <= 5.0
        for rm, std in zip(rim_medians, rim_stds, strict=True)
    )
    if white_rims == 4:
        return full, True

    # Estimate paper colour from bright-to-mid pixels in the interior (ignoring dark ink strokes).
    # When the outer rim is dark (e.g. black cutting mat with a narrow pamphlet inside), sample the
    # brightest quartile of the interior so the cutting mat itself doesn't dominate the median.
    y0, y1 = int(h * 0.15), int(h * 0.85)
    x0, x1 = int(w * 0.15), int(w * 0.85)
    interior = lab[y0:y1, x0:x1]
    int_l = interior[:, :, 0]
    if float(bg_lab[0]) < 110.0:
        lo, hi = np.percentile(int_l, [78, 98])
    else:
        lo, hi = np.percentile(int_l, [45, 95])
    sample_mask = (int_l >= lo) & (int_l <= hi)
    if sample_mask.sum() < 80:
        sample_mask = np.ones_like(int_l, dtype=bool)
    paper_lab = np.median(interior[sample_mask], axis=0)
    paper_l = float(paper_lab[0])

    border_de = np.linalg.norm(border_pixels - paper_lab, axis=1)
    # If almost the entire outer rim already matches paper, there is no outside-book background.
    if (
        float(np.percentile(border_de, 70)) < 14.0
        and float(paper_l - np.percentile(border_pixels[:, 0], 30)) < 18.0
    ):
        return full, True

    # Build a paper-like mask in Lab space. Only use outer rims that are reasonably uniform
    # (low std, not a colour bar or paper-with-ink touching the edge) as background references.
    de = np.linalg.norm(lab - paper_lab, axis=2)
    uniform_rim_medians = [
        rm
        for rm, std in zip(rim_medians, rim_stds, strict=True)
        if float(np.linalg.norm(rm - paper_lab)) > 12.0 and std < 24.0
    ]
    de_rims = [np.linalg.norm(lab - rm, axis=2) for rm in uniform_rim_medians]
    chroma_diff = np.hypot(lab[:, :, 1] - paper_lab[1], lab[:, :, 2] - paper_lab[2])
    lum_diff = paper_l - lum
    # On dark scanner beds (L < 110), aged paper can vary widely in brightness/illustrations while
    # still sitting far above the dark bed; relax Lab tolerances accordingly.
    dark_bed = float(bg_lab[0]) < 110.0
    max_de = 42.0 if dark_bed else 28.0
    max_chroma = 26.0 if dark_bed else 18.0
    max_lum_diff = 55.0 if dark_bed else 32.0
    paper_like = (de < max_de) & (chroma_diff < max_chroma) & (lum_diff < max_lum_diff)
    min_de_bg = np.minimum.reduce(de_rims) if de_rims else None
    if min_de_bg is not None:
        paper_like &= de < min_de_bg * (1.05 if dark_bed else 0.95)
        # Mode B fix: on asymmetric spreads photographed on a neutral grey studio backdrop (e.g.
        # bright modern lining paper beside an aged warm tan leaf), warm paper pixels clearly
        # distinct from every neutral rim still belong to the book.
        neutral_rims = [
            rm for rm in uniform_rim_medians if float(np.hypot(rm[1] - 128.0, rm[2] - 128.0)) <= 6.0
        ]
        if not dark_bed and len(neutral_rims) >= 2:
            rim_chroma_dist = np.minimum.reduce(
                [np.hypot(lab[:, :, 1] - rm[1], lab[:, :, 2] - rm[2]) for rm in neutral_rims]
            )
            abs_chroma = np.hypot(lab[:, :, 1] - 128.0, lab[:, :, 2] - 128.0)
            not_bg = (
                (min_de_bg >= 13.0)
                & (rim_chroma_dist >= 8.0)
                & (abs_chroma <= 26.0)
                & (lab[:, :, 2] >= 134.0)
                & (lum >= 80.0)
            )
            paper_like |= not_bg
    paper_like_u8 = paper_like.astype(np.uint8)

    # Close across ink strokes and narrow binding shadows so the book forms solid leaf component(s).
    k = max(5, int(round(min(h, w) * 0.025)) | 1)
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (k, k))
    closed = cv2.morphologyEx(paper_like_u8, cv2.MORPH_CLOSE, kernel)

    # Open slightly to detach thin bridges to rulers or labels on the scanner bed.
    k_open = max(3, int(round(min(h, w) * 0.012)) | 1)
    opened = cv2.morphologyEx(
        closed, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (k_open, k_open))
    )

    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(opened, connectivity=8)
    if num_labels <= 1:
        return full, True

    # Keep all substantial paper components (>= 6% of image area and >= 35% of largest component)
    # so narrow folded pamphlets on large scanner beds and split double-page spreads both succeed.
    areas = stats[1:, cv2.CC_STAT_AREA]
    max_area = float(np.max(areas))
    if max_area < 0.06 * w * h:
        return full, True

    min_keep = max(0.06 * w * h, 0.35 * max_area)
    kept_ids = [idx + 1 for idx, area in enumerate(areas) if float(area) >= min_keep]
    mask = np.isin(labels, kept_ids).astype(np.uint8)

    # Bounding box of kept leaf component(s), trimmed of thin protrusions via row/col occupancy.
    ys_all, xs_all = np.where(mask > 0)
    x, y = int(xs_all.min()), int(ys_all.min())
    cw, ch = int(xs_all.max()) - x + 1, int(ys_all.max()) - y + 1
    sub = mask[y : y + ch, x : x + cw]
    col_cov = sub.mean(axis=0)
    row_cov = sub.mean(axis=1)
    cols = np.where(col_cov >= 0.45)[0]
    rows = np.where(row_cov >= 0.45)[0]
    if len(cols) >= 10 and len(rows) >= 10:
        x_start = x + int(cols[0])
        x_end = x + int(cols[-1]) + 1
        y_start = y + int(rows[0])
        y_end = y + int(rows[-1]) + 1
    else:
        x_start, y_start, x_end, y_end = x, y, x + cw, y + ch

    # Mode C validator: if a trimmed top/bottom/side strip (> 5% of that dimension) is actually
    # mostly paper matching the interior's paper colour (e.g. a blank upper headnote margin above a
    # red kyokaku border when paper luminance is close to the studio backdrop), revert that edge.
    if min_de_bg is not None and not dark_bed:
        paper_strip_mask = (chroma_diff <= 10.0) & (np.abs(lum - paper_l) <= 22.0) & (min_de_bg >= 10.0)
        if y_start > int(h * 0.05):
            strip = paper_strip_mask[:y_start, x_start:x_end]
            if strip.size and float(strip.mean()) >= 0.45:
                y_start = 0
        if h - y_end > int(h * 0.05):
            strip = paper_strip_mask[y_end:, x_start:x_end]
            if strip.size and float(strip.mean()) >= 0.45:
                y_end = h
        if x_start > int(w * 0.05):
            strip = paper_strip_mask[y_start:y_end, :x_start]
            if strip.size and float(strip.mean()) >= 0.45:
                x_start = 0
        if w - x_end > int(w * 0.05):
            strip = paper_strip_mask[y_start:y_end, x_end:]
            if strip.size and float(strip.mean()) >= 0.45:
                x_end = w

    return Box(float(x_start), float(y_start), float(x_end - x_start), float(y_end - y_start)), False


def _detect_gutter(gray: np.ndarray, page: Box) -> Box | None:
    """Detect a central vertical binding gutter in a landscape double-page spread."""
    if page.h <= 0 or page.w / page.h < SPREAD_ASPECT:
        return None
    px, py, pw, ph = int(round(page.x)), int(round(page.y)), int(round(page.w)), int(round(page.h))
    crop = gray[py : py + ph, px : px + pw]
    if crop.size == 0:
        return None

    # Search central 16% band [0.42, 0.58] for either:
    # (1) a continuous dark spine shadow / tilted black spine line running top-to-bottom, or
    # (2) twin inner woodblock borders flanking a clean central fold channel.
    c0, c1 = int(pw * 0.42), int(pw * 0.58)
    if c1 <= c0 + 4:
        return None
    r0, r1 = int(ph * 0.10), int(ph * 0.90)
    # Horizontal 3px minimum filter keeps thin (~1-2px) tilted B&W spine lines continuous without
    # smearing calligraphy strokes into fake gutters.
    eroded = cv2.erode(crop, cv2.getStructuringElement(cv2.MORPH_RECT, (3, 1)))
    full_band = eroded[:, c0:c1].astype(np.float32)
    mid_band = eroded[r0:r1, c0:c1].astype(np.float32)
    top_band = eroded[: max(2, r0), c0:c1].astype(np.float32).mean(axis=0)
    bot_band = eroded[min(ph - 2, r1) :, c0:c1].astype(np.float32).mean(axis=0)
    col_mean = mid_band.mean(axis=0)
    col_p75 = np.percentile(full_band, 75, axis=0)

    paper_ref = float(np.percentile(crop[r0:r1, :], 75))
    score = 0.5 * col_mean + 0.25 * top_band + 0.25 * bot_band
    min_idx = int(np.argmin(score))
    min_val = float(col_mean[min_idx])
    min_p75 = float(col_p75[min_idx])
    margin_dark = (paper_ref - float(top_band[min_idx])) + (paper_ref - float(bot_band[min_idx]))

    if paper_ref - min_p75 >= 14.0 and paper_ref - min_val >= 22.0 and margin_dark >= 20.0:
        thresh = min_val + 0.45 * (paper_ref - min_val)
        left = min_idx
        while left > 0 and col_mean[left - 1] < thresh and (min_idx - left) < int(pw * 0.04):
            left -= 1
        right = min_idx
        while (
            right + 1 < len(col_mean) and col_mean[right + 1] < thresh and (right - min_idx) < int(pw * 0.04)
        ):
            right += 1
        gx = float(px + c0 + left)
        gw = float(max(2, right - left + 1))
        return Box(gx, page.y, gw, page.h)

    # Fallback: twin inner vertical kyokaku borders flanking an ink-free central fold channel
    # (never firing on single-page broadsheets whose columns contain text between vertical rules).
    ink = _binarize_ink(crop)
    v_len = max(25, int(round(ph * 0.14)))
    v_lines = cv2.morphologyEx(
        cv2.dilate(ink, cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))),
        cv2.MORPH_OPEN,
        cv2.getStructuringElement(cv2.MORPH_RECT, (1, v_len)),
    )
    v_thick = cv2.dilate(v_lines, cv2.getStructuringElement(cv2.MORPH_RECT, (5, 1)))
    v_prof = (v_thick[r0:r1, :] > 0).mean(axis=0)
    mid_x = pw // 2
    left_zone = v_prof[int(pw * 0.40) : mid_x]
    right_zone = v_prof[mid_x : int(pw * 0.60)]
    if (
        left_zone.size > 0
        and right_zone.size > 0
        and float(left_zone.max()) >= 0.45
        and float(right_zone.max()) >= 0.45
    ):
        lx = int(pw * 0.40) + int(np.argmax(left_zone))
        rx = mid_x + int(np.argmax(right_zone))
        gap = rx - lx
        if max(8, int(pw * 0.02)) <= gap <= int(pw * 0.15):
            # Channel strictly between the two inner borders must be sparse (< 12% ink: blank paper
            # or a thin spine crease, never a dense column of text).
            ch0, ch1 = lx + 6, rx - 6
            if ch1 > ch0 and float((ink[r0:r1, ch0:ch1] > 0).mean()) < 0.12:
                gx = float(px + (lx + rx) / 2.0 - 2.0)
                return Box(gx, page.y, 4.0, page.h)
    return None


def _binarize_ink(gray: np.ndarray) -> np.ndarray:
    """Adaptive ink mask (255 = dark ink/lines, 0 = paper) resilient to uneven illumination."""
    block = max(15, (min(gray.shape[:2]) // 20) | 1)
    return cv2.adaptiveThreshold(
        gray,
        255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY_INV,
        block,
        12,
    )


def _best_border_line(
    profile: np.ndarray,
    lo: int,
    hi: int,
    *,
    min_coverage: float,
    pick_inner: str,
    double_gap_max: int,
    prefer_outer: bool = False,
) -> tuple[int, int] | None:
    """Find a strong border line peak in `[lo, hi)`, returning `(outer_pos, inner_pos)`.

    Handles double-line (*sōhen*) woodblock borders by detecting a companion peak within
    `double_gap_max` pixels on the inner side and returning the innermost edge.
    """
    if hi <= lo:
        return None
    segment = profile[lo:hi]
    if segment.size == 0 or float(segment.max()) < min_coverage:
        return None

    # Find contiguous runs above 55% of max (and at least min_coverage).
    cutoff = max(min_coverage, float(segment.max()) * 0.55)
    above = np.where(segment >= cutoff)[0]
    if above.size == 0:
        return None

    # Group into peaks separated by > 2 px.
    peaks: list[tuple[int, int, float]] = []  # (start, end, max_val)
    start = prev = int(above[0])
    peak_val = float(segment[start])
    for idx in above[1:]:
        idx_i = int(idx)
        if idx_i <= prev + 2:
            prev = idx_i
            peak_val = max(peak_val, float(segment[idx_i]))
        else:
            peaks.append((lo + start, lo + prev, peak_val))
            start = prev = idx_i
            peak_val = float(segment[idx_i])
    peaks.append((lo + start, lo + prev, peak_val))

    if prefer_outer:
        anchor = peaks[0] if pick_inner == "high" else peaks[-1]
    else:
        anchor = max(peaks, key=lambda p: p[2])
    a_start, a_end, _ = anchor

    # Check if there is a double-border companion line just inward of the anchor.
    if pick_inner == "high":  # top or left border -> inner is higher coordinate
        outer_pos = a_start
        inner_pos = a_end
        for p_start, p_end, _ in peaks:
            if p_start > a_end and (p_start - a_end) <= double_gap_max:
                inner_pos = max(inner_pos, p_end)
    else:  # bottom or right border -> inner is lower coordinate
        outer_pos = a_end
        inner_pos = a_start
        for p_start, p_end, _ in peaks:
            if p_end < a_start and (a_start - p_end) <= double_gap_max:
                inner_pos = min(inner_pos, p_start)
    return outer_pos, inner_pos


def _detect_leaf_border(
    gray: np.ndarray,
    leaf: Box,
    *,
    spine_side: str | None = None,
) -> tuple[Box, list[Box], bool]:
    """Detect a woodblock border (*kyōkaku*) inside one page leaf.

    Returns `(inner_box, border_boxes, has_border)`. If no frame is detected, returns the leaf
    inset by a small edge safety margin and `has_border=False`.
    """
    lx, ly = int(round(leaf.x)), int(round(leaf.y))
    lw, lh = int(round(leaf.w)), int(round(leaf.h))
    if lw < 40 or lh < 40:
        return leaf, [], False

    crop = gray[ly : ly + lh, lx : lx + lw]
    ink = _binarize_ink(crop)

    # Extract only long straight horizontal and vertical strokes using 1D morphological opening.
    # A 12% structuring element removes all characters while keeping woodblock border lines.
    h_len = max(25, int(round(lw * 0.12)))
    v_len = max(25, int(round(lh * 0.12)))
    # Slight dilation perpendicular to the line tolerates ~1-2 deg scan skew.
    ink_h = cv2.dilate(ink, cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3)))
    ink_v = ink_h

    h_lines = cv2.morphologyEx(ink_h, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (h_len, 1)))
    v_lines = cv2.morphologyEx(ink_v, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (1, v_len)))

    # Dilate slightly perpendicular to each line so 1-2 deg scan skew still accumulates in the 1D profile.
    h_thick = cv2.dilate(h_lines, cv2.getStructuringElement(cv2.MORPH_RECT, (1, 5)))
    v_thick = cv2.dilate(v_lines, cv2.getStructuringElement(cv2.MORPH_RECT, (5, 1)))

    # 1D coverage profiles: fraction of leaf width/height covered by long straight strokes.
    # Exclude the outermost 1% rim so sharp page-edge shadows don't masquerade as woodblock frames.
    rim_y = max(2, int(round(lh * 0.012)))
    rim_x = max(2, int(round(lw * 0.012)))
    h_prof = (h_thick > 0).mean(axis=1)
    v_prof = (v_thick > 0).mean(axis=0)

    gap_y = max(4, int(round(lh * 0.025)))
    gap_x = max(4, int(round(lw * 0.025)))

    top = _best_border_line(
        h_prof, rim_y, int(round(lh * 0.30)), min_coverage=0.48, pick_inner="high", double_gap_max=gap_y
    )
    bottom = _best_border_line(
        h_prof, int(round(lh * 0.70)), lh - rim_y, min_coverage=0.48, pick_inner="low", double_gap_max=gap_y
    )

    # If top and bottom borders were found, measure vertical border coverage strictly within [top, bottom]
    # and anchor the left/right search to the horizontal endpoints of the top/bottom rules so neither
    # outer paper-edge shadows nor interior column dividers (kaisen) are mistaken for the frame.
    vy0 = top[1] if top is not None else rim_y
    vy1 = bottom[1] if bottom is not None else (lh - rim_y)
    v_prof_span = (v_thick[vy0:vy1, :] > 0).mean(axis=0) if vy1 > vy0 + 40 else v_prof

    # On a spread leaf, tighten the spine-side border search to 12% so interior column dividers
    # (kaisen) are never mistaken for a hidden spine-side kyokaku border.
    left_max_frac = 0.12 if spine_side == "left" else 0.25
    right_min_frac = 0.88 if spine_side == "right" else 0.75
    left_lo, left_hi = rim_x, int(round(lw * left_max_frac))
    right_lo, right_hi = int(round(lw * right_min_frac)), lw - rim_x
    if top is not None or bottom is not None:
        h_mask = np.zeros(lw, dtype=bool)
        if top is not None:
            h_mask |= (h_lines[max(0, top[0] - 2) : min(lh, top[1] + 3), :] > 0).any(axis=0)
        if bottom is not None:
            h_mask |= (h_lines[max(0, bottom[1] - 2) : min(lh, bottom[0] + 3), :] > 0).any(axis=0)
        xs = np.where(h_mask)[0]
        if xs.size >= int(lw * 0.4):
            tol = max(12, int(round(lw * 0.04)))
            hx0, hx1 = int(xs[0]), int(xs[-1])
            left_lo = max(rim_x, hx0 - tol)
            right_hi = min(lw - rim_x, hx1 + tol)

    left = _best_border_line(
        v_prof_span,
        left_lo,
        left_hi,
        min_coverage=0.45,
        pick_inner="high",
        double_gap_max=gap_x,
        prefer_outer=True,
    )
    right = _best_border_line(
        v_prof_span,
        right_lo,
        right_hi,
        min_coverage=0.45,
        pick_inner="low",
        double_gap_max=gap_x,
        prefer_outer=True,
    )

    found_count = sum(edge is not None for edge in (top, bottom, left, right))
    # Require at least 2 perpendicular borders (or top+bottom, or left+right) to declare a woodblock frame.
    if found_count < 2:
        inset_x = max(2.0, lw * 0.01)
        inset_y = max(2.0, lh * 0.01)
        inner = Box(
            leaf.x + inset_x, leaf.y + inset_y, max(1.0, leaf.w - 2 * inset_x), max(1.0, leaf.h - 2 * inset_y)
        )
        return inner, [], False

    # Construct border strips and inner text box (inset by 2px past the inner edge of each detected rule).
    pad = 2
    border_boxes: list[Box] = []
    iy0 = float(ly + (top[1] + pad if top is not None else rim_y))
    iy1 = float(ly + (bottom[1] - pad if bottom is not None else lh - rim_y))
    ix0 = float(lx + (left[1] + pad if left is not None else rim_x))
    ix1 = float(lx + (right[1] - pad if right is not None else lw - rim_x))

    # Sanity check: inner area must remain a meaningful portion of the leaf (>= 35% width and height).
    if (ix1 - ix0) < 0.35 * lw or (iy1 - iy0) < 0.35 * lh:
        inset_x = max(2.0, lw * 0.01)
        inset_y = max(2.0, lh * 0.01)
        inner = Box(
            leaf.x + inset_x, leaf.y + inset_y, max(1.0, leaf.w - 2 * inset_x), max(1.0, leaf.h - 2 * inset_y)
        )
        return inner, [], False

    if top is not None:
        border_boxes.append(Box(ix0, float(ly + top[0]), ix1 - ix0, float(max(2, top[1] - top[0] + 1))))
    if bottom is not None:
        border_boxes.append(
            Box(ix0, float(ly + bottom[1]), ix1 - ix0, float(max(2, bottom[0] - bottom[1] + 1)))
        )
    if left is not None:
        border_boxes.append(Box(float(lx + left[0]), iy0, float(max(2, left[1] - left[0] + 1)), iy1 - iy0))
    if right is not None:
        border_boxes.append(Box(float(lx + right[1]), iy0, float(max(2, right[0] - right[1] + 1)), iy1 - iy0))

    inner = Box(ix0, iy0, ix1 - ix0, iy1 - iy0)
    return inner, border_boxes, True


def _scale_box(box: Box, inv: float, width: int, height: int) -> Box:
    scaled = Box(box.x * inv, box.y * inv, box.w * inv, box.h * inv)
    clipped = scaled.clipped(width, height)
    return clipped if clipped is not None else Box(0.0, 0.0, float(width), float(height))


def _detect_plates(gray: np.ndarray) -> list[Box]:
    """Detect photographic plate regions printed on a bright white modern page."""
    h, w = gray.shape[:2]
    non_white = (gray < 235).astype(np.uint8)
    k = max(5, int(round(min(h, w) * 0.02)) | 1)
    closed = cv2.morphologyEx(non_white, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_RECT, (k, k)))
    num_labels, _, stats, _ = cv2.connectedComponentsWithStats(closed, connectivity=8)
    plates: list[Box] = []
    min_area = 0.08 * w * h
    for idx in range(1, num_labels):
        area = float(stats[idx, cv2.CC_STAT_AREA])
        if area < min_area:
            continue
        x = float(stats[idx, cv2.CC_STAT_LEFT])
        y = float(stats[idx, cv2.CC_STAT_TOP])
        pw = float(stats[idx, cv2.CC_STAT_WIDTH])
        ph = float(stats[idx, cv2.CC_STAT_HEIGHT])
        plates.append(Box(x, y, pw, ph))
    plates.sort(key=lambda b: (b.y, -b.centre[0]))
    return plates


def analyze(image: Image.Image, *, profile: str = "auto") -> PageLayout:
    """Analyze a scanned book image into outside-book, page, book-border, gutter and inner areas.

    `profile` selects the page-detection mode:
    - `"auto"`: preserve tall columns (height >= 6 widths), otherwise find rim, gutter and borders.
    - `"full-frame"`: treat the entire image as `page_box` while still detecting gutter and borders.
    - `"plates"`: treat the entire image as a modern white page and detect photographic plates as inner areas.
    """
    width, height = image.size
    # On a single column, character strokes can span the width like horizontal frame rules.
    if profile == "auto" and height >= COLUMN_ASPECT * width:
        frame = Box(0.0, 0.0, float(width), float(height))
        return PageLayout(image.size, frame, (frame,), page_abstained=True)

    rgb_full = np.asarray(image.convert("RGB"))
    rgb, scale = _resize_for_layout(rgb_full)
    inv = 1.0 / scale
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)

    if profile == "plates":
        sh, sw = rgb.shape[:2]
        page_small = Box(0.0, 0.0, float(sw), float(sh))
        plates_small = _detect_plates(gray)
        inner_areas = tuple(_scale_box(b, inv, width, height) for b in (plates_small or [page_small]))
        return PageLayout(
            page_size=(width, height),
            page_box=Box(0.0, 0.0, float(width), float(height)),
            inner_areas=inner_areas,
            border_boxes=(),
            gutter_box=None,
            is_spread=False,
            has_border=False,
            page_abstained=True,
        )

    if profile == "full-frame":
        sh, sw = rgb.shape[:2]
        page_small, page_abstained = Box(0.0, 0.0, float(sw), float(sh)), True
    else:
        page_small, page_abstained = _detect_page_box(rgb)

    gutter_small = _detect_gutter(gray, page_small)

    leaves: list[tuple[Box, str | None]]
    if gutter_small is not None:
        left_leaf = Box(page_small.x, page_small.y, max(1.0, gutter_small.x - page_small.x), page_small.h)
        right_leaf = Box(
            gutter_small.x2,
            page_small.y,
            max(1.0, page_small.x2 - gutter_small.x2),
            page_small.h,
        )
        leaves = [
            (leaf, side)
            for leaf, side in ((left_leaf, "right"), (right_leaf, "left"))
            if leaf.w >= 40 and leaf.h >= 40
        ]
    else:
        leaves = [(page_small, None)]

    inner_small: list[Box] = []
    borders_small: list[Box] = []
    any_border = False
    for leaf, spine_side in leaves:
        inner, borders, has_border = _detect_leaf_border(gray, leaf, spine_side=spine_side)
        inner_small.append(inner)
        borders_small.extend(borders)
        any_border = any_border or has_border

    page_box = _scale_box(page_small, inv, width, height)
    gutter_box = _scale_box(gutter_small, inv, width, height) if gutter_small is not None else None
    # Order inner areas in classical V-RTL reading order (rightmost leaf first).
    inner_areas = tuple(
        sorted((_scale_box(b, inv, width, height) for b in inner_small), key=lambda b: -b.centre[0])
    )
    border_boxes = tuple(_scale_box(b, inv, width, height) for b in borders_small)

    return PageLayout(
        page_size=(width, height),
        page_box=page_box,
        inner_areas=inner_areas,
        border_boxes=border_boxes,
        gutter_box=gutter_box,
        is_spread=gutter_box is not None,
        has_border=any_border,
        page_abstained=page_abstained,
    )


def filter_detections(
    detections: list[Detection],
    layout: PageLayout,
    *,
    min_overlap: float = 0.5,
) -> list[Detection]:
    """Keep only character detections lying inside the layout's inner text areas."""
    return [det for det in detections if layout.contains_box(det.box, min_overlap=min_overlap)]


def draw_debug(image: Image.Image, layout: PageLayout, *, max_side: int = 1000) -> Image.Image:
    """Render a debug overlay: page (blue), gutter (purple), borders (orange) and inner (green)."""
    vis = image.convert("RGB").copy()
    w, h = vis.size
    scale = min(1.0, max_side / max(w, h))
    if scale < 1.0:
        vis = vis.resize((round(w * scale), round(h * scale)), Image.Resampling.LANCZOS)
    draw = ImageDraw.Draw(vis, "RGBA")

    def rect(box: Box) -> tuple[float, float, float, float]:
        return (box.x * scale, box.y * scale, box.x2 * scale, box.y2 * scale)

    # Dim outside-book area slightly.
    pw, ph = vis.size
    px0, py0, px1, py1 = rect(layout.page_box)
    shade = (20, 20, 30, 90)
    if py0 > 0:
        draw.rectangle([0, 0, pw, py0], fill=shade)
    if py1 < ph:
        draw.rectangle([0, py1, pw, ph], fill=shade)
    if px0 > 0:
        draw.rectangle([0, py0, px0, py1], fill=shade)
    if px1 < pw:
        draw.rectangle([px1, py0, pw, py1], fill=shade)

    draw.rectangle(rect(layout.page_box), outline=(30, 120, 255, 255), width=3)
    if layout.gutter_box is not None:
        draw.rectangle(rect(layout.gutter_box), fill=(160, 40, 220, 70), outline=(160, 40, 220, 255), width=2)
    for b in layout.border_boxes:
        draw.rectangle(rect(b), fill=(255, 140, 0, 90), outline=(255, 140, 0, 255), width=2)
    for inner in layout.inner_areas:
        draw.rectangle(rect(inner), outline=(20, 200, 80, 255), width=3)
    return vis
