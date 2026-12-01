"""Page, book-border (kyokaku) and inner text-area layout analysis.

Separates a scanned book image into a three-tier hierarchy before character cutting:

1. **Outside book vs physical page (`page_box`)**: separates dark scanner beds, grey tables,
   colour calibration bars, rulers and library placards from the paper leaf (or spread).
2. **Double-page spread & central gutter (`gutter_box`)**: when the detected page is landscape
   (`w / h > 1.15`), checks for a central binding fold/gutter so each leaf's border can be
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


def _detect_page_box(rgb: np.ndarray) -> Box:
    """Locate the physical paper leaf or spread, excluding outside-book background and artifacts."""
    h, w = rgb.shape[:2]
    lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB).astype(np.float32)
    lum = lab[:, :, 0]

    # Estimate paper colour from bright-to-mid pixels in the interior (ignoring dark ink strokes).
    y0, y1 = int(h * 0.2), int(h * 0.8)
    x0, x1 = int(w * 0.2), int(w * 0.8)
    interior = lab[y0:y1, x0:x1]
    int_l = interior[:, :, 0]
    lo, hi = np.percentile(int_l, [40, 95])
    sample_mask = (int_l >= lo) & (int_l <= hi)
    if sample_mask.sum() < 100:
        sample_mask = np.ones_like(int_l, dtype=bool)
    paper_lab = np.median(interior[sample_mask], axis=0)
    paper_l = float(paper_lab[0])

    # Check whether the outer 3% border differs materially from the paper colour.
    bw, bh = max(1, w // 33), max(1, h // 33)
    border_pixels = np.concatenate(
        [
            lab[:bh, :, :].reshape(-1, 3),
            lab[-bh:, :, :].reshape(-1, 3),
            lab[:, :bw, :].reshape(-1, 3),
            lab[:, -bw:, :].reshape(-1, 3),
        ],
        axis=0,
    )
    border_de = np.linalg.norm(border_pixels - paper_lab, axis=1)
    # If almost the entire outer rim already matches paper, there is no outside-book background.
    if (
        float(np.percentile(border_de, 70)) < 14.0
        and float(paper_l - np.percentile(border_pixels[:, 0], 30)) < 18.0
    ):
        return Box(0.0, 0.0, float(w), float(h))

    # Build a paper-like mask in Lab space (tolerant to aged paper shading, strict on black/grey beds
    # and saturated colour bars). Comparing against the outer-rim background colour separates neutral
    # grey tables from warm aged paper even when absolute Lab distance is modest.
    bg_lab = np.median(border_pixels, axis=0)
    bg_paper_dist = float(np.linalg.norm(bg_lab - paper_lab))
    de = np.linalg.norm(lab - paper_lab, axis=2)
    de_bg = np.linalg.norm(lab - bg_lab, axis=2)
    chroma_diff = np.hypot(lab[:, :, 1] - paper_lab[1], lab[:, :, 2] - paper_lab[2])
    lum_diff = paper_l - lum
    paper_like = (de < 26.0) & (chroma_diff < 18.0) & (lum_diff < 32.0)
    if bg_paper_dist > 10.0:
        paper_like &= de < de_bg * 0.95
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
        return Box(0.0, 0.0, float(w), float(h))

    # Keep all substantial paper components (>= 12% of image area and >= 35% of largest component)
    # so a dark spine shadow splitting a double-page spread never drops one of the two leaves.
    areas = stats[1:, cv2.CC_STAT_AREA]
    max_area = float(np.max(areas))
    if max_area < 0.15 * w * h:
        return Box(0.0, 0.0, float(w), float(h))

    min_keep = max(0.12 * w * h, 0.35 * max_area)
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
        return Box(float(x_start), float(y_start), float(x_end - x_start), float(y_end - y_start))
    return Box(float(x), float(y), float(cw), float(ch))


def _detect_gutter(gray: np.ndarray, page: Box) -> Box | None:
    """Detect a central vertical binding gutter in a landscape double-page spread."""
    if page.h <= 0 or page.w / page.h < SPREAD_ASPECT:
        return None
    px, py, pw, ph = int(round(page.x)), int(round(page.y)), int(round(page.w)), int(round(page.h))
    crop = gray[py : py + ph, px : px + pw]
    if crop.size == 0:
        return None

    # Search central 16% band [0.42, 0.58] for a vertical dark fold shadow that runs continuously
    # from the top margin through the bottom margin (distinguishing it from both calligraphy columns
    # and inner kyokaku border lines, which stop at the margins).
    c0, c1 = int(pw * 0.42), int(pw * 0.58)
    if c1 <= c0 + 4:
        return None
    r0, r1 = int(ph * 0.10), int(ph * 0.90)
    full_band = crop[:, c0:c1].astype(np.float32)
    mid_band = crop[r0:r1, c0:c1].astype(np.float32)
    top_band = crop[: max(2, r0), c0:c1].astype(np.float32).mean(axis=0)
    bot_band = crop[min(ph - 2, r1) :, c0:c1].astype(np.float32).mean(axis=0)
    col_mean = mid_band.mean(axis=0)
    col_p75 = np.percentile(full_band, 75, axis=0)

    paper_ref = float(np.percentile(crop[r0:r1, :], 75))
    # Score each column by combining interior darkness with top/bottom margin darkness.
    score = 0.5 * col_mean + 0.25 * top_band + 0.25 * bot_band
    min_idx = int(np.argmin(score))
    min_val = float(col_mean[min_idx])
    min_p75 = float(col_p75[min_idx])

    if paper_ref - min_p75 < 14.0 or paper_ref - min_val < 22.0:
        return None
    margin_dark = (paper_ref - float(top_band[min_idx])) + (paper_ref - float(bot_band[min_idx]))
    if margin_dark < 20.0:
        return None

    # Expand gutter width while columns remain clearly darker than surrounding paper.
    thresh = min_val + 0.45 * (paper_ref - min_val)
    left = min_idx
    while left > 0 and col_mean[left - 1] < thresh and (min_idx - left) < int(pw * 0.04):
        left -= 1
    right = min_idx
    while right + 1 < len(col_mean) and col_mean[right + 1] < thresh and (right - min_idx) < int(pw * 0.04):
        right += 1

    gx = float(px + c0 + left)
    gw = float(max(2, right - left + 1))
    return Box(gx, page.y, gw, page.h)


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


def _detect_leaf_border(gray: np.ndarray, leaf: Box) -> tuple[Box, list[Box], bool]:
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

    left_lo, left_hi = rim_x, int(round(lw * 0.25))
    right_lo, right_hi = int(round(lw * 0.75)), lw - rim_x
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


def analyze(image: Image.Image) -> PageLayout:
    """Analyze a scanned book image into outside-book, page, book-border, gutter and inner areas."""
    width, height = image.size
    rgb_full = np.asarray(image.convert("RGB"))
    rgb, scale = _resize_for_layout(rgb_full)
    inv = 1.0 / scale
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)

    page_small = _detect_page_box(rgb)
    gutter_small = _detect_gutter(gray, page_small)

    leaves: list[Box]
    if gutter_small is not None:
        left_leaf = Box(page_small.x, page_small.y, max(1.0, gutter_small.x - page_small.x), page_small.h)
        right_leaf = Box(
            gutter_small.x2,
            page_small.y,
            max(1.0, page_small.x2 - gutter_small.x2),
            page_small.h,
        )
        leaves = [leaf for leaf in (left_leaf, right_leaf) if leaf.w >= 40 and leaf.h >= 40]
    else:
        leaves = [page_small]

    inner_small: list[Box] = []
    borders_small: list[Box] = []
    any_border = False
    for leaf in leaves:
        inner, borders, has_border = _detect_leaf_border(gray, leaf)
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
