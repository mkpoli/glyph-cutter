"""Tests for page, book-border and inner-area layout analysis."""

from __future__ import annotations

import numpy as np
from PIL import Image, ImageDraw

from glyph_cutter import layout
from glyph_cutter.schema import Box, Detection


def _paper_on_dark_bed(w: int = 800, h: int = 600) -> Image.Image:
    """Synthetic manuscript on a black scanner bed with a white library placard and colour bar."""
    arr = np.full((h, w, 3), 20, dtype=np.uint8)
    # Paper leaf in the middle: x=140..680, y=50..500
    arr[50:500, 140:680] = (232, 224, 198)
    # White library label outside the book at the bottom
    arr[535:565, 200:460] = (245, 245, 245)
    # Saturated colour bar on the left outside the book
    arr[250:320, 30:65] = (210, 40, 30)
    arr[320:390, 30:65] = (30, 160, 50)
    img = Image.fromarray(arr, mode="RGB")
    draw = ImageDraw.Draw(img)
    # Add some dark text strokes inside the paper
    for col in range(220, 620, 80):
        for row in range(110, 430, 60):
            draw.rectangle([col, row, col + 26, row + 30], fill=(35, 32, 28))
    return img


def _woodblock_page(w: int = 600, h: int = 900, *, double_border: bool = False) -> Image.Image:
    """Synthetic woodblock page with dark scanner rim, kyokaku border, kaisen dividers and hanshin."""
    arr = np.full((h, w, 3), 45, dtype=np.uint8)
    # Physical paper: x=40..580, y=20..880
    arr[20:880, 40:580] = (228, 218, 194)
    img = Image.fromarray(arr, mode="RGB")
    draw = ImageDraw.Draw(img)

    # Outer kyokaku border: x=85..535, y=150..810
    draw.rectangle([85, 150, 535, 810], outline=(30, 28, 25), width=4)
    if double_border:
        draw.rectangle([94, 159, 526, 801], outline=(30, 28, 25), width=2)

    # Interior vertical kaisen column dividers (must NOT be mistaken for outer border)
    for x in (175, 265, 355, 445):
        draw.line([(x, 155), (x, 805)], fill=(50, 48, 44), width=2)

    # Characters inside columns
    for col_x in (115, 205, 295, 385, 475):
        for y in range(190, 760, 65):
            draw.rectangle([col_x, y, col_x + 32, y + 36], fill=(32, 30, 28))

    # Red ownership seal in top margin (outside kyokaku)
    draw.rectangle([470, 55, 535, 125], outline=(190, 45, 40), width=4)
    # Hanshin running title in left margin (outside kyokaku)
    draw.rectangle([52, 300, 72, 460], fill=(40, 38, 35))
    return img


def _double_page_spread(w: int = 1000, h: int = 700) -> Image.Image:
    """Synthetic landscape double-page spread on a grey table with central gutter and left kyokaku."""
    arr = np.full((h, w, 3), 135, dtype=np.uint8)
    # Spread paper: x=60..940, y=40..660
    arr[40:660, 60:940] = (232, 224, 202)
    # Dark vertical central gutter: x=492..508 across full height of spread
    arr[40:660, 492:508] = (110, 104, 96)
    img = Image.fromarray(arr, mode="RGB")
    draw = ImageDraw.Draw(img)
    # Left leaf kyokaku: x=95..475, y=120..595
    draw.rectangle([95, 120, 475, 595], outline=(30, 28, 25), width=4)
    return img


def test_excludes_outside_book_background_and_placards() -> None:
    img = _paper_on_dark_bed()
    res = layout.analyze(img)
    assert not res.is_spread
    assert not res.has_border
    assert 125 <= res.page_box.x <= 155
    assert 665 <= res.page_box.x2 <= 695
    assert 35 <= res.page_box.y <= 65
    assert 485 <= res.page_box.y2 <= 515
    # Library placard at y=535..565 and colour bar at x=30..65 are strictly outside inner areas
    assert not res.contains_box(Box(240, 540, 40, 20))
    assert not res.contains_box(Box(32, 260, 30, 40))
    # Text inside paper is retained
    assert res.contains_box(Box(300, 200, 30, 30))


def test_detects_single_and_double_kyokaku_without_chopping_kaisen() -> None:
    for double_border in (False, True):
        img = _woodblock_page(double_border=double_border)
        res = layout.analyze(img)
        assert res.has_border
        assert len(res.inner_areas) == 1
        inner = res.inner_areas[0]
        # Must hug outer kyokaku (~85..535, ~150..810), NOT jump inward to kaisen at x=175
        assert 82 <= inner.x <= 105
        assert 515 <= inner.x2 <= 540
        assert 148 <= inner.y <= 170
        assert 790 <= inner.y2 <= 815
        # Top ownership seal and left hanshin are excluded
        assert not res.contains_box(Box(475, 60, 50, 55))
        assert not res.contains_box(Box(52, 320, 20, 35))
        # Leftmost column inside kyokaku is retained!
        assert res.contains_box(Box(115, 250, 32, 36))


def test_detects_double_page_spread_and_gutter() -> None:
    img = _double_page_spread()
    res = layout.analyze(img)
    assert res.is_spread
    assert res.gutter_box is not None
    assert 480 <= res.gutter_box.centre[0] <= 520
    assert len(res.inner_areas) == 2
    assert res.has_border
    left_inner = min(res.inner_areas, key=lambda b: b.x)
    assert 92 <= left_inner.x <= 110
    assert 118 <= left_inner.y <= 135


def test_filter_detections_drops_outside_and_border_boxes() -> None:
    img = _woodblock_page()
    res = layout.analyze(img)
    dets = [
        Detection(Box(200, 300, 32, 36), 0.9),  # inside inner area -> keep
        Detection(Box(480, 65, 45, 50), 0.8),  # top margin seal -> drop
        Detection(Box(52, 340, 20, 30), 0.7),  # hanshin -> drop
        Detection(Box(5, 5, 25, 25), 0.6),  # outside book -> drop
    ]
    kept = layout.filter_detections(dets, res)
    assert len(kept) == 1
    assert kept[0].box == Box(200, 300, 32, 36)


def test_blank_white_page_graceful() -> None:
    img = Image.new("RGB", (500, 700), (245, 240, 230))
    res = layout.analyze(img)
    assert res.page_box.w >= 480 and res.page_box.h >= 680
    assert len(res.inner_areas) == 1
    assert not res.has_border


def test_narrow_pamphlet_on_dark_cutting_mat() -> None:
    """A narrow folded document (~11% of image area) on a dark bed is isolated, not split as a spread."""
    w, h = 900, 600
    arr = np.full((h, w, 3), 25, dtype=np.uint8)
    # Narrow vertical pamphlet: x=370..520 (150px), y=100..520 (420px) -> 11.6% of image area
    arr[100:520, 370:520] = (232, 224, 198)
    img = Image.fromarray(arr, mode="RGB")
    res = layout.analyze(img)
    assert not res.is_spread
    assert len(res.inner_areas) == 1
    assert 355 <= res.page_box.x <= 385
    assert 505 <= res.page_box.x2 <= 535


def test_twin_inner_borders_split_soft_fold_spread() -> None:
    """A spread with twin inner kyokaku borders and a very faint fold still splits into 2 leaves."""
    w, h = 1000, 700
    arr = np.full((h, w, 3), 135, dtype=np.uint8)
    arr[40:660, 60:940] = (232, 224, 202)
    img = Image.fromarray(arr, mode="RGB")
    draw = ImageDraw.Draw(img)
    draw.rectangle([95, 120, 470, 595], outline=(30, 28, 25), width=4)
    draw.rectangle([530, 120, 905, 595], outline=(30, 28, 25), width=4)
    res = layout.analyze(img)
    assert res.is_spread
    assert len(res.inner_areas) == 2
    # V-RTL order: right leaf first, left leaf second
    assert res.inner_areas[0].centre[0] > res.inner_areas[1].centre[0]


def test_uneven_aged_scroll_touching_left_edge_on_dark_bed() -> None:
    """Aged scroll with darker left half touching x=0 on a black bed keeps the full sheet."""
    w, h = 900, 600
    arr = np.full((h, w, 3), 18, dtype=np.uint8)
    # Left half of scroll is darker aged paper touching x=0, right half is brighter cream paper
    arr[40:540, 0:300] = (178, 174, 162)
    arr[40:540, 300:720] = (212, 208, 196)
    img = Image.fromarray(arr, mode="RGB")
    res = layout.analyze(img)
    assert res.page_box.x <= 25
    assert 695 <= res.page_box.x2 <= 740
    assert 25 <= res.page_box.y <= 55
    assert 520 <= res.page_box.y2 <= 555


def test_white_monograph_double_plates_abstain_and_plates_profile() -> None:
    """Modern pure-white printed page with two stacked dark plates abstains in auto and finds 2 plates."""
    w, h = 600, 900
    arr = np.full((h, w, 3), 255, dtype=np.uint8)
    arr[80:380, 70:530] = (145, 145, 145)
    arr[480:780, 70:530] = (140, 140, 140)
    img = Image.fromarray(arr, mode="RGB")

    res_auto = layout.analyze(img)
    assert res_auto.page_abstained
    assert res_auto.page_box == Box(0.0, 0.0, float(w), float(h))

    res_plates = layout.analyze(img, profile="plates")
    assert res_plates.page_abstained
    assert len(res_plates.inner_areas) == 2
    assert res_plates.inner_areas[0].y < res_plates.inner_areas[1].y


def test_asymmetric_bright_and_aged_spread_keeps_both_leaves() -> None:
    """Spread pairing bright cream lining paper with aged warm tan leaf on grey studio bed keeps both."""
    w, h = 1000, 680
    arr = np.full((h, w, 3), 162, dtype=np.uint8)  # neutral grey studio backdrop
    arr[60:610, 120:500] = (182, 165, 138)  # aged warm tan left leaf
    arr[60:610, 500:880] = (232, 228, 212)  # bright cream right lining paper
    img = Image.fromarray(arr, mode="RGB")
    res = layout.analyze(img)
    assert res.page_box.x <= 145
    assert res.page_box.x2 >= 855


def test_classify_box_typed_zones() -> None:
    img = _woodblock_page()
    res = layout.analyze(img)
    assert res.classify_box(Box(200, 300, 32, 36)) == "inner"
    assert res.classify_box(Box(475, 60, 40, 40)) == "head"
    assert res.classify_box(Box(52, 320, 20, 35)) == "margin"
    assert res.classify_box(Box(5, 5, 25, 25)) == "outside"


def test_full_frame_profile_skips_page_trim() -> None:
    img = _woodblock_page()
    res = layout.analyze(img, profile="full-frame")
    assert res.page_abstained
    assert res.page_box == Box(0.0, 0.0, float(img.width), float(img.height))
    assert res.has_border


def test_auto_keeps_an_isolated_column_intact() -> None:
    # Long strokes in the first and last characters resemble the top and bottom of a frame.
    image = Image.new("RGB", (100, 600), "white")
    draw = ImageDraw.Draw(image)
    for y in range(10, 600, 100):
        draw.rectangle((6, y, 93, y + 5), fill="black")
        draw.rectangle((46, y, 52, y + 74), fill="black")
    frame = Box(0, 0, *image.size)
    result = layout.analyze(image)
    assert result.inner_areas == (frame,)
    assert result.page_abstained and result.page_box == frame
    assert not result.border_boxes and not result.has_border
    assert result.gutter_box is None and not result.is_spread
    assert result.contains_box(Box(6, 510, 88, 75))

    # A real frame remains detectable under an explicit profile or below the aspect threshold.
    image = Image.new("RGB", (100, 600), "white")
    ImageDraw.Draw(image).rectangle((10, 80, 90, 520), outline="black", width=4)
    assert layout.analyze(image, profile="full-frame").has_border
    assert layout.analyze(image.crop((0, 0, 100, 599))).has_border
