"""Tests for the pixel-only typeset line-strip cutter."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from glyph_cutter import typeset
from glyph_cutter.schema import Box, Line


def _line(x1: int, y1: int, x2: int, y2: int, *, text: str = "", vertical: bool = True) -> Line:
    return Line(id="line", text=text, vertical=vertical, box=Box(x1, y1, x2 - x1, y2 - y1))


def test_cut_line_characters_segments_thin_yi_split_er_and_narrow_ku():
    img = Image.new("L", (200, 400), 255)
    dr = ImageDraw.Draw(img)
    # 1. 一 (thin horizontal bar)
    dr.rectangle([65, 40, 125, 48], fill=20)
    # 2. 二 (two horizontal bars with a small vertical gap)
    dr.rectangle([72, 100, 118, 108], fill=20)
    dr.rectangle([65, 116, 125, 124], fill=20)
    # 3. く (narrow full-height hiragana)
    dr.rectangle([85, 175, 105, 225], fill=20)
    gray = np.asarray(img, dtype=np.uint8)
    line = _line(60, 30, 130, 240, text="一二く")

    boxes = typeset.cut_line_characters(gray, line)
    assert len(boxes) == 3
    assert all(isinstance(box, Box) for box in boxes)
    # cut_typeset_page skips only boxes overlapping existing crops
    new_only = typeset.cut_typeset_page(img.convert("RGB"), [line], existing_boxes=[boxes[0]])
    assert len(new_only) == 2


def test_cut_line_characters_splits_pixel_only_warichu_and_parenthesized_warichu():
    # Build a synthetic vertical column: 壁 + [於保 | 加倍] + ︵[和地な | らんか]︶
    img = Image.new("L", (120, 480), 255)
    dr = ImageDraw.Draw(img)
    # Full-width main kanji 壁 (y=10..68, x=28..88)
    dr.rectangle([28, 10, 88, 68], fill=20)
    # 2x2 warichū 於保 | 加倍 (left col x=24..52, right col x=60..88)
    dr.rectangle([60, 84, 88, 114], fill=20)  # 於 (right top)
    dr.rectangle([60, 126, 88, 156], fill=20)  # 保 (right bottom)
    dr.rectangle([24, 84, 52, 114], fill=20)  # 加 (left top)
    dr.rectangle([24, 126, 52, 156], fill=20)  # 倍 (left bottom)
    # Parenthesized 3x2 warichū: curved ︵ arc touching top row ら和
    dr.arc([22, 180, 90, 212], start=180, end=360, fill=20, width=4)
    for y0 in (198, 236, 274):
        dr.rectangle([60, y0, 86, y0 + 28], fill=20)  # right: 和, 地, な
        dr.rectangle([24, y0, 50, y0 + 28], fill=20)  # left: ら, ん, か
    dr.arc([22, 304, 90, 330], start=0, end=180, fill=20, width=4)

    gray = np.asarray(img, dtype=np.uint8)
    line = _line(20, 0, 92, 350)
    boxes = typeset.cut_line_characters(gray, line)

    # First box is 壁 (wide), next 4 are 於, 保, 加, 倍 in right-then-left reading order
    assert boxes[0].w >= 55
    warichu_4 = boxes[1:5]
    # Right column (x >= 55) comes before left column (x < 55)
    assert warichu_4[0].x >= 55 and warichu_4[1].x >= 55
    assert warichu_4[2].x < 55 and warichu_4[3].x < 55
    assert warichu_4[0].y < warichu_4[1].y
    assert warichu_4[2].y < warichu_4[3].y

    # Parenthesized 3x2 warichū: 6 small boxes (3 right then 3 left) between the 2 paren arcs
    small_after = [b for b in boxes[5:] if b.w <= 42 and b.h <= 42]
    assert len(small_after) == 6
    assert all(b.x >= 55 for b in small_after[:3])
    assert all(b.x < 55 for b in small_after[3:])


def test_find_line_warichu_blocks_strips_edge_bleed_and_skips_single_kanji():
    # Wide skewed strip (x=0..115) with a 5px neighbor-column bleed on far left (x=0..4),
    # a single left-right kanji like 海/距 (two halves separated by a central gutter, h=58),
    # a kanji with a flat top bar like 五 (h=52), and a genuine 2x2 warichū block (x=52..112).
    img = Image.new("L", (140, 420), 255)
    dr = ImageDraw.Draw(img)

    # Single left-right kanji (e.g. 海/距): h=56, left radical + right component
    dr.rectangle([52, 20, 72, 76], fill=20)
    dr.rectangle([80, 20, 112, 76], fill=20)

    # Single kanji with flat horizontal top bar (e.g. 五): h=50
    dr.rectangle([54, 100, 110, 106], fill=20)
    dr.rectangle([60, 106, 74, 150], fill=20)
    dr.rectangle([88, 106, 104, 150], fill=20)

    # Genuine 2x2 warichū block with neighbor-column bleed at x=2..6 on top row
    dr.rectangle([2, 182, 6, 212], fill=20)  # neighbor-column bleed
    dr.rectangle([86, 182, 114, 214], fill=20)  # 於
    dr.rectangle([86, 232, 114, 264], fill=20)  # 保
    dr.rectangle([52, 182, 80, 214], fill=20)  # 加
    dr.rectangle([52, 232, 80, 264], fill=20)  # 倍

    gray = np.asarray(img, dtype=np.uint8)
    line = _line(0, 0, 116, 300, text="海五於保加")
    blocks = typeset.find_line_warichu_blocks(gray, line)

    # Only the genuine 2x2 warichū block is detected (neither 海/距 nor 五 is split, and bleed is ignored).
    assert len(blocks) == 1
    blk = blocks[0]
    assert len(blk.boxes) == 4
    assert blk.box.x >= 48
    assert blk.boxes[0].x >= 80 and blk.boxes[1].x >= 80
    assert blk.boxes[2].x < 80 and blk.boxes[3].x < 80


def test_typeset_cli_cuts_line_boxes_without_models(tmp_path: Path):
    from typer.testing import CliRunner

    from glyph_cutter.cli import app

    image_path = tmp_path / "page.png"
    image = Image.new("RGB", (120, 240), "white")
    dr = ImageDraw.Draw(image)
    dr.rectangle([30, 20, 90, 78], fill="black")
    dr.rectangle([30, 130, 90, 188], fill="black")
    image.save(image_path)
    lines = tmp_path / "lines.jsonl"
    lines.write_text(
        '{"file":"page.png","page":1,"box":[20,10,80,190],"vertical":true}\n',
        encoding="utf-8",
    )
    out = tmp_path / "out"
    result = CliRunner().invoke(
        app,
        [
            "cut",
            str(image_path),
            "--mode",
            "typeset",
            "--lines",
            str(lines),
            "--out",
            str(out),
            "--size",
            "0",
            "--no-layout",
        ],
    )
    assert result.exit_code == 0, result.output
    manifest = (out / "manifest.jsonl").read_text(encoding="utf-8").splitlines()
    assert len(manifest) == 2
    assert '"mode": "typeset"' in manifest[0]
