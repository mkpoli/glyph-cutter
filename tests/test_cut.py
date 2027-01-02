from __future__ import annotations

from glyph_cutter import cut, segment
from glyph_cutter.ink import columns_of
from glyph_cutter.schema import Box, Detection, Line, Piece


def test_tokens_keep_kana_and_mark_whitespace():
    tokens = cut.tokens_of("あ い")
    assert [token.text for token in tokens] == ["あ", "", "い"]
    assert [token.kind for token in tokens] == ["char", "gap", "char"]
    assert tokens[0].code_points == {"あ"}


def test_tokens_attach_a_combining_mark():
    tokens = cut.tokens_of("か\u3099")
    assert len(tokens) == 1
    assert tokens[0].text == "が"
    assert tokens[0].code_points == {"が"}


def test_columns_group_by_x_and_read_right_to_left():
    boxes = [Box(10, 10, 10, 10), Box(50, 10, 10, 10)]
    groups = columns_of(boxes)
    assert groups == [[1], [0]]


def test_assign_page_keeps_a_detection_in_the_smallest_line():
    lines = [
        Line(id="a", text="一", box=Box(0, 0, 100, 100)),
        Line(id="b", text="二", box=Box(0, 0, 20, 20)),
    ]
    detections = [Detection(Box(5, 5, 5, 5), 0.9)]
    own = cut.assign_page(lines, detections)
    assert own["b"] == detections
    assert own["a"] == []


def test_assign_page_sorts_a_vertical_line_top_to_bottom():
    line = Line(id="a", text="一二", vertical=True, box=Box(0, 0, 50, 100))
    detections = [Detection(Box(5, 50, 10, 10), 0.9), Detection(Box(5, 5, 10, 10), 0.9)]
    own = cut.assign_page([line], detections)
    assert [detection.box.y for detection in own["a"]] == [5, 50]


def test_reading_order_rtl_starts_at_the_right_column():
    pieces = [
        Piece(Box(10, 0, 20, 20), "box", 0.9),
        Piece(Box(100, 20, 20, 20), "box", 0.9),
        Piece(Box(100, 0, 20, 20), "box", 0.9),
    ]
    assert [piece.box.x for piece in segment.ordered(pieces, "rtl")] == [100, 100, 10]
    assert [piece.box.x for piece in segment.ordered(pieces, "ltr")] == [10, 100, 100]


def test_rtl_separates_columns_linked_by_offset_characters():
    # The largest gap between neighbouring centres is only half a character.
    pieces = [
        Piece(Box(x, y, 20, 20), "box", 0.9)
        for x, y in [(0, 0), (27, 0), (9, 20), (19, 20), (0, 40), (27, 40)]
    ]
    assert segment.ordered(pieces) == [pieces[i] for i in (1, 3, 5, 0, 2, 4)]
    assert segment.ordered(pieces, "none") == pieces


def test_rtl_keeps_a_single_sloping_column_together():
    pieces = [Piece(Box(i * 8, i * 20, 20, 20), "box", 0.9) for i in range(6)]
    assert segment.ordered(pieces[::-1]) == pieces


def test_reading_order_ltr_reads_top_to_bottom():
    pieces = [
        Piece(Box(100, 20, 20, 20), "box", 0.9),
        Piece(Box(10, 0, 20, 20), "box", 0.9),
    ]
    assert [piece.box.y for piece in segment.ordered(pieces, "ltr")] == [0, 20]


def test_detect_style_distinguishes_kai_from_cursive() -> None:
    # Uniform near-square boxes -> Kai/regular print
    kai_dets = [Detection(Box(100, i * 60, 48 + (i % 3), 48 + ((i + 1) % 3)), 0.9) for i in range(15)]
    assert segment.detect_style(kai_dets) == "kai"
    # Highly variable heights (vertical ligatures + wide kana) -> Cursive
    cursive_dets = [
        Detection(Box(100, i * 60, 44, 18 if i % 3 == 0 else (115 if i % 3 == 1 else 45)), 0.9)
        for i in range(15)
    ]
    assert segment.detect_style(cursive_dets) == "cursive"


def test_kai_max_parts_splits_four_character_box() -> None:
    import numpy as np
    from PIL import Image

    # Build a synthetic vertical column of 4 stacked square ink glyphs inside one tall detection.
    arr = np.full((260, 120, 3), 245, dtype=np.uint8)
    for i in range(4):
        y = 20 + i * 52
        arr[y : y + 46, 36:84] = 20
    img = Image.fromarray(arr, mode="RGB")
    dets = [Detection(Box(34, 18, 52, 208), 0.9)]
    cols_default = segment.columns_of(dets, img, max_parts=3)
    cols_kai = segment.columns_of(dets, img, max_parts=6)
    alone_default = next(c for c in cols_default if c.work.line_id == "alone-0")
    alone_kai = next(c for c in cols_kai if c.work.line_id == "alone-0")
    assert len(alone_default.work.cells) == 3
    assert len(alone_kai.work.cells) == 4
    # Whole box span covering all 4 parts must still be present alongside part spans.
    assert any(span.kind == "box" and span.cells == 4 for span in alone_kai.work.spans)


def test_per_column_style_routing_mixed_page() -> None:
    import numpy as np
    from PIL import Image

    # Mixed page: right column is regular Kai (10 near-square boxes), left column is cursive,
    # and a short 3-box column inherits the page style.
    kai_col = [Detection(Box(400, 40 + i * 55, 46, 46 + (i % 2)), 0.9) for i in range(10)]
    cursive_col = [
        Detection(Box(200, 40 + i * 55, 44, 16 if i % 3 == 0 else (110 if i % 3 == 1 else 44)), 0.9)
        for i in range(10)
    ]
    short_col = [Detection(Box(60, 40 + i * 55, 46, 46), 0.9) for i in range(3)]
    all_dets = kai_col + cursive_col + short_col
    page_style = segment.detect_style(all_dets)
    assert page_style == "cursive"

    assert segment.detect_column_style(kai_col, page_style=page_style) == "kai"
    assert segment.detect_column_style(cursive_col, page_style=page_style) == "cursive"
    assert segment.detect_column_style(short_col, page_style=page_style) == page_style

    img = Image.fromarray(np.full((700, 500, 3), 245, dtype=np.uint8), mode="RGB")
    cols = [
        c
        for c in segment.columns_of(all_dets, img, style="auto")
        if c.work.line_id.startswith("column-")
    ]
    styles_by_x = {round(all_dets[c.members[0]].box.x): c.style for c in cols}
    assert styles_by_x == {400: "kai", 200: "cursive", 60: "cursive"}


def test_rtl_tracks_staggered_and_overlapping_columns():
    for left, right in [
        ([(0, 0), (10, 20), (0, 40)], [(27, 0), (18, 20), (27, 40)]),
        ([(0, 20), (9, 60), (0, 100)], [(27, 0), (19, 40), (27, 80)]),
        ([(8 * i, 20 * i) for i in range(6)], [(27 + 8 * i, 20 * i) for i in range(6)]),
    ]:
        expected = [Piece(Box(x, y, 20, 20), "box", 0.9) for x, y in right + left]
        assert segment.ordered(expected[::-1]) == expected


def test_rtl_orders_leaning_columns_of_unequal_length():
    for dx, n, m in [(7, 3, 12), (8, 2, 10), (10, 6, 6)]:
        expected = [
            Piece(Box(x + dx * i, 20 * i, 20, 20), "box", 0.9)
            for x, count in [(27, n), (0, m)]
            for i in range(count)
        ]
        assert segment.ordered(expected[::-1]) == expected


def test_isolated_split_respects_a_confident_cursive_column():
    import numpy as np
    from PIL import Image

    class Framing:
        def probabilities(self, rows):
            # Two parts win at zero margin. The column accepts the whole.
            return np.array([row["p"] for row in rows])

    def cut_box(*, vertical=True, gap=0, style="cursive", probability=0.6, part=0.75, **options):
        pixels = np.full((100, 60), 255, dtype=np.uint8)
        pixels[10:90, 30:35] = 0
        pixels[10:20, 10:50] = pixels[80:90, 10:50] = 0
        # Wider shoulders give the smoothed profile a unique minimum for a one-row gap.
        pixels[[48, 52], 25:40] = 0
        pixels[50 : 50 + gap, 10:50] = 255
        image = Image.fromarray(pixels if vertical else pixels.T)
        box = Box(10, 10, 40, 80) if vertical else Box(10, 10, 80, 40)
        found = segment.columns_of([Detection(box, 0.9)], image, style=style)
        for col in found:
            for span in col.work.spans:
                span.features = {"p": probability if span.kind == "box" else part}
        return [p.kind for p in segment.pieces_of(found, Framing(), **options)]

    for vertical in (True, False):
        assert cut_box(vertical=vertical) == ["box"]
        for gap in (1, 2, 4):
            assert cut_box(vertical=vertical, gap=gap) == ["part", "part"]
        assert cut_box(vertical=vertical, part=0.99) == ["part", "part"]
    assert cut_box(probability=0.49) == ["part", "part"]
    assert cut_box(style="kai") == ["part", "part"]
    assert cut_box(min_probability=0.7) == ["part", "part"]
    assert cut_box(margin=0) == ["part", "part"]


def test_nested_stroke_in_a_strip_does_not_set_the_floor_for_whole_cells():
    from PIL import Image

    from glyph_cutter import segment
    from glyph_cutter.schema import Box, Detection

    boxes = [Detection(Box(4, 24 * i, 20, 20), 0.8) for i in range(10)]
    boxes.append(Detection(Box(4, 0, 2, 20), 0.1))
    assert segment.detect_style(boxes) == "cursive"
    strip = Image.new("RGB", (30, 250), "white")
    assert segment.columns_of(boxes, strip)[0].regular_size == 20
    assert segment.columns_of(boxes, strip, style="cursive")[0].regular_size is None
    assert segment.columns_of(boxes, strip.resize((90, 250)))[0].regular_size is None
