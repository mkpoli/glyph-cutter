import numpy as np

from glyph_cutter.schema import Box, PageLayout
from glyph_cutter.zones import label_zones


def test_body_paired_and_nested_notes_on_one_leaf():
    page = Box(0, 0, 300, 300)
    body = [Box(200, y, 30, 30) for y in range(10, 280, 32)]
    notes = [Box(x, y, 18, 18) for x in (120, 140) for y in (60, 80)]
    nested = [Box(x, y, 10, 10) for x in (96, 108) for y in (60, 72)]
    labels = label_zones(
        np.zeros((300, 300), bool), PageLayout((300, 300), page, (page,)), body + notes + nested
    )
    assert labels == ["body"] * len(body) + ["commentary"] * 4 + ["nested_commentary"] * 4


def test_margin_and_structure_are_separate_from_body():
    layout = PageLayout(
        (120, 160),
        Box(10, 10, 100, 140),
        (Box(30, 35, 70, 90),),
        border_boxes=(Box(25, 35, 4, 90),),
        gutter_box=Box(102, 35, 8, 90),
    )
    boxes = [
        Box(32, 60, 12, 12),
        Box(32, 15, 12, 12),
        Box(12, 64, 10, 10),
        Box(25, 64, 4, 10),
        Box(102, 65, 8, 10),
        Box(0, 0, 5, 5),
    ]
    assert label_zones(np.zeros((160, 120), bool), layout, boxes) == [
        "body",
        "marginalia",
        "marginalia",
        "border",
        "gutter",
        "outside",
    ]


def test_repeated_grid_and_sparse_graphic():
    page = Box(0, 0, 200, 200)
    grid = [Box(x, y, 10, 10) for x in (50, 70, 90) for y in (50, 70, 90)]
    layout = PageLayout((200, 200), page, (page,))
    ink = np.zeros((200, 200), bool)
    assert label_zones(ink, layout, grid) == ["table"] * 9
    ink[30:110, 30:110] = True
    assert label_zones(ink, layout, grid[:1]) == ["illustration"]
    assert ink.sum() == 80**2
    assert label_zones(ink, layout, []) == []


def test_notes_can_outnumber_body_characters():
    page = Box(0, 0, 360, 360)
    body = [Box(200, y, 30, 30) for y in range(10, 280, 32)]
    notes = [Box(x, y, 18, 18) for x in (120, 140) for y in range(20, 320, 20)]
    for areas in ((), (page,)):
        layout = PageLayout((360, 360), page, areas)
        assert label_zones(np.zeros((360, 360), bool), layout, body + notes) == [
            *(["body"] * 9),
            *(["commentary"] * 30),
        ]


def test_drawing_with_grid_like_detections_in_a_tight_frame():
    page = Box(0, 0, 200, 200)
    grid = [Box(x, y, 10, 10) for x in (50, 70, 90) for y in (50, 70, 90)]
    ink = np.zeros((200, 200), bool)
    ink[30:110, 30:110] = True
    for inner in (Box(40, 40, 70, 70), Box(30, 30, 140, 140)):
        layout = PageLayout((200, 200), page, (inner,))
        assert label_zones(ink, layout, grid)[4] == "illustration"


def test_one_narrow_run_inside_paired_notes_is_not_a_second_level():
    page = Box(0, 0, 300, 300)
    body = [Box(200, y, 30, 30) for y in range(10, 280, 32)]
    notes = [Box(x, y, 18, 18) for x in (120, 140) for y in (60, 80)]
    narrow = [Box(108, y, 12, 10) for y in (60, 72)]
    labels = label_zones(
        np.zeros((300, 300), bool), PageLayout((300, 300), page, (page,)), body + notes + narrow
    )
    assert labels[-2:] == ["commentary"] * 2


def test_missing_companion_column_requires_ink_beside_the_run():
    page = Box(0, 0, 300, 300)
    layout = PageLayout((300, 300), page, (page,))
    body = [Box(220, y, 30, 30) for y in range(20, 260, 30)]
    narrow = [Box(80, y, 18, 20) for y in range(60, 180, 30)]
    ink = np.zeros((300, 300), bool)
    for b in body + narrow:
        ink[b.y : b.y2, b.x : b.x2] = True
    assert label_zones(ink, layout, body + narrow) == ["body"] * 12
    ruled = ink.copy()
    ruled[:, 65:67] = True
    assert label_zones(ruled, layout, body + narrow) == ["body"] * 12
    for b in narrow:
        ink[b.y : b.y2, 60:74] = True
    assert label_zones(ink, layout, body + narrow) == ["body"] * 8 + ["commentary"] * 4


def test_side_note_touching_a_rule_needs_an_aligned_margin_character():
    page = Box(0, 0, 200, 200)
    rule = Box(35, 10, 5, 180)
    layout = PageLayout((200, 200), page, (Box(40, 10, 150, 180),), border_boxes=(rule,))
    note = Box(23, 60, 17, 22)
    above = Box(23, 35, 12, 20)
    ink = np.zeros((200, 200), bool)
    assert label_zones(ink, layout, [note]) == ["border"]
    assert label_zones(ink, layout, [note, above, rule]) == ["marginalia", "marginalia", "border"]


def test_grid_support_ends_at_adjacent_tightly_set_prose():
    page = Box(0, 0, 240, 240)
    layout = PageLayout((240, 240), page, (page,))
    grid = [Box(x, y, 10, 10) for x in range(40, 140, 20) for y in range(40, 140, 20)]
    grid.remove(Box(60, 40, 10, 10))
    grid.remove(Box(40, 60, 10, 10))
    body = [Box(140, y, 10, 10) for y in range(20, 160, 10)]
    ink = np.zeros((240, 240), bool)
    labels = ["table"] * len(grid) + ["body"] * len(body)
    boxes = grid + body
    assert label_zones(ink, layout, boxes) == labels
    assert label_zones(ink, layout, boxes[::-1]) == labels[::-1]


def test_clean_caption_above_a_drawing():
    page = Box(0, 0, 200, 200)
    layout = PageLayout((200, 200), page, (page,))
    ink = np.zeros((200, 200), bool)
    ink[70:130, 30:170] = True
    ink[40:50, 90:100] = True
    boxes = [Box(90, 40, 10, 10), Box(90, 90, 10, 10)]
    assert label_zones(ink, layout, boxes) == ["body", "illustration"]


def test_small_pair_needs_repeated_vertical_support_and_a_larger_run_to_be_nested():
    page = Box(0, 0, 240, 240)
    layout = PageLayout((240, 240), page, (page,))
    body = [Box(180, y, 30, 30) for y in range(20, 200, 30)]
    fragments = [Box(x, y, 10, 10) for x in (60, 72) for y in (60, 96)]
    assert label_zones(np.zeros((240, 240), bool), layout, body + fragments) == ["body"] * 10
    paired = [Box(x, y, 10, 10) for x in (60, 72) for y in (60, 73)]
    assert label_zones(np.zeros((240, 240), bool), layout, body + paired) == ["body"] * 6 + ["commentary"] * 4
