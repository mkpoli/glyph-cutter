import numpy as np

from glyph_cutter.bounds import snap_boxes
from glyph_cutter.schema import Box


def test_tightens_to_ink_with_a_halo():
    ink = np.zeros((50, 50), dtype=bool)
    ink[14:24, 13:25] = True
    assert snap_boxes(ink, [Box(10, 10, 20, 20)]) == [Box(12, 13, 14, 12)]


def test_overlapping_boxes_keep_a_detached_stroke():
    ink = np.zeros((60, 60), dtype=bool)
    ink[9:27, 12:28] = True
    ink[28, 18:22] = True
    ink[30:48, 12:28] = True
    upper, lower = Box(10, 8, 20, 24), Box(10, 25, 20, 24)
    assert snap_boxes(ink, [lower, upper]) == [Box(11, 27, 18, 22), Box(11, 8, 18, 22)]
    assert snap_boxes(ink, [lower]) == [Box(11, 25, 18, 24)]


def test_offset_neighbour_cannot_lose_edge_ink():
    ink = np.zeros((60, 60), dtype=bool)
    ink[9:27, 12:28] = True
    ink[30:48, 12:28] = True
    upper, lower = Box(15, 8, 20, 24), Box(10, 25, 20, 24)
    # The upper box cannot retain the left end of the stroke at y=25.
    assert snap_boxes(ink, [upper, lower])[1] == lower
    assert snap_boxes(ink, [lower, upper])[0] == lower


def test_never_cut_a_connected_stroke():
    ink = np.zeros((60, 60), dtype=bool)
    ink[9:48, 12:28] = True
    upper, lower = Box(10, 8, 20, 24), Box(10, 25, 20, 24)
    a, b = snap_boxes(ink, [upper, lower])
    assert a.y2 == upper.y2 and b.y == lower.y


def test_no_ink_or_uncertain_coordinates_leave_boxes_alone():
    ink = np.zeros((60, 60), dtype=bool)
    ink[10, 10] = True
    boxes = [Box(0, 0, 20, 20), Box(5.5, 4, 20, 20), Box(50, 50, 20, 20), Box(4, 4, 4, 4)]
    assert snap_boxes(ink, boxes) == boxes
    assert snap_boxes(ink, []) == []


def test_padding_cannot_restore_neighbour_ink():
    from PIL import Image

    from glyph_cutter.crop import crop_square

    ink = np.zeros((60, 60), dtype=bool)
    ink[9:27, 12:28] = True
    ink[30:48, 12:28] = True
    upper, lower = Box(10, 8, 20, 24), Box(10, 25, 20, 24)
    box = snap_boxes(ink, [lower, upper])[0]
    page = Image.fromarray(np.where(ink, 0, 255).astype(np.uint8)).convert("RGB")
    image, _ = crop_square(page, box, size=0, paper=(255, 255, 255), clip=True)
    assert (np.asarray(image)[:, :, 0] == 0).sum() == 16 * 18
