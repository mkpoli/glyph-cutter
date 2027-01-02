import numpy as np

from glyph_cutter.bounds import snap_boxes
from glyph_cutter.schema import Box


def test_tightens_to_mask_edges():
    ink = np.zeros((50, 50), dtype=bool)
    ink[14:24, 13:25] = True
    assert snap_boxes(ink, [Box(10, 10, 20, 20)]) == [Box(13, 14, 12, 10)]


def test_overlapping_boxes_keep_a_detached_stroke():
    ink = np.zeros((60, 60), dtype=bool)
    ink[9:27, 12:28] = True
    ink[28, 18:22] = True
    ink[30:48, 12:28] = True
    upper, lower = Box(10, 8, 20, 24), Box(10, 25, 20, 24)
    assert snap_boxes(ink, [lower, upper]) == [Box(12, 28, 16, 20), Box(12, 9, 16, 20)]
    assert snap_boxes(ink, [lower]) == [Box(12, 25, 16, 23)]


def test_offset_neighbour_cannot_lose_edge_ink():
    ink = np.zeros((60, 60), dtype=bool)
    ink[9:27, 12:28] = True
    ink[30:48, 12:28] = True
    upper, lower = Box(15, 8, 20, 24), Box(10, 25, 20, 24)
    # The upper box cannot retain the left end of the stroke at y=25.
    assert snap_boxes(ink, [upper, lower])[1] == Box(12, 25, 16, 23)
    assert snap_boxes(ink, [lower, upper])[0] == Box(12, 25, 16, 23)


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
    image, _ = crop_square(page, box, size=0, paper=(255, 255, 255), original=lower)
    assert (np.asarray(image)[:, :, 0] == 0).sum() == 16 * 18


def test_separates_side_notes_before_searching_for_row_gaps():
    ink = np.zeros((60, 60), dtype=bool)
    ink[8:22, 8:24] = True
    ink[25:40, 8:24] = True
    ink[10:38, 27:32] = True
    boxes = [Box(5, 5, 25, 22), Box(5, 19, 25, 24), Box(22, 8, 14, 32)]
    assert snap_boxes(ink, boxes) == [Box(8, 8, 16, 14), Box(8, 25, 16, 15), Box(27, 10, 5, 28)]


def test_crop_mask_keeps_faint_ink_beside_the_main_stroke():
    from PIL import Image

    from glyph_cutter.ink import ink_map

    pixels = np.full((70, 70), 255, np.uint8)
    pixels[25:37, 30:36] = 0
    pixels[25:37, 29] = 210
    page = Image.fromarray(pixels)
    assert not ink_map(page)[30, 29]
    crop_mask = ink_map(page, include_faint=True)
    assert snap_boxes(crop_mask, [Box(25, 22, 15, 18)]) == [Box(29, 25, 7, 12)]


def test_detached_stroke_in_an_overlap_does_not_belong_to_the_note():
    ink = np.zeros((60, 60), bool)
    ink[8:22, 8:24] = True
    ink[12:18, 27:29] = True
    ink[25:38, 27:32] = True
    main, note = Box(5, 5, 25, 22), Box(22, 8, 14, 32)
    assert snap_boxes(ink, [main, note])[0].x2 >= 29


def test_saved_crop_preserves_faint_fringe_within_original_detection():
    from PIL import Image

    from glyph_cutter.crop import crop_square
    from glyph_cutter.ink import ink_map

    pixels = np.full((70, 70), 255, np.uint8)
    pixels[25:37, 30:36] = 0
    pixels[25:37, 29] = 215
    pixels[25:37, 36] = 0
    page = Image.fromarray(pixels).convert("RGB")
    original = Box(25, 22, 11, 18)
    snapped = snap_boxes(ink_map(page, include_faint=True), [original])[0]
    crop, _ = crop_square(page, snapped, original=original, size=0)
    assert (np.asarray(crop)[:, :, 0] == 215).sum() == 12
    assert (np.asarray(crop)[:, :, 0] == 0).sum() == 72


def test_interlocking_strokes_share_rows_without_sharing_ink():
    from PIL import Image

    from glyph_cutter.bounds import snap_crops
    from glyph_cutter.crop import crop_square

    ink = np.zeros((200, 30), dtype=bool)
    ink[6:33, 5:10] = ink[6:37, 20:25] = True
    ink[35:62, 5:10] = ink[40:62, 20:25] = True
    boxes = [Box(5, 30, 20, 32), Box(5, 6, 20, 32)]
    page = Image.fromarray(np.where(ink, 0, 255).astype(np.uint8))
    result, corners = snap_crops(ink, boxes)
    assert result == [Box(5, 35, 20, 27), Box(5, 6, 20, 31)]
    # Reproject both finished crops. Every black pixel must appear exactly once.
    total = 0
    for box, original, masks in zip(result, boxes, corners, strict=True):
        crop, square = crop_square(page, box, original=original, corners=masks, size=0, paper=(255,) * 3)
        total += int((np.asarray(crop)[:, :, 0] == 0).sum())
        for x, y in [(5, 35), (24, 36)]:
            dark = crop.getpixel((x - square.x, y - square.y))[0] == 0
            assert dark == ((x == 5) == (box == result[0]))
    assert total == ink.sum()
    assert snap_crops(ink[:80], boxes) == (snap_boxes(ink[:80], boxes), [[], []])
    ink[33:35, 5] = True
    assert snap_crops(ink, boxes)[1] == [[], []]


def test_paper_gap_protects_padding_of_untrimmed_column_cells():
    from glyph_cutter.bounds import snap_crops

    ink = np.zeros((200, 30), dtype=bool)
    ink[6:30, 5:25] = ink[32:56, 5:25] = True
    boxes = [Box(5, 6, 20, 24), Box(5, 32, 20, 24)]
    assert snap_crops(ink, boxes) == (boxes, [[boxes[1]], [boxes[0]]])
    ink[30:32, 6] = True
    assert snap_crops(ink, boxes) == (boxes, [[], []])


def test_side_note_does_not_hide_a_shared_boundary_or_cost_faint_ink():
    from PIL import Image

    from glyph_cutter.bounds import snap_crops
    from glyph_cutter.crop import crop_square

    ink = np.zeros((200, 30), dtype=bool)
    ink[6:33, 5:10] = ink[6:37, 20:25] = True
    ink[35:62, 5:10] = ink[40:62, 20:25] = True
    ink[25:29, 26:29] = True
    boxes = [Box(5, 6, 20, 32), Box(26, 25, 3, 4), Box(5, 30, 20, 32)]
    pixels = np.where(ink, 0, 255).astype(np.uint8)
    pixels[37, 20:25] = 215
    result, masks = snap_crops(ink, boxes)
    assert masks[0] and masks[2] and not masks[1]
    crop, _ = crop_square(Image.fromarray(pixels), result[0], original=boxes[0], corners=masks[0], size=0)
    assert (np.asarray(crop)[:, :, 0] == 215).sum() == 5
    # A detached bottom stroke can end in the overlap. Require evidence on both sides.
    ink[38, 5:10] = False
    assert snap_crops(ink, boxes)[1] == [[], [], []]


def test_short_interlock_needs_paper_between_the_tips():
    from glyph_cutter.bounds import snap_crops

    ink = np.zeros((200, 30), dtype=bool)
    ink[6:36, 5:10] = ink[6:26, 20:25] = True
    ink[40:63, 5:10] = ink[33:63, 20:25] = True
    boxes = [Box(5, 6, 20, 30), Box(5, 32, 20, 31)]
    cells, masks = snap_crops(ink, boxes)
    assert cells[1] == Box(5, 33, 20, 30)
    assert all(masks)
    ink[32, 20:25] = True
    assert snap_crops(ink, boxes)[1] == [[], []]
