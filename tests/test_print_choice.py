from __future__ import annotations

import hashlib
import sys
from types import SimpleNamespace

import pytest
from typer.testing import CliRunner

from glyph_cutter import models, print_choice
from glyph_cutter.cli import app
from glyph_cutter.schema import Box, PageLayout, Piece

PAGE = Box(0, 0, 800, 800)
LAYOUT = PageLayout((800, 800), PAGE, (PAGE,))


def grid():
    return [Piece(Box(x, y, 80, 80), "box", 0.78) for x in range(0, 800, 100) for y in range(0, 800, 100)]


def test_outliers_do_not_hide_dense_print():
    predictions = grid()
    predictions[-1] = Piece(Box(700, 700, 80, 4), "box", 0.3)
    assert print_choice.select_print(predictions, LAYOUT) == predictions


def test_sparse_uncertain_or_irregular_pages_use_native_reading():
    native = [Piece(Box(10, 10, 80, 80), "ink", 0.4)]
    for predictions in (
        [],
        grid()[:20],
        [Piece(p.box, "box", 0.60) for p in grid()],
        [Piece(Box(p.box.x, p.box.y, 50, 80), "box", 0.9) for p in grid()],
        [Piece(Box(p.box.x, p.box.y, 30, 30), "box", 0.9) for p in grid()],
    ):
        assert print_choice.choose(native, predictions, LAYOUT, "rtl") is native


def test_scanner_strip_and_partial_outer_column_do_not_enter_print_reading():
    layout = PageLayout((1200, 1200), Box(50, 50, 950, 950), (Box(100, 100, 800, 800),))
    target = Piece(Box(1020, 250, 60, 60), "box", 0.99)
    edge = Piece(Box(80, 300, 50, 80), "box", 0.9)
    kept = print_choice.select_print([target, edge, *grid()], layout)
    assert kept and edge not in kept and target not in kept
    assert all(layout.contains_box(p.box, min_overlap=0.9) for p in kept)


def test_fallback_recovers_split_missing_and_merged_characters_in_order():
    whole, missing, a, b, *others = grid()
    native = [Piece(p.box, "box", 0.95) for p in (whole, missing, a, b)]
    split = [Piece(Box(0, 0, 80, 39), "box", 0.7)]
    merged = Piece(Box(0, 200, 80, 180), "box", 0.9)
    got = print_choice.choose(native, [*others, merged, *split], LAYOUT, "rtl")
    assert len(got) == 64
    assert [p for p in got if p.box.x == 0][:4] == native
    assert all(p not in got for p in [*split, merged])


def test_only_confident_nonconflicting_native_repairs_fill_gaps():
    predictions = grid()[2:]
    weak = Piece(Box(0, 0, 80, 80), "box", 0.4)
    fragment = Piece(Box(0, 100, 80, 80), "part", 0.99)
    conflict = Piece(Box(0, 180, 80, 80), "box", 0.97)
    assert print_choice.choose([weak, fragment, conflict], predictions, LAYOUT, "none") == [
        fragment,
        *predictions,
    ]


def test_checkpoint_requires_opt_in_and_verification(tmp_path, monkeypatch):
    with pytest.raises(FileNotFoundError):
        models.ensure_print(tmp_path)
    spec = models.PRINT_MODEL
    calls = []

    def fetch(url, path, sha, progress):
        calls.append((url, sha))
        path.write_bytes(b"weights")

    monkeypatch.setattr(models, "_download", fetch)
    monkeypatch.setitem(spec, "sha256", hashlib.sha256(b"weights").hexdigest())
    target = models.ensure_print(tmp_path, download=True)
    assert models.ensure_print(tmp_path) == target
    assert calls == [(f"{spec['source']}/resolve/{spec['revision']}/{spec['file']}", spec["sha256"])]
    target.write_bytes(b"damaged")
    with pytest.raises(RuntimeError, match="SHA-256"):
        models.ensure_print(tmp_path, download=True)


@pytest.mark.parametrize("option", [["--no-layout"], ["--style", "print"], ["--mode", "lines"]])
def test_print_mode_needs_layout(tmp_path, option):
    result = CliRunner().invoke(
        app, ["cut", str(tmp_path), "--out", str(tmp_path), "--print-detector", *option]
    )
    assert result.exit_code == 2
    assert "needs" in result.output


def test_one_native_piece_must_not_erase_the_other_half_of_a_join():
    joined = Piece(Box(0, 0, 80, 180), "box", 0.75)
    native = [Piece(Box(0, y, 80, 80), "box", p) for y, p in [(0, 0.95), (100, 0.79)]]
    predictions = [joined, *grid()[2:]]
    assert print_choice.choose(native, predictions, LAYOUT, "none") == predictions


def test_confident_native_merge_cannot_replace_two_notes():
    notes = [Piece(Box(x, 20, 38, 38), "box", 0.82) for x in (0, 40)]
    predictions = [*notes, *grid()[1:]]
    native = [Piece(grid()[0].box, "merge", 0.99)]
    assert print_choice.choose(native, predictions, LAYOUT, "none") == predictions


def test_layout_exclusions_on_cropped_page_apply_to_both_detectors():
    layout = PageLayout((800, 800), PAGE, (Box(100, 0, 700, 800),))
    predictions = grid()
    native = [Piece(Box(0, 0, 80, 80), "box", 0.99)]
    result = print_choice.choose(native, predictions, layout, "none")
    assert result == predictions[8:]


def test_order_horizontal_spread_one_leaf_at_a_time():
    layout = PageLayout((800, 800), PAGE, (Box(400, 0, 400, 800), Box(0, 0, 400, 800)))
    result = print_choice.choose([], grid(), layout, "ltr")
    assert len(result) == 64
    assert all(p.box.x < 400 for p in result[:32])
    assert [p.box.x for p in result[32:36]] == [400, 500, 600, 700]


def test_detector_converts_coordinates_and_respects_score(monkeypatch, tmp_path):
    def tensor(values):
        return SimpleNamespace(cpu=lambda: SimpleNamespace(tolist=lambda: values))

    def predict(image, **options):
        assert options["conf"] == 0.65 and options["device"] == "cpu"
        boxes = SimpleNamespace(xyxy=tensor([[0.1, 2, 9.9, 15], [1, 1, 1.2, 5]]), conf=tensor([0.7, 0.8]))
        return [SimpleNamespace(boxes=boxes)]

    monkeypatch.setitem(
        sys.modules, "ultralytics", SimpleNamespace(YOLO=lambda path: SimpleNamespace(predict=predict))
    )
    monkeypatch.setattr(models, "ensure_print", lambda directory, download: tmp_path / "model.pt")
    reader = print_choice.PrintDetector(tmp_path, "cpu")
    assert reader.detect(None, score=0.65) == [Piece(Box(0, 2, 10, 13), "box", 0.7, detector="YOLO26m")]


def test_missing_optional_runtime(monkeypatch, tmp_path):
    monkeypatch.setitem(sys.modules, "ultralytics", None)
    with pytest.raises(RuntimeError, match="ultralytics"):
        print_choice.PrintDetector(tmp_path, "cpu")


def test_manifest_names_detector_only_when_enabled(tmp_path, monkeypatch):
    import json

    from PIL import Image

    from glyph_cutter import cli

    src = tmp_path / "scan.png"
    Image.new("RGB", (800, 800), "white").save(src)
    monkeypatch.setattr(cli, "_model_directory", lambda *a: tmp_path)
    monkeypatch.setattr(models, "describe", lambda *a: {})
    for name in ("Detector", "Classifier", "Cutter"):
        monkeypatch.setattr(cli, name, lambda *a, **kw: SimpleNamespace(providers=list, framing=True))
    monkeypatch.setattr(cli.layout, "analyze", lambda *a: LAYOUT)
    monkeypatch.setattr(cli.segment, "cut_inner_areas", lambda *a, **kw: [Piece(grid()[0].box, "box", 0.98)])
    predictions = [Piece(p.box, "box", 0.94, detector="YOLO26m") for p in grid()[1:]]
    monkeypatch.setattr(
        print_choice, "PrintDetector", lambda *a, **kw: SimpleNamespace(detect=lambda *a, **kw: predictions)
    )
    for opt in ([], ["--print-detector"]):
        out = tmp_path / ("print" if opt else "main")
        result = CliRunner().invoke(app, ["cut", str(src), "--out", str(out), "--size", "64", *opt])
        assert result.exit_code == 0, result.exception
        rows = [json.loads(line) for line in (out / "manifest.jsonl").read_text().splitlines()]
        run = json.loads((out / "run.json").read_text())
        if opt:
            assert run["print_detector"] == models.PRINT_MODEL
            assert {r["detector"] for r in rows} == {"native", "YOLO26m"}
        else:
            assert "print_detector" not in run and "detector" not in rows[0]


def test_page_outline_and_predictions_share_pixel_edges():
    # Rescaling layout coordinates can leave the last edge a fraction of a pixel short.
    outline = Box.from_xyxy(0.2, 0.2, 799.8, 799.8)
    layout = PageLayout((800, 800), outline, (outline,))
    corner = Piece(Box(720, 720, 80, 80), "box", 0.9)
    outside = Piece(Box(721, 720, 80, 80), "box", 0.9)
    assert print_choice._inside(layout, [corner, outside]) == [corner]
    inset = Box.from_xyxy(0, 0, 799.4, 799.4)
    assert not print_choice._inside(PageLayout((800, 800), inset, (inset,)), [corner])


def test_rounding_does_not_relax_the_inner_frame_filter():
    page = Box.from_xyxy(0.2, 0, 799.8, 800)
    layout = PageLayout((800, 800), page, (Box(40, 0, 720, 800),))
    partial = Piece(Box(10, 300, 80, 80), "box", 0.98)
    assert not print_choice._inside(layout, [partial])
