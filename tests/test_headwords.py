"""Tests for the specialized 1-class stride-4 FPN headword detector."""

from __future__ import annotations

import json

import numpy as np
from PIL import Image
from typer.testing import CliRunner

from glyph_cutter import cli
from glyph_cutter.headwords import PITCH, STRIDE, decode_predictions, order_three_column
from glyph_cutter.schema import Box, Detection


def test_decode_predictions_recovers_box_and_suppresses_duplicates() -> None:
    out = np.full((5, 32, 32), -10.0, dtype=np.float32)
    # Two adjacent cells proposing the same headword box near (x=10, y=12) at stride=4
    out[:, 12, 10] = [6.0, 0.0, 0.0, 1.0, 1.0]
    out[:, 12, 11] = [4.0, -0.8, 0.0, 1.0, 1.0]
    # Softplus-like positive widths already applied by the exported ONNX model
    dets = decode_predictions(out, page_width=2048, page_height=2048, scale=0.5, score_threshold=0.45)
    assert len(dets) == 1
    b = dets[0].box
    expected_center_x = (10 + 0.5) * STRIDE / 0.5
    expected_size = PITCH / 0.5
    assert abs((b.x + b.w / 2) - expected_center_x) <= 2.0
    assert abs(b.w - expected_size) <= 2.0
    assert abs(b.h - expected_size) <= 2.0
    assert dets[0].score > 0.9


def test_order_three_column_groups_columns_and_horizontal_variant_rows() -> None:
    # Page width = 1000 -> col 0 (<375), col 1 (375..665), col 2 (>=665)
    dets = [
        Detection(Box(700, 100, 40, 40), 0.9),  # col 2
        Detection(Box(160, 205, 40, 40), 0.9),  # col 0 row 2 right variant
        Detection(Box(100, 200, 40, 40), 0.9),  # col 0 row 2 left headword
        Detection(Box(420, 120, 40, 40), 0.9),  # col 1
        Detection(Box(100, 80, 40, 40), 0.9),   # col 0 row 1
    ]
    ordered = order_three_column(dets, page_width=1000)
    xs = [int(d.box.x) for d in ordered]
    assert xs == [100, 100, 160, 420, 700]


def test_headwords_command_writes_crops_manifest_and_run(tmp_path, monkeypatch) -> None:
    class Stub:
        def __init__(self, *_args, **_kwargs) -> None: ...

        def detect(self, _image, *, order: str) -> list[Detection]:
            assert order == "three-column"
            return [Detection(Box(20, 30, 40, 50), 0.98765), Detection(Box(100, 30, 40, 40), 0.5)]

    monkeypatch.setattr(cli.headwords, "HeadwordDetector", Stub)
    page, model, out = tmp_path / "leaf.png", tmp_path / "model.onnx", tmp_path / "out"
    Image.new("RGB", (200, 120), "white").save(page)
    model.touch()
    result = CliRunner().invoke(
        cli.app, ["headwords", str(page), "--model", str(model), "--out", str(out), "--format", "jpeg"]
    )
    assert result.exit_code == 0, result.output

    rows = [json.loads(line) for line in (out / "manifest.jsonl").read_text(encoding="utf-8").splitlines()]
    assert [row["index"] for row in rows] == [1, 2]
    assert rows[0]["box"] == [20, 30, 40, 50]
    assert rows[0]["square"] == [9, 24, 62, 62]
    assert rows[0]["score"] == 0.9877
    assert rows[0]["crop"].endswith("/p0001/0001.jpg")
    with Image.open(out / rows[0]["crop"]) as crop:
        assert crop.size == (62, 62)
    run = json.loads((out / "run.json").read_text(encoding="utf-8"))
    assert (run["mode"], run["pages"], run["crops"]) == ("headwords", 1, 2)
