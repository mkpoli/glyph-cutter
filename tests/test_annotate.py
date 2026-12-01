"""Tests for the layout annotation store and sample loader."""

from __future__ import annotations

import json
from pathlib import Path

from PIL import Image

from glyph_cutter.annotate import AnnotationStore, load_samples


def test_load_samples_diverse_jsonl(tmp_path: Path) -> None:
    (tmp_path / "img").mkdir()
    rows = []
    for book in ("A", "B"):
        for i in range(3):
            p = tmp_path / "img" / f"{book}_{i}.jpg"
            Image.new("RGB", (100, 120), (230, 220, 200)).save(p)
            rows.append({"id": f"{book}:{i}", "title": book, "image": f"img/{book}_{i}.jpg"})
    listing = tmp_path / "pages.jsonl"
    listing.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")

    samples = load_samples(listing, limit=4, diverse=True)
    assert [s.id for s in samples] == ["A:0", "B:0", "A:1", "B:1"]


def test_annotation_store_roundtrip(tmp_path: Path) -> None:
    out = tmp_path / "ann.jsonl"
    store = AnnotationStore(out)
    store.save(
        {"id": "p2", "status": "accepted", "page_box": [0, 0, 100, 100], "inner_areas": [[10, 10, 80, 80]]}
    )
    store.save(
        {"id": "p1", "status": "corrected", "page_box": [5, 5, 90, 90], "inner_areas": [[12, 12, 76, 76]]}
    )
    reloaded = AnnotationStore(out)
    assert sorted(reloaded.records) == ["p1", "p2"]
    assert reloaded.records["p1"]["status"] == "corrected"
