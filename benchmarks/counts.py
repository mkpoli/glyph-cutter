"""Measure a page cutter on pages that have no transcription (Kyujanggak count benchmark).

    uv run python benchmarks/counts.py --images-dir path/to/images --cutter segment

`benchmarks/data/kyujanggak.json` lists 268 detector boxes across eight pages of Kyujanggak land
registers (1722 and 1904), each labelled with the number of characters it holds. A cutter is right
about a box when it makes as many boxes of it as it holds characters.
"""

from __future__ import annotations

import argparse
import glob
import json
from collections import Counter
from fractions import Fraction
from pathlib import Path

from PIL import Image

from glyph_cutter import cut, models, segment
from glyph_cutter.classify import Classifier
from glyph_cutter.detect import Detector
from glyph_cutter.schema import Detection

ROOT = Path(__file__).resolve().parents[1]
LABELS = ROOT / "benchmarks/data/kyujanggak.json"
SAME = 0.7


def iou(a, b) -> float:
    across = min(a[0] + a[2], b[0] + b[2]) - max(a[0], b[0])
    down = min(a[1] + a[3], b[1] + b[3]) - max(a[1], b[1])
    if across <= 0 or down <= 0:
        return 0.0
    return across * down / (a[2] * a[3] + b[2] * b[3] - across * down)


def inside(a, b) -> float:
    across = min(a[0] + a[2], b[0] + b[2]) - max(a[0], b[0])
    down = min(a[1] + a[3], b[1] + b[3]) - max(a[1], b[1])
    return max(0, across) * max(0, down) / max(1, a[2] * a[3])


def shares(pieces: list[tuple[int, ...]], boxes: list[tuple[int, int, int, int]]) -> Counter:
    made: Counter = Counter()
    for detections in pieces:
        outer = [
            index
            for index in detections
            if not any(other != index and inside(boxes[index], boxes[other]) >= 0.7 for other in detections)
        ]
        for index in outer or detections:
            made[index] += Fraction(1, len(outer or detections))
    return made


def stood_for(
    made: list[tuple[int, int, int, int]], boxes: list[tuple[int, int, int, int]]
) -> list[tuple[int, ...]]:
    pieces = []
    for box in made:
        within = [index for index, det in enumerate(boxes) if inside(det, box) >= 0.6]
        around = [index for index, det in enumerate(boxes) if inside(box, det) >= 0.6]
        whole = max(around, key=lambda index: iou(box, boxes[index]), default=None)
        if whole is not None and whole not in within:
            within.append(whole)
        if within:
            pieces.append(tuple(sorted(within)))
    return pieces


class Cutters:
    def __init__(self, models_dir: Path | None = None) -> None:
        directory = models.ensure(models_dir)
        self.detector = Detector(directory / "detector.onnx", score=0.02, nms=0.2)
        self.classifier = Classifier(directory / "classifier.onnx")
        self.framing = cut.Logistic(directory / "frame.json")

    def made(
        self, name: str, image: Image.Image, scale: float = 1.0, fill: tuple[float, ...] = ()
    ) -> tuple[list[tuple[int, int, int, int]], list[int]]:
        own = self.detector.boxes(image)
        boxes = [(round(box.x), round(box.y), round(box.w), round(box.h)) for box, _ in own]
        resized = scale != 1.0 or bool(fill)
        found = self.detector.boxes_at(image, scale, fill) if resized else own
        if name == "detector" and not resized:
            return boxes, [1] * len(boxes)
        if name == "detector":
            made = [(round(box.x), round(box.y), round(box.w), round(box.h)) for box, _ in found]
        else:
            detections = [Detection(box=box, score=float(s)) for box, s in found]
            pieces = segment.cut_page(detections, image, self.classifier, self.framing)
            if not resized:
                counts = shares([piece.detections for piece in pieces], boxes)
                return boxes, [counts[index] for index in range(len(boxes))]
            made = [
                (round(piece.box.x), round(piece.box.y), round(piece.box.w), round(piece.box.h))
                for piece in pieces
            ]
        counts = shares(stood_for(made, boxes), boxes)
        return boxes, [counts[index] for index in range(len(boxes))]


def score(rows: list[dict], pages: dict) -> dict:
    drawn = [row for row in rows if row["characters"] is not None and row["made"] is not None]
    judged = [row for row in drawn if row["characters"]]
    singles = [row for row in judged if row["characters"] == 1]
    several = [row for row in judged if row["characters"] > 1]
    total = right = halved = lost = missed = 0.0
    for name, page in pages.items():
        for group, size in page["boxes"].items():
            listed = [row for row in drawn if row["page"] == name and row["group"] == group]
            own = [row for row in listed if row["characters"]]
            if own:
                weight = size / len(listed)
                total += weight * len(own)
                right += weight * sum(row["made"] == row["characters"] for row in own)
                halved += weight * sum(row["characters"] == 1 and row["made"] > 1 for row in own)
                lost += weight * sum(row["characters"] == 1 and row["made"] < 1 for row in own)
                missed += weight * sum(
                    row["characters"] > 1 and row["made"] != row["characters"] for row in own
                )
    total = total or 1.0
    return {
        "boxes": len(judged),
        "gone": sum(row["made"] is None for row in rows),
        "one_character": len(singles),
        "one_character_cut": sum(row["made"] > 1 for row in singles),
        "one_character_lost": sum(row["made"] < 1 for row in singles),
        "several_characters": len(several),
        "several_right": sum(row["made"] == row["characters"] for row in several),
        "several_too_few": sum(row["made"] < row["characters"] for row in several),
        "several_too_many": sum(row["made"] > row["characters"] for row in several),
        "per_100_boxes": {
            "right": round(100 * right / total, 1),
            "one_character_cut": round(100 * halved / total, 1),
            "one_character_lost": round(100 * lost / total, 1),
            "several_wrong": round(100 * missed / total, 1),
        },
    }


def _find_image(images_dir: Path, sha256: str) -> Path | None:
    direct = images_dir / sha256
    if direct.exists():
        return direct
    for pattern in (str(images_dir / sha256[:2] / f"{sha256}.*"), str(images_dir / f"{sha256}.*")):
        matches = glob.glob(pattern)
        if matches:
            return Path(matches[0])
    return None


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "--images-dir", type=Path, required=True, help="directory containing cached page images"
    )
    parser.add_argument("--models", type=Path, default=None)
    parser.add_argument("--out", type=Path, default=ROOT / "benchmarks/results")
    parser.add_argument("--cutter", default="segment", choices=("segment", "detector"))
    parser.add_argument("--scale", type=float, default=1.0)
    parser.add_argument("--fill", type=float, nargs="*", default=[])
    args = parser.parse_args()

    labels = json.loads(LABELS.read_text(encoding="utf-8"))
    cutters = Cutters(args.models)
    rows = []
    for name, page in labels["pages"].items():
        path = _find_image(args.images_dir, page["sha256"])
        if path is None:
            raise SystemExit(f"{name} ({page['sha256'][:12]}) not found under {args.images_dir}")
        with Image.open(path) as handle:
            image = handle.convert("RGB")
        boxes, made = cutters.made(args.cutter, image, args.scale, tuple(args.fill))
        for row in labels["boxes"]:
            if row["page"] != name:
                continue
            best = max(range(len(boxes)), key=lambda i: iou(boxes[i], row["box"]), default=None)
            found = best is not None and iou(boxes[best], row["box"]) >= SAME
            rows.append({**row, "made": made[best] if found else None})

    report = {"cutter": args.cutter, "scale": args.scale, "fill": args.fill}
    for sample in ("first", "second", "both"):
        chosen = {name: page for name, page in labels["pages"].items() if sample in ("both", page["sample"])}
        report[sample] = score([row for row in rows if row["page"] in chosen], chosen)
        print(sample, json.dumps(report[sample], ensure_ascii=False))
    args.out.mkdir(parents=True, exist_ok=True)
    tag = ("" if args.scale == 1.0 else f"-x{args.scale:g}") + "".join(
        f"-fill{value:g}" for value in args.fill
    )
    (args.out / f"counts-{args.cutter}{tag}.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=1) + "\n", encoding="utf-8"
    )


if __name__ == "__main__":
    main()
