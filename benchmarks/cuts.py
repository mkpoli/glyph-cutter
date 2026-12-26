"""Measure a cutter on pages whose character boxes are known.

    uv run python benchmarks/cuts.py run --bench path/to/cut-bench --split test --pages 40

A cutter is given the page image, each line's box and its transcription. The benchmark JSONL gives
every character its own box in reading order, so lines are grouped from those boxes and the cutter's
output is compared against them. A character counts as cut when the cutter's box for its token
reaches IoU 0.5 with ground truth; `yield` is the share of characters both cut and accepted, and
`precision` is the share of accepted boxes that are cut.
"""

from __future__ import annotations

import argparse
import json
import os
import random
import statistics
import time
from collections import Counter, defaultdict
from pathlib import Path

from PIL import Image

from glyph_cutter import cut, models
from glyph_cutter.classify import Classifier
from glyph_cutter.detect import Detector
from glyph_cutter.schema import Box, Detection, Line

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_BENCH = Path(os.environ.get("CUT_BENCH", ROOT / "work/cut-bench"))
IOU = 0.5


def shrunk(image: Image.Image, page: dict, by: float) -> tuple[Image.Image, dict]:
    """Resize a page and its boxes by `by`, simulating scans of smaller writing."""
    small = image.resize(
        (max(1, round(image.width * by)), max(1, round(image.height * by))),
        Image.Resampling.LANCZOS,
    )
    units = [
        {
            **unit,
            "box": {
                "x": round(unit["box"]["x"] * by),
                "y": round(unit["box"]["y"] * by),
                "w": max(1, round(unit["box"]["w"] * by)),
                "h": max(1, round(unit["box"]["h"] * by)),
            },
        }
        for unit in page["units"]
    ]
    return small, {**page, "units": units}


def lines_of(page: dict, *, pad: float = 0.12, slack: float = 0.0) -> list[tuple[Line, list[dict]]]:
    """Group a page's character boxes into vertical lines in reading order.

    Returns `(Line, [truth unit, ...])` pairs. Each line box is the union of its character boxes,
    widened by `pad` of its width on each side and lengthened at both ends by `slack` of the page's
    median character height.
    """
    units = page["units"]
    if not units:
        return []
    width = statistics.median(u["box"]["w"] for u in units)
    longer = round(slack * statistics.median(u["box"]["h"] for u in units))
    groups: list[list[dict]] = []
    current = [units[0]]
    for unit in units[1:]:
        last = current[-1]["box"]
        box = unit["box"]
        centre = statistics.median(u["box"]["x"] + u["box"]["w"] / 2 for u in current)
        moved = abs(box["x"] + box["w"] / 2 - centre) > 0.6 * width
        up = box["y"] + box["h"] / 2 < last["y"] + last["h"] * 0.25
        if moved or up:
            groups.append(current)
            current = [unit]
        else:
            current.append(unit)
    groups.append(current)
    lines: list[tuple[Line, list[dict]]] = []
    for number, group in enumerate(groups):
        x0 = min(u["box"]["x"] for u in group)
        y0 = min(u["box"]["y"] for u in group)
        x1 = max(u["box"]["x"] + u["box"]["w"] for u in group)
        y1 = max(u["box"]["y"] + u["box"]["h"] for u in group)
        margin = round((x1 - x0) * pad)
        x0, x1 = max(0, x0 - margin), x1 + margin
        y0, y1 = max(0, y0 - longer), y1 + longer
        text = "".join(u["text"] or "" for u in group)
        line = Line(
            id=f"{page['id']}:L{number:03d}",
            page_id=page["id"],
            seq=number,
            box=Box(x=x0, y=y0, w=x1 - x0, h=y1 - y0),
            vertical=True,
            text=text,
        )
        lines.append((line, group))
    return lines


def reviewed_lines_of(
    page: dict, size: tuple[int, int]
) -> list[tuple[Line, list[tuple[dict | None, dict | None]]]]:
    """Return a partially-annotated page's lines with `(confirmed_box, rejected_box)` per token."""
    width, height = size
    right = {(unit["line"], unit["token"]): unit["box"] for unit in page["units"]}
    wrong = {(unit["line"], unit["token"]): unit["box"] for unit in page.get("rejected", ())}
    pairs = []
    for row in page["lines"]:
        raw_box = row.get("box")
        if raw_box is None:
            continue
        box = Box(raw_box["x"], raw_box["y"], raw_box["w"], raw_box["h"])
        if box.x < 0 or box.y < 0 or box.x + box.w > width or box.y + box.h > height:
            continue
        line = Line(
            id=row["id"],
            page_id=row.get("page_id", page["id"]),
            seq=row.get("seq", 0),
            box=box,
            vertical=bool(row.get("vertical", True)),
            text=row.get("text") or row.get("text_raw") or "",
        )
        pairs.append(
            (
                line,
                [
                    (right.get((line.id, token)), wrong.get((line.id, token)))
                    for token in range(len(cut.tokens_of(line.text)))
                ],
            )
        )
    return pairs


def iou(a: dict, b: dict) -> float:
    left, top = max(a["x"], b["x"]), max(a["y"], b["y"])
    right = min(a["x"] + a["w"], b["x"] + b["w"])
    bottom = min(a["y"] + a["h"], b["y"] + b["h"])
    if right <= left or bottom <= top:
        return 0.0
    inter = (right - left) * (bottom - top)
    return inter / (a["w"] * a["h"] + b["w"] * b["h"] - inter)


def box_dict(box: Box | None) -> dict | None:
    if box is None:
        return None
    return {"x": box.x, "y": box.y, "w": box.w, "h": box.h}


def summary(counts: Counter, overlaps: list[float]) -> dict:
    n = max(1, counts["characters"])
    return {
        "characters": counts["characters"],
        "lines_skipped": counts["lines-skipped"],
        "boxed_share": round(counts["boxed"] / n, 4),
        "cut_share": round(counts["cut"] / n, 4),
        "accepted": counts["accepted"],
        "right": counts["right"],
        "yield": round(counts["right"] / n, 4),
        "precision": round(counts["right"] / max(1, counts["accepted"]), 4),
        "mean_iou": round(statistics.fmean(overlaps), 4) if overlaps else 0.0,
        "withheld": {key[9:]: value for key, value in sorted(counts.items()) if key.startswith("withheld:")},
    }


def _providers(device: str) -> list[str] | None:
    if device == "cpu":
        return ["CPUExecutionProvider"]
    if device == "cuda":
        return ["CUDAExecutionProvider", "CPUExecutionProvider"]
    return None


def run(args: argparse.Namespace) -> None:
    bench: Path = args.bench
    directory = models.ensure(args.models)
    providers = _providers(args.device)
    detector = Detector(directory / "detector.onnx", score=0.02, nms=0.2, providers=providers)
    classifier = Classifier(directory / "classifier.onnx", providers=providers)
    cutter = cut.Cutter(directory)

    pages = [
        json.loads(row)
        for row in (bench / "pages.jsonl").read_text(encoding="utf-8").splitlines()
        if row.strip()
    ]
    pages = [p for p in pages if p["split"] == args.split]
    by_book: dict[str, list[dict]] = defaultdict(list)
    for page in pages:
        by_book[page["title"]].append(page)
    chosen: list[dict] = []
    for title in sorted(by_book):
        book = by_book[title]
        random.Random(0).shuffle(book)
        chosen += book[: args.pages] if args.pages else book
    if args.shrink <= 0:
        raise SystemExit("--shrink must be positive")

    totals: dict[str, Counter] = defaultdict(Counter)
    ious: dict[str, list[float]] = defaultdict(list)
    records: list[dict] = []
    started = time.time()
    for number, page in enumerate(chosen):
        with Image.open(bench / page["image"]) as handle:
            image = handle.convert("RGB")
        if args.shrink != 1.0:
            image, page = shrunk(image, page, args.shrink)
        pairs = []
        for line, truth in lines_of(page, slack=args.slack):
            if len(cut.tokens_of(line.text)) == len(truth):
                pairs.append((line, truth))
            else:
                totals[page["title"]]["lines-skipped"] += 1
        found = detector.boxes_sized(image) if args.sized else detector.boxes(image)
        detections = [Detection(box=b, score=s) for b, s in found]
        placements = cutter.cut([line for line, _ in pairs], detections, image, classifier)
        for line, truth in pairs:
            line_places = placements.get(line.id) or []
            for position, unit in enumerate(truth):
                if position < len(line_places):
                    p = line_places[position]
                    bdict = box_dict(p.box)
                    accepted = p.accepted
                    reason = "accepted" if accepted else ("skip" if p.box is None else "gate")
                else:
                    p = None
                    bdict, accepted, reason = None, False, "missing"
                overlap = iou(bdict, unit["box"]) if bdict else 0.0
                counts = totals[page["title"]]
                counts["characters"] += 1
                counts["cut"] += overlap >= IOU
                counts["boxed"] += bdict is not None
                if accepted:
                    counts["accepted"] += 1
                    counts["right"] += overlap >= IOU
                    ious[page["title"]].append(overlap)
                else:
                    counts["withheld:" + reason] += 1
                if args.records:
                    record = {
                        "page": page["id"],
                        "book": page["title"],
                        "line": line.id,
                        "position": position,
                        "text": unit["text"],
                        "truth": unit["box"],
                        "box": bdict,
                        "accepted": accepted,
                        "reason": reason,
                        "iou": round(overlap, 3),
                    }
                    if p is not None:
                        record["kind"] = p.kind
                        record["features"] = p.features
                    records.append(record)
        if (number + 1) % 10 == 0:
            print(f"  {number + 1}/{len(chosen)} pages, {time.time() - started:.0f} s", flush=True)

    report: dict = {
        "cutter": "lattice" if args.sized else "lattice-own",
        "split": args.split,
        "pages": len(chosen),
        "seconds_per_page": round((time.time() - started) / max(1, len(chosen)), 2),
        "slack": args.slack,
        "shrink": args.shrink,
        "books": {},
    }
    overall: Counter = Counter()
    for title, counts in totals.items():
        overall.update(counts)
        report["books"][title] = summary(counts, ious[title])
    report["all"] = summary(overall, [v for values in ious.values() for v in values])

    out = args.out or (bench / "results")
    out.mkdir(parents=True, exist_ok=True)
    stem = (
        f"{report['cutter']}-{args.split}"
        + ("" if args.shrink == 1.0 else f"-shrink{args.shrink:g}")
        + (f"-{args.tag}" if args.tag else "")
    )
    (out / f"{stem}.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=1) + "\n", encoding="utf-8"
    )
    if args.records:
        with (out / f"{stem}.records.jsonl").open("w", encoding="utf-8") as handle:
            for record in records:
                handle.write(json.dumps(record, ensure_ascii=False) + "\n")
    print(f"{'book':<14}{'chars':>8}{'boxed':>8}{'cut':>8}{'yield':>8}{'precision':>10}{'mean IoU':>9}")
    for title, row in [*report["books"].items(), ("all", report["all"])]:
        print(
            f"{title:<14}{row['characters']:>8}{row['boxed_share']:>8.3f}{row['cut_share']:>8.3f}"
            f"{row['yield']:>8.3f}{row['precision']:>10.3f}{row['mean_iou']:>9.3f}"
        )


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    commands = parser.add_subparsers(dest="command", required=True)
    runner = commands.add_parser("run", help="run the transcribed-line cutter benchmark")
    runner.add_argument("--bench", type=Path, default=DEFAULT_BENCH)
    runner.add_argument("--models", type=Path, default=None)
    runner.add_argument("--out", type=Path, default=None)
    runner.add_argument("--split", default="test", choices=("val", "test"))
    runner.add_argument("--pages", type=int, default=0, help="pages per book (0 = all)")
    runner.add_argument("--slack", type=float, default=0.0)
    runner.add_argument("--shrink", type=float, default=1.0)
    runner.add_argument("--no-sized", dest="sized", action="store_false")
    runner.add_argument("--device", default="auto", choices=("auto", "cpu", "cuda"))
    runner.add_argument("--tag", default="")
    runner.add_argument("--records", action="store_true")
    args = parser.parse_args()
    run(args)


if __name__ == "__main__":
    main()
