"""Benchmark layout analysis and transcription-free page character cutting.

Compares:
  - baseline `glyph-cutter` (v0.1.0, no layout stage)
  - layout-aware `glyph-cutter` (v0.2.0, page -> book border -> inner areas -> character cutting)
  - optional YomiToku layout/text-region comparison via an external Python environment

Examples:
    uv run python benchmarks/layout_bench.py codh --bench ../glyph-atlas/work/cut-bench --pages 10
    uv run python benchmarks/layout_bench.py scans --bench ../glyph-atlas/work/cut-bench --pages 20
"""

from __future__ import annotations

import argparse
import json
import random
import statistics
import subprocess
import time
from collections import defaultdict
from pathlib import Path

from PIL import Image

from glyph_cutter import cut, layout, models, segment
from glyph_cutter.classify import Classifier
from glyph_cutter.detect import Detector
from glyph_cutter.schema import Box, Detection, PageLayout

ROOT = Path(__file__).resolve().parents[1]


def _providers(device: str) -> list[str] | None:
    if device == "cpu":
        return ["CPUExecutionProvider"]
    if device == "cuda":
        return ["CUDAExecutionProvider", "CPUExecutionProvider"]
    return None


def _match_boxes(preds: list[Box], gts: list[Box], iou_thresh: float) -> tuple[int, list[float]]:
    """Greedy 1-to-1 matching by descending IoU."""
    pairs: list[tuple[float, int, int]] = []
    for pi, p in enumerate(preds):
        for gi, g in enumerate(gts):
            score = p.iou(g)
            if score >= iou_thresh:
                pairs.append((score, pi, gi))
    pairs.sort(reverse=True)
    used_p: set[int] = set()
    used_g: set[int] = set()
    matched_ious: list[float] = []
    for score, pi, gi in pairs:
        if pi in used_p or gi in used_g:
            continue
        used_p.add(pi)
        used_g.add(gi)
        matched_ious.append(score)
    return len(matched_ious), matched_ious


def _gt_hull(gts: list[Box], margin: float = 16.0) -> Box | None:
    if not gts:
        return None
    x0 = min(b.x for b in gts) - margin
    y0 = min(b.y for b in gts) - margin
    x1 = max(b.x2 for b in gts) + margin
    y1 = max(b.y2 for b in gts) + margin
    return Box(x0, y0, max(1.0, x1 - x0), max(1.0, y1 - y0))


def _cut_with_layout(
    detections: list[Detection],
    image: Image.Image,
    classifier: Classifier,
    framing: cut.Logistic,
    page_layout: PageLayout,
) -> list[Box]:
    boxes: list[Box] = []
    for inner in sorted(page_layout.inner_areas, key=lambda b: -b.x):
        inner_dets = [
            d for d in detections if d.box.area > 0 and d.box.intersection(inner) / d.box.area >= 0.5
        ]
        if not inner_dets:
            continue
        pieces = segment.cut_page(inner_dets, image, classifier, framing)
        boxes.extend(p.box for p in pieces)
    return boxes


def _run_yomitoku(yomitoku_python: Path, image_paths: list[Path]) -> dict[str, list[list[float]]]:
    """Run YomiToku layout/word detection in an external venv and return word/paragraph boxes per image."""
    script = r"""
import json, sys, cv2
from yomitoku import DocumentAnalyzer

analyzer = DocumentAnalyzer(configs={}, visualize=False, device="cuda")
out = {}
for p in sys.argv[1:]:
    img = cv2.imread(p)
    if img is None:
        out[p] = {"paragraphs": [], "words": []}
        continue
    res, _, _ = analyzer(img)
    paras = [list(map(float, par.box)) for par in getattr(res, "paragraphs", [])]
    words = []
    for w in getattr(res, "words", []):
        pts = w.points
        xs = [pt[0] for pt in pts]
        ys = [pt[1] for pt in pts]
        words.append([float(min(xs)), float(min(ys)), float(max(xs)), float(max(ys))])
    out[p] = {"paragraphs": paras, "words": words}
print("__YOMITOKU_JSON__")
print(json.dumps(out))
"""
    proc = subprocess.run(
        [str(yomitoku_python), "-c", script, *(str(p) for p in image_paths)],
        capture_output=True,
        text=True,
        check=True,
    )
    marker = "__YOMITOKU_JSON__"
    if marker not in proc.stdout:
        raise RuntimeError(f"YomiToku output missing marker:\n{proc.stderr[-500:]}")
    payload = proc.stdout.split(marker, 1)[1].strip()
    return json.loads(payload)


def _pr_f1(tp: int, pred_n: int, gt_n: int) -> dict[str, float]:
    prec = tp / pred_n if pred_n else 0.0
    rec = tp / gt_n if gt_n else 0.0
    f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) else 0.0
    return {"precision": round(prec, 4), "recall": round(rec, 4), "f1": round(f1, 4)}


def bench_codh(args: argparse.Namespace) -> None:
    bench: Path = args.bench
    directory = models.ensure(args.models)
    providers = _providers(args.device)
    detector = Detector(directory / "detector.onnx", score=args.score, nms=args.nms, providers=providers)
    classifier = Classifier(directory / "classifier.onnx", providers=providers)
    framing = cut.Logistic(directory / "frame.json")

    rows = [
        json.loads(line)
        for line in (bench / "pages.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    by_book: dict[str, list[dict]] = defaultdict(list)
    for r in rows:
        if r["split"] == args.split:
            by_book[r["title"]].append(r)

    chosen: list[dict] = []
    for title in sorted(by_book):
        book = list(by_book[title])
        random.Random(0).shuffle(book)
        chosen.extend(book[: args.pages] if args.pages else book)

    yomitoku_data = None
    if args.yomitoku_python:
        print(f"Running YomiToku on {len(chosen)} pages...", flush=True)
        yomitoku_data = _run_yomitoku(args.yomitoku_python, [bench / p["image"] for p in chosen])

    acc: dict[str, dict[str, list]] = defaultdict(lambda: defaultdict(list))
    started = time.time()

    for idx, page in enumerate(chosen, start=1):
        img_path = bench / page["image"]
        with Image.open(img_path) as handle:
            image = handle.convert("RGB")
        w, h = image.size
        gts = [Box(u["box"]["x"], u["box"]["y"], u["box"]["w"], u["box"]["h"]) for u in page["units"]]
        hull = _gt_hull(gts)

        t0 = time.perf_counter()
        page_layout = layout.analyze(image)
        layout_ms = (time.perf_counter() - t0) * 1000

        found = detector.boxes_sized(image) if args.sized else detector.boxes(image)
        detections = [Detection(box=b, score=s) for b, s in found]

        # Baseline v0.1.0: full-page detection, no layout, old margin=0.0, min_probability=0.0
        base_pieces = segment.cut_page(
            detections, image, classifier, framing, margin=0.0, min_probability=0.0
        )
        base_boxes = [p.box for p in base_pieces]
        # v0.2.1: cropped inner-area detection + calibrated margin & framing threshold
        lay_pieces = segment.cut_inner_areas(
            image, detector, classifier, framing, page_layout, sized=args.sized
        )
        lay_boxes = [p.box for p in lay_pieces]

        gt_in_inner = sum(page_layout.contains_box(g, min_overlap=0.5) for g in gts)
        inner_ratio = sum(b.area for b in page_layout.inner_areas) / max(1.0, float(w * h))

        for mode_name, preds in (("baseline", base_boxes), ("layout", lay_boxes)):
            tp50, ious50 = _match_boxes(preds, gts, 0.5)
            tp70, _ = _match_boxes(preds, gts, 0.7)
            outside_fp = sum(1 for p in preds if hull is not None and p.intersection(hull) == 0.0)
            for group in (page["title"], "all"):
                key = f"{mode_name}:{group}"
                acc[key]["tp50"].append(tp50)
                acc[key]["tp70"].append(tp70)
                acc[key]["pred"].append(len(preds))
                acc[key]["gt"].append(len(gts))
                acc[key]["outside_fp"].append(outside_fp)
                acc[key]["ious"].extend(ious50)

        for group in (page["title"], "all"):
            acc[f"meta:{group}"]["gt_in_inner"].append(gt_in_inner)
            acc[f"meta:{group}"]["gt_total"].append(len(gts))
            acc[f"meta:{group}"]["inner_ratio"].append(inner_ratio)
            acc[f"meta:{group}"]["has_border"].append(int(page_layout.has_border))
            acc[f"meta:{group}"]["layout_ms"].append(layout_ms)
            if yomitoku_data is not None:
                yt = yomitoku_data[str(img_path)]
                yt_regions = [Box.from_xyxy(*b) for b in (yt["paragraphs"] or yt["words"])]
                yt_gt_in = sum(
                    1
                    for g in gts
                    if any(g.area > 0 and g.intersection(r) / g.area >= 0.5 for r in yt_regions)
                )
                yt_outside = sum(1 for r in yt_regions if hull is not None and r.intersection(hull) == 0.0)
                acc[f"yomitoku:{group}"]["gt_in"].append(yt_gt_in)
                acc[f"yomitoku:{group}"]["gt_total"].append(len(gts))
                acc[f"yomitoku:{group}"]["outside_regions"].append(yt_outside)

        if idx % 10 == 0 or idx == len(chosen):
            print(f"  {idx}/{len(chosen)} pages ({time.time() - started:.1f}s)", flush=True)

    report: dict = {
        "benchmark": "codh-page-mode",
        "split": args.split,
        "pages": len(chosen),
        "seconds_per_page": round((time.time() - started) / max(1, len(chosen)), 2),
        "books": {},
    }
    for group in [*sorted(by_book), "all"]:
        meta = acc[f"meta:{group}"]
        entry: dict = {
            "layout_stage": {
                "gt_in_inner": round(sum(meta["gt_in_inner"]) / max(1, sum(meta["gt_total"])), 4),
                "inner_area_ratio": round(statistics.fmean(meta["inner_ratio"]), 4),
                "border_rate": round(statistics.fmean(meta["has_border"]), 4),
                "layout_ms": round(statistics.fmean(meta["layout_ms"]), 1),
            }
        }
        for mode_name in ("baseline", "layout"):
            m = acc[f"{mode_name}:{group}"]
            entry[mode_name] = {
                "gt": sum(m["gt"]),
                "pred": sum(m["pred"]),
                "outside_fp": sum(m["outside_fp"]),
                "iou50": _pr_f1(sum(m["tp50"]), sum(m["pred"]), sum(m["gt"])),
                "iou70": _pr_f1(sum(m["tp70"]), sum(m["pred"]), sum(m["gt"])),
                "mean_iou": round(statistics.fmean(m["ious"]), 4) if m["ious"] else 0.0,
            }
        if yomitoku_data is not None:
            ym = acc[f"yomitoku:{group}"]
            entry["yomitoku_layout"] = {
                "gt_in_regions": round(sum(ym["gt_in"]) / max(1, sum(ym["gt_total"])), 4),
                "outside_regions": sum(ym["outside_regions"]),
            }
        if group == "all":
            report["all"] = entry
        else:
            report["books"][group] = entry

    args.out.mkdir(parents=True, exist_ok=True)
    out_path = args.out / f"layout-codh-{args.split}-{len(chosen)}p.json"
    out_path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    print("\n=== CODH Page-Mode Benchmark (No Transcription) ===")
    print(
        f"{'book':<12} {'GTin%':>6} {'Area%':>6} | "
        f"{'Base P/R/F1@50':<20} {'OutFP':>5} | {'Lay  P/R/F1@50':<20} {'OutFP':>5}"
    )
    for group in [*sorted(by_book), "all"]:
        row = report["all"] if group == "all" else report["books"][group]
        b50 = row["baseline"]["iou50"]
        l50 = row["layout"]["iou50"]
        b_out = row["baseline"]["outside_fp"]
        l_out = row["layout"]["outside_fp"]
        print(
            f"{group:<12} {row['layout_stage']['gt_in_inner'] * 100:5.1f}% "
            f"{row['layout_stage']['inner_area_ratio'] * 100:5.1f}% | "
            f"{b50['precision']:.3f}/{b50['recall']:.3f}/{b50['f1']:.3f}  {b_out:>5} | "
            f"{l50['precision']:.3f}/{l50['recall']:.3f}/{l50['f1']:.3f}  {l_out:>5}"
        )
    print(f"\nSaved -> {out_path}")


def bench_scans(args: argparse.Namespace) -> None:
    """Measure outside-book / border suppression and confirmed-character retention on diverse real scans."""
    bench: Path = args.bench
    directory = models.ensure(args.models)
    providers = _providers(args.device)
    detector = Detector(directory / "detector.onnx", score=args.score, nms=args.nms, providers=providers)

    rows = [
        json.loads(line)
        for line in (bench / "reviewed-pages.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    held = [r for r in rows if r["split"] == "held" and r.get("units")]
    # Pick 1 page per distinct book for maximum layout diversity.
    by_book: dict[str, list[dict]] = defaultdict(list)
    for r in held:
        by_book[r["title"]].append(r)
    chosen = [by_book[t][0] for t in sorted(by_book)][: args.pages]

    yomitoku_data = None
    if args.yomitoku_python:
        print(f"Running YomiToku on {len(chosen)} real scans...", flush=True)
        yomitoku_data = _run_yomitoku(args.yomitoku_python, [bench / p["image"] for p in chosen])

    total_confirmed = retained_confirmed = 0
    total_raw = total_outside_page = total_border_margin = total_inner = 0
    yt_retained = yt_outside_page = 0
    spreads = borders = 0
    layout_times: list[float] = []
    area_ratios: list[float] = []

    for page in chosen:
        img_path = bench / page["image"]
        with Image.open(img_path) as handle:
            image = handle.convert("RGB")
        w, h = image.size
        t0 = time.perf_counter()
        res = layout.analyze(image)
        layout_times.append((time.perf_counter() - t0) * 1000)
        spreads += int(res.is_spread)
        borders += int(res.has_border)
        area_ratios.append(sum(b.area for b in res.inner_areas) / max(1.0, float(w * h)))

        found = detector.boxes(image)
        raw_boxes = [b for b, _ in found]
        total_raw += len(raw_boxes)
        for b in raw_boxes:
            in_page = b.area > 0 and (b.intersection(res.page_box) / b.area >= 0.5)
            in_inner = res.contains_box(b, min_overlap=0.5)
            if not in_page:
                total_outside_page += 1
            elif not in_inner:
                total_border_margin += 1
            else:
                total_inner += 1

        for u in page["units"]:
            gt = Box(u["box"]["x"], u["box"]["y"], u["box"]["w"], u["box"]["h"])
            total_confirmed += 1
            if res.contains_box(gt, min_overlap=0.5):
                retained_confirmed += 1

        if yomitoku_data is not None:
            yt = yomitoku_data[str(img_path)]
            yt_regions = [Box.from_xyxy(*b) for b in (yt["paragraphs"] or yt["words"])]
            for u in page["units"]:
                gt = Box(u["box"]["x"], u["box"]["y"], u["box"]["w"], u["box"]["h"])
                if any(gt.area > 0 and gt.intersection(r) / gt.area >= 0.5 for r in yt_regions):
                    yt_retained += 1
            for r in yt_regions:
                if r.area > 0 and (r.intersection(res.page_box) / r.area < 0.5):
                    yt_outside_page += 1

    report = {
        "benchmark": "real-scans-held",
        "pages": len(chosen),
        "spreads_detected": spreads,
        "borders_detected": borders,
        "mean_layout_ms": round(statistics.fmean(layout_times), 1),
        "mean_inner_area_ratio": round(statistics.fmean(area_ratios), 4),
        "confirmed_chars": total_confirmed,
        "confirmed_retained": retained_confirmed,
        "confirmed_retention_rate": round(retained_confirmed / max(1, total_confirmed), 4),
        "detector_boxes": {
            "raw": total_raw,
            "dropped_outside_book": total_outside_page,
            "dropped_border_margin": total_border_margin,
            "kept_inner": total_inner,
            "drop_rate": round((total_outside_page + total_border_margin) / max(1, total_raw), 4),
        },
    }
    if yomitoku_data is not None:
        report["yomitoku"] = {
            "confirmed_retention_rate": round(yt_retained / max(1, total_confirmed), 4),
            "regions_outside_book": yt_outside_page,
        }

    args.out.mkdir(parents=True, exist_ok=True)
    out_path = args.out / f"layout-scans-held-{len(chosen)}p.json"
    out_path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))
    print(f"\nSaved -> {out_path}")


def _run_ndl_rtmdet(onnx_path: Path, image: Image.Image, *, score: float = 0.3) -> list[Box]:
    """Run NDL-Koten-OCR-Lite's RTMDet-s ONNX line detector on one page image."""
    import cv2
    import numpy as np
    import onnxruntime as ort

    sess = getattr(_run_ndl_rtmdet, "_sess", None)
    if sess is None or getattr(_run_ndl_rtmdet, "_path", None) != onnx_path:
        sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
        _run_ndl_rtmdet._sess = sess
        _run_ndl_rtmdet._path = onnx_path

    inp_name = sess.get_inputs()[0].name
    _, _, in_h, in_w = sess.get_inputs()[0].shape
    w, h = image.size
    side = max(w, h)
    bgr = cv2.cvtColor(np.asarray(image.convert("RGB")), cv2.COLOR_RGB2BGR)
    padded = np.zeros((side, side, 3), dtype=np.uint8)
    padded[:h, :w] = bgr
    resized = cv2.resize(padded, (in_w, in_h), interpolation=cv2.INTER_LINEAR).astype(np.float32)
    mean = np.asarray([103.53, 116.28, 123.675], dtype=np.float32)
    std = np.asarray([57.375, 57.12, 58.395], dtype=np.float32)
    tensor = ((resized - mean) / std).transpose(2, 0, 1)[None, ...]

    outputs = sess.run(None, {inp_name: tensor})
    dets = outputs[0][0]
    sx, sy = side / float(in_w), side / float(in_h)
    boxes: list[Box] = []
    for row in dets:
        if float(row[4]) < score:
            continue
        x1, y1, x2, y2 = float(row[0]) * sx, float(row[1]) * sy, float(row[2]) * sx, float(row[3]) * sy
        clipped = Box.from_xyxy(x1, y1, x2, y2).clipped(w, h)
        if clipped is not None and clipped.w >= 2 and clipped.h >= 2:
            boxes.append(clipped)
    return boxes


def _hull_boxes(boxes: list[Box]) -> Box | None:
    if not boxes:
        return None
    x0 = min(b.x for b in boxes)
    y0 = min(b.y for b in boxes)
    x1 = max(b.x2 for b in boxes)
    y1 = max(b.y2 for b in boxes)
    return Box(x0, y0, max(1.0, x1 - x0), max(1.0, y1 - y0))


def _eval_region_set(regions: list[Box], gt_page: Box, gt_inners: list[Box]) -> tuple[float, int, int]:
    """Score a line/block detector's regions against GT page_box and inner_areas."""
    outside_page = sum(1 for r in regions if r.area > 0 and r.intersection(gt_page) / r.area < 0.5)
    outside_inner = sum(
        1
        for r in regions
        if r.area > 0 and max((r.intersection(g) / r.area for g in gt_inners), default=0.0) < 0.5
    )
    buckets: list[list[Box]] = [[] for _ in gt_inners]
    for r in regions:
        if r.area <= 0 or r.intersection(gt_page) / r.area < 0.5:
            continue
        cx = r.centre[0]
        nearest = min(range(len(gt_inners)), key=lambda i: abs(gt_inners[i].centre[0] - cx))
        buckets[nearest].append(r)
    ious = []
    for g, bucket in zip(gt_inners, buckets, strict=True):
        h = _hull_boxes(bucket)
        ious.append(h.iou(g) if h is not None else 0.0)
    return (statistics.fmean(ious) if ious else 0.0), outside_page, outside_inner


def bench_annotations(args: argparse.Namespace) -> None:
    """Evaluate `layout.analyze` (and optionally NDL-Koten-OCR-Lite & YomiToku) against human annotations."""
    rows = [
        json.loads(line) for line in args.annotations.read_text(encoding="utf-8").splitlines() if line.strip()
    ]
    rows = [r for r in rows if r.get("status") in ("accepted", "corrected")]
    if not rows:
        raise SystemExit(f"No accepted/corrected rows in {args.annotations}")

    yomitoku_data = None
    yt_ms = 0.0
    if args.yomitoku_python:
        print(f"Running YomiToku on {len(rows)} annotated pages...", flush=True)
        t_yt = time.perf_counter()
        yomitoku_data = _run_yomitoku(args.yomitoku_python, [Path(r["image_path"]) for r in rows])
        yt_ms = (time.perf_counter() - t_yt) * 1000 / len(rows)

    page_ious: list[float] = []
    inner_ious: list[float] = []
    gc_times: list[float] = []
    spread_ok = border_ok = 0
    worst: list[tuple[float, str, str]] = []

    ndl_ious: list[float] = []
    ndl_out_page = ndl_out_inner = 0
    ndl_times: list[float] = []

    yt_ious: list[float] = []
    yt_out_page = yt_out_inner = 0

    for row in rows:
        img_path = Path(row["image_path"])
        with Image.open(img_path) as handle:
            image = handle.convert("RGB")
        gt_page = Box(*row["page_box"])
        gt_inners = [Box(*b) for b in row["inner_areas"]]

        t0 = time.perf_counter()
        pred = layout.analyze(image)
        gc_times.append((time.perf_counter() - t0) * 1000)

        p_iou = pred.page_box.iou(gt_page)
        page_ious.append(p_iou)
        best_inners: list[float] = []
        used: set[int] = set()
        for g in gt_inners:
            best_i, best_v = -1, 0.0
            for idx, p in enumerate(pred.inner_areas):
                if idx in used:
                    continue
                v = p.iou(g)
                if v > best_v:
                    best_i, best_v = idx, v
            if best_i >= 0:
                used.add(best_i)
            best_inners.append(best_v)
        mean_in = statistics.fmean(best_inners) if best_inners else 0.0
        inner_ious.append(mean_in)
        spread_ok += int(pred.is_spread == bool(row.get("is_spread")))
        border_ok += int(pred.has_border == bool(row.get("has_border")))
        worst.append((mean_in, row["id"], row.get("title", "")))

        if args.ndl_rtmdet:
            t1 = time.perf_counter()
            ndl_boxes = _run_ndl_rtmdet(args.ndl_rtmdet, image)
            ndl_times.append((time.perf_counter() - t1) * 1000)
            ni, nop, noi = _eval_region_set(ndl_boxes, gt_page, gt_inners)
            ndl_ious.append(ni)
            ndl_out_page += nop
            ndl_out_inner += noi

        if yomitoku_data is not None:
            yt = yomitoku_data[str(img_path)]
            yt_boxes = [Box.from_xyxy(*b) for b in (yt["paragraphs"] or yt["words"])]
            yi, yop, yoi = _eval_region_set(yt_boxes, gt_page, gt_inners)
            yt_ious.append(yi)
            yt_out_page += yop
            yt_out_inner += yoi

    worst.sort()
    report: dict = {
        "benchmark": "human-annotations",
        "pages": len(rows),
        "glyph_cutter": {
            "mean_page_iou": round(statistics.fmean(page_ious), 4),
            "mean_inner_iou": round(statistics.fmean(inner_ious), 4),
            "spread_accuracy": round(spread_ok / len(rows), 4),
            "border_accuracy": round(border_ok / len(rows), 4),
            "mean_ms": round(statistics.fmean(gc_times), 1),
        },
        "worst_pages": [{"inner_iou": round(v, 4), "id": i, "title": t} for v, i, t in worst[:5]],
    }
    if args.ndl_rtmdet:
        report["ndl_koten_rtmdet"] = {
            "mean_inner_hull_iou": round(statistics.fmean(ndl_ious), 4),
            "outside_page_lines": ndl_out_page,
            "outside_inner_lines": ndl_out_inner,
            "mean_ms": round(statistics.fmean(ndl_times), 1),
        }
    if yomitoku_data is not None:
        report["yomitoku"] = {
            "mean_inner_hull_iou": round(statistics.fmean(yt_ious), 4),
            "outside_page_regions": yt_out_page,
            "outside_inner_regions": yt_out_inner,
            "mean_ms": round(yt_ms, 1),
        }
    print(json.dumps(report, ensure_ascii=False, indent=2))


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    sub = parser.add_subparsers(dest="command", required=True)
    for name, default_pages in (("codh", 10), ("scans", 25)):
        p = sub.add_parser(name)
        p.add_argument("--bench", type=Path, required=True)
        p.add_argument("--models", type=Path, default=None)
        p.add_argument("--out", type=Path, default=ROOT / "benchmarks/results")
        p.add_argument("--split", default="test", choices=("val", "test"))
        p.add_argument(
            "--pages", type=int, default=default_pages, help="pages per book (codh) or total books (scans)"
        )
        p.add_argument("--no-sized", dest="sized", action="store_false")
        p.add_argument("--score", type=float, default=0.02)
        p.add_argument("--nms", type=float, default=0.2)
        p.add_argument("--device", default="auto", choices=("auto", "cpu", "cuda"))
        p.add_argument(
            "--yomitoku-python", type=Path, default=None, help="path to python with yomitoku installed"
        )
    ann = sub.add_parser("annotations", help="score layout.analyze against human annotations.jsonl")
    ann.add_argument("--annotations", type=Path, required=True)
    ann.add_argument("--ndl-rtmdet", type=Path, default=None, help="path to NDLkotenOCR-Lite rtmdet.onnx")
    ann.add_argument("--yomitoku-python", type=Path, default=None, help="path to python with yomitoku")
    args = parser.parse_args()
    if args.command == "codh":
        bench_codh(args)
    elif args.command == "scans":
        bench_scans(args)
    else:
        bench_annotations(args)


if __name__ == "__main__":
    main()
