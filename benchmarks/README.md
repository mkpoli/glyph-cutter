# Benchmarks

`benchmarks/` measures both **layout analysis** (outside-book / book-border / inner-area isolation)
and **character cutting** (transcription-free page mode and transcription-guided line mode).

## 1. Layout & transcription-free page cutting (`layout_bench.py`)

```sh
uv run python benchmarks/layout_bench.py codh --bench path/to/cut-bench --pages 5
uv run python benchmarks/layout_bench.py scans --bench path/to/cut-bench --pages 20 \
    --yomitoku-python path/to/yomitoku/bin/python
```

### Held-out CODH test books (20 pages, 5,488 ground-truth characters, no transcription)

| Book | GT in inner | Inner area | Baseline v0.1 P / R / F1 @0.5 | Base OutFP | Improved v0.2.1 P / R / F1 @0.5 | OutFP | YomiToku GT in regions (OutRegions) |
| --- | ---: | ---: | --- | ---: | --- | ---: | --- |
| うすゆき物語 | 100.0% | 62.0% | 0.811 / 0.911 / 0.858 | 24 | **0.925 / 0.915 / 0.920** | **3** | 100.0% (2) |
| 料理物語 | 100.0% | 63.9% | 0.681 / 0.820 / 0.744 | 6 | **0.851 / 0.819 / 0.834** | **1** | 96.1% (1) |
| 源氏物語 | 100.0% | 88.3% | 0.728 / 0.819 / 0.771 | 2 | **0.803 / 0.784 / 0.794** | **0** | 100.0% (0) |
| 物類称呼 | 99.5% | 69.7% | 0.838 / 0.929 / 0.881 | 8 | **0.935 / 0.915 / 0.925** | **1** | 99.7% (10) |
| **All** | **99.8%** | **71.0%** | **0.782 / 0.887 / 0.831** | **40** | **0.897 / 0.878 / 0.887** | **5** | **99.2% (13)** |

- Cropping to each `inner_area` before detection + calibrating `segment.MARGIN = 1.0` and
  `MIN_PROBABILITY = 0.2` (tuned on CODH `val`, evaluated on held-out `test`) lifts precision by
  **+11.5 points** (`0.782 → 0.897`), F1 by **+5.6 points** (`0.831 → 0.887`), and cuts
  outside-frame false positives by **87.5%** (`40 → 5`).
- YomiToku (0.15.1) outputs paragraph/word regions rather than character boxes; its layout covers
  99.2% of CODH characters but emits 13 regions outside the text hull (ownership seals and *hanshin*
  running headers).

### Held-out real historical scans (20 distinct books: scanner beds, placards, spreads, woodblock frames)

| Metric | `glyph-cutter` v0.2 layout | YomiToku 0.15.1 |
| --- | ---: | ---: |
| Human-confirmed inner characters retained | **100.0% (24/24)** | 66.7% (16/24) |
| Outside-book regions / boxes | **368 outside-book + 185 border/margin boxes dropped (5.8%)** | 26 regions outside the physical book |
| Mean inner-area share of scan | 58.4% (41.6% non-text excluded) | — |
| Layout speed (CPU, 4k–5.6k px scans) | 120.7 ms / page | ~1,000 ms / page (GPU) |

### Human-annotated diverse historical scans (40 pages, 40 distinct books)

```sh
uv run python benchmarks/layout_bench.py annotations \
    --annotations layout-annotations.jsonl \
    --ndl-rtmdet path/to/rtmdet.onnx
```

| System | Weights / Licence | Page IoU | Inner-Area IoU | Spread Acc | Outside-Page Lines | Outside-Inner Lines | Speed / page |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| **`glyph-cutter` v0.2.3** (`layout.py`) | 0 MB (MIT) | **0.9417** | **0.8881** | **95.0%** | **0** | **0** | **113.4 ms** (CPU) |
| **`glyph-cutter` v0.2.2** (`layout.py`) | 0 MB (MIT) | 0.9289 | 0.8680 | 95.0% | 0 | 0 | 210.7 ms (CPU) |
| **`glyph-cutter` v0.2.1** (`layout.py`) | 0 MB (MIT) | 0.9332 | 0.8399 | 90.0% | 0 | 0 | 162.8 ms (CPU) |
| **NDL-Koten-OCR-Lite (`rtmdet.onnx`)** | 40 MB (CC BY 4.0) | — | 0.8510 (line hull) | — | 32 | 50 | 359.3 ms (CPU) |

- On the first 10-page subset with YomiToku 0.15.1 included, YomiToku scored `0.7157` inner-hull IoU
  with `55` outside-page and `70` outside-inner regions at `3,880 ms/page` (GPU).
- `glyph-cutter` v0.2.3 leads NDL-Koten-OCR-Lite's 40 MB RTMDet model by **+3.7 points** (`0.8881`
  vs `0.8510`, `100%` woodblock-border accuracy) at 3.2× the CPU speed with zero extra weights.

## 2. Transcribed-line cutting (`cuts.py`)

```sh
uv run python benchmarks/cuts.py run --bench path/to/cut-bench --split test --pages 40
```

Measures character yield, precision and mean IoU when cutting lines with transcriptions.

## 3. Unlabelled box-count benchmark (`counts.py`)

```sh
uv run python benchmarks/counts.py --images-dir path/to/images --cutter segment
```

Evaluates split/merge accuracy on 268 labelled boxes across eight Kyujanggak land-register pages
(`benchmarks/data/kyujanggak.json`).
