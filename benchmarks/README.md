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

| Book | GT in inner | Inner area | Baseline P / R / F1 @0.5 | Base OutFP | Layout P / R / F1 @0.5 | Layout OutFP | YomiToku GT in regions (OutRegions) |
| --- | ---: | ---: | --- | ---: | --- | ---: | --- |
| うすゆき物語 | 100.0% | 62.0% | 0.811 / 0.911 / 0.858 | 24 | 0.824 / 0.911 / 0.865 | 10 | 100.0% (2) |
| 料理物語 | 100.0% | 63.9% | 0.681 / 0.820 / 0.744 | 6 | 0.685 / 0.819 / 0.746 | 0 | 96.1% (1) |
| 源氏物語 | 100.0% | 88.3% | 0.728 / 0.819 / 0.771 | 2 | 0.729 / 0.819 / 0.772 | 0 | 100.0% (0) |
| 物類称呼 | 99.5% | 69.7% | 0.838 / 0.929 / 0.881 | 8 | 0.842 / 0.924 / 0.881 | 1 | 99.7% (10) |
| **All** | **99.8%** | **71.0%** | **0.782 / 0.887 / 0.831** | **40** | **0.789 / 0.885 / 0.834** | **11** | **99.2% (13)** |

- `glyph-cutter` layout retains **99.8%** of ground-truth characters inside `inner_areas` while
  eliminating **29.0%** of page pixels and reducing outside-frame false positives by **72.5%**
  (`40 → 11`).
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
