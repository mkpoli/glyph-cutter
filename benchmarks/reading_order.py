"""Measure RTL order on the character boxes in a cut-bench pages.jsonl file.

Run the same script with each revision on PYTHONPATH. The page's stored unit
sequence supplies the reference. Every adjacent pair counts once, in order.
"""

import argparse
import json
from collections import Counter
from itertools import pairwise
from pathlib import Path

from glyph_cutter.schema import Box, Piece
from glyph_cutter.segment import ordered


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pages", type=Path)
    args = parser.parse_args()
    totals = Counter()
    with args.pages.open(encoding="utf-8") as pages:
        for line in pages:
            if not line.strip():
                continue
            page = json.loads(line)
            if page["split"] != "test" or len(page["units"]) < 2:
                continue
            pieces = [
                Piece(Box(**unit["box"]), "box", 1.0, (i,))
                for i, unit in enumerate(page["units"])
            ]
            indices = [p.detections[0] for p in ordered(pieces)]
            hits = sum(b == a + 1 for a, b in pairwise(indices))
            print(page["id"], hits, len(indices) - 1, sep="\t")
            totals.update(pages=1, hits=hits, pairs=len(indices) - 1)
    print("total", totals["pages"], totals["hits"], totals["pairs"], sep="\t")


if __name__ == "__main__":
    main()
