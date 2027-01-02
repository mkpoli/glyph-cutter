# The small network

One network of 0.5 MB that finds characters on a page, for places where the full set of 130 MB is too much, such as a browser. [Glyph Atlas](https://glyphatlas.org/en/cutter) runs it in `/cutter`. It finds boxes only; it does not read, and it does not use a transcription.

| File | What it is |
| --- | --- |
| `train.py` | the network and its training |
| `gloss.mjs` | boxes for the small type of dictionary pages |
| `export.py` | the trained network as one file, a byte a weight |
| `runtime/` | the Rust source of the 23 kB WebAssembly module that runs it |
| `find.mjs` | page in, boxes out: the two looks at a page and the choice of boxes |
| `held-out.json` | titles never trained on |

## Training

A page is a line of JSON: `gray` (a file of raw grey bytes, `w` × `h`, long side 1,536), `book`, `title`, `split` (`train`, `valid` or `test`) and `boxes` (`[x, y, w, h]`). Each file given to `train.py` is a group, and every group, book and page of a group is drawn equally often.

```sh
python train.py base 9000 codh.jsonl chinese.jsonl
python export.py base
(cd runtime && cargo build --release)
node gloss.mjs runtime/target/wasm32-unknown-unknown/release/small_net.wasm base.net headwords.jsonl dictionaries.jsonl
python train.py characters 18000 codh.jsonl chinese.jsonl dictionaries.jsonl
python export.py characters
```

The first network draws the small type on dictionary pages where only the headwords have boxes (`heads`), so it must itself be free of every held-out title.

| Group | Pages | Licence |
| --- | --- | --- |
| [『日本古典籍くずし字データセット』](https://doi.org/10.20676/00000340), ROIS-DS CODH | 720 | CC BY-SA 4.0 |
| [AncientDoc](https://huggingface.co/datasets/ByteDance/AncientDoc) and 北行日錄 of [開源古籍](https://www.openguji.com/about) | 341 | CC0; CC BY-SA 4.0 |
| 廣韻: the copy of 1169 in the [National Archives of Japan](https://www.digital.archives.go.jp/), 26 pages, and [鉅宋廣韻](https://commons.wikimedia.org/wiki/File:ZHSY000074_鉅宋廣韻五卷_(宋)陳彭年等_撰_宋乾道五年建寧府黃三八郎刻本.pdf) on Wikimedia Commons, 26 pages | 52 | Public domain |
| Headwords of dictionaries on Glyph Atlas: 玉篇, 類篇, 古今韻會舉要, 洪武正韻, 王仁昫刊謬補缺切韻, 字彙, 廣韻, 五經文字, 中原音韻 | 270 | CC BY-SA 4.0 |

The weights are CC BY-SA 4.0 after their training pages.

## Held out by title

`held-out.json` bars a title in every edition and under every number. Two copies of one work can have different numbers in a collection: 『源氏物語』 is there twice, so a split by number would train on one and count the other.

## Counts

A box counts as found when it covers a character by an IoU of 0.5 or more. No title below was trained on, and the settings in `find.mjs` were fixed before the count.

| | Pages | Characters | Found | Boxes right |
| --- | --- | --- | --- | --- |
| Japanese: 源氏物語, うすゆき物語, 料理物語, 物類称呼 | 436 | 124,196 | 93.6% | 93.4% |
| Chữ Nôm: six books | 24 | 5,273 | 98.8% | 96.0% |
| 脈經, partly marked | 20 | 571 | 92.5% | |

Of 1,163 dictionary headwords in 集韻 and 龍龕手鑑, 90.5% come out whole and 8.3% in two or more boxes, mostly characters of two halves side by side.

A page takes 0.3 to 1.4 seconds on one thread of a desktop browser. The runtime needs about 50 MB of memory for the first look and up to 155 MB for a second, closer one.
