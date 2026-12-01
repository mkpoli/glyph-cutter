# Prior Art: Classical Book Layout Analysis and Character Cutting

This study compares `glyph-cutter` (v0.1.0) against existing document layout and historical East Asian OCR systems to design a two-stage pipeline: **page and book-border layout analysis** followed by **inner-area character cutting**.

## Summary comparison

| System | Layout stage | Text unit | Page / outside-book separation | Woodblock border (*kyōkaku* 匡郭) handling | Licence |
| --- | --- | --- | --- | --- | --- |
| **YomiToku** (Kinoshita, 2024–2025) | `PageNet` (dewarp) + `RT-DETRv2` (layout & tables) | Line (`DBNetv2`) + `PARSeq` | Optional `PageNet` perspective crop | None (modern document classes) | CC BY-NC-SA 4.0 |
| **NDL-Koten-OCR-Lite / NDLOCR-Lite** (NDL Japan) | `Cascade R-CNN` → `RTMDet` → `DEIM` / `DEIMv2` (16–17 classes) | Line + `PARSeq` | Implicit (filters non-line classes) | Partial (separates `block_pillar` / `line_main`, no explicit frame geometry) | CC BY 4.0 / MIT (varies by repo) |
| **KuroNet** (Clanuwat et al., ICDAR 2019) | None (full-page residual U-Net) | Character (joint det + cls) | None | None | MIT / CODH |
| **MTHv2 / Guji layout** (Ma et al., 2020) | Multi-task block / line / char | Line & character | Implicit | Annotates main text, commentary, illustrations; woodblock frame awareness in follow-up works | Research |
| **DocLayout-YOLO / Surya** | Single-stage YOLO / SegFormer | Block / line | None (assumes cropped PDFs) | None | AGPL / GPL / Apache |
| **`glyph-cutter` v0.1.0** | None (1024 px tiled RT-DETR) | Character (RT-DETR + lattice) | None | None | MIT (code), CC BY-SA 4.0 (weights) |
| **`glyph-cutter` target** | **Page → Book Border → Inner Area(s)** | **Character inside inner area(s)** | **Explicit (`outside` vs `page`)** | **Explicit (`border` / `gutter` vs `inner`)** | MIT |

## Key lessons from prior systems

### 1. YomiToku: global layout before local detection
YomiToku separates global structure (`RT-DETRv2` over the full page) from local text localization (`DBNetv2`). Running a local character detector on 1024 px tiles without a global page model leaves the detector blind to whether a dark stroke is a character inside the text frame, a woodblock border (*kyōkaku*), a binding thread, a colour calibration strip, or a stray mark on the scanner bed.

### 2. NDL-Koten-OCR-Lite: domain-specific classical book taxonomy
The National Diet Library's classical OCR pipeline evolved from Cascade Mask R-CNN to lightweight ONNX detectors (`RTMDet` and `DEIM`/`DEIMv2`) classifying ~17 page elements (`text_block`, `line_main`, `line_title`, `line_caption`, `line_note`, `block_rubi`, `block_pillar`, `block_table`). Filtering downstream recognition to text-bearing regions cuts false positives on marginalia, illustrations, and running headers (*hashira* / *hanshin*). However, NDL outputs line boxes rather than tight per-character crops.

### 3. Classical woodblock book anatomy (*wagasho* 和古書 / *kanseki* 漢籍)
Scanned historical East Asian books share a recurring geometric hierarchy:
1. **Outside book (`outside`)**: dark scanner bed, table surface, colour bars, rulers, adjacent leaf edges, or library slip stickers.
2. **Physical page (`page`)**: one leaf or a two-page spread (*mihiraki* 見開き) of warm/aged paper, often with a darker central binding gutter (*nodo* / *hanshin* 版心).
3. **Book border (`border`)**: carved woodblock frame lines (*kyōkaku* 匡郭, single *tanpen* 単辺 or double *sōhen* 双辺), optional column rules (*kaisen* 界線), and central fold markers (*gyobi* 魚尾 / *zōbi* 象鼻) in the *hanshin*.
4. **Inner text area (`inner`)**: the rectangular (or mildly skewed) region strictly inside the page edges and book border where main text characters sit.

### 4. KuroNet and character-level cutting
KuroNet demonstrated that cursive *kuzushiji* benefits from direct character-level localization rather than brittle projection-based line cutting. `glyph-cutter`'s RT-DETR + column-lattice segmenter follows this principle for character crops, but adding a dedicated Stage 1 layout pass (`outside → page → border → inner`) gives the character cutter the global context it currently lacks without giving up character-level precision.

## Design implications for `glyph-cutter`

1. **Fast, interpretable Stage 1 layout detector (`glyph_cutter.layout`)**:
   - Classify every page scan into explicit geometric zones: `page_box`, `border_boxes` / `frame_box`, `gutter_box` (for spreads), and `inner_areas`.
   - Start with a deterministic, zero-extra-weight computer-vision baseline (paper/background segmentation via Lab/luminance + morphological hull, long straight-line / projection analysis for *kyōkaku* borders and *hanshin* gutter, and spread splitting) that runs in <50 ms/page on CPU and handles both framed woodblock prints and unframed manuscripts.
   - Keep the `PageLayout` schema clean and model-agnostic so a learned ONNX layout detector (e.g., DEIM/RT-DETR trained on annotated page/border/inner masks) can drop into the exact same interface later.
2. **Stage 2 inner-area character cutting**:
   - Restrict or filter character detections to `inner_areas` before column chaining and lattice segmentation.
   - Measure both **layout accuracy** (outer-noise rejection, inner-character retention, border-stroke suppression) and **end-to-end character cutting** (precision, recall, F1, IoU@0.5 / IoU@0.7) on real scanned pages, comparing baseline `glyph-cutter`, layout-aware `glyph-cutter`, and external engines (YomiToku).

## References

- Clanuwat, T., Lamb, A., & Kitamoto, A. (2019). *KuroNet: Pre-Modern Japanese Kuzushiji Character Recognition with Deep Learning*. ICDAR 2019 (arXiv:1910.09433).
- Kinoshita, K. (2024–2025). *YomiToku: Document Image Analysis for Japanese*. https://github.com/kotaro-kinoshita/yomitoku
- National Diet Library of Japan (NDL). *NDL-Koten-OCR-Lite* & *NDLOCR-Lite*. https://github.com/ndl-lab/ndlkotenocr-lite
- Ma, W., Zhang, H., Jin, L., Wu, S., Wang, J., & Wang, Y. (2020). *Joint Layout Analysis, Character Detection and Recognition for Historical Document Digitization (MTHv2)*. ICFHR / Pattern Recognition.
