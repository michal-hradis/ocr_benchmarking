# Handwritten English, Czech and Slovak: dataset and first benchmark (December 2026)

Three small test sets of modern handwriting, and the results of 42 local OCR presets on them. Runs date from 2026-12-14.

## Datasets

| Manifest | Pages | Ref. lines | Ref. chars | Content | Images |
|---|---:|---:|---:|---|---|
| [`eng-handwritten-v1`](../../datasets/eng-handwritten-v1.json) | 10 | 184 | 9,087 | Prose copied from printed books, one poem | 4 scans, 5 phone photos, 1 PNG; 1074×1349 to 3000×4000 px |
| [`ces-handwritten-v1`](../../datasets/ces-handwritten-v1.json) | 10 | 177 | 6,979 | Prose, a poem, a recipe, school notes | 4 larger images (3000×4000 or about 2480×3300 px); 6 smaller ones at 1180×1572 px |
| [`slk-handwritten-v1`](../../datasets/slk-handwritten-v1.json) | 10 | 309 | 14,222 | Letters and notes, study notes | 2 photos at 3000×4000 px, 2 small photos, 6 small screenshots (≤ 910 px wide) of dense, coloured, partly multi-column study notes, which hold about 77 % of the characters |

All pages are by various writers and have a simple layout. The reference is PAGE XML, transcribed with ScribbleSense and then checked and corrected by hand. Every sample has `doc_type` `handwritten` and split `test`.

**Provenance and distribution.** The pages and their transcriptions come from a third party (source: Jakubovic) and were not created by this project. Only the manifests are committed. They list sample IDs (derived from the original file names), relative paths and SHA-256 checksums, but no images or text. The files are expected in `dev_data/{eng,ces,slk}_handwritten/` and are not distributed. Before the set is published anywhere, its rights and attribution have to be cleared with its creator.

**Preparation.** [`scripts/prepare_handwritten.py`](../../scripts/prepare_handwritten.py) builds the local folder and the manifest from the source folder (`<lang>/images`, `<lang>/page`):

```sh
uv run python scripts/prepare_handwritten.py en   # also cz, sk; optional 2nd argument: source root
uv run ocrbench dataset validate datasets/eng-handwritten-v1.json
```

- PAGE XML is copied unchanged.
- File names with characters outside `[A-Za-z0-9._-]` get sanitized sample IDs: `Screenshot YYYY-MM-DD at HH-MM-SS …` becomes `screenshot-YYYY-MM-DD-HH-MM-SS`.
- One English photo (`20261113_142851`) has EXIF orientation 6, and its PAGE coordinates refer to the upright image. The script stores it with the rotation applied to the pixels (JPEG quality 95, no chroma subsampling), so every engine sees the same upright image.
- All three manifests validate with 0 errors and 0 warnings. The Slovak info findings include `image-filename-differs` for the renamed screenshots and `points-out-of-bounds`.
- Line boxes drawn over all 30 pages showed that the reference covers all visible text.

## Setup

**Presets run (42).** All ran locally, one after another, on one RTX 4090 GPU:

- **PERO:** `pero-universal-2025-03-19`, plus two local presets with the 2022 universal ParseNet layout and the universal recognizers, `pero-parsenet2022-transformer-conf065` and `pero-parsenet2022-ctc-conf03`.
- **Page vision-language models:**
  - Chandra OCR 2, dots.mocr, olmOCR 2, Nanonets-OCR2-3B, GLM-OCR and Infinity-Parser2;
  - LightOnOCR-2, and LightOnOCR-3 in six presets (0.8B, 1B and 4B; plain and grounding);
  - HunyuanOCR (default and text), FireRed-OCR, OvisOCR2;
  - MonkeyOCRv2 (2 presets), Nemotron Parse (2), Unlimited-OCR, DeepSeek-OCR-2, MinerU2.5-Pro and PaddleOCR-VL 1.6.
- **Detection and recognition pipelines:** Surya 1 and 2, PaddleOCR PP-OCRv6 (2), PP-StructureV3 (2), Docling with RapidOCR (3), docTR (2), Indra OCR, Kraken with the McCATMuS HTR model, and Tesseract (`tessdata_best`, PSM 3).

**Excluded:**

- **Hosted, paid APIs:** OpenRouter and Mistral OCR.
- **Tesseract:** the other Tesseract presets and all Docling Tesseract presets. Tesseract has no handwriting model, and its PSM 3 preset scored 65 % fCER here.
- **Presets whose models are declared to be for print:**
  - Kraken `kraken`, `kraken-german-print` and `kraken-catmus-print-tiled`;
  - OCR-D/Calamari (three historical print presets);
  - PyLaia, whose only model is trained on printed 19th-century Austrian newspapers;
  - the two PERO presets with the printed NFKD recognizer.

**Metrics.** Metrics version 3 from PR #140, which is not merged yet: flexible character and word error rates (fCER and fWER), micro-averaged over the pages. On the single-column English pages, the flexible rates equal the strict ordered rates. A failed or truncated page counts as empty output (failure policy `empty-output`).

**Code state.**

- The runs and evaluations used branch `feat/flexible-split-reference-lines` at 5d86030, with uncommitted changes to the PERO engine.
- All three PERO presets therefore ran with `engine_version` 2 and image `ocrbench/engine-pero:0.7.0-81b496e-v2`, which are not on `main`.
- The two `pero-parsenet2022-*` presets exist only locally and are not part of this PR.
- `pero-universal-2025-03-19` uses the same model bundles as the `main` preset.

**Chandra OCR 2 on English.** It first failed because its weights were not in the cache. It was rerun after `make chandra-ocr2-model`, and the scores use the successful attempt.

## Results

The table gives rates in %; lower is better. Rows are sorted by the mean fCER across the three languages. The last column counts pages whose status was not `success`:

- **Truncated:** the engine hit its output limit, usually while repeating text.
- **Partial:** no text was scored.

| Preset | en fCER | en fWER | cs fCER | cs fWER | sk fCER | sk fWER | Mean fCER | Not success |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| `pero-parsenet2022-transformer-conf065` | 1.46 | 6.24 | 1.59 | 6.61 | 6.35 | 19.14 | 3.14 |  |
| `pero-universal-2025-03-19` | 1.83 | 8.08 | 2.60 | 8.95 | 5.93 | 19.72 | 3.45 |  |
| `pero-parsenet2022-ctc-conf03` | 2.84 | 13.80 | 2.50 | 10.79 | 8.31 | 28.49 | 4.55 |  |
| `chandra-ocr2` | 2.10 | 7.16 | 11.77 | 33.61 | 9.84 | 29.50 | 7.90 |  |
| `dots-mocr` | 1.29 | 5.52 | 12.77 | 37.96 | 13.46 | 41.08 | 9.17 |  |
| `lightonocr3-4b-grounding` | 1.33 | 6.44 | 13.51 | 36.29 | 15.17 | 37.05 | 10.00 |  |
| `olmocr2` | 2.06 | 8.41 | 17.15 | 43.23 | 12.82 | 37.05 | 10.68 |  |
| `lightonocr3-4b-plain` | 1.45 | 6.83 | 14.32 | 38.04 | 16.77 | 39.49 | 10.85 |  |
| `nemotron-parse` | 2.67 | 10.05 | 18.74 | 57.02 | 15.22 | 51.24 | 12.21 |  |
| `nemotron-parse-double` | 2.67 | 10.05 | 18.74 | 57.02 | 15.22 | 51.24 | 12.21 |  |
| `lightonocr3-1b-grounding` | 1.93 | 6.11 | 21.45 | 51.25 | 13.32 | 40.83 | 12.23 |  |
| `lightonocr3-0.8b-grounding` | 1.68 | 7.42 | 17.98 | 48.08 | 18.67 | 50.44 | 12.78 |  |
| `nanonets-ocr2-3b` | 3.44 | 8.28 | 17.02 | 42.39 | 19.46 | 47.59 | 13.31 |  |
| `surya2` | 3.53 | 9.86 | 18.56 | 50.84 | 19.33 | 49.73 | 13.81 |  |
| `hunyuanocr-text` | 3.73 | 10.78 | 17.79 | 51.51 | 21.47 | 55.94 | 14.33 |  |
| `glm-ocr` | 1.95 | 8.02 | 20.56 | 59.95 | 20.53 | 60.64 | 14.34 |  |
| `lightonocr3-1b-plain` | 12.06 | 17.15 | 15.87 | 48.16 | 15.48 | 42.47 | 14.47 |  |
| `hunyuanocr` | 4.20 | 11.30 | 18.04 | 51.92 | 21.21 | 55.10 | 14.49 |  |
| `lightonocr3-0.8b-plain` | 8.06 | 13.60 | 17.71 | 48.66 | 20.77 | 51.07 | 15.51 |  |
| `infinityparser2` | 1.86 | 6.70 | 16.38 | 44.06 | 34.91 | 57.20 | 17.72 | sk: 2 partial |
| `surya` | 12.88 | 29.17 | 23.34 | 65.97 | 17.58 | 53.84 | 17.93 |  |
| `paddleocr-vl` | 3.24 | 11.37 | 30.59 | 72.49 | 25.30 | 65.67 | 19.71 |  |
| `unlimited-ocr` | 6.25 | 14.52 | 34.73 | 78.93 | 25.91 | 65.97 | 22.30 |  |
| `paddleocr` | 32.63 | 52.37 | 32.31 | 79.10 | 30.59 | 78.01 | 31.84 |  |
| `paddleocr-det8000` | 32.63 | 52.37 | 32.31 | 79.10 | 30.59 | 78.01 | 31.84 |  |
| `kraken-mccatmus` | 24.80 | 76.08 | 40.93 | 91.14 | 43.50 | 90.64 | 36.41 |  |
| `indra-ocr` | 29.17 | 48.88 | 47.99 | 84.87 | 35.71 | 78.89 | 37.62 |  |
| `ppstructurev3-ocrv6` | 29.78 | 51.05 | 35.54 | 79.52 | 49.53 | 84.01 | 38.28 |  |
| `doctr` | 34.93 | 79.89 | 46.05 | 93.14 | 38.55 | 87.96 | 39.84 |  |
| `docling-rapidocr-fullpage` | 31.07 | 64.59 | 44.09 | 85.87 | 47.66 | 87.91 | 40.94 |  |
| `doctr-det2048` | 37.69 | 88.90 | 48.49 | 102.09 | 37.19 | 89.17 | 41.12 |  |
| `docling` | 36.00 | 67.15 | 43.49 | 85.45 | 47.56 | 87.41 | 42.35 |  |
| `docling-rapidocr-regions` | 36.00 | 67.15 | 43.49 | 85.45 | 47.56 | 87.41 | 42.35 |  |
| `ppstructurev3` | 36.19 | 58.94 | 43.03 | 85.12 | 53.73 | 88.17 | 44.32 |  |
| `tesseract-best-psm3` | 64.64 | 105.65 | 70.70 | 120.07 | 64.36 | 95.22 | 66.57 |  |
| `deepseek-ocr2` | 15.48 | 27.53 | 235.09 | 417.31 | 24.33 | 58.71 | 91.63 | cs: 1 truncated |
| `ovisocr2` | 3.08 | 10.32 | 27.03 | 68.90 | 257.99 | 271.63 | 96.03 | sk: 1 truncated |
| `mineru25-pro` | 11.31 | 26.15 | 256.11 | 249.50 | 21.27 | 60.64 | 96.23 | cs: 1 truncated |
| `monkeyocrv2-b-parsing-dflash-nodewarp` | 5.94 | 16.36 | 131.61 | 276.09 | 172.88 | 141.63 | 103.48 | cs: 1 truncated, sk: 2 truncated |
| `monkeyocrv2-b-parsing-nodewarp` | 5.51 | 16.03 | 131.30 | 275.92 | 213.21 | 200.38 | 116.68 | cs: 1 truncated, sk: 2 truncated |
| `lightonocr` | 4.45 | 9.40 | 21.88 | 58.28 | 470.70 | 431.56 | 165.68 | sk: 3 truncated |
| `fireredocr` | 2.52 | 9.07 | 449.86 | 495.74 | 261.36 | 286.15 | 237.91 | cs: 2 truncated, sk: 3 truncated |


**Variants with identical scores.** Three presets that change only an engine setting gave exactly the same scores as their defaults on these pages:

- `nemotron-parse-double`
- `paddleocr-det8000`
- `docling-rapidocr-regions`

### Per page: fCER of the five best presets

The five are the two best PERO presets, the best vision-language model on Czech and Slovak (Chandra OCR 2), and the two best vision-language models on English (dots.mocr and LightOnOCR-3 4B grounding).

### English

| Page | Ref. chars | PERO 2022 transformer | PERO universal | Chandra 2 | dots.mocr | LightOnOCR-3 4B grounding |
|---|---:|---:|---:|---:|---:|---:|
| `20261113_142851` | 1280 | 1.2 | 1.3 | 1.2 | 1.0 | 0.9 |
| `907301003_1655829052680163_…` | 965 | 1.6 | 2.4 | 4.9 | 2.6 | 3.0 |
| `915059250_3013953775624544_…` | 476 | 7.4 | 8.0 | 6.1 | 3.6 | 3.4 |
| `918196277_1141081461669914_…` | 903 | 0.7 | 0.7 | 0.8 | 0.6 | 0.4 |
| `919343315_1815401543078015_…` | 925 | 2.2 | 3.0 | 4.0 | 1.7 | 1.9 |
| `919998768_1400772078803771_…` | 875 | 2.5 | 2.1 | 2.5 | 1.7 | 1.4 |
| `IWwV0Jbx` | 972 | 0.5 | 0.7 | 0.4 | 0.2 | 0.2 |
| `NjP4RvKL` | 871 | 1.3 | 2.1 | 1.3 | 0.9 | 1.1 |
| `g4hRVF5y` | 822 | 0.4 | 0.6 | 1.5 | 1.0 | 1.3 |
| `lB3TXWv1` | 998 | 0.1 | 0.6 | 0.7 | 0.8 | 0.8 |

### Czech

| Page | Ref. chars | PERO 2022 transformer | PERO universal | Chandra 2 | dots.mocr | LightOnOCR-3 4B grounding |
|---|---:|---:|---:|---:|---:|---:|
| `5lp6qDm_` | 1215 | 0.6 | 0.5 | 5.3 | 5.1 | 6.6 |
| `900630307_29850784524527478…` | 256 | 0.0 | 0.8 | 24.6 | 24.2 | 26.2 |
| `906071038_1452185080448832_…` | 717 | 0.8 | 1.0 | 11.9 | 13.9 | 17.6 |
| `907401167_1693172652424067_…` | 527 | 3.8 | 10.6 | 14.2 | 14.2 | 13.5 |
| `910868613_1006516149171935_…` | 569 | 2.3 | 5.1 | 17.9 | 21.8 | 20.7 |
| `910879123_996261296414274_1…` | 792 | 2.8 | 3.8 | 25.5 | 24.6 | 27.3 |
| `912467944_4519954021653735_…` | 939 | 1.9 | 2.3 | 14.0 | 16.4 | 17.3 |
| `913028287_2330148351112178_…` | 285 | 5.6 | 6.0 | 7.7 | 19.3 | 11.6 |
| `913924334_29267096229599287…` | 1001 | 1.1 | 1.3 | 3.8 | 3.7 | 3.2 |
| `WVu0exI4` | 855 | 0.1 | 0.5 | 7.0 | 5.8 | 7.3 |

### Slovak

| Page | Ref. chars | PERO 2022 transformer | PERO universal | Chandra 2 | dots.mocr | LightOnOCR-3 4B grounding |
|---|---:|---:|---:|---:|---:|---:|
| `910229213_1135654669357632_…` | 986 | 9.1 | 10.8 | 22.2 | 25.7 | 38.2 |
| `916021384_1124518330294633_…` | 629 | 2.2 | 3.3 | 15.7 | 18.0 | 19.7 |
| `fdxMMLwl` | 685 | 1.5 | 2.2 | 6.1 | 7.9 | 7.6 |
| `ow75eEKj` | 954 | 1.2 | 1.6 | 6.5 | 7.5 | 6.5 |
| `screenshot-2026-11-18-17-57-12` | 2154 | 3.7 | 9.7 | 11.8 | 14.9 | 22.7 |
| `screenshot-2026-11-18-17-58-04` | 2078 | 4.4 | 4.6 | 7.0 | 7.7 | 8.4 |
| `screenshot-2026-11-18-17-58-39` | 1868 | 4.5 | 4.2 | 8.3 | 11.2 | 11.7 |
| `screenshot-2026-11-18-17-59-08` | 859 | 4.7 | 3.3 | 7.1 | 13.7 | 10.1 |
| `screenshot-2026-11-19-16-52-14` | 2397 | 9.0 | 5.2 | 5.3 | 15.2 | 12.9 |
| `screenshot-2026-11-19-16-54-27` | 1910 | 15.0 | 8.9 | 13.8 | 15.1 | 16.1 |

## Observations

- **English.** Many engines are good:
  - eleven presets are at or below 2.1 % fCER;
  - dots.mocr is best, at 1.29 % fCER and 5.52 % fWER;
  - LightOnOCR-3 4B grounding (1.33 %) and PERO 2022 transformer (1.46 %) follow.
- **Czech and Slovak: PERO is far ahead.**
  - `pero-parsenet2022-transformer-conf065` gets 1.6 % in Czech and 6.4 % in Slovak, and `pero-universal-2025-03-19` 2.6 % and 5.9 %.
  - The best vision-language model, Chandra OCR 2, gets 11.8 % and 9.8 %.
  - dots.mocr, olmOCR 2 and the LightOnOCR-3 4B presets get 13–17 %.
  - The PERO 2022 transformer preset beats PERO universal on 9 of 10 Czech pages, but is worse on four Slovak screenshots.
- **Diacritics explain little of the gap.** An ad hoc check removed the accents from both sides before scoring, on the first 15 presets.
  - The vision models' Czech and Slovak error dropped by only 1.5–3 points, for example Chandra on Czech from 11.8 % to 9.9 % and dots.mocr from 12.8 % to 10.1 %.
  - PERO universal changed by at most 0.5 points.
  - What remains are misread words.
- **Hardest Slovak pages.** The small Slovak photo `910229213…` is the hardest page for Chandra OCR 2, dots.mocr and LightOnOCR-3 4B grounding. For the PERO presets, two screenshots are as hard or harder: PERO 2022 transformer gets 15.0 % on `screenshot-2026-11-19-16-54-27`.
- **Text repetition (looping) on Czech and Slovak.**

  | Preset | Truncated pages | Mean fCER | fCER without the truncated pages |
  |---|---|---:|---|
  | FireRed-OCR | 5 (cs and sk) | 238 % | cs 26.7 %, sk 21.3 % |
  | LightOnOCR-2 | 3 (sk screenshots) | 166 % | sk 32.6 % |
  | MonkeyOCRv2 (`nodewarp`; `dflash` is similar) | 3 (cs and sk) | 103–117 % | cs 22.5 %, sk 32.0 % |
  | OvisOCR2 | 1 (sk) | 96 % | sk 25.7 % |
  | DeepSeek-OCR-2 | 1 (cs) | 92 % | cs 160 % |
  | MinerU2.5-Pro | 1 (cs) | 96 % | cs 33.2 % |

  - Single pages reach 400–3,700 % fCER.
  - DeepSeek-OCR-2 still reaches 640 % on a Czech page that it did not truncate.
  - In English, `lightonocr3-1b-plain` looped on the poem page (`915059250…`), with 897 insertions and 192 % fCER.
- **Infinity-Parser2.** It returned no scorable text for two Slovak pages, and its Slovak fCER (34.9 %) mostly reflects that.
- **Detection and recognition pipelines without a handwriting model are far behind.** PaddleOCR PP-OCRv6, PP-StructureV3, Docling with RapidOCR, docTR, Indra OCR and Kraken McCATMuS are at about 25–55 % fCER, and Tesseract at about 65 %.

## Caveats

- **Possible bias towards PERO.** The references were pre-transcribed with ScribbleSense and then corrected.
  - If ScribbleSense pre-transcribes with PERO models, any PERO error the annotators did not catch counts as correct for PERO only.
  - Czech pages with 0.0–0.6 % fCER for the PERO presets fit that pattern, but do not prove it.
  - Which model ScribbleSense uses has not been checked. Until it is, read PERO's lead on Czech and Slovak as an upper bound.
- **Small sample.** There are 10 pages per language, and six of the Slovak pages are screenshots of one kind of document. Differences of about a point between presets are not meaningful.
- **No hosted models.** Hosted models (Gemini, Claude, GPT, Mistral OCR) were not evaluated.
