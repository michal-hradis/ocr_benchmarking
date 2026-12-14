# Handwritten English, Czech and Slovak: dataset and first benchmark (December 2026)

Three small test sets of modern handwriting, and the results of 15 local OCR presets on them. Runs date from 2026-12-14.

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

- **Engines.** 15 local presets ran on one RTX 4090 GPU: PERO, Chandra OCR 2, dots.mocr, olmOCR 2, LightOnOCR-3 (1B and 4B, plain), Nanonets-OCR2-3B, Surya 2, HunyuanOCR, GLM-OCR, PaddleOCR-VL 1.6, PaddleOCR PP-OCRv6, Tesseract (`tessdata_best`, PSM 3), DeepSeek-OCR-2 and MinerU2.5-Pro.
- **No paid APIs.** Hosted APIs were not run.
- **Metrics.** Metrics version 3, from PR #140 (unmerged): flexible character and word error rates (fCER and fWER), micro-averaged over the pages. On the single-column English pages, flexible and strict ordered rates are identical.
- **Code state.** The runs used branch `feat/flexible-split-reference-lines` at 5d86030, plus uncommitted changes to the PERO engine. Because of those changes, `pero-universal-2025-03-19` ran as `engine_version` 2 with image `ocrbench/engine-pero:0.7.0-81b496e-v2`, which is not on `main`. Its model bundles are the same as in the `main` preset.
- **Chandra OCR 2 on English.** It first failed because its weights were not in the cache. It was re-run after `make chandra-ocr2-model`, and the scores use the successful attempt.

## Results

Rates are in %, lower is better. Rows are sorted by the mean fCER across the three languages.

| Preset | en fCER | en fWER | cs fCER | cs fWER | sk fCER | sk fWER | mean fCER |
|---|---:|---:|---:|---:|---:|---:|---:|
| `pero-universal-2025-03-19` | 1.83 | 8.08 | 2.60 | 8.95 | 5.93 | 19.72 | 3.45 |
| `chandra-ocr2` | 2.10 | 7.16 | 11.77 | 33.61 | 9.84 | 29.50 | 7.90 |
| `dots-mocr` | 1.29 | 5.52 | 12.77 | 37.96 | 13.46 | 41.08 | 9.17 |
| `olmocr2` | 2.06 | 8.41 | 17.15 | 43.23 | 12.82 | 37.05 | 10.68 |
| `lightonocr3-4b-plain` | 1.45 | 6.83 | 14.32 | 38.04 | 16.77 | 39.49 | 10.85 |
| `nanonets-ocr2-3b` | 3.44 | 8.28 | 17.02 | 42.39 | 19.46 | 47.59 | 13.31 |
| `surya2` | 3.53 | 9.86 | 18.56 | 50.84 | 19.33 | 49.73 | 13.81 |
| `hunyuanocr-text` | 3.73 | 10.78 | 17.79 | 51.51 | 21.47 | 55.94 | 14.33 |
| `glm-ocr` | 1.95 | 8.02 | 20.56 | 59.95 | 20.53 | 60.64 | 14.34 |
| `lightonocr3-1b-plain` | 12.06 | 17.15 | 15.87 | 48.16 | 15.48 | 42.47 | 14.47 |
| `paddleocr-vl` | 3.24 | 11.37 | 30.59 | 72.49 | 25.30 | 65.67 | 19.71 |
| `paddleocr` | 32.63 | 52.37 | 32.31 | 79.10 | 30.59 | 78.01 | 31.84 |
| `tesseract-best-psm3` | 64.64 | 105.65 | 70.70 | 120.07 | 64.36 | 95.22 | 66.57 |
| `deepseek-ocr2` | 15.48 | 27.53 | 235.09 | 417.31 | 24.33 | 58.71 | 91.63 |
| `mineru25-pro` | 11.31 | 26.15 | 256.11 | 249.50 | 21.27 | 60.64 | 96.23 |

Every preset produced output for all 30 pages. On one Czech page each, `deepseek-ocr2` and `mineru25-pro` hit the output limit (`truncated`) while repeating text.

### Per page: fCER of the five best presets

### English

| Page | Ref. chars | PERO | Chandra 2 | dots.mocr | LightOnOCR-3 4B | olmOCR 2 |
|---|---:|---:|---:|---:|---:|---:|
| `20261113_142851` | 1280 | 1.3 | 1.2 | 1.0 | 0.8 | 1.2 |
| `907301003_1655829052680163_…` | 965 | 2.4 | 4.9 | 2.6 | 3.9 | 5.2 |
| `915059250_3013953775624544_…` | 476 | 8.0 | 6.1 | 3.6 | 3.6 | 5.0 |
| `918196277_1141081461669914_…` | 903 | 0.7 | 0.8 | 0.6 | 0.4 | 0.4 |
| `919343315_1815401543078015_…` | 925 | 3.0 | 4.0 | 1.7 | 2.2 | 3.7 |
| `919998768_1400772078803771_…` | 875 | 2.1 | 2.5 | 1.7 | 1.4 | 1.6 |
| `IWwV0Jbx` | 972 | 0.7 | 0.4 | 0.2 | 0.3 | 0.3 |
| `NjP4RvKL` | 871 | 2.1 | 1.3 | 0.9 | 1.4 | 1.1 |
| `g4hRVF5y` | 822 | 0.6 | 1.5 | 1.0 | 1.3 | 2.4 |
| `lB3TXWv1` | 998 | 0.6 | 0.7 | 0.8 | 0.5 | 1.3 |

### Czech

| Page | Ref. chars | PERO | Chandra 2 | dots.mocr | LightOnOCR-3 4B | olmOCR 2 |
|---|---:|---:|---:|---:|---:|---:|
| `5lp6qDm_` | 1215 | 0.5 | 5.3 | 5.1 | 6.0 | 11.7 |
| `900630307_29850784524527478…` | 256 | 0.8 | 24.6 | 24.2 | 27.3 | 28.5 |
| `906071038_1452185080448832_…` | 717 | 1.0 | 11.9 | 13.9 | 17.7 | 19.7 |
| `907401167_1693172652424067_…` | 527 | 10.6 | 14.2 | 14.2 | 12.5 | 19.4 |
| `910868613_1006516149171935_…` | 569 | 5.1 | 17.9 | 21.8 | 28.8 | 25.5 |
| `910879123_996261296414274_1…` | 792 | 3.8 | 25.5 | 24.6 | 26.8 | 29.4 |
| `912467944_4519954021653735_…` | 939 | 2.3 | 14.0 | 16.4 | 17.0 | 20.9 |
| `913028287_2330148351112178_…` | 285 | 6.0 | 7.7 | 19.3 | 12.6 | 13.7 |
| `913924334_29267096229599287…` | 1001 | 1.3 | 3.8 | 3.7 | 4.7 | 4.5 |
| `WVu0exI4` | 855 | 0.5 | 7.0 | 5.8 | 8.2 | 13.0 |

### Slovak

| Page | Ref. chars | PERO | Chandra 2 | dots.mocr | LightOnOCR-3 4B | olmOCR 2 |
|---|---:|---:|---:|---:|---:|---:|
| `910229213_1135654669357632_…` | 986 | 10.8 | 22.2 | 25.7 | 40.5 | 36.3 |
| `916021384_1124518330294633_…` | 629 | 3.3 | 15.7 | 18.0 | 64.9 | 25.4 |
| `fdxMMLwl` | 685 | 2.2 | 6.1 | 7.9 | 8.5 | 11.1 |
| `ow75eEKj` | 954 | 1.6 | 6.5 | 7.5 | 5.6 | 9.7 |
| `screenshot-2026-11-18-17-57-12` | 2154 | 9.7 | 11.8 | 14.9 | 21.0 | 14.7 |
| `screenshot-2026-11-18-17-58-04` | 2078 | 4.6 | 7.0 | 7.7 | 8.6 | 11.0 |
| `screenshot-2026-11-18-17-58-39` | 1868 | 4.2 | 8.3 | 11.2 | 10.4 | 8.1 |
| `screenshot-2026-11-18-17-59-08` | 859 | 3.3 | 7.1 | 13.7 | 9.2 | 9.5 |
| `screenshot-2026-11-19-16-52-14` | 2397 | 5.2 | 5.3 | 15.2 | 12.6 | 9.0 |
| `screenshot-2026-11-19-16-54-27` | 1910 | 8.9 | 13.8 | 15.1 | 16.2 | 9.4 |

## Observations

- **English.** Five vision-language models and PERO all have at most 2.1 % fCER. dots.mocr is best, at 1.3 % fCER and 5.5 % fWER.
- **Czech and Slovak.** PERO is far ahead, at 2.6 % (cs) and 5.9 % (sk). The best vision-language model, Chandra OCR 2, gets 11.8 % and 9.8 %; dots.mocr, olmOCR 2 and LightOnOCR-3 4B get 13–17 %.
- **Diacritics explain little of the gap.** In an ad hoc check, accents were removed from both sides before scoring. The vision models' cs/sk error dropped by only 1.5–3 points, for example Chandra on Czech from 11.8 % to 9.9 %, and dots.mocr from 12.8 % to 10.1 %. PERO changed by at most 0.5 points. The remaining errors are misread words.
- **Hardest Slovak pages.** The small Slovak photo `910229213…` is the hardest page for every one of the five best engines. The other small photo, `916021384…`, is the second hardest for the four vision-language models. The dense screenshots are moderate: 3–10 % for PERO and 5–21 % for the vision models.
- **Text repetition (looping).**
  - `deepseek-ocr2` reached 640 % and 735 % fCER on Czech pages `5lp6qDm_` and `912467944…`.
  - `mineru25-pro` reached 1,732 % on `912467944…`.
  - `lightonocr3-1b-plain` looped on the English poem page (`915059250…`), with 897 insertions and 192 % fCER.
  - These single pages dominate the micro averages of those presets.
- **Weak engines.** PaddleOCR PP-OCRv6 (about 32 % fCER) and Tesseract (about 65 %) are far behind.

## Caveats

- **Possible bias towards PERO.** The references were pre-transcribed with ScribbleSense and then corrected. If ScribbleSense pre-transcribes with PERO models, any PERO error the annotators did not catch counts as correct for PERO only. PERO's 0.5 % on two Czech pages fits that pattern, but does not prove it. Which model ScribbleSense uses has not been checked. Until it is, PERO's lead on cs and sk should be read as an upper bound.
- **Small sample.** 10 pages per language, and in Slovak 6 screenshots of one kind of document. Differences of about a point between presets are not meaningful.
- **No hosted models.** Hosted models (Gemini, Claude, GPT, Mistral OCR) were not evaluated.
