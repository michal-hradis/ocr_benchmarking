# Czech handwritten paragraphs (Brno HWR): dataset and benchmark (December 2026)

A test set of 161 paragraph crops of modern Czech handwriting, and the results of 42 local OCR presets on it.

## Dataset

| Manifest | Samples | Source pages | Ref. lines | Ref. chars | Images |
|---|---:|---:|---:|---:|---|
| [`ces-brno-hwr-paragraphs-v1`](../../datasets/ces-brno-hwr-paragraphs-v1.json) | 161 | 51 | 876 | 24,654 | JPEG crops, 118×44 to 1982×2514 px (median 990×315) |

- **Content.** Each sample is one paragraph cropped from a handwritten page (test split of the Brno HWR dataset), with `unit` `paragraph`.
- **Size.** A sample has 1 to 20 reference lines (median 4) and 7 to 581 characters (median 98). There are 24 single-line samples, and 41 crops are narrower than 400 px.
- **Reference.** PAGE XML with one `TextRegion` and line-level `TextEquiv` per sample. The handwriting is copied from printed texts, and the reference is the original printed text.
- **Known reference defects.** Three lines contain U+FFFD (`�`), each counted as one character that no engine can match. This affects samples `Brno_HWR-10064_r000`, `Brno_HWR-10153_r000` and `Brno_HWR-mfq201_0000000396_r003`.
- **Lines missing from the reference.** Some crops show handwritten lines that the reference does not contain, so every engine is charged insertions for correctly read text. Two confirmed cases:
  - `Brno_HWR-10139_r003`: the image has eight lines and the reference has four.
  - `Brno_HWR-10040_r000`: three lines in the image have no reference text.

  Other crops include fragments of the neighbouring paragraphs' lines at their edges. PERO universal outputs more lines than the reference on 57 of the 161 samples, and these samples hold 1,209 of its 1,444 character errors. That count is only an upper bound for the defect, because it also includes lines that PERO split in two, which cost almost nothing.
- **Labels added.** The source manifest has only IDs, paths, `unit` and checksums. The repository manifest adds `language` `ces`, `doc_type` `handwritten` and split `test`. IDs, sample order and checksums are unchanged.

**Provenance and distribution.** Only the manifest is committed. It lists sample IDs, relative paths and SHA-256 checksums, but no images or text. The files are expected in `dev_data/brno_hwr_paragraph/` and are not distributed. The dataset's licence and attribution have not been checked here and must be cleared before the data is published anywhere.

**Preparation.**

```sh
uv run python scripts/prepare_brno_hwr.py   # optional argument: source folder, default ../data/brno_hwr_paragraph
uv run ocrbench dataset validate datasets/ces-brno-hwr-paragraphs-v1.json
```

The script copies the images and PAGE XML unchanged and checks them against the source checksums. The manifest validates with 0 errors and 0 warnings.

## Setup

Presets run locally, one after another, on one RTX 4090 GPU, in two rounds:

1. **Round 1, 18 presets expected to do well on handwriting.** These are the 15 presets of the first round on the [Jakubovic handwritten sets](https://github.com/michal-hradis/ocr_benchmarking/pull/144), plus PERO 2022 transformer, PERO 2022 CTC and LightOnOCR-3 4B grounding, which ranked in the top six there.
2. **Round 2.** All other local presets except those excluded as unsuitable for handwriting, with the same exclusions as in #144.

The metrics and code state match #144: metrics version 3 from the unmerged #140, and the uncommitted PERO engine changes (`engine_version` 2). The `pero-parsenet2022-*` presets are local and not committed.

## Results

All 42 presets ran on 2026-12-15 and 2026-12-16: round 1 (18 presets) from 22:43 to 02:26, round 2 (24 presets) from 02:27 to 06:27 CET.

**How to read the table.** Rates are in %; lower is better.

- **fCER and fWER** are the tool's micro-averaged rates over all 161 samples, with a failed or truncated sample counted as empty output.
- **Looping.** Many vision-language models looped on a few samples and wrote thousands of characters for a reference of a few dozen. On this set those few samples dominate the micro-averaged rates. For Chandra OCR 2, four such samples push its fCER to 365 %.
- **Two robust summaries** are added. Neither is an `ocrbench` metric; both were computed from the per-sample counts in `scores.json`:
  - **Capped fCER:** each sample's errors are capped at its reference length, so a runaway output counts the same as an empty one.
  - **Median sample fCER:** the median of the 161 per-sample rates.
- **Ordering.** Rows are sorted by capped fCER.
- **Samples with errors > ref.** The number of samples with more character errors than reference characters.
- **Not success:**
  - *Truncated:* the engine hit its output limit.
  - *Partial:* InfinityParser2 returned malformed layout JSON and dropped the part it could not parse. The remaining text was scored.

| Preset | fCER | fWER | Capped fCER | Median sample fCER | Samples with errors > ref. | Not success |
|---|---:|---:|---:|---:|---:|---|
| `pero-universal-2025-03-19` | 5.69 | 11.42 | 5.50 | 2.23 | 2 |  |
| `pero-parsenet2022-transformer-conf065` | 5.79 | 11.62 | 5.62 | 2.48 | 2 |  |
| `pero-parsenet2022-ctc-conf03` | 6.31 | 16.47 | 6.17 | 3.48 | 1 |  |
| `dots-mocr` | 24.48 | 58.66 | 24.02 | 21.90 | 5 | 1 truncated |
| `chandra-ocr2` | 365.37 | 948.18 | 25.02 | 29.80 | 9 | 4 truncated |
| `lightonocr3-4b-grounding` | 637.14 | 730.84 | 25.55 | 25.30 | 9 | 4 truncated |
| `hunyuanocr-text` | 25.74 | 63.44 | 25.57 | 24.41 | 2 |  |
| `olmocr2` | 115.05 | 117.22 | 26.22 | 25.93 | 4 | 1 truncated |
| `hunyuanocr` | 26.68 | 63.97 | 26.24 | 25.81 | 3 |  |
| `nemotron-parse` | 33.08 | 78.97 | 32.52 | 31.33 | 7 |  |
| `nemotron-parse-double` | 33.08 | 78.97 | 32.52 | 31.33 | 7 |  |
| `glm-ocr` | 32.97 | 76.96 | 32.65 | 31.71 | 3 |  |
| `nanonets-ocr2-3b` | 269.45 | 422.51 | 32.84 | 37.04 | 3 | 1 truncated |
| `lightonocr3-4b-plain` | 369.17 | 426.13 | 34.49 | 26.14 | 17 | 2 truncated |
| `infinityparser2` | 36.10 | 69.45 | 35.74 | 33.59 | 4 | 1 truncated, 7 partial |
| `lightonocr3-1b-grounding` | 223.67 | 271.29 | 36.98 | 35.19 | 15 | 1 truncated |
| `surya` | 37.67 | 88.07 | 37.15 | 35.09 | 5 |  |
| `lightonocr3-0.8b-grounding` | 379.00 | 503.50 | 38.46 | 37.98 | 18 | 3 truncated |
| `surya2` | 425.01 | 973.73 | 39.51 | 40.26 | 24 | 8 truncated |
| `paddleocr-vl` | 39.92 | 84.40 | 39.79 | 40.94 | 3 |  |
| `paddleocr` | 40.58 | 86.48 | 40.57 | 39.59 | 1 |  |
| `paddleocr-det8000` | 40.58 | 86.48 | 40.57 | 39.59 | 1 |  |
| `ovisocr2` | 350.54 | 495.19 | 41.14 | 41.41 | 5 | 4 truncated |
| `ppstructurev3-ocrv6` | 43.41 | 86.96 | 43.26 | 45.66 | 2 |  |
| `monkeyocrv2-b-parsing-nodewarp` | 239.33 | 321.32 | 43.65 | 42.62 | 9 | 7 truncated |
| `ppstructurev3` | 43.94 | 90.49 | 43.84 | 45.54 | 3 |  |
| `monkeyocrv2-b-parsing-dflash-nodewarp` | 204.93 | 293.33 | 44.49 | 43.31 | 8 | 6 truncated |
| `lightonocr3-0.8b-plain` | 640.47 | 690.61 | 44.89 | 39.39 | 21 | 5 truncated |
| `mineru25-pro` | 51.38 | 92.10 | 45.72 | 41.38 | 3 |  |
| `fireredocr` | 682.01 | 1100.00 | 48.30 | 44.90 | 11 | 11 truncated |
| `lightonocr3-1b-plain` | 510.99 | 880.87 | 48.85 | 37.04 | 16 | 5 truncated |
| `unlimited-ocr` | 109.13 | 156.70 | 50.72 | 52.33 | 9 |  |
| `indra-ocr` | 51.11 | 100.75 | 50.83 | 50.00 | 4 |  |
| `docling` | 59.21 | 94.08 | 59.21 | 67.92 |  |  |
| `docling-rapidocr-regions` | 59.21 | 94.08 | 59.21 | 67.92 |  |  |
| `deepseek-ocr2` | 359.03 | 586.36 | 60.01 | 60.67 | 15 | 6 truncated |
| `docling-rapidocr-fullpage` | 60.10 | 93.99 | 60.10 | 68.22 |  |  |
| `kraken-mccatmus` | 60.47 | 102.83 | 60.37 | 66.67 | 2 |  |
| `doctr` | 62.60 | 121.08 | 62.12 | 66.67 | 7 |  |
| `lightonocr` | 483.61 | 711.93 | 65.65 | 58.46 | 44 | 6 truncated |
| `tesseract-best-psm3` | 77.85 | 105.22 | 77.77 | 77.78 | 3 |  |
| `doctr-det2048` | 82.03 | 189.11 | 79.23 | 86.36 | 39 |  |

**Variants with identical output.** Three presets that change only an engine setting produced byte-identical predictions to their defaults on all 161 samples:

- `nemotron-parse-double`
- `paddleocr-det8000`
- `docling-rapidocr-regions`

**Observations.**

- **PERO leads by a wide margin.** The three PERO presets are at 5.5 to 6.2 % capped fCER, about a quarter of the best other preset. On the Czech Jakubovic pages in #144 the gap was smaller: PERO universal 2.6 % against Chandra OCR 2 at 11.8 %. Whether the PERO models saw this dataset during training is not yet confirmed (see Caveats).
- **Best vision-language models.** dots.mocr, Chandra OCR 2, LightOnOCR-3 4B grounding, HunyuanOCR (text and default) and olmOCR 2 are within about 2 points of each other, at 24 to 26 % capped fCER. Their median per-sample fCER is 22 to 30 %, so the gap to PERO is not just a few bad samples.
- **Round 2 added nothing near the top.** Its best presets are HunyuanOCR default (26.2 %), Nemotron Parse (32.5 %) and InfinityParser2 (35.7 %).
- **Looping is common.** 18 of the 39 non-PERO presets have at least one `truncated` sample. FireRed-OCR has 11, Surya 2 has 8, and MonkeyOCRv2 and LightOnOCR-2 have 6 to 7. Several presets also looped on samples that still counted as `success`, for example MinerU2.5-Pro and Unlimited-OCR. LightOnOCR-2 has 44 samples with more errors than reference characters. Most runaway samples are short crops, but some presets also looped on paragraphs of 200 to 500 characters.
- **Smaller LightOnOCR-3 models** are worse than 4B and loop more. Grounding beats plain at every size on capped fCER.
- **Shared error floor.** The worst samples are the same for almost every preset, mostly crops with lines missing from the reference (see Dataset). Part of each preset's error therefore comes from the reference.
- **Non-optimal fCER warnings.** The evaluator could not prove the flexible alignment optimal on 20 to 100 samples per preset. On this set the reported fCER is within 0.5 points of the strict ordered CER for every preset (within 0.15 points for all but Docling and Kraken), so the ranking does not depend on the unproven reordering.
- **Weakest presets.** The detection-and-recognition pipelines without a handwriting model (Docling with RapidOCR, docTR, Kraken McCATMuS, Tesseract) are at 59 to 79 % capped fCER. `doctr-det2048` is last.

## Caveats

- **Reference source.** The writers copied printed texts by hand, and the reference is the original printed text, not a transcription of an OCR output, so no PERO output is in it. Where a writer departed from the printed text (a skipped, added or misspelled word), the reference does not match the handwriting, and every engine is charged for it.
- **PERO training data.** It has not yet been confirmed that the PERO models used here were not trained on Brno HWR. The maintainer is checking this.
