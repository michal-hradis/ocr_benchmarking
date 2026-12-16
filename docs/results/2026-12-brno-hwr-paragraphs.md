# Czech handwritten paragraphs (Brno HWR): dataset and benchmark (December 2026)

A test set of 161 paragraph crops of modern Czech handwriting, and the results of local OCR presets on it. **Work in progress:** round 1 results are in; round 2 is running.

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

**Round 1 (18 presets)** ran on 2026-12-15 and 2026-12-16. Round 2 is running.

**How to read the table.** Rates are in %; lower is better.

- **fCER and fWER** are the tool's micro-averaged rates over all 161 samples, with a failed or truncated sample counted as empty output.
- **Looping.** Several vision-language models looped on a few samples and wrote thousands of characters for a reference of a few dozen. On this set those few samples dominate the micro-averaged rates. For Chandra OCR 2, four such samples push its fCER to 365 %.
- **Two robust summaries** are added. Neither is an `ocrbench` metric; both were computed from the per-sample counts in `scores.json`:
  - **Capped fCER:** each sample's errors are capped at its reference length, so a runaway output counts the same as an empty one.
  - **Median sample fCER:** the median of the 161 per-sample rates.
- **Ordering.** Rows are sorted by capped fCER.
- **Samples with errors > ref.** The number of samples with more character errors than reference characters.
- **Not success.** Samples whose status was not `success`. *Truncated* means the engine hit its output limit.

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
| `glm-ocr` | 32.97 | 76.96 | 32.65 | 31.71 | 3 |  |
| `nanonets-ocr2-3b` | 269.45 | 422.51 | 32.84 | 37.04 | 3 | 1 truncated |
| `lightonocr3-4b-plain` | 369.17 | 426.13 | 34.49 | 26.14 | 17 | 2 truncated |
| `surya2` | 425.01 | 973.73 | 39.51 | 40.26 | 24 | 8 truncated |
| `paddleocr-vl` | 39.92 | 84.40 | 39.79 | 40.94 | 3 |  |
| `paddleocr` | 40.58 | 86.48 | 40.57 | 39.59 | 1 |  |
| `mineru25-pro` | 51.38 | 92.10 | 45.72 | 41.38 | 3 |  |
| `lightonocr3-1b-plain` | 510.99 | 880.87 | 48.85 | 37.04 | 16 | 5 truncated |
| `deepseek-ocr2` | 359.03 | 586.36 | 60.01 | 60.67 | 15 | 6 truncated |
| `tesseract-best-psm3` | 77.85 | 105.22 | 77.77 | 77.78 | 3 |  |

**Observations.**

- **PERO leads by a wide margin.** The three PERO presets are at 5.5 to 6.2 % capped fCER, about a quarter of the best vision-language model. On the Czech Jakubovic pages in #144 the gap was smaller: PERO universal 2.6 % against Chandra OCR 2 at 11.8 %. Whether the PERO models saw this dataset during training is not yet confirmed (see Caveats).
- **Best vision-language models.** dots.mocr, Chandra OCR 2, LightOnOCR-3 4B grounding, HunyuanOCR text and olmOCR 2 are within about 2 points of each other, at 24 to 26 % capped fCER. Their median per-sample fCER is 22 to 30 %, so the gap to PERO is not just a few bad samples.
- **Looping.** Ten of the 15 vision-language and pipeline presets had at least one sample with more than twice as many character errors as reference characters. Surya 2 had the most such samples (12), then LightOnOCR-3 4B plain (9) and DeepSeek-OCR-2 (8). Some of these samples were `truncated` and some still counted as `success`. Most are short crops under 150 reference characters, but DeepSeek-OCR-2 and LightOnOCR-3 4B plain also looped on paragraphs of 200 to 500 characters.
- **Shared error floor.** The worst samples are the same for almost every preset, mostly crops with lines missing from the reference (see Dataset), so part of each preset's error is a property of the reference.
- **Non-optimal fCER warnings.** The evaluator could not prove the flexible alignment optimal on 20 to 49 samples per preset. On this set the reported fCER equals the strict ordered CER within 0.1 points for every preset, so the values are the ordered rates. The ranking does not depend on the unproven reordering.
- **Tesseract** (`tessdata_best`, PSM 3) is the weakest preset at 78 % capped fCER.

**Round 2.** Pending.

## Caveats

- **Reference source.** The writers copied printed texts by hand, and the reference is the original printed text, not a transcription of an OCR output, so no PERO output is in it. Where a writer departed from the printed text (a skipped, added or misspelled word), the reference does not match the handwriting, and every engine is charged for it.
- **PERO training data.** It has not yet been confirmed that the PERO models used here were not trained on Brno HWR. The maintainer is checking this.
