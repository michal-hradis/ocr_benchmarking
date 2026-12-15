# Czech handwritten paragraphs (Brno HWR): dataset and benchmark (December 2026)

A test set of 161 paragraph crops of modern Czech handwriting, and the results of local OCR presets on it. **Work in progress:** results are added as the two rounds of runs finish.

## Dataset

| Manifest | Samples | Source pages | Ref. lines | Ref. chars | Images |
|---|---:|---:|---:|---:|---|
| [`ces-brno-hwr-paragraphs-v1`](../../datasets/ces-brno-hwr-paragraphs-v1.json) | 161 | 51 | 876 | 24,654 | JPEG crops, 118×44 to 1982×2514 px (median 990×315) |

- **Content.** Each sample is one paragraph cropped from a handwritten page (test split of the Brno HWR dataset), with `unit` `paragraph`.
- **Size.** A sample has 1 to 20 reference lines (median 4) and 7 to 581 characters (median 98). There are 24 single-line samples, and 41 crops are narrower than 400 px.
- **Reference.** PAGE XML with one `TextRegion` and line-level `TextEquiv` per sample. The handwriting is copied from printed texts, and the reference is the original printed text.
- **Known reference defects.** Three lines contain U+FFFD (`�`), each counted as one character that no engine can match. This affects samples `Brno_HWR-10064_r000`, `Brno_HWR-10153_r000` and `Brno_HWR-mfq201_0000000396_r003`.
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

Pending.

## Caveats

- **Reference source.** The writers copied printed texts by hand, and the reference is the original printed text, not a transcription of an OCR output, so no PERO output is in it. Where a writer departed from the printed text (a skipped, added or misspelled word), the reference does not match the handwriting, and every engine is charged for it.
- **PERO training data.** It has not yet been confirmed that the PERO models used here were not trained on Brno HWR. The maintainer is checking this.
