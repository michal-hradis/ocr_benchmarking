"""Build datasets/ces-brno-hwr-paragraphs-v1.json from the Brno HWR paragraph crops.

Usage, from the repository root:

    python scripts/prepare_brno_hwr.py [source]   (default ../data/brno_hwr_paragraph)

The source holds test/<id>.{jpg,xml} and test_paragraphs.json, a manifest with only id, image, gt,
unit and checksums. The images and PAGE XML are copied unchanged into dev_data/brno_hwr_paragraph/
(ignored by Git). The new manifest keeps the sample IDs, order and checksums, and adds the
language, document type and split.
"""

import hashlib
import json
import os
import shutil
import sys
from pathlib import Path

source = Path(sys.argv[1] if len(sys.argv) > 1 else "../data/brno_hwr_paragraph")
root = Path("dev_data/brno_hwr_paragraph")
output = Path("datasets/ces-brno-hwr-paragraphs-v1.json")
EXPECTED = 161

original = json.loads((source / "test_paragraphs.json").read_text(encoding="utf-8"))
if len(original["samples"]) != EXPECTED:
    raise SystemExit(f"Expected {EXPECTED} samples, found {len(original['samples'])}")


def checksum(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


samples = []
for s in original["samples"]:
    copied = {}
    for key in ("image", "gt"):
        src = source / s[key]
        dst = root / s[key]
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(src, dst)
        if checksum(dst) != s[f"{key}_sha256"]:
            raise SystemExit(f"{s['id']}: {key} checksum does not match the source manifest")
        copied[key] = os.path.relpath(dst, output.parent)
    samples.append(
        {
            "id": s["id"],
            "image": copied["image"],
            "gt": copied["gt"],
            "unit": "paragraph",
            "doc_type": "handwritten",
            "language": ["ces"],
            "split": "test",
            "image_sha256": s["image_sha256"],
            "gt_sha256": s["gt_sha256"],
        }
    )

manifest = {
    "format": "ocrbench.dataset-manifest",
    "version": 1,
    "name": "ces-brno-hwr-paragraphs-v1",
    "description": (
        f"{EXPECTED} paragraph crops (test split) of modern Czech handwriting from the Brno HWR "
        "dataset, one text region each, with line-level PAGE XML reference."
    ),
    "samples": samples,
}
output.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
print(f"Created {output} with {len(samples)} samples")
