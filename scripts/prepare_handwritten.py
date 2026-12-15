"""Build datasets/<lang>-handwritten-v1.json from the Jakubovic handwritten pages.

Usage, from the repository root:
    uv run python scripts/prepare_handwritten.py {en,cz,sk} [source-root]
(default source-root ../jakubovic_data: a folder with en/, cz/ and sk/, each holding
images/ and page/)

Copies images and PAGE XML (unchanged) from <source>/<lang>/{images,page} into
dev_data/{eng,ces,slk}_handwritten/ (ignored by Git). File names with characters outside
[A-Za-z0-9._-] (screenshots) get a sanitized name, which is also the sample ID. An image with an
EXIF orientation tag is stored with the rotation applied to its pixels, because its PAGE
coordinates and imageWidth/imageHeight refer to the upright image; engines then all see the same
upright pixels whether or not they honour EXIF.
"""

import hashlib
import json
import os
import re
import shutil
import sys
from pathlib import Path

from PIL import Image, ImageOps

LANGS = {
    "en": {
        "code": "eng",
        "name": "eng-handwritten-v1",
        "dir": "eng_handwritten",
        "what": "modern English handwriting (various writers, simple single-column layout, "
        "phone photos and scans) copying printed prose and one poem",
    },
    "cz": {
        "code": "ces",
        "name": "ces-handwritten-v1",
        "dir": "ces_handwritten",
        "what": "modern Czech handwriting (various writers, simple layout, phone photos and "
        "scans): prose, a poem, a recipe and school notes",
    },
    "sk": {
        "code": "slk",
        "name": "slk-handwritten-v1",
        "dir": "slk_handwritten",
        "what": "modern Slovak handwriting (various writers, simple layout, phone photos, scans "
        "and screenshots of handwritten study notes)",
    },
}
EXPECTED = 10

lang = sys.argv[1]
cfg = LANGS[lang]
source = Path(sys.argv[2] if len(sys.argv) > 2 else "../jakubovic_data") / lang
root = Path("dev_data") / cfg["dir"]
image_dir = root / "images"
xml_dir = root / "page"
output = Path(f"datasets/{cfg['name']}.json")

images = {p.stem: p for p in (source / "images").iterdir() if p.is_file()}
annotations = {p.stem: p for p in (source / "page").glob("*.xml")}
if images.keys() != annotations.keys():
    raise SystemExit(
        f"Missing XML for: {sorted(images.keys() - annotations.keys())}\n"
        f"Missing image for: {sorted(annotations.keys() - images.keys())}"
    )
if len(images) != EXPECTED:
    raise SystemExit(f"Expected {EXPECTED} image/XML pairs, found {len(images)}")


def sample_id(stem):
    """Sanitized ID; screenshot names become screenshot-<date>-<time>."""
    m = re.match(r"Screenshot (\d{4}-\d\d-\d\d) at (\d\d-\d\d-\d\d)", stem)
    if m:
        return f"screenshot-{m.group(1)}-{m.group(2)}"
    if re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]*", stem):
        return stem
    return re.sub(r"[^A-Za-z0-9._-]+", "_", stem).strip("_")


def checksum(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def relative(path):
    return os.path.relpath(path, output.parent)


image_dir.mkdir(parents=True, exist_ok=True)
xml_dir.mkdir(parents=True, exist_ok=True)
samples = []
for stem, src_image in sorted(images.items(), key=lambda kv: sample_id(kv[0])):
    sid = sample_id(stem)
    if len(sid) > 128 or any(s["id"] == sid for s in samples):
        raise SystemExit(f"Bad or duplicate sample ID {sid!r} from {stem!r}")
    image = image_dir / (sid + src_image.suffix.lower())
    with Image.open(src_image) as im:
        orientation = im.getexif().get(0x0112, 1)
        if orientation != 1:
            upright = ImageOps.exif_transpose(im)
            upright.save(image, quality=95, subsampling=0)
            print(f"{src_image.name}: applied EXIF orientation {orientation} -> {upright.size}")
        else:
            shutil.copyfile(src_image, image)
    gt = xml_dir / (sid + ".xml")
    shutil.copyfile(annotations[stem], gt)
    samples.append(
        {
            "id": sid,
            "image": relative(image),
            "gt": relative(gt),
            "unit": "page",
            "doc_type": "handwritten",
            "language": [cfg["code"]],
            "split": "test",
            "image_sha256": checksum(image),
            "gt_sha256": checksum(gt),
        }
    )

manifest = {
    "format": "ocrbench.dataset-manifest",
    "version": 1,
    "name": cfg["name"],
    "description": (
        f"{EXPECTED} pages of {cfg['what']}. PAGE XML transcribed using ScribbleSense and "
        "manually checked/corrected. Source: Jakubovic."
    ),
    "samples": samples,
}
output.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
print(f"Created {output} with {len(samples)} samples")
