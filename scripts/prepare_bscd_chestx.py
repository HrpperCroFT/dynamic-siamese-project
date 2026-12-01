"""Download the released 25,848-image, seven-class ChestX split.

The class/image manifest is the public ChestX test list released with the
DARA CDFSL implementation; image bytes are fetched from the public NIH S3
mirror. This avoids downloading all 112k NIH images.
"""
import argparse
import concurrent.futures
import io
import json
import threading
from collections import Counter
from pathlib import Path, PurePosixPath

try:
    import requests
    from PIL import Image
except ImportError as exc:
    raise SystemExit(
        "Install the data helpers in the project venv: "
        "python -m pip install -r requirements-data.txt"
    ) from exc


MANIFEST_URL = (
    "https://raw.githubusercontent.com/iCVTEAM/Dara/master/"
    "metadata/chestX/test.txt"
)
IMAGE_BASE_URL = "https://nih-chest-x-rays.s3.us-east-2.amazonaws.com/images_1024x1024/"
CLASS_NAMES = {
    0: "Atelectasis",
    1: "Cardiomegaly",
    2: "Effusion",
    3: "Infiltration",
    4: "Mass",
    5: "Nodule",
    6: "Pneumothorax",
}
EXPECTED_IMAGES = 25_848
_LOCAL = threading.local()


def _session():
    if not hasattr(_LOCAL, "session"):
        _LOCAL.session = requests.Session()
    return _LOCAL.session


def _parse_manifest(text):
    entries = []
    for line_number, line in enumerate(text.splitlines(), 1):
        if not line.strip():
            continue
        try:
            label, relative = line.split("$", 1)
            label = int(label)
        except (ValueError, TypeError) as exc:
            raise ValueError("Invalid ChestX manifest line {}".format(
                line_number)) from exc
        path = PurePosixPath(relative)
        if (label not in CLASS_NAMES or path.is_absolute() or ".." in path.parts
                or path.parts[0] != "images" or path.suffix.lower() != ".png"):
            raise ValueError("Unsafe or unknown ChestX manifest entry: " + line)
        entries.append((label, path.name))
    if len(entries) != EXPECTED_IMAGES or len(set(name for _, name in entries)) != EXPECTED_IMAGES:
        raise ValueError(
            "Expected {} unique ChestX rows, found {}".format(
                EXPECTED_IMAGES, len(entries)))
    return entries


def _download_one(item):
    label, filename, destination = item
    output = destination / CLASS_NAMES[label] / filename
    if output.is_file() and output.stat().st_size > 0:
        return label, filename, output.stat().st_size
    output.parent.mkdir(parents=True, exist_ok=True)
    partial = output.with_suffix(output.suffix + ".part")
    response = _session().get(IMAGE_BASE_URL + filename, timeout=(20, 120))
    response.raise_for_status()
    payload = response.content
    if not payload:
        raise IOError("Empty ChestX image response: " + filename)
    with Image.open(io.BytesIO(payload)) as image:
        image.verify()
    partial.write_bytes(payload)
    partial.replace(output)
    return label, filename, len(payload)


def prepare(destination, workers=16):
    destination = Path(destination).resolve()
    if destination.is_dir():
        existing = [p for p in destination.rglob("*.png") if p.is_file()]
        if len(existing) == EXPECTED_IMAGES:
            print("Already prepared: 7 classes, {} images".format(len(existing)))
            return
        if existing:
            print("Resuming partial ChestX preparation ({} images)".format(
                len(existing)), flush=True)

    print("Fetching released ChestX split manifest", flush=True)
    response = requests.get(MANIFEST_URL, timeout=30)
    response.raise_for_status()
    entries = _parse_manifest(response.text)
    destination.mkdir(parents=True, exist_ok=True)
    jobs = [(label, filename, destination) for label, filename in entries]
    counts = Counter()
    bytes_downloaded = 0
    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
        futures = [pool.submit(_download_one, job) for job in jobs]
        for index, future in enumerate(concurrent.futures.as_completed(futures), 1):
            label, _, size = future.result()
            counts[label] += 1
            bytes_downloaded += size
            if index % 1_000 == 0 or index == len(futures):
                print("  ChestX images: {}/{}".format(index, len(futures)),
                      flush=True)

    if sum(counts.values()) != EXPECTED_IMAGES or set(counts) != set(CLASS_NAMES):
        raise RuntimeError("ChestX count validation failed: {}".format(counts))
    manifest = {
        "source_manifest": MANIFEST_URL,
        "source_images": IMAGE_BASE_URL,
        "images": EXPECTED_IMAGES,
        "classes": {CLASS_NAMES[i]: counts[i] for i in sorted(CLASS_NAMES)},
        "downloaded_bytes": bytes_downloaded,
        "note": "Released 25,848-image, seven-class ChestX split.",
    }
    (destination.parent / "ChestX.split.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    print("Prepared ChestX: {} classes, {} images ({:.2f} GB)".format(
        len(CLASS_NAMES), EXPECTED_IMAGES, bytes_downloaded / 1e9))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", default="data/bscd_fsl/ChestX")
    parser.add_argument("--workers", type=int, default=16)
    args = parser.parse_args()
    if args.workers < 1 or args.workers > 64:
        parser.error("--workers must be in the range 1..64")
    prepare(args.output, args.workers)


if __name__ == "__main__":
    main()
