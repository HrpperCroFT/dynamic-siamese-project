"""Download the official ISIC 2018 Task 3 train data and arrange its classes."""
import argparse
import csv
import shutil
import zipfile
from pathlib import Path, PurePosixPath

try:
    import requests
except ImportError as exc:
    raise SystemExit(
        "Install the data helpers in the project venv: "
        "python -m pip install -r requirements-data.txt"
    ) from exc


BASE_URL = "https://isic-archive.s3.amazonaws.com/challenges/2018/"
ARCHIVES = {
    "images": "ISIC2018_Task3_Training_Input.zip",
    "labels": "ISIC2018_Task3_Training_GroundTruth.zip",
}
LABELS = ("MEL", "NV", "BCC", "AKIEC", "BKL", "DF", "VASC")
EXPECTED_IMAGES = 10_015


def _download(url, destination):
    destination = Path(destination)
    if destination.is_file() and zipfile.is_zipfile(destination):
        return
    destination.parent.mkdir(parents=True, exist_ok=True)
    partial = destination.with_suffix(destination.suffix + ".part")
    offset = partial.stat().st_size if partial.exists() else 0
    headers = {"Range": "bytes={}-".format(offset)} if offset else {}
    with requests.get(url, headers=headers, stream=True, timeout=60) as response:
        response.raise_for_status()
        append = offset > 0 and response.status_code == 206
        if offset and not append:
            offset = 0
        total = int(response.headers.get("Content-Length", 0)) + offset
        mode = "ab" if append else "wb"
        downloaded = offset
        with partial.open(mode) as stream:
            for chunk in response.iter_content(chunk_size=1024 * 1024):
                if chunk:
                    stream.write(chunk)
                    downloaded += len(chunk)
                    if downloaded % (100 * 1024 * 1024) < len(chunk):
                        print("  {}: {:.0f}/{:.0f} MB".format(
                            destination.name, downloaded / 1e6, total / 1e6),
                            flush=True)
    if total and downloaded != total:
        raise IOError("Incomplete download: {} of {} bytes".format(
            downloaded, total))
    if not zipfile.is_zipfile(partial):
        raise IOError("Downloaded file is not a valid zip: {}".format(partial))
    partial.replace(destination)


def _read_labels(label_archive):
    with zipfile.ZipFile(label_archive) as archive:
        csv_names = [name for name in archive.namelist()
                     if name.lower().endswith(".csv")]
        if len(csv_names) != 1:
            raise ValueError("Expected one label CSV in the ISIC archive")
        with archive.open(csv_names[0]) as binary:
            text = (line.decode("utf-8-sig") for line in binary)
            reader = csv.DictReader(text)
            rows = {}
            for row in reader:
                image_id = row.get("image") or row.get("image_id")
                positives = [name for name in LABELS
                             if float(row.get(name, "0") or 0) == 1.0]
                if not image_id or len(positives) != 1:
                    raise ValueError("Unexpected ISIC training label row")
                rows[image_id + ".jpg"] = positives[0]
    if len(rows) != EXPECTED_IMAGES:
        raise ValueError("Expected {} ISIC labels; found {}".format(
            EXPECTED_IMAGES, len(rows)))
    return rows


def prepare(root):
    root = Path(root).resolve()
    archives_dir = root / "archives"
    for name, filename in ARCHIVES.items():
        print("Checking/downloading official ISIC {} archive".format(name),
              flush=True)
        _download(BASE_URL + filename, archives_dir / filename)
    labels = _read_labels(archives_dir / ARCHIVES["labels"])

    destination = root / "ISIC"
    if destination.is_dir() and any(destination.iterdir()):
        existing = sum(1 for path in destination.rglob("*.jpg") if path.is_file())
        if existing == EXPECTED_IMAGES:
            print("Already prepared: {} ISIC images".format(existing))
            return
        raise FileExistsError(
            "ISIC destination is non-empty but incomplete; move it aside "
            "before retrying: {}".format(destination)
        )
    destination.mkdir(parents=True, exist_ok=True)
    copied = 0
    with zipfile.ZipFile(archives_dir / ARCHIVES["images"]) as archive:
        candidates = [name for name in archive.namelist()
                      if PurePosixPath(name).suffix.lower() in (".jpg", ".jpeg")]
        for name in candidates:
            member = PurePosixPath(name)
            if member.is_absolute() or ".." in member.parts:
                raise ValueError("Unsafe path in ISIC archive: " + name)
            basename = member.name
            label = labels.get(basename)
            if not label:
                continue
            output = destination / label / basename
            output.parent.mkdir(parents=True, exist_ok=True)
            with archive.open(name) as source, output.open("wb") as target:
                shutil.copyfileobj(source, target)
            copied += 1
    if copied != EXPECTED_IMAGES:
        raise RuntimeError("Expected {} ISIC images; prepared {}".format(
            EXPECTED_IMAGES, copied))
    print("Prepared ISIC: 7 classes, {} images".format(copied))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", default="data/bscd_fsl")
    args = parser.parse_args()
    prepare(args.data_root)


if __name__ == "__main__":
    main()
