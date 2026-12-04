"""Prepare official Meta-Album Micro archives as class folders."""
import argparse
import csv
import io
import shutil
import tempfile
import zipfile
from collections import Counter
from pathlib import Path
from urllib.request import urlopen

from PIL import Image


DATASETS = {"FNG_Micro": 44272, "TEX_ALOT_Micro": 44274}
EXTENDED_TARGETS = {
    **DATASETS,
    "PLK_Micro": 44238,
    "DOG_Micro": 44313,
    "RSICB_Micro": 44315,
    "ACT_40_Micro": 44247,
}


def prepare(root, datasets=DATASETS):
    root = Path(root).resolve()
    archives = root / "archives"
    archives.mkdir(parents=True, exist_ok=True)
    for name, dataset_id in datasets.items():
        archive = archives / f"{name}.zip"
        if not archive.exists():
            partial = archive.with_suffix(".zip.partial")
            url = f"https://openml.org/datasets/0004/{dataset_id}/{archive.name}"
            with urlopen(url, timeout=60) as response, partial.open("wb") as stream:
                shutil.copyfileobj(response, stream)
            if not zipfile.is_zipfile(partial):
                raise ValueError(f"OpenML did not return a ZIP: {url}")
            partial.replace(archive)

        with zipfile.ZipFile(archive) as source:
            labels = list(csv.DictReader(io.StringIO(
                source.read(f"{name}/labels.csv").decode("utf-8-sig"))))
            counts = Counter(row["CATEGORY"] for row in labels)
            names = [row["FILE_NAME"] for row in labels]
            expected_classes = 19 if name == "DOG_Micro" else 20
            if (len(counts) != expected_classes or set(counts.values()) != {40}
                    or len(set(names)) != len(names)):
                raise ValueError(f"Unexpected class counts or duplicate images in {archive}")
            categories = {label: f"class_{index:02}" for index, label in enumerate(sorted(counts))}
            paths = {}
            for row in labels:
                image = row["FILE_NAME"]
                if Path(image).name != image or "/" in image or "\\" in image or ":" in image:
                    raise ValueError(f"Invalid image filename: {image!r}")
                paths[Path(categories[row["CATEGORY"]]) / image] = f"{name}/images/{image}"
            destination = root / name
            if not destination.exists():
                with tempfile.TemporaryDirectory(dir=root) as staging:
                    prepared = Path(staging) / name
                    for relative, member in paths.items():
                        output = prepared / relative
                        output.parent.mkdir(parents=True, exist_ok=True)
                        with source.open(member) as image, output.open("wb") as stream:
                            shutil.copyfileobj(image, stream)
                        with Image.open(output) as image:
                            image.verify()
                    prepared.rename(destination)
            actual = {p.relative_to(destination) for p in destination.rglob("*") if p.is_file()}
            if actual != paths.keys():
                raise ValueError(f"Existing class folders do not match {archive}: {destination}")
        print(f"{name}: {len(counts)} classes, 40 images per class, OpenML {dataset_id}",
              flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", default="data/meta_album_micro")
    parser.add_argument("--six-domains", action="store_true")
    args = parser.parse_args()
    prepare(args.data_root, EXTENDED_TARGETS if args.six_domains else DATASETS)
