"""Prepare a fixed-size stratified CropDisease folder from public PlantVillage data.

The public PlantVillage mirror contains all RGB classes but not the original
BSCD-FSL image-list split. This script therefore creates a deterministic,
class-stratified 43,456-image subset and records the sampling seed in metadata.
"""
import argparse
import json
import random
import shutil
import zipfile
from collections import defaultdict
from pathlib import Path, PurePosixPath


EXPECTED_CLASSES = 38
EXPECTED_IMAGES = 43_456
SPLIT_SEED = 20261125
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png"}


def _allocation(counts, total):
    """Allocate exactly total examples in proportion to class sizes."""
    n_all = sum(counts.values())
    exact = {name: count * total / n_all for name, count in counts.items()}
    result = {name: int(value) for name, value in exact.items()}
    remaining = total - sum(result.values())
    order = sorted(counts, key=lambda name: (-(exact[name] - result[name]), name))
    for name in order[:remaining]:
        result[name] += 1
    return result


def prepare(archive_path, destination, seed=SPLIT_SEED):
    archive_path = Path(archive_path).resolve()
    destination = Path(destination).resolve()
    if not archive_path.is_file() or not zipfile.is_zipfile(archive_path):
        raise FileNotFoundError("PlantVillage archive is missing or invalid: {}".format(
            archive_path))
    if destination.exists() and any(destination.iterdir()):
        images = [p for p in destination.rglob("*")
                  if p.is_file() and p.suffix.lower() in IMAGE_SUFFIXES]
        classes = [p for p in destination.iterdir() if p.is_dir()]
        if len(images) == EXPECTED_IMAGES and len(classes) == EXPECTED_CLASSES:
            print("Already prepared: {} classes, {} images".format(
                len(classes), len(images)))
            return
        raise FileExistsError(
            "CropDisease destination is non-empty but incomplete; move it "
            "aside before retrying: {}".format(destination))

    with zipfile.ZipFile(archive_path) as archive:
        members = defaultdict(list)
        for name in archive.namelist():
            member = PurePosixPath(name)
            if (len(member.parts) == 4 and member.parts[:2] == ("raw", "color")
                    and member.suffix.lower() in IMAGE_SUFFIXES):
                if member.is_absolute() or ".." in member.parts:
                    raise ValueError("Unsafe path in PlantVillage archive: " + name)
                members[member.parts[2]].append(name)
        counts = {name: len(paths) for name, paths in members.items()}
        if len(counts) != EXPECTED_CLASSES or sum(counts.values()) != 54_305:
            raise ValueError(
                "Expected 38 RGB PlantVillage classes and 54305 images, found "
                "{} classes and {} images".format(len(counts), sum(counts.values())))
        allocation = _allocation(counts, EXPECTED_IMAGES)
        rng = random.Random(seed)
        selected = {}
        for class_name, paths in members.items():
            if allocation[class_name] > len(paths):
                raise ValueError("Invalid sample allocation for " + class_name)
            selected[class_name] = sorted(rng.sample(paths, allocation[class_name]))

        destination.mkdir(parents=True, exist_ok=True)
        copied = 0
        for class_name in sorted(selected):
            for name in selected[class_name]:
                basename = PurePosixPath(name).name
                output = destination / class_name / basename
                output.parent.mkdir(parents=True, exist_ok=True)
                with archive.open(name) as source, output.open("wb") as target:
                    shutil.copyfileobj(source, target)
                copied += 1

    manifest = {
        "source": "mohanty/PlantVillage, public Hugging Face mirror of PlantVillage",
        "source_archive": str(archive_path),
        "selection": "deterministic class-stratified sample from raw/color",
        "seed": seed,
        "total_source_images": sum(counts.values()),
        "prepared_images": copied,
        "classes": allocation,
        "note": (
            "The mirror does not provide the original BSCD-FSL image-list split. "
            "This fixed-size local sample is an independent re-evaluation."
        ),
    }
    (destination.parent / "CropDiseases.split.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    if copied != EXPECTED_IMAGES:
        raise RuntimeError("Expected {} selected images, prepared {}".format(
            EXPECTED_IMAGES, copied))
    print("Prepared CropDisease: {} classes, {} images (seed={})".format(
        len(counts), copied, seed))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--archive", default="data/bscd_fsl/archives/plantvillage_hf/data.zip")
    parser.add_argument("--output", default="data/bscd_fsl/CropDiseases")
    parser.add_argument("--seed", type=int, default=SPLIT_SEED)
    args = parser.parse_args()
    prepare(args.archive, args.output, args.seed)


if __name__ == "__main__":
    main()
