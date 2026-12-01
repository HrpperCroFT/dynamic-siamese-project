"""Download and arrange the public Meta Omnium classification splits.

The archive's official ``info.json`` maps each image filename to its class.
This script materializes the requested splits as class-folder trees accepted by
the benchmark episode runner.  It does not create official task manifests.
"""
import argparse
import json
import shutil
import zipfile
from pathlib import Path, PurePosixPath

try:
    import gdown
except ImportError as exc:
    raise SystemExit(
        "Install the optional downloader in the project venv: "
        "python -m pip install gdown"
    ) from exc


FILES = {
    "BCT_Mini_Trn": "1NRDb-7F6hLbcOOttBDIq73OVVc39Cf3j",
    "BRD_Mini_Trn": "17cVvmQKqW77_LbM7vknsqoHu_chDIA8a",
    "CRS_Mini_Trn": "1Vm9BWzJTBQO2d5LbhRxcP2bwSyn42rbr",
    "PLT_VIL_Mini": "1bXlI2Pr3ELPdD80apP0zCQhhp8N37tMA",
    "RESISC_Mini": "1rYn86qSAtC_6RC76JT95KLxidIGrIcaf",
    "SPT_Mini": "1vsz4aJxoqYTSgXdkpQALs00U-aJbIlxA",
    "TEX_Mini": "1WVc-j29PUcCdxhaBvuXelRrWNqhN26nj",
}


def _safe_archive_member(name):
    member = PurePosixPath(name)
    return not member.is_absolute() and ".." not in member.parts


def prepare(root):
    root = Path(root).resolve()
    archive_dir = root / "archives"
    archive_dir.mkdir(parents=True, exist_ok=True)
    for split, file_id in FILES.items():
        archive_path = archive_dir / (split + ".zip")
        valid_archive = archive_path.is_file() and zipfile.is_zipfile(archive_path)
        if not valid_archive:
            result = gdown.download(
                id=file_id, output=str(archive_path), quiet=False, resume=True
            )
            if result is None or not zipfile.is_zipfile(archive_path):
                raise RuntimeError("Failed to download a valid archive: " + split)

        destination = root / split
        if destination.is_dir() and any(destination.iterdir()):
            print("Already prepared; skipping:", split)
            continue
        if destination.exists() and any(destination.iterdir()):
            raise FileExistsError(
                "Destination is non-empty; move it aside before preparing: "
                + str(destination)
            )
        destination.mkdir(parents=True, exist_ok=True)

        with zipfile.ZipFile(archive_path) as archive:
            info_name = split + "/info.json"
            metadata = json.loads(archive.read(info_name))
            filenames = metadata["file_name"]
            labels = metadata["category"]
            if len(filenames) != len(labels):
                raise ValueError("Filename/class metadata lengths differ: " + split)
            for filename, label in zip(filenames, labels):
                source_member = split + "/images/" + filename
                if not _safe_archive_member(source_member):
                    raise ValueError("Unsafe image path in archive: " + source_member)
                output = destination / str(label) / Path(filename).name
                output.parent.mkdir(parents=True, exist_ok=True)
                with archive.open(source_member) as source, output.open("wb") as target:
                    shutil.copyfileobj(source, target)
        class_count = sum(1 for path in destination.iterdir() if path.is_dir())
        image_count = sum(1 for path in destination.rglob("*") if path.is_file())
        print("Prepared {}: {} classes, {} images".format(
            split, class_count, image_count))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", default="data/meta_omnium")
    args = parser.parse_args()
    prepare(args.data_root)


if __name__ == "__main__":
    main()
