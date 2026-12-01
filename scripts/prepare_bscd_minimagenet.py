"""Prepare the official BSCD-FSL MiniImageNet source archive as class folders."""
import argparse
import shutil
import zipfile
from pathlib import Path, PurePosixPath


MINIIMAGENET_FILE_ID = "1uxpnJ3Pmmwl-6779qiVJ5JpWwOGl48xt"


def prepare(root):
    root = Path(root).resolve()
    archive_path = root / "archives" / "miniImageNet.zip"
    destination = root / "miniImageNet" / "train"
    if not archive_path.is_file() or not zipfile.is_zipfile(archive_path):
        try:
            import gdown
        except ImportError as exc:
            raise SystemExit(
                "Install the data helpers in the project venv: "
                "python -m pip install -r requirements-data.txt"
            ) from exc
        archive_path.parent.mkdir(parents=True, exist_ok=True)
        result = gdown.download(
            id=MINIIMAGENET_FILE_ID, output=str(archive_path), quiet=False,
            resume=True,
        )
        if result is None or not zipfile.is_zipfile(archive_path):
            raise RuntimeError("MiniImageNet download did not produce a valid zip")

    if destination.is_dir() and any(destination.rglob("*.JPEG")):
        classes = [path for path in destination.iterdir() if path.is_dir()]
        images = list(destination.rglob("*.JPEG"))
        if len(classes) == 64 and len(images) == 38_400:
            print("Already prepared: 64 classes, 38400 images")
            return
        raise FileExistsError(
            "MiniImageNet destination is non-empty but incomplete; move it "
            "aside before retrying: {}".format(destination)
        )

    with zipfile.ZipFile(archive_path) as archive:
        image_members = []
        for name in archive.namelist():
            member = PurePosixPath(name)
            if (member.is_absolute() or ".." in member.parts or
                    len(member.parts) != 3 or member.parts[0] != "miniImagenet" or
                    member.suffix.lower() not in (".jpeg", ".jpg")):
                continue
            image_members.append((member, name))
        if len(image_members) != 38_400:
            raise ValueError(
                "Expected the 64-class BSCD MiniImageNet train archive "
                "(38400 images), found {} image members".format(len(image_members))
            )
        destination.mkdir(parents=True, exist_ok=True)
        for member, name in image_members:
            output = destination / member.parts[1] / member.name
            output.parent.mkdir(parents=True, exist_ok=True)
            with archive.open(name) as source, output.open("wb") as target:
                shutil.copyfileobj(source, target)

    classes = [path for path in destination.iterdir() if path.is_dir()]
    images = list(destination.rglob("*.JPEG"))
    if len(classes) != 64 or len(images) != 38_400:
        raise RuntimeError("Prepared MiniImageNet failed count validation")
    print("Prepared MiniImageNet: {} classes, {} images".format(
        len(classes), len(images)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", default="data/bscd_fsl")
    args = parser.parse_args()
    prepare(args.data_root)


if __name__ == "__main__":
    main()
