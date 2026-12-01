"""Materialize the full RGB EuroSAT Hub Parquet mirror as class folders."""
import argparse
from pathlib import Path

try:
    import pyarrow.parquet as pq
except ImportError as exc:
    raise SystemExit(
        "Install the data helpers in the project venv: "
        "python -m pip install -r requirements-data.txt"
    ) from exc


LABELS = {
    0: "AnnualCrop",
    1: "Forest",
    2: "HerbaceousVegetation",
    3: "Highway",
    4: "Industrial",
    5: "Pasture",
    6: "PermanentCrop",
    7: "Residential",
    8: "River",
    9: "SeaLake",
}


def prepare(input_dir, destination):
    input_dir = Path(input_dir).resolve()
    destination = Path(destination).resolve()
    files = sorted(input_dir.glob("*.parquet"))
    if not files:
        raise FileNotFoundError("No EuroSAT Parquet files found in {}".format(
            input_dir))
    existing = list(destination.rglob("*.jpg")) if destination.is_dir() else []
    if existing:
        if len(existing) == 27_000:
            print("Already prepared: 27000 EuroSAT RGB images")
            return
        raise FileExistsError(
            "EuroSAT destination is non-empty but incomplete; move it "
            "aside before retrying: {}".format(destination)
        )
    destination.mkdir(parents=True, exist_ok=True)
    seen = set()
    total = 0
    for parquet_path in files:
        parquet = pq.ParquetFile(parquet_path)
        for batch in parquet.iter_batches(
                batch_size=256, columns=["image", "label", "filename"]):
            for row in batch.to_pylist():
                filename = Path(row["filename"]).name
                label = LABELS.get(int(row["label"]))
                image_bytes = row["image"].get("bytes")
                if not label or not image_bytes or filename in seen:
                    raise ValueError(
                        "Invalid or duplicate EuroSAT row in {}: {}".format(
                            parquet_path.name, filename)
                    )
                seen.add(filename)
                output = destination / label / filename
                output.parent.mkdir(parents=True, exist_ok=True)
                output.write_bytes(image_bytes)
                total += 1
    if total != 27_000:
        raise RuntimeError("Expected 27000 EuroSAT RGB images, found {}".format(total))
    print("Prepared EuroSAT RGB: {} classes, {} images".format(
        len(LABELS), total))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", default="data/bscd_fsl/archives/eurosat_hf/data")
    parser.add_argument("--output", default="data/bscd_fsl/EuroSAT")
    args = parser.parse_args()
    prepare(args.input_dir, args.output)


if __name__ == "__main__":
    main()
