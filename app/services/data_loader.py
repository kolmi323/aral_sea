import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
MAPS_DIR = ROOT / "data/results/maps"

METHOD_PREFIXES = {
    "Random Forest": "classification",
    "NDVI": "ndvi"
}


def load_map(year, method="Random Forest"):
    prefix = METHOD_PREFIXES[method]

    image_path = MAPS_DIR / f"{prefix}_{year}.png"
    metadata_path = MAPS_DIR / f"{prefix}_{year}.json"

    if not image_path.exists():
        raise FileNotFoundError(image_path)

    if not metadata_path.exists():
        raise FileNotFoundError(metadata_path)

    with metadata_path.open(encoding="utf-8") as file:
        metadata = json.load(file)

    return image_path, metadata["bounds"]


def map_exists(year, method="Random Forest"):
    prefix = METHOD_PREFIXES[method]

    return (
        (MAPS_DIR / f"{prefix}_{year}.png").exists()
        and
        (MAPS_DIR / f"{prefix}_{year}.json").exists()
    )