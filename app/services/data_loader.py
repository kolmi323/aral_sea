import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
MAPS_DIR = ROOT / "data/results/maps"


def load_map(year):
    image_path = MAPS_DIR / f"classification_{year}.png"
    metadata_path = MAPS_DIR / f"classification_{year}.json"

    if not image_path.exists():
        raise FileNotFoundError(image_path)

    with metadata_path.open(encoding="utf-8") as file:
        metadata = json.load(file)

    return image_path, metadata["bounds"]
