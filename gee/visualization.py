from pathlib import Path
from urllib.request import urlretrieve
from urllib.error import HTTPError


def save_rgb_preview(image, region, output_path):
    visualized = image.visualize(
        bands=["red", "green", "blue"],
        min=0.0,
        max=0.3
    )

    url = visualized.getThumbURL({
        "region": region,
        "dimensions": 1200,
        "format": "png"
    })

    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)

    urlretrieve(url, path)

    return path

def save_ndvi_preview(ndvi, region, output_path):
    visualized = ndvi.visualize(
        min=-0.2,
        max=0.8,
        palette=[
            "#2166ac",
            "#d9d9d9",
            "#ffffbf",
            "#a6d96a",
            "#1a9641",
            "#006837"
        ]
    )

    url = visualized.getThumbURL({
        "region": region,
        "dimensions": 1200,
        "format": "png"
    })

    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)

    urlretrieve(url, path)

    return path

    return statistics.get("coverage").getInfo()

def save_coverage_preview(observation_count, region, output_path):
    visualized = observation_count.visualize(
        min=0,
        max=20,
        palette=[
            "#000000",
            "#d73027",
            "#fee08b",
            "#91cf60",
            "#1a9850"
        ]
    )

    url = visualized.getThumbURL({
        "region": region,
        "dimensions": 1200,
        "format": "png"
    })

    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)

    urlretrieve(url, path)

    return path

def save_classification_preview(classified, region, output_path):
    visualized = classified.visualize(
        min=0,
        max=2,
        palette=[
            "#2166ac",
            "#1a9641",
            "#f4d03f"
        ]
    )

    url = visualized.getThumbURL({
        "region": region,
        "dimensions": 1200,
        "format": "png"
    })

    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)

    try:
        urlretrieve(url, path)
    except HTTPError as error:
        print(f"HTTP status: {error.code}")
        print(error.read().decode("utf-8"))
        raise

    return path

def save_classification_map(image, classified, output_path):
    import folium

    map_view = folium.Map(
        location=[45.0, 59.8],
        zoom_start=7,
        tiles=None
    )

    rgb = image.visualize(
        bands=["red", "green", "blue"],
        min=0,
        max=0.3
    )

    classification = classified.visualize(
        min=0,
        max=2,
        palette=[
            "#2166ac",
            "#1a9641",
            "#f4d03f"
        ]
    )

    for layer, name in [
        (rgb, "Landsat RGB"),
        (classification, "Random Forest")
    ]:
        map_id = layer.getMapId()

        folium.TileLayer(
            tiles=map_id["tile_fetcher"].url_format,
            attr="Google Earth Engine",
            name=name,
            overlay=True
        ).add_to(map_view)

    folium.LayerControl().add_to(map_view)

    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)

    map_view.save(str(path))

    return path
