from pathlib import Path

import folium

from folium.plugins import Draw


CLASSES = {
    "water": "Вода",
    "vegetation": "Растительность",
    "land": "Суша"
}


def create_training_map(image, class_name, output_path):
    map_view = folium.Map(
        location=[45.0, 59.8],
        zoom_start=7,
        tiles="OpenStreetMap"
    )

    visualized = image.visualize(
        bands=["red", "green", "blue"],
        min=0,
        max=0.3
    )

    map_id = visualized.getMapId()

    folium.TileLayer(
        tiles=map_id["tile_fetcher"].url_format,
        attr="Google Earth Engine",
        name="Landsat",
        overlay=True
    ).add_to(map_view)

    Draw(
        export=True,
        filename=f"training_{class_name}.geojson",
        draw_options={
            "polyline": False,
            "rectangle": False,
            "circle": False,
            "circlemarker": False,
            "marker": False,
            "polygon": True
        }
    ).add_to(map_view)

    folium.LayerControl().add_to(map_view)

    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)

    map_view.save(str(path))

    return path