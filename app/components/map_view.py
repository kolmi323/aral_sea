import folium
import folium.plugins

from services.data_loader import load_map


def create_map(year, method="Random Forest"):
    image_path, bounds = load_map(year, method)

    south, west = bounds[0]
    north, east = bounds[1]

    center = [
        (south + north) / 2,
        (west + east) / 2
    ]

    map_view = folium.Map(
        location=center,
        zoom_start=7,
        min_zoom=5,
        max_zoom=14,
        tiles=None,
        control_scale=True,
        prefer_canvas=True
    )

    folium.TileLayer(
        "OpenStreetMap",
        name="Географическая карта",
        show=True
    ).add_to(map_view)

    folium.FeatureGroup(
        name="Без подложки",
        overlay=False,
        show=False
    ).add_to(map_view)

    folium.raster_layers.ImageOverlay(
        image=str(image_path),
        bounds=bounds,
        opacity=1.0,
        name=f"{method} — {year}",
        interactive=False,
        cross_origin=False,
        zindex=2,
        show=True
    ).add_to(map_view)

    folium.LayerControl(
        position="topright",
        collapsed=True
    ).add_to(map_view)

    folium.plugins.Fullscreen(
        position="topleft"
    ).add_to(map_view)

    return map_view