
import ee
import json
import pandas as pd
from pathlib import Path


# 1. Настройки проекта
PROJECT_ID = "aral-sea-climate-analysis"

START_YEAR = 1987
END_YEAR = 2025

BASE_DIR = Path(__file__).resolve().parent.parent

REGION_PATH = BASE_DIR / "data/region/aral_region.geojson"
OUTPUT_PATH = BASE_DIR / "data/results/climate_history.csv"


# 2. Подключение к Google Earth Engine
ee.Initialize(project=PROJECT_ID)

print("Google Earth Engine connected successfully")


# 3. Загрузка границ исследуемой территории
with open(REGION_PATH, "r", encoding="utf-8") as file:
    geojson = json.load(file)

region = ee.Geometry(
    geojson["features"][0]["geometry"]
)


# 4. Подключение климатического набора данных
climate = ee.ImageCollection(
    "ECMWF/ERA5_LAND/MONTHLY_AGGR"
)


# 5. Функция расчета показателей за один год
def calculate_climate(year):

    start = ee.Date.fromYMD(year, 1, 1)
    end = start.advance(1, "year")

    annual = climate.filterDate(start, end)

    # Среднегодовая температура с учетом длины месяцев
    def weighted_temperature(image):
        date = image.date()
        days = date.advance(1, "month").difference(
            date, "day"
        )
        return image.select("temperature_2m").multiply(days)

    days_in_year = end.difference(start, "day")

    temperature = (
        annual.map(weighted_temperature)
        .sum()
        .divide(days_in_year)
        .subtract(273.15)
        .rename("mean_temp_c")
    )

    # Средняя летняя температура
    summer_start = ee.Date.fromYMD(year, 6, 1)
    summer_end = ee.Date.fromYMD(year, 9, 1)

    summer = annual.filterDate(summer_start, summer_end)

    summer_temperature = (
        summer.map(weighted_temperature)
        .sum()
        .divide(summer_end.difference(summer_start, "day"))
        .subtract(273.15)
        .rename("summer_temp_c")
    )

    # Годовое количество осадков
    precipitation = (
        annual.select("total_precipitation_sum")
        .sum()
        .multiply(1000)
        .rename("precipitation_mm")
    )

    # Объединение климатических показателей
    combined = temperature.addBands(
        summer_temperature
    ).addBands(precipitation)

    # Расчет средних значений по территории
    stats = combined.reduceRegion(
        reducer=ee.Reducer.mean(),
        geometry=region,
        scale=11132,
        maxPixels=10000000
    ).getInfo()

    return {
        "year": year,
        "mean_temp_c": stats["mean_temp_c"],
        "summer_temp_c": stats["summer_temp_c"],
        "precipitation_mm": stats["precipitation_mm"]
    }


# 6. Получение данных по всем годам
def main():

    results = []

    for year in range(START_YEAR, END_YEAR + 1):

        print(f"Processing {year}...", flush=True)

        result = calculate_climate(year)

        results.append(result)

        print(result)

    # Создание таблицы
    df = pd.DataFrame(results)

    df = df.round(2)

    # Сохранение результатов
    OUTPUT_PATH.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    df.to_csv(OUTPUT_PATH, index=False)

    print("\nClimate analysis completed!")
    print(f"Results saved to: {OUTPUT_PATH}")

    print(df.to_string(index=False))


if __name__ == "__main__":
    main()
