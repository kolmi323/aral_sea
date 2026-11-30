import json
from itertools import combinations
from pathlib import Path

from pyproj import Transformer
from shapely.geometry import shape
from shapely.ops import transform, unary_union
from shapely.validation import explain_validity

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / 'data/results/training_geometry_validation.json'
CLASSES = ('water', 'vegetation', 'land')
PROJECT = Transformer.from_crs('EPSG:4326', 'EPSG:32640', always_xy=True).transform


def get_paths():
    for year in (1987, 2005, 2025):
        for name in CLASSES:
            if year == 2025:
                path = ROOT / f'data/training/labels/training_{name}.geojson'
            else:
                path = ROOT / f'data/training/historical/labels/training_{year}_{name}.geojson'
            yield ('training', year, name), path
    for name in CLASSES:
        yield ('validation', 2025, name), ROOT / f'data/validation/labels/validation_{name}.geojson'


def load_group(key, path):
    record = dict(dataset=key[0], year=key[1], class_name=key[2], path=str(path.relative_to(ROOT)), feature_count=0, valid_count=0, issues=[])
    geometries = []
    try:
        data = json.loads(path.read_text(encoding='utf-8'))
        if data.get('type') != 'FeatureCollection':
            raise ValueError('Expected FeatureCollection')
        features = data['features']
        record['feature_count'] = len(features)
        for i, feature in enumerate(features):
            try:
                geom = shape(feature['geometry'])
                if geom.is_empty or geom.geom_type not in ('Polygon', 'MultiPolygon'):
                    raise ValueError('Empty or non-polygon geometry')
                if not geom.is_valid:
                    raise ValueError(explain_validity(geom))
                x1, y1, x2, y2 = geom.bounds
                if not (-180 <= x1 <= x2 <= 180 and -90 <= y1 <= y2 <= 90):
                    raise ValueError('Invalid longitude/latitude bounds')
                projected = transform(PROJECT, geom)
                if not projected.is_valid or projected.is_empty or projected.area <= 0:
                    raise ValueError('Invalid projected polygon')
                geometries.append(projected)
            except Exception as error:
                record['issues'].append({'feature': i, 'error': str(error)})
        if not features:
            record['issues'].append({'error': 'Empty FeatureCollection'})
    except Exception as error:
        record['issues'].append({'error': str(error)})
    record['valid_count'] = len(geometries)
    merged = unary_union(geometries) if geometries else None
    record['union_area_km2'] = merged.area / 1e6 if merged is not None else None
    return record, merged


def compare(a, b, groups, category):
    left, right = groups[a], groups[b]
    result = {'category': category, 'left': list(a), 'right': list(b)}
    if left is None or right is None:
        return dict(result, status='unavailable')
    area = left.intersection(right).area
    distance = left.distance(right)
    return dict(result, status='ok', intersects=bool(left.intersects(right)), overlap_m2=area, overlap_percent_left=100 * area / left.area, overlap_percent_right=100 * area / right.area, distance_m=distance, within_30m=bool(distance <= 30), within_90m=bool(distance <= 90))


def main():
    records, groups = [], {}
    for key, path in get_paths():
        record, groups[key] = load_group(key, path)
        records.append(record)
        print(f'{key}: {record["valid_count"]}/{record["feature_count"]} valid; issues={len(record["issues"])}')
    comparisons = []
    for dataset, year in [('training', 1987), ('training', 2005), ('training', 2025), ('validation', 2025)]:
        for a, b in combinations(CLASSES, 2):
            comparisons.append(compare((dataset, year, a), (dataset, year, b), groups, 'within_dataset_cross_class'))
    for year in (1987, 2005, 2025):
        for a in CLASSES:
            for b in CLASSES:
                category = 'same_year_train_validation' if year == 2025 else 'historical_train_validation'
                comparisons.append(compare(('training', year, a), ('validation', 2025, b), groups, category))
    print('\nCOMPARISONS')
    for row in comparisons:
        if row['status'] == 'ok':
            print(f'{row["category"]}: {row["left"]} / {row["right"]}: overlap={row["overlap_m2"]:.2f} m2; distance={row["distance_m"]:.2f} m; intersects={row["intersects"]}')
        else:
            print(row)
    complete = all(not r['issues'] for r in records)
    summary = {'geometry_complete': complete}
    for category in ('within_dataset_cross_class', 'same_year_train_validation', 'historical_train_validation'):
        rows = [r for r in comparisons if r['category'] == category]
        valid = [r for r in rows if r['status'] == 'ok']
        summary[category] = {'pairs': len(rows), 'available_pairs': len(valid), 'intersecting_pairs': sum(r['intersects'] for r in valid), 'positive_area_overlap_pairs': sum(r['overlap_m2'] > 0 for r in valid), 'pairs_within_30m': sum(r['within_30m'] for r in valid), 'pairs_within_90m': sum(r['within_90m'] for r in valid), 'minimum_distance_m': min((r['distance_m'] for r in valid), default=None)}
    result = {'projection': 'EPSG:32640', 'distance_thresholds_m': [30, 90], 'summary': summary, 'files': records, 'comparisons': comparisons}
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT.write_text(json.dumps(result, ensure_ascii=False, indent=4), encoding='utf-8')
    print('\nSUMMARY')
    print(json.dumps(summary, indent=4))
    print(f'\nSaved: {OUTPUT}')


if __name__ == '__main__':
    main()
