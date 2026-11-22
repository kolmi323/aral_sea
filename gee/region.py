import ee


ARAL_BOUNDS = [57.5, 43.0, 62.0, 47.0]


def get_aral_region():
    return ee.Geometry.Rectangle(ARAL_BOUNDS)