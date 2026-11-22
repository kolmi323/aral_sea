import ee

from config.settings import EE_PROJECT_ID


def authenticate():
    ee.Authenticate()


def initialize():
    ee.Initialize(project=EE_PROJECT_ID)


def check_connection():
    result = ee.Number(2).add(3)
    return result.getInfo()