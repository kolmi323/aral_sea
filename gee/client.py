
import os

import ee


def authenticate():
    ee.Authenticate()


def initialize():
    project_id = os.getenv("EE_PROJECT_ID")

    if not project_id:
        raise RuntimeError(
            "Не задана переменная окружения EE_PROJECT_ID"
        )

    ee.Initialize(project=project_id)


def check_connection():
    result = ee.Number(2).add(3)
    return result.getInfo()
