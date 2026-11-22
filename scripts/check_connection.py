import ee

from gee.client import authenticate, initialize, check_connection


def main():
    try:
        initialize()
    except ee.EEException:
        authenticate()
        initialize()

    result = check_connection()

    print(f"Google Earth Engine connected: {result}")


if __name__ == "__main__":
    main()
