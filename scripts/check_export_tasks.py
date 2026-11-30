import ee

from gee.client import initialize


def main():
    initialize()

    tasks = ee.batch.Task.list()

    for prefix, title in [
        ("classification_", "Random Forest"),
        ("ndvi_", "NDVI")
    ]:
        print(f"\n{'=' * 45}")
        print(title)
        print('=' * 45)

        seen = set()
        counts = {}

        for task in tasks:
            status = task.status()
            description = status.get("description", "")

            if not description.startswith(prefix):
                continue

            if description in seen:
                continue

            seen.add(description)

            state = status.get("state", "UNKNOWN")
            counts[state] = counts.get(state, 0) + 1

            print(f"{description}: {state}")

            if status.get("error_message"):
                print(f"Ошибка: {status['error_message']}")

        print("\nИтого:")

        for state, count in counts.items():
            print(f"{state}: {count}")


if __name__ == "__main__":
    main()