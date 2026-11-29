import ee

from gee.client import initialize


def main():
    initialize()

    tasks = ee.batch.Task.list()

    for task in tasks:
        status = task.status()
        description = status.get("description", "")

        if not description.startswith("classification_"):
            continue

        print(f"\nЗадача: {description}")
        print(f"Статус: {status.get('state')}")

        if status.get("error_message"):
            print(f"Ошибка: {status['error_message']}")


if __name__ == "__main__":
    main()
