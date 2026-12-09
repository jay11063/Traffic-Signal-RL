
import csv


def write_csv(path, rows):
    """Write the row dictionaries to a CSV file using their keys as column names."""
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
