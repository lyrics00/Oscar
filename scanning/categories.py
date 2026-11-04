"""Look up the waste category (trash, recycling or compost) for a scanned barcode."""

import csv

CATEGORIES = {"trash", "recycling", "compost"}


def normalize(barcode):
    """UPC-A and EAN-13 differ only by a leading 0, so drop leading zeros before comparing."""
    return barcode.strip().lstrip("0")


def load_categories(path):
    """Read a CSV with `barcode,category` columns into {normalized barcode: category}."""
    table = {}
    with open(path, newline="") as f:
        for row in csv.DictReader(f):
            category = row["category"].strip().lower()
            if category not in CATEGORIES:
                raise ValueError(f"{row['barcode']}: category must be one of {sorted(CATEGORIES)}, got {category!r}")
            table[normalize(row["barcode"])] = category
    return table


def lookup(table, barcode):
    return table.get(normalize(barcode), "unknown")
