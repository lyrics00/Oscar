'''
Docstring for analysis.barcode_processing

    Processes barcode scan data and returns a structured record.
'''

from datetime import datetime
from scanning import categories


def process(scanner_name, code, items):
    """Turn one scan into a record: which scanner read what, the product, and its category."""
    item = categories.lookup(items, code)
    return {
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "scanner": scanner_name,
        "barcode": code,
        "name": item["name"],
        "category": item["category"],
    }