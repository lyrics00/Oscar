"""Look up the product and waste category (trash, recycling or compost) for a scanned barcode."""

import json

CATEGORIES = {"trash", "recycling", "compost"}
UNKNOWN = {"name": "unknown", "category": "unknown"}


def normalize(barcode):
    """UPC-A and EAN-13 differ only by a leading 0, so drop leading zeros before comparing."""
    return barcode.strip().lstrip("0")


def is_barcode(code):
    """True for an EAN-8, UPC-A or EAN-13 with a correct check digit. Rejects scanner noise."""
    code = code.strip()
    if not (code.isascii() and code.isdigit() and len(code) in (8, 12, 13)):
        return False
    total = sum(int(d) * (1 if i % 2 else 3) for i, d in enumerate(reversed(code[:-1])))
    return (10 - total % 10) % 10 == int(code[-1])


def _no_duplicate_keys(pairs):
    keys = [key for key, _ in pairs]
    repeated = sorted({key for key in keys if keys.count(key) > 1})
    if repeated:
        raise ValueError(f"listed more than once: {repeated}")
    return dict(pairs)


def load_items(path):
    """Read {"barcode": {"name": ..., "category": ...}} from a JSON file into {normalized barcode: item}."""
    with open(path) as f:
        raw = json.load(f, object_pairs_hook=_no_duplicate_keys)
    items = {}
    for barcode, item in raw.items():
        if item.get("category") not in CATEGORIES:
            raise ValueError(f"{barcode}: category must be one of {sorted(CATEGORIES)}, got {item.get('category')!r}")
        if normalize(barcode) in items:
            raise ValueError(f"{barcode}: same barcode as another entry (they differ only by leading zeros)")
        items[normalize(barcode)] = item
    return items


def lookup(items, barcode):
    """The item for this barcode, or UNKNOWN if it isn't listed."""
    return items.get(normalize(barcode), UNKNOWN)
