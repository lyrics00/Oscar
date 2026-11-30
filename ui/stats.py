"""Numbers for the statistics screen, worked out from the scan log (output/barcode/scans.jsonl).

A record is what analysis.barcode_processing.process makes: {"timestamp", "scanner", "barcode",
"name", "category"}. "scanner" is the bin the item was dropped in, so a scan is correct when its
category matches it. Reads that found no barcode never reach the log, so those are counted
separately, per session, by the display.
"""

import json
from collections import Counter

BINS = ("trash", "recycling", "compost")


def load_scans(path):
    """Every record in the log, oldest first. A missing file is no scans; unreadable lines are skipped."""
    records = []
    try:
        with open(path) as f:
            for line in f:
                try:
                    records.append(json.loads(line))
                except ValueError:
                    pass
    except FileNotFoundError:
        pass
    return records


def outcome(record):
    """"correct", "incorrect" or "unknown" (the barcode isn't in the item list)."""
    if record["category"] == "unknown":
        return "unknown"
    return "correct" if record["category"] == record["scanner"] else "incorrect"


def summarize(records, unread=0):
    per_bin = {name: Counter() for name in BINS}
    totals = Counter()
    items = Counter()
    for r in records:
        result = outcome(r)
        totals[result] += 1
        per_bin.setdefault(r["scanner"], Counter())[result] += 1
        if result != "unknown":
            items[r["name"]] += 1
    judged = totals["correct"] + totals["incorrect"]  # unknown items can't be right or wrong
    return {
        "total": len(records),
        "correct": totals["correct"],
        "incorrect": totals["incorrect"],
        "unknown": totals["unknown"],
        "unread": unread,
        "accuracy": totals["correct"] / judged if judged else None,
        "per_bin": per_bin,
        "top_items": items.most_common(5),
    }
