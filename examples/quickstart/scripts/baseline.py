"""Toy example: count and average a synthetic price column. No strategy."""

import csv
import json
import sys

with open(sys.argv[1], newline="") as handle:
    closes = [float(row["close"]) for row in csv.DictReader(handle)]

with open("result.json", "w") as handle:
    json.dump({"rows": len(closes), "mean": sum(closes) / len(closes)}, handle)

print("rows", len(closes))
