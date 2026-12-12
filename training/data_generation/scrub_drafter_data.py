#!/usr/bin/env python3
"""Removes machine-local paths and user names from the drafter training data AFTER it was built and used: applies
build_drafter_data.normalize_paths to the text of every row of IN.jsonl and writes OUT.jsonl (same rows, same
order). The drafter was trained on IN; only path/user-name strings differ. Usage: scrub_drafter_data.py IN OUT"""
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from build_drafter_data import normalize_paths  # noqa: E402


def main():
    src, dst = sys.argv[1], sys.argv[2]
    rows = 0
    with open(src, encoding="utf8") as f, open(dst, "w", encoding="utf8") as g:
        for line in f:
            row = json.loads(line)
            row["text"] = normalize_paths(row["text"])
            g.write(json.dumps(row, ensure_ascii=False) + "\n")
            rows += 1
    print(f"{rows} rows -> {dst}")


if __name__ == "__main__":
    main()
