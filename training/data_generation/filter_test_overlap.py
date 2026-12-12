#!/usr/bin/env python3
"""Drops drafter-data rows that mention the public test split in any way: its path, its business ids (dev_0xx),
its question ids, or the verbatim text of a public question (>= 40 chars). Evaluation splits are never training
data (Rule 6); this removes even incidental mentions (directory listings, template phrasings).
Usage: filter_test_overlap.py IN.jsonl PUBLIC_QUESTIONS.jsonl OUT.jsonl"""
import json
import re
import sys


def main():
    src, public, dst = sys.argv[1:4]
    pub = [json.loads(line) for line in open(public, encoding="utf8")]
    ids = {q["id"] for q in pub}
    texts = [q["question"] for q in pub if len(q["question"]) >= 40]
    kept = dropped = 0
    with open(dst, "w", encoding="utf8") as out:
        for line in open(src, encoding="utf8"):
            text = json.loads(line)["text"]
            if ("public_test" in text or re.search(r"\bdev_0\d\d\b", text)
                    or set(re.findall(r"q_[0-9a-f]{12}", text)) & ids or any(q in text for q in texts)):
                dropped += 1
                continue
            out.write(line)
            kept += 1
    print(f"kept {kept}, dropped {dropped} -> {dst}")


if __name__ == "__main__":
    main()
