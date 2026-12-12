"""DataMate scorer, implementing docs/evaluation.md."""
import math
import re
import unicodedata


def norm(value) -> str:
    text = unicodedata.normalize("NFC", str(value)).lower()
    text = "".join(c if c.isalnum() or c.isspace() else " " for c in text)
    return " ".join(text.split())


def num(value):
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    return float(value) if math.isfinite(value) else None


def num_eq(a, b) -> bool:
    a, b = num(a), num(b)
    return a is not None and b is not None and abs(a - b) < 1e-6


def str_eq(answer, forms) -> bool:
    return isinstance(answer, str) and norm(answer) in {norm(f) for f in forms}


def cell_eq(answer, ref, aliases=()) -> bool:
    if num(ref) is not None:
        return num_eq(answer, ref)
    return str_eq(answer, [ref, *aliases])


def table_eq(answer, ref, aliases) -> bool:
    if not isinstance(answer, dict) or set(answer) < {"columns", "rows"}:
        return False
    cols, rows = answer["columns"], answer["rows"]
    if len(cols) != len(ref["columns"]) or len(rows) != len(ref["rows"]):
        return False
    wanted = [norm(c) for c in ref["columns"]]
    got = [norm(c) for c in cols]
    order = [got.index(c) for c in wanted] if sorted(got) == sorted(wanted) else range(len(wanted))
    remaining = list(ref["rows"])
    for row in rows:
        if len(row) != len(wanted):
            return False
        ordered = [row[i] for i in order]
        match = next(
            (r for r in remaining if all(cell_eq(a, b, aliases) for a, b in zip(ordered, r))), None
        )
        if match is None:
            return False
        remaining.remove(match)
    return True


def is_correct(pred: dict, ref: dict) -> bool:
    kind = ref["type"]
    if pred.get("type") != kind:
        return False
    if kind == "unanswerable":
        return True
    answer, gold = pred.get("answer"), ref["answer"]
    aliases = ref.get("alias") or []
    if kind == "number":
        return num_eq(answer, gold)
    if kind == "percent":
        return num(answer) is not None and round(answer, 2) == round(gold, 2)
    if kind == "string":
        return str_eq(answer, [gold, *aliases])
    if kind == "date" or kind == "boolean":
        return answer == gold and type(answer) is type(gold)
    if kind == "list":
        return (
            isinstance(answer, list)
            and len(answer) == len(gold)
            and all(cell_eq(a, g, aliases) for a, g in zip(answer, gold))
        )
    if kind == "table":
        return table_eq(answer, gold, aliases)
    return False


def valid_format(pred: dict) -> bool:
    """Strict per-type format from rulebook section 9; a bad format is scored as wrong."""
    kind, answer = pred.get("type"), pred.get("answer")
    if kind in ("number", "percent"):
        return num(answer) is not None
    if kind == "string":
        return isinstance(answer, str) and bool(answer.strip())
    if kind == "date":
        return isinstance(answer, str) and re.fullmatch(r"\d{4}-\d{2}(-\d{2})?", answer) is not None
    if kind == "boolean":
        return isinstance(answer, bool)
    if kind == "list":
        return isinstance(answer, list) and all(
            isinstance(x, str) or num(x) is not None for x in answer
        )
    if kind == "table":
        return (
            isinstance(answer, dict)
            and isinstance(answer.get("columns"), list)
            and isinstance(answer.get("rows"), list)
            and all(isinstance(r, list) and len(r) == len(answer["columns"]) for r in answer["rows"])
        )
    return kind in ("unanswerable", "abstain")


def score(pred: dict | None, ref: dict) -> int:
    """+1 correct, 0 abstain or missing, -1 wrong."""
    if pred is None or pred.get("type") in (None, "abstain"):
        return 0
    return 1 if is_correct(pred, ref) else -1


if __name__ == "__main__":
    q = {"type": "string", "answer": "Sting dâu 330ml", "alias": ["SP0042"]}
    assert score({"type": "string", "answer": "STING-dâu 330ml"}, q) == 1
    assert score({"type": "string", "answer": "sp0042"}, q) == 1
    assert score({"type": "string", "answer": "Sting dầu 330ml"}, q) == -1
    assert score({"type": "abstain"}, q) == 0 and score(None, q) == 0
    assert score({"type": "number", "answer": "48250000"}, {"type": "number", "answer": 48250000}) == -1
    assert score({"type": "percent", "answer": -12.449}, {"type": "percent", "answer": -12.45}) == 1
    assert score({"type": "percent", "answer": 12.45}, {"type": "percent", "answer": -12.45}) == -1
    assert score({"type": "boolean", "answer": 1}, {"type": "boolean", "answer": True}) == -1
    assert score({"type": "list", "answer": ["b", "a"]}, {"type": "list", "answer": ["a", "b"]}) == -1
    t = {"type": "table", "answer": {"columns": ["kh", "no"], "rows": [["An", 1], ["Binh", 2]]}}
    p = {"type": "table", "answer": {"columns": ["no", "kh"], "rows": [[2, "binh"], [1, "AN"]]}}
    assert score(p, t) == 1
    assert score({"type": "unanswerable"}, {"type": "unanswerable", "answer": None}) == 1
    assert score({"type": "number", "answer": 0}, {"type": "unanswerable", "answer": None}) == -1
    assert not valid_format({"type": "number", "answer": "4820000"})
    assert not valid_format({"type": "date", "answer": "15/08/2026"})
    assert not valid_format({"type": "boolean", "answer": 1})
    assert not valid_format({"type": "list", "answer": "a, b"})
    assert valid_format({"type": "date", "answer": "2025-09"})
    print("score.py self-test ok")
