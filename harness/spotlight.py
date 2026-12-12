"""Rule spotlight: quotes the rulebook rows that decide a question right next to it.

The whole rulebook is in every prompt, but a long session often applies the wrong rule or none (for
example revenue by shift taken from the cash report, which the rulebook forbids). One short model call
per question picks the deciding rows from the current rulebook, and they are quoted verbatim beside
the question. Rows come from whatever rulebook ships with the data, so rulebook changes carry over.
The choice is cached per question, so every attempt at a question sees the same rows.
"""
import json
import re
import threading
import urllib.request

_cache, _lock = {}, threading.Lock()


FORMAT_SECTION = re.compile(r"đáp án|chấm điểm|answer|scor", re.I)


def rulebook_rows(rulebook):
    """Numbered rules of the rulebook: table rows, bullets and prose lines, each with its section.

    The answer-format section is left out: submit_answer checks formats, and those rows otherwise take
    a slot in almost every pick. A rulebook written as bullets or prose is read the same way as tables.
    """
    rows, section, header = [], "", None
    for line in rulebook.splitlines():
        text = line.strip()
        if text.startswith("#"):
            section, header = text.lstrip("# ").strip(), None
            continue
        if not text or FORMAT_SECTION.search(section):
            continue
        if text.startswith("|"):
            if re.fullmatch(r"\|[\s:|-]+\|?", text):
                continue
            cells = [c.strip() for c in text.strip("|").split("|")]
            if header is None:  # The first row of a table names its columns.
                header = cells
                continue
            if len(cells) >= 2 and cells[0]:
                rows.append(f"[{section}] {cells[0]}: {' | '.join(cells[1:])}")
        else:
            body = re.sub(r"^[-*•]\s*", "", text)
            if len(body) > 30:
                rows.append(f"[{section}] {body}")
    return rows


def choose(url, rows, question, readme, seed=0):
    listing = "\n".join(f"{i}. {row}" for i, row in enumerate(rows))
    prompt = (
        "A shop owner asks a question about the shop's data. Below are the numbered rules of the "
        "rulebook that defines how such questions are answered.\n\n"
        f"Question: {question}\n\nShop description (first lines):\n{readme[:1500]}\n\nRules:\n{listing}\n\n"
        "Which rules decide how this question must be computed or answered (what counts, which source, "
        "which period, which rounding or format)? Pick only rules that apply; usually 2 to 6. "
        "Reply with a JSON list of rule numbers only."
    )
    body = {"model": "dm", "messages": [{"role": "user", "content": prompt}], "max_tokens": 200,
            "temperature": 0 if seed == 0 else 0.7, "seed": seed, "chat_template_kwargs": {"enable_thinking": False}}
    request = urllib.request.Request(f"{url}/chat/completions", json.dumps(body).encode(), {"Content-Type": "application/json"})
    with urllib.request.urlopen(request, timeout=300) as response:
        import run_eval

        text = run_eval.chat_tokens(json.load(response))["choices"][0]["message"].get("content") or ""
    match = re.search(r"\[[^\]]*\]", text)  # The list may hold numbers or quoted numbers.
    numbers = [int(n) for n in re.findall(r"\d+", match.group(0))] if match else []
    return [n for n in dict.fromkeys(numbers) if 0 <= n < len(rows)][:8]


def spotlight(q, split, url):
    """The deciding rulebook rows for a question as prompt text, or "" if none could be chosen."""
    with _lock:
        if q["id"] in _cache:
            return _cache[q["id"]]
    try:
        rulebook = (split / "rulebook.md").read_text(encoding="utf8")
        readme = (split / "data" / q["business_id"] / "README.md").read_text(encoding="utf8")
        rows = rulebook_rows(rulebook)
        # Union of three readings (one greedy, two sampled): one miss no longer reaches every attempt.
        picked = []
        for seed in (0, 1, 2):
            try:
                picked += choose(url, rows, q["question"], readme, seed)
            except Exception:
                continue
        chosen = [rows[n] for n in dict.fromkeys(picked)][:12]
    except Exception:
        chosen = []
    text = ("\n\nRulebook rows that decide this question (quoted from the rulebook below; they override "
            "your own assumptions):\n" + "\n".join(f"- {row}" for row in chosen)) if chosen else ""
    with _lock:
        _cache[q["id"]] = text
    return text
