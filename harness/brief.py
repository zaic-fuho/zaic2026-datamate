"""Business brief: the system explores each business's data itself before any question.

Every public gain from 0.48 to 0.73 came from a person reading where attempts disagreed and finding the
data trap behind it (total rows, order amounts repeated on lines, voucher lines, status labels, name
spellings). This moves that discovery into the run: several independent explorer sessions per business
follow a fixed checklist taken from what such traps look like, back every claim with code they ran, and
write a JSON brief. One model call keeps what most explorers found and lists the rest as open questions;
the result is appended to the business catalog that every attempt reads. Nothing is business-specific:
the checklist names kinds of structure, the rulebook names the concepts, the data supplies the answers.
"""
import concurrent.futures as cf
import json
import re
import urllib.request

EXPLORERS = 3
EXPLORER_SECONDS = 1200

CHECKLIST = """Write a brief of this shop's data. Explore with code, then write the brief as JSON to the file
brief.json in your working directory, and finally call submit_answer with {"type": "string", "answer": "done"}.
You have about 15 minutes: write brief.json after the first few points and rewrite it as you go, so the
file always holds what you have checked so far. Keep each code cell fast (no loops over rows).

Check each point with code and keep the result that supports it:
1. For each table: what one row is (one item line, one order, one payment, one product...), and its key.
2. Which columns hold one value per order repeated on every line, and which are per line
   (check: number of distinct values per order).
3. Where an order's status is recorded (a status column, or a notes column), every label used there,
   and what each label means in the rulebook's terms.
4. Rows that are not data: totals or subtotals (check that their amount equals a sum of other rows),
   repeated headers, notes, lines that are discounts, fees or points rather than items.
5. Repeated lines: identical lines within one order, and how many.
6. Units: which quantities are in which unit, and the conversion table if there is one.
7. Dates: the date range of each table, and any table whose dates need care (blank, text, no year).
8. For each concept the rulebook defines that this shop's data can answer (revenue, number of orders,
   cancellations, returns, debt balance, debt repayments, stock, purchases, customers, staff, warranty,
   anything else in the rulebook): which table and columns to use, and which filters the rulebook implies.
9. How a customer is identified (code, name, phone), and name spelling variants.
10. Anything else that would make a careless sum or count wrong.

Write structure and meaning only. Do NOT write computed totals, sums, averages or answers for any period
(no revenue figure, no order count for a month): analysts compute those per question, and a wrong total in
the brief would mislead every one of them. Counts of trap rows (how many repeats, totals, non-item lines)
are fine. When the meaning of a label or rule is not certain, put it under "open", not under "claims".

JSON format: {"claims": [{"topic": "<one of the points above>", "claim": "<what is true>",
"test": "<one Python expression over the loaded tables that is True exactly when the claim holds>"}],
"open": ["<anything you could not settle>"]}.
Every claim needs a test: the harness re-runs each test on the same tables (tables loaded by name, pd and
np available) and drops every claim whose test is missing, fails or is not True. Example test:
"int(sales['x__repeat_of_earlier_row'].sum()) == 561". Run each test yourself before writing it.
Keep claims short and specific (table and column names as in the catalog)."""

MERGE = """Below are {n} independent briefs of the same shop's data. Every claim shown was re-run by the
harness and its test held. Merge them into one brief for the analysts who will answer questions:
- Keep a claim when at least {need} briefs support it (same meaning, even if worded differently). Write it
  once, with table and column names exactly as given, and add (k/{n}) for how many briefs support it.
  Do not add anything that is not in the briefs.
- When briefs contradict each other on a point, list it under "Open questions" with each reading and its
  count. Do not decide it yourself.
- Drop claims made by only one brief unless no other brief covers that point; then list them under
  "Single readings".
- Drop every computed total, sum, average or per-period figure (revenue, order counts for a period): the
  analysts compute those per question. Keep counts of trap rows only.
- Keep every "open" item; never resolve an ambiguous label or rule yourself.
Write plain text with three headings: Agreed, Open questions, Single readings. The whole brief must stay
under 5000 characters: keep the facts that decide answers (traps, which table and columns answer each
rulebook concept and with which filters, status label meanings, units, cross-checks that confirm a
total) and drop what the catalog already shows (column lists, row counts, date ranges, table shapes).

{briefs}"""


def explorer_question(business, as_of_date):
    return {"id": f"brief_{business}", "business_id": business, "as_of_date": as_of_date, "question": CHECKLIST}


def merge(url, briefs):
    text = "\n\n".join(f"Brief {i + 1}:\n{json.dumps(b, ensure_ascii=False)[:12000]}" for i, b in enumerate(briefs))
    # Verified claims only, and every successful explorer must support a claim for it to be "agreed".
    prompt = MERGE.format(n=len(briefs), need=len(briefs), briefs=text)
    # With thinking, a long merge can spend the whole budget reasoning and return nothing: retry
    # without thinking, then fall back to the most complete single brief.
    for thinking in (True, False):
        body = {"model": "dm", "messages": [{"role": "user", "content": prompt}], "max_tokens": 16000, "temperature": 0,
                "chat_template_kwargs": {"enable_thinking": thinking}}
        request = urllib.request.Request(f"{url}/chat/completions", json.dumps(body).encode(), {"Content-Type": "application/json"})
        with urllib.request.urlopen(request, timeout=1800) as response:
            text = (json.load(response)["choices"][0]["message"].get("content") or "").strip()
        if len(text) > 200:
            return text[:8000]
    best = max(briefs, key=lambda b: len(b.get("claims", [])))
    return ("Single reading (merge failed):\n" + "\n".join(f"- {c.get('claim')}" for c in best.get("claims", [])))[:8000]


# Never shared as fact, whatever a test says: computed money figures (a long number next to a money
# word) and "cannot be answered" verdicts. Each attempt must reach those itself.
FORBIDDEN = re.compile(
    r"(?:\d{1,3}(?:[.,]\d{3}){2,}|\d{7,})\s*(?:đ\b|đồng|vnd|tr\b|triệu)|(?:đ|đồng|vnd|tiền|doanh thu|revenue|total|tổng)"
    r"[^\n]{0,25}?(?:\d{1,3}(?:[.,]\d{3}){2,}|\d{7,})|unanswerable|not computable|cannot be (?:computed|answered)|"
    r"không (?:thể )?(?:tính|trả lời)", re.I)
# Method advice ("use X", "do not rely on Y") cannot be tested; it is shown as an open question only.
METHOD = re.compile(r"\b(?:use|using|do not|don't|never|instead|rely|avoid|should|must|prefer)\b|không dùng|nên dùng|hãy dùng",
                    re.I)

PROBE = """__test = {test!r}
import numpy as __np
def __half(d):
    return d.iloc[:len(d) // 2] if hasattr(d, "iloc") else d
def __shuffle(d):
    if not hasattr(d, "iloc"):
        return d
    out, rng = d.copy(), __np.random.default_rng(0)
    for c in out.columns:
        out[c] = out[c].values[rng.permutation(len(out))]
    return out
def __run(change):
    space = dict(globals())
    named = {{k: v for k, v in tables.items() if k in __test}}
    space.update({{k: change(v) for k, v in named.items()}})
    space["tables"] = {{**tables, **{{k: change(v) for k, v in named.items()}}}}
    try:
        return bool(eval(compile(__test, "<test>", "eval"), space))
    except Exception:
        return None
print("VERIFY", __run(lambda d: d), __run(__half), __run(__shuffle))"""


def identifiers(tables):
    """Table and column names of a business, longest first, for tying a claim to its test."""
    import pandas as pd

    names = set()
    for path in tables.glob("*.parquet"):
        names.add(path.stem)
        try:
            names.update(c for c in pd.read_parquet(path).columns if len(c) >= 3)
        except Exception:
            continue
    return sorted(names, key=len, reverse=True)


def sort_claims(brief, tables):
    """Splits claims into testable ones and ones that only become open questions."""
    names = identifiers(tables)
    testable, opened = [], [o for o in brief.get("open", []) if isinstance(o, str) and not FORBIDDEN.search(o)]
    for claim in brief.get("claims", []):
        if not isinstance(claim, dict):
            continue
        text, test = str(claim.get("claim", "")), str(claim.get("test") or "")
        if FORBIDDEN.search(text):
            continue
        if METHOD.search(text):
            opened.append(f"(unverified advice from one exploration) {text}")
            continue
        named, rest = [], text
        for name in names:  # Longest first, so "Ma don__filled" is matched before "Ma don".
            if name in rest:
                named.append(name)
                rest = rest.replace(name, " ")
        # Every table and column the claim names must appear in its test, or the test is not about it.
        if test.strip() and named and all(name in test for name in named):
            testable.append(claim)
    return testable, opened


class Kernel:
    """A sandboxed kernel on one business's tables, read by a thread so a hanging test can time out."""

    def __init__(self, tables, check):
        import os
        import pathlib
        import queue
        import subprocess
        import threading

        import run_eval

        root = pathlib.Path(__file__).resolve().parent
        venv = root.parent / ".venv"
        python_home = pathlib.Path(os.path.realpath(venv / "bin/python")).parents[1]
        keep = [venv, python_home, tables, check, root / "kernel"]
        command = [str(venv / "bin/bwrap"), *run_eval.kernel_sandbox_args(
            run_eval.deny_except(pathlib.Path.home(), keep), check, tables, "pandas")]
        self.process = subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                        stderr=subprocess.DEVNULL, text=True)
        self.lines, self.n = queue.Queue(), 0
        threading.Thread(target=lambda: [self.lines.put(line) for line in self.process.stdout], daemon=True).start()

    def run(self, code, timeout):
        import queue

        self.n += 1
        self.process.stdin.write(json.dumps({"jsonrpc": "2.0", "id": self.n, "method": "tools/call",
                                             "params": {"name": "python", "arguments": {"code": code}}}) + "\n")
        self.process.stdin.flush()
        try:
            reply = self.lines.get(timeout=timeout)
        except queue.Empty:
            return None
        return json.loads(reply).get("result", {}).get("content", [{}])[0].get("text", "")

    def close(self):
        self.process.kill()


def verify(brief, tables, work, timeout=90):
    """Re-runs every claim's test in a fresh sandboxed kernel; keeps a claim only if its test is True on
    the real tables and turns False when the tables it names are halved or their columns shuffled (a
    test that survives both does not test the data, e.g. a column-exists check)."""
    testable, opened = sort_claims(brief, tables)
    kept = []
    if testable:
        check = work / "verify"
        (check / "tmp").mkdir(parents=True, exist_ok=True)
        kernel = Kernel(tables, check)
        try:
            for claim in testable:
                text = kernel.run(PROBE.format(test=str(claim["test"])), timeout)
                if text is None:  # A hanging test drops only its own claim.
                    kernel.close()
                    kernel = Kernel(tables, check)
                    continue
                found = re.search(r"VERIFY (\w+) (\w+) (\w+)", text)
                if found and found[1] == "True" and not (found[2] == "True" and found[3] == "True"):
                    kept.append(claim)
        finally:
            kernel.close()
    return {**brief, "claims": kept, "open": opened}


def read_brief(work):
    path = work / "brief.json"
    try:
        text = path.read_text(encoding="utf8")
    except OSError:
        return None
    match = re.search(r"\{.*\}", text, re.S)
    try:
        return json.loads(match.group(0)) if match else None
    except ValueError:
        return None


def build(split, tables_cache, out_dir, args, run_session, server_url, log=print, businesses=None):
    """Explores every business, merges the briefs, and appends them to the catalogs. Returns {business: brief}."""
    questions = [json.loads(line) for line in open(split / "questions.jsonl", encoding="utf8") if line.strip()]
    if businesses:
        questions = [q for q in questions if q["business_id"] in businesses]
    last_date = {}
    for q in questions:
        last_date[q["business_id"]] = max(last_date.get(q["business_id"], ""), q["as_of_date"])
    jobs = [(business, i) for business in sorted(last_date) for i in range(EXPLORERS)]

    import copy

    # Explorers are capped (one slow cell once held a whole run for 45 minutes) and retried once with a
    # new seed when they write no brief, so most businesses get the two briefs sharing requires.
    capped = copy.copy(args)
    capped.timeout = min(getattr(args, "timeout", EXPLORER_SECONDS), EXPLORER_SECONDS)
    capped.continues = min(getattr(args, "continues", 1), 1)

    def explore(job):
        business, i = job
        q = explorer_question(business, last_date[business])
        brief, session = None, None
        for retry in range(2):
            work = out_dir / "work" / q["id"] / f"explorer_{i}" / f"try_{retry}"
            work.mkdir(parents=True, exist_ok=True)
            session = run_session(0, q, "explorer", CHECKLIST_PROMPT(split, q), work, split, out_dir, capped,
                                  sampled=True, tag=f"explorer_{i}_try{retry}", seed=2000 + i + 100 * retry)
            brief = read_brief(work)
            if brief:
                break
        if brief:
            written = len(brief.get("claims", []))
            try:
                brief = verify(brief, tables_cache / business, work)
            except Exception as error:
                log(f"{business} explorer {i}: verification failed: {error}")
                brief = {**brief, "claims": []}
            log(f"{business} explorer {i}: {len(brief['claims'])}/{written} claims verified")
            (work / "brief_verified.json").write_text(json.dumps(brief, ensure_ascii=False, indent=1), encoding="utf8")
        return business, brief, session

    found = {}
    with cf.ThreadPoolExecutor(min(len(jobs), getattr(args, "workers", 40))) as pool:
        for business, brief, session in pool.map(explore, jobs):
            if brief and (brief.get("claims") or brief.get("open")):
                found.setdefault(business, []).append(brief)
    # No merge: each attempt that sees a brief sees ONE explorer's verified claims (rotating), so a
    # claim only one explorer made reaches only some attempts and shows up as a vote split, not as fact.
    written = {}
    for business in sorted(last_date):
        for old in (tables_cache / business).glob("brief_*.md"):
            old.unlink()
    for business, briefs in found.items():
        folder = tables_cache / business
        briefs = [b for b in briefs if b.get("claims")]
        if len(briefs) < 2:
            # One reading shared with every attempt is the riskiest context: share nothing instead.
            log(f"{business}: only {len(briefs)} verified brief(s); no brief shared")
            continue
        for j, brief in enumerate(briefs):
            text = render(brief)
            (folder / f"brief_{j}.md").write_text(text, encoding="utf8")
        written[business] = len(briefs)
        log(f"{business}: {len(briefs)} verified briefs, claims {[len(b.get('claims', [])) for b in briefs]}")
    return written


def render(brief, limit=6000):
    """One explorer's verified claims and open questions, as catalog text."""
    claims = "\n".join(f"- {c.get('claim')}" for c in brief.get("claims", []))
    opened = "\n".join(f"- {o}" for o in brief.get("open", []))
    text = f"Verified claims (the harness re-ran each claim's test on these tables):\n{claims}"
    if opened:
        text += f"\n\nOpen questions (not settled; decide from the rulebook and the data):\n{opened}"
    return text[:limit]


SHARE = "all"  # "all": every attempt sees every verified brief; "rotate": one explorer's brief per attempt.


def for_attempt(folder, number):
    """The brief one attempt sees. Empty if there is none."""
    briefs = sorted(folder.glob("brief_*.md"))
    if not briefs:
        return ""
    if SHARE == "rotate":
        chosen = [briefs[(number // 2) % len(briefs)]]
    else:
        chosen = briefs
    text = "\n\n".join(f"Exploration {k + 1}:\n" + path.read_text(encoding="utf8") for k, path in enumerate(chosen))
    return (f"\n\n## Business brief ({len(chosen)} independent exploration(s); each claim's test was re-run on "
            "these tables and held, but claims can be incomplete: check anything an answer turns on)\n" + text)


def CHECKLIST_PROMPT(split, q):
    """The explorer's prompt: the usual business header, with the checklist in place of a question."""
    data = split / "data" / q["business_id"]
    readme = (data / "README.md").read_text(encoding="utf8")
    return (f"Data directory (read-only): {data}\nToday (as_of_date): {q['as_of_date']}\n"
            f"Calendar: {split / 'calendar.csv'}\n\nREADME of this business:\n{readme}\n\nQuestion: {CHECKLIST}")
