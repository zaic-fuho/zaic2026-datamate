#!/usr/bin/env python3
"""Multi-solver + refiner over `codex exec`, scored at every stage."""
import argparse
import concurrent.futures as cf
import hashlib
import collections
import json
import os
import pathlib
import random
import re
import shutil
import statistics
import subprocess
import threading
import time
import urllib.request

from preprocess import process_split
from roles import BUDGET_OVERRIDES, PATCH_SETTINGS, ROLE_INSTRUCTIONS
from score import is_correct, score, valid_format

ROOT = pathlib.Path(__file__).resolve().parent
SOLVERS = ("solver_a", "solver_b")
SKIP = {"abstain", None}
RETRY_NUDGE = (
    "\n\nYour reasoning must stay short: do not repeat yourself or weigh the same option twice. "
    "Run code early, then finish with the final JSON line."
)
ENGINES = {"solver_a": "pandas", "solver_b": "duckdb", "arbiter": "pandas", "explorer": "pandas"}
DATE_VALUE = re.compile(r"\d{4}-\d{2}(-\d{2})?")
MONTH_VALUE = re.compile(r"(\d{1,2})[/-](\d{4})")
DAY_VALUE = re.compile(r"(\d{1,2})[/-](\d{1,2})[/-](\d{4})")


def load_jsonl(path):
    """Records of a JSON Lines file, tolerant of what a hand-made file may contain: blank lines, a UTF-8 BOM, CRLF
    line ends, objects pretty-printed over several lines, or one JSON array. A malformed record is skipped (and
    reported) instead of stopping the run."""
    text = open(path, encoding="utf-8-sig").read()
    decoder, rows, index = json.JSONDecoder(), [], 0
    while True:
        while index < len(text) and text[index] in " \t\r\n,":
            index += 1
        if index >= len(text):
            return rows
        try:
            value, index = decoder.raw_decode(text, index)
        except ValueError:
            end = text.find("\n", index)
            print(f"{path}: skipped a malformed record at char {index}: {text[index:index + 80]!r}", flush=True)
            index = len(text) if end < 0 else end + 1
            continue
        rows.extend(value if isinstance(value, list) else [value])


def questions_for_check(split):
    with open(split / "questions.jsonl", encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def business_group(business_id):
    """Stable split by business: failures are studied on dev only, holdout confirms changes."""
    return "holdout" if hashlib.sha256(business_id.encode()).digest()[0] % 3 == 0 else "dev"


def sample(questions, refs, n, seed, stratify=True):
    """Stratifies by answer type so rare types and unanswerables are represented."""
    if n <= 0:
        return sorted(questions, key=lambda q: q["id"])
    rng = random.Random(seed)
    if not stratify:
        return sorted(rng.sample(sorted(questions, key=lambda q: q["id"]), n), key=lambda q: q["id"])
    by_type = collections.defaultdict(list)
    for q in sorted(questions, key=lambda q: q["id"]):
        by_type[refs[q["id"]]["type"]].append(q)
    for items in by_type.values():
        rng.shuffle(items)
    picked = []
    while len(picked) < n and any(by_type.values()):
        for kind in sorted(by_type):
            if by_type[kind] and len(picked) < n:
                picked.append(by_type[kind].pop())
    return sorted(picked, key=lambda q: q["id"])


def normalize_answer(pred):
    """A date written as a string is still a date; the scorer needs ISO text and the exact type."""
    if not pred:
        return pred
    # A whole answer object passed as the answer string ({"type": "string", "answer": "..."}) is unwrapped.
    inner = pred.get("answer")
    if isinstance(inner, str) and inner.strip().startswith("{") and '"type"' in inner:
        try:
            nested = json.loads(inner)
        except ValueError:
            nested = None
        if isinstance(nested, dict) and "type" in nested and ("answer" in nested or nested["type"] == "unanswerable"):
            return normalize_answer(nested)
    if pred.get("type") not in ("string", "date"):
        return pred
    text = str(pred.get("answer")).strip()
    if DATE_VALUE.fullmatch(text):
        return {**pred, "type": "date", "answer": text}
    if month := MONTH_VALUE.fullmatch(text):
        return {**pred, "type": "date", "answer": f"{month[2]}-{int(month[1]):02d}"}
    if day := DAY_VALUE.fullmatch(text):
        return {**pred, "type": "date", "answer": f"{day[3]}-{int(day[2]):02d}-{int(day[1]):02d}"}
    return pred


def submitted_answer(work):
    """The answer accepted by the submit tool, if the session used it."""
    path = work / "final_answer.json"
    try:
        return json.loads(path.read_text(encoding="utf8"))
    except (OSError, ValueError):
        return None


def final_json(text):
    for line in reversed((text or "").strip().splitlines()):
        line = line.strip().strip("`")
        if line.startswith("{") and line.endswith("}"):
            try:
                return json.loads(line)
            except json.JSONDecodeError:
                continue
    return None


def deny_except(root, keep):
    """Lists everything under `root` except `keep` and the directories leading to it.

    Codex lets deny win over a nested read, so allowed paths must never sit inside a denied one.
    """
    denied = []
    for child in sorted(root.iterdir()):
        # Bind mounts cannot cover a symlink, and its target is denied or outside this tree.
        if child in keep or child.is_symlink():
            continue
        if child.is_dir() and any(child in k.parents for k in keep):
            denied += deny_except(child, keep)
        else:
            denied.append(child)
    return denied


def bwrap_works(binary):
    """Docker's default seccomp profile often blocks user namespaces, so test before relying on it."""
    try:
        probe = [binary, "--ro-bind", "/", "/", "--dev", "/dev", "--unshare-net", "--unshare-pid", "true"]
        return subprocess.run(probe, capture_output=True, timeout=20).returncode == 0
    except (OSError, subprocess.TimeoutExpired):
        return False


def kernel_mcp_table(denied, work, tables, engine, args, extra=None):
    """TOML for the session's kernel: inside bubblewrap when available, otherwise run directly.

    Direct mode is for the contest container, where /data is read-only and networking is off.
    """
    python = ROOT.parent / ".venv/bin/python"
    if args.sandbox:
        command = args.bwrap
        arguments = kernel_sandbox_args(denied, work, tables, engine, extra)
        extra = ""
    else:
        command = str(args.python)
        arguments = [str(ROOT / "kernel/kernel.py")]
        variables = {"HOME": str(work), "TMPDIR": str(work / "tmp"), "OMP_NUM_THREADS": "2",
                     "OPENBLAS_NUM_THREADS": "2", "MKL_NUM_THREADS": "2"}
        if tables:
            variables.update(DM_TABLES=str(tables), DM_ENGINE=engine)
        variables.update(extra or {})
        table = ", ".join(f'{key} = {json.dumps(value)}' for key, value in variables.items())
        extra = f'cwd = "{work}"\nenv = {{ {table} }}\n'
    return f"""[mcp_servers.python]
command = "{command}"
args = {json.dumps(arguments)}
{extra}required = true
startup_timeout_sec = 300
tool_timeout_sec = 180
default_tools_approval_mode = "approve"
"""


def kernel_sandbox_args(denied, work, tables=None, engine=None, extra=None):
    """Bubblewrap arguments for the kernel: Codex runs MCP servers outside its own sandbox."""
    python = ROOT.parent / ".venv/bin/python"
    # No --die-with-parent: it follows the spawning thread, and Codex's worker threads exit when
    # idle. The kernel already stops when its stdin closes, including if Codex dies.
    sandbox = [
        "--new-session", "--unshare-net", "--unshare-pid",
        "--ro-bind", "/", "/", "--dev", "/dev", "--proc", "/proc", "--tmpfs", "/tmp",
    ]
    for path in denied:
        sandbox += ["--tmpfs", str(path)] if path.is_dir() else ["--ro-bind", "/dev/null", str(path)]
    sandbox += ["--bind", str(work), str(work), "--chdir", str(work)]
    sandbox += ["--setenv", "HOME", str(work), "--setenv", "TMPDIR", str(work / "tmp")]
    for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        sandbox += ["--setenv", name, "2"]
    if tables:
        sandbox += ["--setenv", "DM_TABLES", str(tables), "--setenv", "DM_ENGINE", engine]
    for name, value in (extra or {}).items():
        sandbox += ["--setenv", name, value]
    return sandbox + [str(python), str(ROOT / "kernel/kernel.py")]


def write_home(home, role, split, work, args, tables=None, today=None):
    home.mkdir(parents=True, exist_ok=True)
    base = pathlib.Path(args.instructions).read_text(encoding="utf8")
    rulebook = (split / "rulebook.md").read_text(encoding="utf8")
    # Shared text first, so every role and question reuses one cached prefix.
    instructions = home / "instructions.md"
    instructions.write_text(base + rulebook + "\n\n" + ROLE_INSTRUCTIONS[role], encoding="utf8")
    limit = args.refiner_budget if role == "refiner" else args.solver_budget
    overrides = BUDGET_OVERRIDES.format(
        limit=limit, reminder=limit // 2, reserve=args.finalize_reserve
    ) if args.budget else ""
    python_home = pathlib.Path(os.path.realpath(ROOT.parent / ".venv/bin/python")).parents[1]
    keep = [
        ROOT.parent / ".venv", python_home, split / "data", split / "rulebook.md",
        split / "calendar.csv", ROOT / "kernel",
    ]
    # The refiner never sees cleaned tables: its check must not share a preprocessing bug.
    if tables and role in ENGINES:
        keep.append(tables)
    else:
        tables = None
    denied_paths = deny_except(pathlib.Path.home(), keep)
    denied = "\n".join(f'"{path}" = "deny"' for path in denied_paths)
    # Isolation is enforced where code runs: the kernel's own bubblewrap sandbox gets the full deny
    # list. Codex has no shell or file tools here, and any deny in its profile sends every internal
    # file read through a freshly sandboxed helper, which at hundreds of sessions jams the host.
    codex_denied = "" if getattr(args, "codex_full_read", True) else '"/tmp" = "deny"\n' + denied
    (work / "tmp").mkdir(parents=True, exist_ok=True)
    extra = {"DM_TODAY": today, "DM_CALENDAR": str(split / "calendar.csv")} if today else {}
    if getattr(args, "dates", False):
        extra["DM_TOOLKIT"] = "1"
    if getattr(args, "submit_tool", False):
        extra["DM_SUBMIT_TOOL"] = "1"
    if getattr(args, "checks", False):
        extra["DM_CHECKS"] = "1"
    kernel_table = kernel_mcp_table(denied_paths, work, tables, ENGINES.get(role), args, extra)
    tokenizer = f'tool_output_tokenizer_path = "{args.tokenizer}"\n' if args.tokenizer else ""
    (home / "config.toml").write_text(
        f"""model = "dm"
model_provider = "local"
model_context_window = {args.context_window}
model_auto_compact_token_limit = {args.compact_limit}
tool_output_token_limit = {args.tool_limit}
model_instructions_file = "{instructions}"
approval_policy = "never"
default_permissions = "session"
web_search = "disabled"
project_doc_max_bytes = 0
# The real clock must never reach the model: "today" is only ever the question's as_of_date.
include_environment_context = false
include_permissions_instructions = false
minimal_tools = true
{f'model_reasoning_effort = "{args.reasoning_effort}"' if args.reasoning_effort else ""}
{PATCH_SETTINGS if args.patches else ""}{tokenizer}
[model_providers.local]
name = "local"
base_url = "{server_urls(args)[0]}"
wire_api = "responses"
requires_openai_auth = false

# The contest image runs without network, so nothing may phone home.
[analytics]
enabled = false

[skills]
include_instructions = false

[skills.bundled]
enabled = false

[features]
view_image = false
plugins = false
apps = false
memories = false
shell_snapshot = false
shell_tool = false
unified_exec = false
apply_patch_freeform = false
js_repl = false
multi_agent = false
goals = false
tool_search = false

# Each session owns one persistent Python kernel, sandboxed separately from Codex.
{kernel_table}
# Sessions see the split's data and their own folder, never answers or each other.
[permissions.session.filesystem]
":root" = "read"
":tmpdir" = "write"
{codex_denied}

[permissions.session.filesystem.":project_roots"]
"." = "write"

[permissions.session.network]
enabled = false

{overrides}
""",
        encoding="utf8",
    )


class Ranks:
    """Sends each new session to the DP worker with the fewest live sessions.

    A session keeps its worker for life, because prefix caches are per GPU.
    """

    def __init__(self):
        self.lock = threading.Lock()
        self.live = collections.Counter()

    def acquire(self, dp_size):
        with self.lock:
            rank = min(range(dp_size), key=lambda r: (self.live[r], r))
            self.live[rank] += 1
            return rank

    def release(self, rank):
        with self.lock:
            self.live[rank] -= 1


RANKS = Ranks()


def server_urls(args):
    """--base-url may list several servers, comma-separated, each with args.dp_size workers."""
    return [url.strip().rstrip("/") for url in str(args.base_url).split(",") if url.strip()]
LIVE_PROCESSES = set()


def blank_warning(catalog):
    """Puts tables with group blanks at the top: filtering on such a column drops rows silently."""
    tables = re.findall(r"^### (\S+).*?(?=^### |\Z)", catalog, re.S | re.M)
    affected = [name for name, block in re.findall(r"^### (\S+)(.*?)(?=^### |\Z)", catalog, re.S | re.M) if "continuation lines" in block]
    if not affected:
        return ""
    return (
        f"WARNING: in {', '.join(affected)}, many rows have blank key, date or status cells on continuation "
        "lines. Filtering or joining on the plain columns silently drops those rows and can lose about half "
        "the data. Read how this rulebook treats blank cells before choosing between a column and its "
        "`__filled` version.\n\n"
    )


def run_session(index, q, role, prompt, work, split, out_dir, args, sampled=False, tag=None, seed=None, no_brief=False, number=0):
    """Runs one isolated agent session, pinned to a single DP worker for its whole life."""
    rank = RANKS.acquire(len(server_urls(args)) * args.dp_size)
    try:
        return run_pinned_session(rank, q, role, prompt, work, split, out_dir, args, sampled=sampled, tag=tag, seed=seed,
                                  no_brief=no_brief, number=number)
    finally:
        RANKS.release(rank)


def run_pinned_session(rank, q, role, prompt, work, split, out_dir, args, sampled=False, tag=None, seed=None, no_brief=False,
                       number=0):
    tag = tag or role
    home = out_dir / "home" / q["id"] / tag
    tables = args.tables_cache / q["business_id"] if args.tables else None
    write_home(home, role, split, work, args, tables, q["as_of_date"])
    if tables and role in ENGINES:
        catalog = (tables / "catalog.md").read_text(encoding="utf8")
        catalog = catalog.split("\n\n## Business brief")[0]
        if not no_brief and role != "explorer":
            import brief
            catalog += brief.for_attempt(tables, number)
        if getattr(args, "checks", False):
            catalog = blank_warning(catalog) + catalog
        prompt = prompt.replace("\nQuestion: ", f"\n{catalog}\n\nQuestion: ", 1)
    start = time.time()
    continues = getattr(args, "continues", 3)
    routing = [
        # Several servers: the slot picks the server, then the DP worker inside it.
        "-c", f'model_providers.local.base_url="{server_urls(args)[rank // args.dp_size]}"',
        "-c", 'model_providers.local.http_headers={"X-Data-Parallel-Rank"="%s"%s%s}'
        % (rank % args.dp_size, ', "X-Sampling"="1"' if sampled else "", f', "X-Sampling-Seed"="{seed}"' if seed is not None else ""),
    ]
    # Sessions are recorded (not --ephemeral) when they may need resuming.
    command = [args.codex, "--json", "--skip-git-repo-check", *([] if continues else ["--ephemeral"]), "-C", str(work), *routing, prompt]
    env = {**os.environ, "CODEX_HOME": str(home), "PATH": f"{args.pybin}:{os.environ['PATH']}"}
    budget = args.timeout
    if getattr(args, "deadline", None):
        budget = max(1, min(budget, args.deadline - time.time()))
    chars_left = OUTPUT_TOKEN_CAP * CHARS_PER_TOKEN if OUTPUT_TOKEN_CAP > 0 else None
    stdout, code, stderr, used = run_codex(command, env, work, budget, chars_left)
    if chars_left is not None:
        chars_left -= used
    resumed, idle = 0, 0
    # A session that ends its turn with a plan instead of a tool call stops mid-work. It is resumed
    # until it submits an answer or its time runs out: resuming keeps its findings, where a fresh
    # retry would redo them. Two resumes in a row without any tool call mean it is stuck talking.
    # A response cut off at the output cap fails the turn (non-zero exit) and was never resumed: on
    # public that was ~45% of the attempts that ended with no answer. It is resumed like a stopped turn.
    last_chunk = stdout
    # A capped attempt (-2) is not resumed: its budget is spent, and early stopping gives the question
    # fresh attempts instead.
    while (submitted_answer(work) is None and resumed < continues and idle < 2 and code not in (-2, -3)
           and not BUDGET.exhausted() and (code == 0 or CUT_OFF in last_chunk)):
        left = budget - (time.time() - start)
        if left < 60:
            break
        resumed += 1
        prompt_next = LENGTH_PROMPT if CUT_OFF in last_chunk else CONTINUE_PROMPT
        more, code, stderr, used = run_codex([args.codex, "resume", "--last", "--json", "--skip-git-repo-check", *routing, prompt_next],
                                             env, work, left, chars_left)
        if chars_left is not None:
            chars_left -= used
        stdout += "\n" + more
        last_chunk = more
        idle = 0 if '"type":"mcp_tool_call"' in more else idle + 1
    if code in (-3, -2) and submitted_answer(work) is None:
        # "Finish now": a session interrupted near the deadline or the budget's end (-3), or one that hit
        # its own token cap (-2, a soft cap), gets one short turn to submit what it has instead of losing
        # its work (a hard cap turned long-but-right attempts into empties: public 0.715 -> 0.668).
        left = budget - (time.time() - start)
        if left > 30:
            more, code, stderr, _ = run_codex([args.codex, "resume", "--last", "--json", "--skip-git-repo-check", *routing,
                                               FINISH_PROMPT], env, work, min(left, 300), FINISH_TOKENS * CHARS_PER_TOKEN,
                                              interruptible=False)
            stdout += "\n" + more
            resumed += 1
    (out_dir / "trace" / f"{q['id']}.{tag}.jsonl").write_text(stdout, encoding="utf8")

    last, usage, commands, compactions, errors = None, {}, [], 0, []
    totals = {}
    for line in stdout.splitlines():
        try:
            event = json.loads(line)
        except json.JSONDecodeError:
            continue
        kind, item = event.get("type"), event.get("item") or {}
        if kind == "item.completed":
            if item.get("type") == "agent_message":
                last = item.get("text")
            elif item.get("type") == "mcp_tool_call" and item.get("tool") != "submit_answer":
                texts = (item.get("result") or {}).get("content") or []
                output = "\n".join(part.get("text", "") for part in texts)
                commands.append(((item.get("arguments") or {}).get("code"), output))
            elif "compaction" in str(item.get("type")):
                compactions += 1
        elif kind == "turn.completed":
            for key, value in (event.get("usage") or {}).items():
                if isinstance(value, (int, float)):
                    totals[key] = totals.get(key, 0) + value
            usage = totals
        elif kind in ("turn.failed", "error"):
            errors.append(str(event)[:300])
    return {
        "role": role, "rank": rank, "pred": normalize_answer(submitted_answer(work) or final_json(last)), "last": last, "exit": code,
        "resumed": resumed,
        "seconds": round(time.time() - start, 1), "tool_calls": len(commands),
        "commands": commands, "compactions": compactions, "usage": usage,
        "errors": errors, "stderr": stderr if code else "",
    }


CUT_OFF = "reason: max_output_tokens"
LENGTH_PROMPT = (
    "Your last response was cut off because it was too long. Do not restate your reasoning. Make the next "
    "python call now (the kernel may have restarted, so reload what you need), or call submit_answer if you "
    "already have the answer."
)
CONTINUE_PROMPT = (
    "You ended your turn before finishing. Continue the work with the python tool (the kernel may have "
    "restarted, so reload what you need) and finish by calling submit_answer."
)


# Output budget per attempt, counted live from the streamed reasoning, messages and code (about 3.2
# characters per output token on train). Train: attempts past 40k tokens were right 20-57% of the time
# and used 41% of all tokens; a fresh attempt is right ~90%. A capped attempt ends, and early stopping
# gives the question fresh attempts instead.
# Off by default. Harmless on train, but public questions need more tokens: public empty attempts rose
# 15% -> 23% -> 28% and PA fell 0.715 -> 0.683 -> 0.668 for no cap / 50k / 35k.
OUTPUT_TOKEN_CAP = int(os.environ.get("DM_ATTEMPT_TOKENS", "0"))
CHARS_PER_TOKEN = 3.2


RESPONSE_TOKENS = int(os.environ.get("SGLANG_RESPONSES_MAX_OUTPUT", "24000"))


def streamed_chars(line):
    """Visible output characters in one Codex JSON event (0 for anything else). A response cut off at the
    server's per-response limit streams nothing, so it counts as a full response of hidden tokens."""
    if CUT_OFF in line and '"type":"error"' in line:
        return int(RESPONSE_TOKENS * CHARS_PER_TOKEN)
    if '"item.completed"' not in line:
        return 0
    try:
        item = json.loads(line).get("item") or {}
    except ValueError:
        return 0
    return len(item.get("text") or "") + len(json.dumps(item.get("arguments") or "", ensure_ascii=False))


class Budget:
    """Output tokens used by the whole run (sessions, alignment, spotlight), and the "finish now" signal.

    With a token budget the run simulates the contest machine on faster GPUs: the budget, not the clock,
    decides how many attempts fit. FINISH is set near the deadline or the budget's end."""

    def __init__(self):
        import threading

        self.lock = threading.Lock()
        self.used = 0
        self.limit = 0  # 0: no token budget.
        self.finish = threading.Event()

    def add(self, tokens):
        with self.lock:
            self.used += int(tokens or 0)
            if self.limit and self.used >= self.limit and not self.finish.is_set():
                self.finish.set()
                print(f"token budget reached ({self.used} >= {self.limit}): finishing live sessions", flush=True)

    def exhausted(self):
        return self.finish.is_set()


BUDGET = Budget()
FINISH_TOKENS = 6000
FINISH_PROMPT = (
    "Time is almost up. Do not start new analysis. If you already have an answer, call submit_answer with "
    "it now. If you have a likely answer from the work so far, submit that. Otherwise submit "
    '{"type": "abstain"}.'
)


def chat_tokens(payload):
    """Counts a chat completion's output tokens against the run budget; returns the payload."""
    BUDGET.add(((payload or {}).get("usage") or {}).get("completion_tokens", 0))
    return payload


def run_codex(command, env, work, limit, chars_left=None, interruptible=True):
    """Runs one Codex invocation in the work folder; returns (stdout, exit code, stderr tail, chars used).

    Stops it at the time limit (-1), when its streamed output passes chars_left (-2), or, if
    interruptible, when the run's FINISH signal is set (-3), so the session can be asked to finish."""
    import threading

    process = subprocess.Popen(command, env=env, cwd=str(work), stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
                               stderr=subprocess.PIPE, text=True)
    LIVE_PROCESSES.add(process)
    lines, err, used, capped = [], [], [0], [False]

    def read_out():
        for line in process.stdout:
            lines.append(line)
            used[0] += streamed_chars(line)
            if chars_left is not None and used[0] > chars_left and not capped[0]:
                capped[0] = True
                process.kill()

    reader = threading.Thread(target=read_out, daemon=True)
    errors = threading.Thread(target=lambda: err.append(process.stderr.read()), daemon=True)
    reader.start()
    errors.start()
    end, finishing = time.time() + limit, False
    try:
        while True:
            try:
                process.wait(timeout=2)
                code = process.returncode
                break
            except subprocess.TimeoutExpired:
                if interruptible and BUDGET.finish.is_set():
                    finishing = True
                    process.kill()
                    process.wait()
                    code = -3
                    break
                if time.time() > end:
                    process.kill()
                    process.wait()
                    code = -1
                    break
    finally:
        LIVE_PROCESSES.discard(process)
    reader.join(timeout=30)
    errors.join(timeout=5)
    BUDGET.add(used[0] / CHARS_PER_TOKEN)
    stderr = (err[0] if err else "")[-1500:]
    if capped[0]:
        return "".join(lines), -2, "output cap", used[0]
    if finishing:
        return "".join(lines), -3, "finish", used[0]
    return "".join(lines), code, ("timeout" if code == -1 else stderr), used[0]


def salvage(session, question, args):
    """Extracts a final answer from a session that concluded without the required JSON line."""
    text = (session.get("last") or "").strip()
    outputs = [output for _, output in session["commands"][-2:] if output]
    if not text and not outputs:
        return None
    evidence = "\n\n".join([text[-3000:], *(output[-1200:] for output in outputs)])
    prompt = (
        "An analyst worked on this question and stopped before writing the final JSON line.\n"
        f"Question: {question}\n\nEnd of the analyst's work:\n{evidence}\n\n"
        "If the work reaches a clear conclusion, output only that conclusion as one line of JSON, for "
        'example {"type":"number","answer":48250000}. Allowed types: number, percent, string, date, '
        'boolean, list, table, unanswerable. If it does not reach one, output {"type":"abstain"}.'
    )
    body = {
        "model": "dm", "messages": [{"role": "user", "content": prompt}],
        "temperature": 0, "max_tokens": 600,
        "chat_template_kwargs": {"enable_thinking": False},
    }
    request = urllib.request.Request(
        f"{server_urls(args)[0]}/chat/completions", json.dumps(body).encode(),
        {"content-type": "application/json", "X-Data-Parallel-Rank": str(session["rank"])},
    )
    try:
        with urllib.request.urlopen(request, timeout=300) as response:
            content = json.load(response)["choices"][0]["message"].get("content")
    except (OSError, ValueError, KeyError, IndexError):
        return None
    return normalize_answer(final_json(content))


def answered(pred):
    return bool(pred) and pred.get("type") != "abstain" and valid_format(pred)


def run_with_recovery(index, q, role, prompt, work, split, out_dir, args):
    """Retries a failed session once; a changed prompt also breaks a deterministic loop.

    Only a session that finished normally may be salvaged. On train, answers extracted from
    finished sessions were right 73% of the time, and from failed sessions only 33%.
    """
    session = run_session(index, q, role, prompt, work, split, out_dir, args)
    if session["exit"] != 0 and session["pred"] is None and may_retry(args):
        first = session
        # A reasoning loop under greedy decoding repeats on retry; sampling breaks it.
        looped = "max_output_tokens" in str(session.get("errors"))
        sampled = bool(getattr(args, "sampled_retry", False) and looped)
        session = run_session(index, q, role, prompt + RETRY_NUDGE, work, split, out_dir, args, sampled=sampled)
        session["retried"] = True
        session["sampled"] = sampled
        session["usage"] = merge_usage(first["usage"], session["usage"])
        session["seconds"] += first["seconds"]
    if session["pred"] is None and session["exit"] == 0:
        session["pred"] = salvage(session, q["question"], args)
        session["salvaged"] = session["pred"] is not None
    # A session can stop in mid-work, ending its turn without a tool call or a conclusion.
    if not answered(session["pred"]) and session["exit"] == 0 and not session.get("retried") and may_retry(args):
        first = session
        session = run_session(index, q, role, prompt + RETRY_NUDGE, work, split, out_dir, args)
        session["retried"] = True
        session["usage"] = merge_usage(first["usage"], session["usage"])
        session["seconds"] += first["seconds"]
        if session["pred"] is None and session["exit"] == 0:
            session["pred"] = salvage(session, q["question"], args)
            session["salvaged"] = session["pred"] is not None
    return session


def merge_usage(first, second):
    return {key: first.get(key, 0) + second.get(key, 0) for key in {*first, *second}}


def may_retry(args):
    """Retries are the first thing dropped when a timed run falls behind its schedule."""
    pace = getattr(args, "behind_pace", None)
    return not (pace and pace())


def decide(a, b, refined):
    """Agreement first, then the refiner. A lone answer counts only if nothing contradicts it."""
    if agree(a, b):
        return a, "agreed"
    if agree(refined, a) or agree(refined, b):
        return refined, "refined"
    candidates = [(label, pred) for label, pred in (("solver_a_only", a), ("solver_b_only", b), ("refiner_only", refined)) if answered(pred)]
    if len(candidates) == 1:
        label, pred = candidates[0]
        return pred, label
    return {"type": "abstain"}, "unresolved"


def arbitrate(index, q, prompt, a, b, root, split, out_dir, args):
    """A short tie-break between two solvers, used when the refiner gave no verdict."""
    candidates = f"\n\nCandidate 1: {json.dumps(a, ensure_ascii=False)}\nCandidate 2: {json.dumps(b, ensure_ascii=False)}"
    return run_session(index, q, "arbiter", prompt + candidates, root / "arbiter", split, out_dir, args)


def agree(a, b):
    """True when two solver outputs would be scored as the same answer."""
    if a is None or b is None or a.get("type") in SKIP or a.get("type") != b.get("type"):
        return False
    return valid_format(a) and valid_format(b) and is_correct(b, a)


def work_log(session):
    parts = [f"Final message:\n{session['last']}\n"]
    for command, output in session["commands"]:
        parts.append(f"$ {command}\n{(output or '')[:1500]}\n")
    return "\n".join(parts)


SPOTLIGHT_URL = None  # Set when --rule-spotlight is on: the server that picks the deciding rule rows.


def question_prompt(q, split):
    data = split / "data" / q["business_id"]
    readme = (data / "README.md").read_text(encoding="utf8")
    rules = ""
    if SPOTLIGHT_URL:
        import spotlight
        rules = spotlight.spotlight(q, split, SPOTLIGHT_URL)
    return (
        f"Data directory (read-only): {data}\nToday (as_of_date): {q['as_of_date']}\n"
        f"Calendar: {split / 'calendar.csv'}\n\nREADME of this business:\n{readme}\n\n"
        f"Question: {q['question']}{rules}"
    )


def run_solver(index, q, role, split, out_dir, args):
    """One solver session for a question, with the usual recovery."""
    root = out_dir / "work" / q["id"]
    return run_with_recovery(index, q, role, question_prompt(q, split), root / role, split, out_dir, args)


def finish_question(index, q, sessions, split, out_dir, args, start):
    """Decision once both solvers have run: agreement, else refiner, else arbiter, else abstain."""
    prompt = question_prompt(q, split)
    root = out_dir / "work" / q["id"]
    a, b = sessions["solver_a"]["pred"], sessions["solver_b"]["pred"]
    refined = None
    if agree(a, b) or not args.refine:
        final, stage = decide(a, b, None)
    else:
        work = root / "refiner"
        (work / "solver_a.md").write_text(work_log(sessions["solver_a"]), encoding="utf8")
        (work / "solver_b.md").write_text(work_log(sessions["solver_b"]), encoding="utf8")
        sessions["refiner"] = run_with_recovery(index, q, "refiner", prompt, work, split, out_dir, args)
        refined = sessions["refiner"]["pred"]
        final, stage = decide(a, b, refined)
        if stage == "unresolved" and args.arbiter and answered(a) and answered(b) and not answered(refined):
            sessions["arbiter"] = arbitrate(index, q, prompt, a, b, root, split, out_dir, args)
            chosen = sessions["arbiter"]["pred"]
            if agree(chosen, a) or agree(chosen, b):
                final, stage = chosen, "arbitrated"
    return {
        "id": q["id"], "business_id": q["business_id"], "stage": stage, "final": final,
        "a": a, "b": b, "seconds": round(time.time() - start, 1),
        "sessions": {r: {k: v for k, v in s.items() if k not in ("commands", "last")} for r, s in sessions.items()},
    }


def single_answer(q, session, start):
    """The coverage-pass decision: one solver's answer, used until the full pipeline replaces it."""
    pred = session["pred"]
    return {
        "id": q["id"], "business_id": q["business_id"], "stage": "single" if answered(pred) else "single_failed",
        "final": pred if answered(pred) else {"type": "abstain"}, "seconds": round(time.time() - start, 1),
        "sessions": {"solver_a": {k: v for k, v in session.items() if k not in ("commands", "last")}},
    }


def arms_confirm(answer, preds, arms):
    """False when one arm's own largest group (2+ votes) backs a different answer.

    Measured on two public runs where both arms had the same context, a strict "every arm must back it"
    rule vetoed 4-5% of answers for noise alone; this weighted rule vetoes only a converged arm.
    """
    if not arms or len(arms) != len(preds):
        return True
    for arm in set(arms):
        own = vote_groups([p for p, a in zip(preds, arms) if a == arm])
        if own and len(own[0]) >= 2 and not agree(answer, own[0][0]) and not any(agree(answer, g[0]) for g in own
                                                                                  if len(g) == len(own[0])):
            return False
    return True


def tied(groups):
    """True when the two largest agreeing groups are the same size: attempt order must not decide."""
    return len(groups) > 1 and len(groups[0]) == len(groups[1])


def vote_groups(preds):
    """Groups answered predictions that agree, largest group first."""
    groups = []
    for pred in preds:
        pred = normalize_answer(pred) if isinstance(pred, dict) else pred
        if not answered(pred):
            continue
        for group in groups:
            if agree(group[0], pred):
                group.append(pred)
                break
        else:
            groups.append([pred])
    return sorted(groups, key=len, reverse=True)


def run_attempts(index, q, split, out_dir, args, numbers):
    """Runs the given attempt numbers of a question in parallel: {tag: session}."""
    root = out_dir / "work" / q["id"]
    prompt = question_prompt(q, split)

    def attempt(i):
        role = SOLVERS[i % len(SOLVERS)]
        tag = f"{role}_v{i}"
        (root / tag).mkdir(parents=True, exist_ok=True)
        # Two arms, crossed with the engines (0 a+T, 1 b+R, 2 a+R, 3 b+T, ...): arm R does not see the
        # shared business brief, so an error the brief spread to every attempt is not confirmed by R.
        no_brief = bool(getattr(args, "brief_arms", False)) and ((i + 1) // 2) % 2 == 1
        session = run_session(index, q, role, prompt, root / tag, split, out_dir, args, sampled=not (i == 0 and getattr(args, "greedy_first", False)), tag=tag,
                              seed=1000 + i, no_brief=no_brief, number=i)
        session["arm"] = "R" if no_brief else "T"
        return tag, session

    with cf.ThreadPoolExecutor(max(1, len(numbers))) as pool:
        return dict(pool.map(attempt, numbers))


def solve_vote(index, q, split, out_dir, args):
    """N independent sampled attempts, alternating the two engines; answer when k of them agree.

    Agreement across independent attempts is the best confidence signal measured on public
    (5 of 6 agreeing runs: 91% precision). Each attempt has its own seed so the attempts differ.
    """
    start = time.time()
    root = out_dir / "work" / q["id"]
    prompt = question_prompt(q, split)

    def attempt(i):
        role = SOLVERS[i % len(SOLVERS)]
        tag = f"{role}_v{i}"
        (root / tag).mkdir(parents=True, exist_ok=True)
        return tag, run_session(index, q, role, prompt, root / tag, split, out_dir, args, sampled=not (i == 0 and getattr(args, "greedy_first", False)), tag=tag, seed=1000 + i)

    with cf.ThreadPoolExecutor(args.votes) as pool:
        sessions = dict(pool.map(attempt, range(args.votes)))
    preds = [s["pred"] for s in sessions.values()]
    groups = vote_groups(preds)
    top = groups[0] if groups else []
    if len(top) >= args.vote_k:
        final, stage = top[0], f"vote{len(top)}of{args.votes}"
    else:
        final, stage = {"type": "abstain"}, f"split{len(top)}of{args.votes}"
    a = sessions.get("solver_a_v0", {}).get("pred")
    b = sessions.get("solver_b_v1", {}).get("pred")
    return {
        "id": q["id"], "business_id": q["business_id"], "stage": stage, "final": final, "a": a, "b": b,
        "votes": preds, "seconds": round(time.time() - start, 1),
        "sessions": {r: {k: v for k, v in s.items() if k not in ("commands", "last")} for r, s in sessions.items()},
    }


def solve_question(index, q, split, out_dir, args):
    """Runs the solvers and, on disagreement, the refiner. Needs no reference answers."""
    start = time.time()
    with cf.ThreadPoolExecutor(len(SOLVERS)) as pool:
        futures = {role: pool.submit(run_solver, index, q, role, split, out_dir, args) for role in SOLVERS}
        sessions = {role: future.result() for role, future in futures.items()}
    return finish_question(index, q, sessions, split, out_dir, args, start)


def run_question(index, q, ref, split, out_dir, args):
    row = (solve_vote if getattr(args, "votes", 0) else solve_question)(index, q, split, out_dir, args)
    a, b, final = row.pop("a"), row.pop("b"), row["final"]
    return {
        **row, "ref_type": ref["type"], "score": score(final, ref), "score_a": score(a, ref),
        "score_b": score(b, ref),
        "score_gate": score(a if row["stage"] == "agreed" else {"type": "abstain"}, ref),
    }


def pa(values):
    values = list(values)
    return round(sum(values) / len(values), 3) if values else None


def summarize(name, rows):
    sessions = [s for r in rows for s in r["sessions"].values()]
    inputs = [s["usage"].get("input_tokens", 0) for s in sessions]
    outputs = [s["usage"].get("output_tokens", 0) for s in sessions]
    cached = sum(s["usage"].get("cached_input_tokens", 0) for s in sessions)
    return {
        "name": name, "n": len(rows),
        "PA_solver_a": pa(r["score_a"] for r in rows), "PA_solver_b": pa(r["score_b"] for r in rows),
        "PA_agree_gate": pa(r["score_gate"] for r in rows), "PA_final": pa(r["score"] for r in rows),
        "right": sum(r["score"] == 1 for r in rows), "wrong": sum(r["score"] == -1 for r in rows),
        "abstain": sum(r["score"] == 0 for r in rows),
        "stages": dict(collections.Counter(r["stage"] for r in rows)),
        "sessions": len(sessions),
        "sessions_failed": sum(bool(s["errors"]) or s["exit"] != 0 for s in sessions),
        "no_json": sum(s["pred"] is None for s in sessions),
        "compacted": sum(s["compactions"] > 0 for s in sessions),
        "input_p50": int(statistics.median(inputs)), "input_max": max(inputs),
        "output_p50": int(statistics.median(outputs)), "output_max": max(outputs),
        "cache_hit": round(cached / max(sum(inputs), 1), 3),
        "tools_p50": statistics.median(s["tool_calls"] for s in sessions),
        "question_sec_p50": statistics.median(r["seconds"] for r in rows),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--name", required=True)
    parser.add_argument("--split", default=str(ROOT.parent / "data/train"))
    parser.add_argument("--n", type=int, default=40, help="questions to sample; 0 runs all")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--random-sample", dest="stratify", action="store_false",
                        help="sample uniformly, keeping the real answer-type mix")
    parser.add_argument("--workers", type=int, default=8, help="questions in flight")
    parser.add_argument("--dp-size", type=int, default=2, help="contest machine has 2 GPUs")
    parser.add_argument("--codex", default=str(ROOT.parent / ".venv/bin/codex-exec"))
    parser.add_argument("--pybin", default=str(ROOT.parent / ".venv/bin"))
    parser.add_argument("--base-url", default="http://127.0.0.1:8012/v1")
    parser.add_argument("--context-window", type=int, default=80000)
    parser.add_argument("--compact-limit", type=int, default=48000)
    parser.add_argument("--tool-limit", type=int, default=4000)
    parser.add_argument("--tokenizer", default="")
    parser.add_argument("--budget", action="store_true", help="enable budgets and finalization")
    parser.add_argument("--no-patches", dest="patches", action="store_false",
                        help="disable pre-compaction flush and compaction prefix reuse")
    parser.add_argument("--solver-budget", type=int, default=24000)
    parser.add_argument("--refiner-budget", type=int, default=16000)
    parser.add_argument("--finalize-reserve", type=int, default=4000)
    parser.add_argument("--no-refine", dest="refine", action="store_false")
    parser.add_argument("--no-tables", dest="tables", action="store_false",
                        help="give solvers raw files only")
    parser.add_argument("--timeout", type=int, default=900)
    parser.add_argument("--out", default=str(ROOT / "runs"))
    parser.add_argument("--no-sandbox", dest="sandbox", action="store_false")
    parser.add_argument("--group", choices=("all", "dev", "holdout"), default="all")
    parser.add_argument("--instructions", default=str(ROOT / "instructions.md"))
    parser.add_argument("--ids-from", default="", help="earlier run whose questions to reuse")
    parser.add_argument("--businesses", default="", help="comma-separated business ids")
    parser.add_argument("--tables-dir", default="", help="prepared tables to use instead of the default cache")
    parser.add_argument("--votes", type=int, default=0, help="N independent sampled attempts per question (0: two solvers + refiner)")
    parser.add_argument("--vote-k", type=int, default=3, help="answer only when this many attempts agree")
    parser.add_argument("--codex-deny", dest="codex_full_read", action="store_false",
                        help="also put the deny list in Codex's own profile (slow: sandboxed file helper)")
    parser.add_argument("--brief-arms", action="store_true",
                        help="half the attempts (crossed with engines) do not see the business brief; an answer needs both arms")
    parser.add_argument("--brief", action="store_true",
                        help="explore each business first and add a verified brief to its catalog (edits the tables folder)")
    parser.add_argument("--rule-spotlight", action="store_true",
                        help="quote the rulebook rows that decide each question next to it")
    parser.add_argument("--align", action="store_true",
                        help="read status labels against the rulebook once per business (edits the tables folder)")
    parser.add_argument("--continues", type=int, default=3,
                        help="resume a session that stops without an answer, until it answers, times out, "
                        "makes no tool call twice in a row, or reaches this many resumes")
    parser.add_argument("--sampled-retry", action="store_true",
                        help="retry a session that hit the output cap with sampling (X-Sampling header)")
    parser.add_argument("--no-dates", dest="dates", action="store_false", help="no date toolkit")
    parser.add_argument("--no-arbiter", dest="arbiter", action="store_false", help="no tie-break")
    parser.add_argument("--no-submit-tool", dest="submit_tool", action="store_false", help="JSON line answers")
    parser.add_argument("--checks", action="store_true", help="answer warnings and catalog warnings")
    parser.add_argument("--reasoning-effort", default="")
    args = parser.parse_args()
    args.python, args.bwrap = ROOT.parent / ".venv/bin/python", str(ROOT.parent / ".venv/bin/bwrap")

    split = pathlib.Path(args.split).resolve()  # Sandboxed kernels run elsewhere: relative paths break there.
    refs = {r["id"]: r for r in load_jsonl(split / "answers.jsonl")}
    questions = load_jsonl(split / "questions.jsonl")
    if args.group != "all":
        questions = [q for q in questions if business_group(q["business_id"]) == args.group]
    if args.businesses:
        wanted = set(args.businesses.split(","))
        questions = [q for q in questions if q["business_id"] in wanted]
    if args.ids_from:
        keep = {r["id"] for r in load_jsonl(pathlib.Path(args.out) / args.ids_from / "results.jsonl")}
        questions = sorted((q for q in questions if q["id"] in keep), key=lambda q: q["id"])
    else:
        questions = sample(questions, refs, args.n, args.seed, args.stratify)
    args.tables_cache = pathlib.Path(args.tables_dir).resolve() if args.tables_dir else ROOT / "parsed" / split.name
    if args.tables:
        process_split(split, args.tables_cache)
    if getattr(args, "rule_spotlight", False):
        global SPOTLIGHT_URL
        SPOTLIGHT_URL = server_urls(args)[0]
    if args.tables and getattr(args, "align", False):
        import align
        # Writes into the tables folder: point --tables-dir at a run-specific copy.
        align.align_split(split, args.tables_cache, server_urls(args)[0])
    if args.tables:
        empty = sorted({q["business_id"] for q in questions_for_check(split)
                        if not any((args.tables_cache / q["business_id"]).glob("*.parquet"))})
        if empty:
            raise SystemExit(f"no prepared tables in {args.tables_cache} for: {', '.join(empty[:10])}")
    out_dir = pathlib.Path(args.out) / args.name
    shutil.rmtree(out_dir, ignore_errors=True)
    (out_dir / "trace").mkdir(parents=True)
    if args.tables and getattr(args, "brief", False):
        import brief
        # Writes into the tables folder: point --tables-dir at a run-specific copy.
        brief.build(split, args.tables_cache, out_dir, args, run_session, server_urls(args)[0])
    for question in questions:
        for role in ROLE_INSTRUCTIONS:
            (out_dir / "work" / question["id"] / role).mkdir(parents=True)

    lock = threading.Lock()
    results = open(out_dir / "results.jsonl", "w", encoding="utf8")

    def run_and_save(pair):
        row = run_question(pair[0], pair[1], refs[pair[1]["id"]], split, out_dir, args)
        with lock:
            results.write(json.dumps(row, ensure_ascii=False) + "\n")
            results.flush()
        return row

    with cf.ThreadPoolExecutor(args.workers) as pool:
        rows = list(pool.map(run_and_save, enumerate(questions)))
    report = summarize(args.name, rows)
    (out_dir / "summary.json").write_text(json.dumps(report, indent=1), encoding="utf8")
    print(json.dumps(report))


if __name__ == "__main__":
    main()
