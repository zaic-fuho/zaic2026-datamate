#!/usr/bin/env python3
"""MCP stdio server exposing one persistent Python kernel to one agent session."""
import ast
import contextlib
import io
import json
import os
import re
import resource
import signal
import sys
import threading
import time
import traceback
from pathlib import Path

CALL_TIMEOUT_SECONDS = 120
HARD_STOP_SECONDS = 300  # The alarm cannot interrupt C code, so a stuck kernel ends itself.
# A runaway pandas join raises MemoryError at this address-space limit. DuckDB cannot run under one
# (its allocator crashes), so its SQL is capped by memory_limit and any kernel by the RSS watchdog.
ADDRESS_SPACE_LIMIT_BYTES = 16 * 1024**3
RSS_LIMIT_BYTES = 24 * 1024**3
# A 7000-char clip with error hints was tried (2026-11-13) and lost on train (0.877 -> 0.847) and public
# (0.641 -> 0.597 at the 38M budget): the model asked for what it could no longer see. Kept at 20000.
MAX_OUTPUT_CHARS = 20000
TOOL_NAME = "python"
TOOL_DESCRIPTION = (
    "Run Python in a persistent kernel. Variables, imports and loaded dataframes stay in memory "
    "between calls, so load each file once and reuse it. pandas (pd), numpy (np), Path, os, re and "
    "json are already imported. The value of the last expression is displayed. Calls stop after "
    f"{CALL_TIMEOUT_SECONDS} seconds."
)
TOOL_SCHEMA = {
    "type": "object",
    "properties": {"code": {"type": "string", "description": "Python code to run"}},
    "required": ["code"],
}


SUBMIT_NAME = "submit_answer"
SUBMIT_DESCRIPTION = (
    "Submit the final answer once, when you are finished. The answer is checked and any format problem "
    "is returned so you can fix it and submit again. Types: number, percent, string, date, boolean, list, "
    "table, unanswerable, abstain."
)
SUBMIT_SCHEMA = {
    "type": "object",
    "properties": {
        "type": {"type": "string", "enum": ["number", "percent", "string", "date", "boolean", "list", "table", "unanswerable", "abstain"]},
        "answer": {"description": "The value in the JSON type this answer type requires. Omit for unanswerable and abstain."},
        "reason": {"type": "string", "description": "Why the data cannot answer; for unanswerable."},
    },
    "required": ["type"],
}


def format_problem(kind, answer):
    """Returns what is wrong with an answer's format, or None. Values are not judged here."""
    number = isinstance(answer, (int, float)) and not isinstance(answer, bool)
    if kind in ("unanswerable", "abstain"):
        return None
    if kind in ("number", "percent") and not number:
        return f"{kind} needs a JSON number with no units or separators, not {answer!r}"
    if kind == "string" and not (isinstance(answer, str) and answer.strip()):
        return f"string needs a non-empty name copied from the data, not {answer!r}"
    if kind == "date" and not (isinstance(answer, str) and re.fullmatch(r"\d{4}-\d{2}(-\d{2})?", answer)):
        return f"date needs YYYY-MM-DD, or YYYY-MM for a month, not {answer!r}"
    if kind == "boolean" and not isinstance(answer, bool):
        return f"boolean needs true or false, not {answer!r}"
    if kind == "list" and not isinstance(answer, list):
        return f"list needs a JSON array even for one item, not {answer!r}"
    if kind == "table":
        if not (isinstance(answer, dict) and isinstance(answer.get("columns"), list) and isinstance(answer.get("rows"), list)):
            return 'table needs {"columns": [...], "rows": [[...], ...]}'
        if any(not isinstance(row, list) or len(row) != len(answer["columns"]) for row in answer["rows"]):
            return "every table row needs one value per column"
    return None


def answer_warnings(kind, answer):
    """Things worth a second look. They name no rule: the agent checks its own rulebook."""
    notes = []
    if kind == "number" and isinstance(answer, float) and answer != round(answer, 0):
        notes.append("the value has decimals: check how this rulebook rounds this kind of value")
    if kind in ("number", "percent") and answer == 0:
        notes.append("the value is 0: confirm your filters really match rows, for example print the distinct "
                     "labels of the filtered column, and check the data covers this period")
    if kind in ("list", "table") and not (answer.get("rows") if isinstance(answer, dict) else answer):
        notes.append("the result is empty: confirm your filters really match rows")
    return notes


def junk_answer(answer):
    text = answer.strip().lower() if isinstance(answer, str) else ""
    return text in ("placeholder", "none", "null", "n/a", "unknown") or bool(re.fullmatch(r"[\w.-]+\.(md|csv|xlsx|json|py|txt)", text))


WARNED = {}


def submit(arguments):
    kind = arguments.get("type")
    # Tool-call parsers deliver an untyped parameter as text, so typed values arrive as JSON strings.
    if kind not in ("string", "date") and isinstance(arguments.get("answer"), str):
        try:
            arguments = {**arguments, "answer": json.loads(arguments["answer"])}
        except ValueError:
            pass
    problem = format_problem(kind, arguments.get("answer"))
    if problem:
        return f"Not accepted: {problem}. Fix it and submit again.", True
    if os.environ.get("DM_CHECKS"):
        if junk_answer(arguments.get("answer")):
            return "Not accepted: this is not an answer. Submit the real value, or abstain.", True
        notes = answer_warnings(kind, arguments.get("answer"))
        key = json.dumps(arguments, sort_keys=True, ensure_ascii=False)
        if notes and WARNED.get("last") != key:
            WARNED["last"] = key
            return "Not saved yet: " + "; ".join(notes) + ". Fix it if needed. If it is right, submit the same answer again to confirm.", True
    with open("final_answer.json", "w", encoding="utf8") as handle:
        json.dump(arguments, handle, ensure_ascii=False)
    return "Accepted. You are finished: end your turn now.", False


class CallTimeout(Exception):
    pass


def on_alarm(_signum, _frame):
    raise CallTimeout(f"call exceeded {CALL_TIMEOUT_SECONDS} seconds; state from earlier calls is kept")


def freeze_clock(today):
    """Makes the question's as-of date the only "today" that agent code can see."""
    import datetime as real

    frozen = real.datetime.fromisoformat(today)

    class FrozenDate(real.date):
        @classmethod
        def today(cls):
            return cls(frozen.year, frozen.month, frozen.day)

    class FrozenDateTime(real.datetime):
        @classmethod
        def now(cls, tz=None):
            return cls(frozen.year, frozen.month, frozen.day, 12, 0, 0, tzinfo=tz)

        @classmethod
        def today(cls):
            return cls.now()

        @classmethod
        def utcnow(cls):
            return cls.now()

    real.date, real.datetime = FrozenDate, FrozenDateTime


def new_namespace():
    import numpy as np
    import pandas as pd

    pd.set_option("display.max_columns", 50, "display.width", 180, "display.max_rows", 60)
    pd.set_option("display.max_colwidth", 60)
    namespace = {"__name__": "__main__", "pd": pd, "np": np, "Path": Path, "os": os, "re": re, "json": json}
    if os.environ.get("DM_TOOLKIT"):
        import dates

        namespace.update(dates=dates, today=dates.as_date(os.environ["DM_TODAY"]))
        namespace["lunar"] = dates.LunarCalendar(os.environ["DM_CALENDAR"])
    folder = os.environ.get("DM_TABLES")
    if folder and not any(Path(folder).glob("*.parquet")):
        # Fail loudly: a kernel with no tables makes every answer wrong while looking like it works.
        raise RuntimeError(f"no prepared tables found in {folder}")
    if folder and os.environ.get("DM_ENGINE") == "duckdb":
        import duckdb

        # The default connection, so that duckdb.sql(...) sees the same views as q(...).
        connection = duckdb.default_connection()
        connection.execute("SET memory_limit='8GB'; SET threads=2;")
        for path in sorted(Path(folder).glob("*.parquet")):
            connection.execute(f"create view \"{path.stem}\" as select * from read_parquet('{path}')")
        namespace["con"] = connection
        namespace["q"] = lambda sql: connection.sql(sql).df()
    elif folder:
        loaded = {path.stem: pd.read_parquet(path) for path in sorted(Path(folder).glob("*.parquet"))}
        namespace["tables"] = loaded
        namespace.update(loaded)
    return namespace


def clip(text):
    if len(text) <= MAX_OUTPUT_CHARS:
        return text
    half = MAX_OUTPUT_CHARS // 2
    return f"{text[:half]}\n...{len(text) - MAX_OUTPUT_CHARS} characters omitted...\n{text[-half:]}"


def user_traceback(error):
    """Keeps only the frames from the agent's own code, plus the error itself."""
    frames = [f for f in traceback.extract_tb(error.__traceback__) if f.filename == "<cell>"]
    lines = [f"line {f.lineno}: {f.line}" if f.line else f"line {f.lineno}" for f in frames]
    message = "".join(traceback.format_exception_only(type(error), error)).strip()
    return "\n".join([*lines, message])


def run_cell(code, namespace):
    """Returns (output, failed). The last expression is displayed, as in a notebook."""
    buffer = io.StringIO()
    failed = False
    with contextlib.redirect_stdout(buffer), contextlib.redirect_stderr(buffer):
        try:
            tree = ast.parse(code, "<cell>")
            last = tree.body.pop() if tree.body and isinstance(tree.body[-1], ast.Expr) else None
            signal.alarm(CALL_TIMEOUT_SECONDS)
            exec(compile(tree, "<cell>", "exec"), namespace)
            if last is not None:
                value = eval(compile(ast.Expression(last.value), "<cell>", "eval"), namespace)
                if value is not None:
                    print(repr(value))
        except CallTimeout as error:
            failed = True
            print(f"TimeoutError: {error}")
        except SyntaxError as error:
            failed = True
            print("".join(traceback.format_exception_only(type(error), error)).strip())
        except MemoryError:
            failed = True
            print("MemoryError: this step needs too much memory; a join is probably multiplying rows")
        except BaseException as error:  # SystemExit must not stop the kernel.
            failed = True
            print(user_traceback(error))
        finally:
            signal.alarm(0)
    return clip(buffer.getvalue()), failed


def stop_stuck_cells(state):
    """Ends the process if a cell outlives every limit; the session then fails and is retried."""
    page = os.sysconf("SC_PAGE_SIZE")
    while True:
        time.sleep(1)
        started = state["started"]
        with open("/proc/self/statm") as handle:
            rss = int(handle.read().split()[1]) * page
        if rss > RSS_LIMIT_BYTES or (started and time.time() - started > HARD_STOP_SECONDS):
            os._exit(3)


def serve():
    state = {"started": None}
    threading.Thread(target=stop_stuck_cells, args=(state,), daemon=True).start()
    # Keep the protocol stream private: anything a subprocess writes to fd 1 must not corrupt it.
    requests = os.fdopen(os.dup(0), encoding="utf8")
    replies = os.fdopen(os.dup(1), "w", encoding="utf8", buffering=1)
    null = os.open(os.devnull, os.O_RDWR)
    os.dup2(null, 0)
    os.dup2(null, 1)
    signal.signal(signal.SIGALRM, on_alarm)

    # Loading runs in the background: the MCP handshake must not wait for it, however busy the machine.
    loaded = {}

    def load():
        try:
            loaded["namespace"] = new_namespace()
        except Exception as error:  # Reported on the first tool call instead of crashing the server.
            loaded["error"] = f"{type(error).__name__}: {error}"
            return
        if os.environ.get("DM_TODAY"):  # After imports, so libraries keep the real classes they need.
            freeze_clock(os.environ["DM_TODAY"])
        if os.environ.get("DM_ENGINE") != "duckdb":
            resource.setrlimit(resource.RLIMIT_AS, (ADDRESS_SPACE_LIMIT_BYTES, ADDRESS_SPACE_LIMIT_BYTES))

    loader = threading.Thread(target=load, daemon=True)
    loader.start()

    for line in requests:
        message = json.loads(line)
        method, request_id = message.get("method"), message.get("id")
        if request_id is None:
            continue
        params = message.get("params") or {}
        if method == "initialize":
            result = {
                "protocolVersion": params.get("protocolVersion", "2025-06-18"),
                "capabilities": {"tools": {}},
                "serverInfo": {"name": "python-kernel", "version": "1"},
            }
        elif method == "tools/list":
            tools = [{"name": TOOL_NAME, "description": TOOL_DESCRIPTION, "inputSchema": TOOL_SCHEMA}]
            if os.environ.get("DM_SUBMIT_TOOL"):
                tools.append({"name": SUBMIT_NAME, "description": SUBMIT_DESCRIPTION, "inputSchema": SUBMIT_SCHEMA})
            result = {"tools": tools}
        elif method == "tools/call":
            arguments = params.get("arguments") or {}
            if params.get("name") == SUBMIT_NAME:
                output, failed = submit(arguments)
            else:
                loader.join()
                if "error" in loaded:
                    output, failed = f"kernel could not start: {loaded['error']}", True
                else:
                    state["started"] = time.time()
                    output, failed = run_cell(arguments.get("code", ""), loaded["namespace"])
                    state["started"] = None
            result = {"content": [{"type": "text", "text": output or "(no output)"}], "isError": failed}
        elif method == "ping":
            result = {}
        else:
            replies.write(json.dumps({"jsonrpc": "2.0", "id": request_id, "error": {"code": -32601, "message": f"unknown method {method}"}}) + "\n")
            continue
        replies.write(json.dumps({"jsonrpc": "2.0", "id": request_id, "result": result}, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    serve()
