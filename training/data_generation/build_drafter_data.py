#!/usr/bin/env python3
"""Builds DFlash drafter fine-tuning data from TRAIN-split Codex rollouts (never public/test runs: Rule 6).

Each rollout (CODEX_HOME/sessions/**/rollout-*.jsonl) is rebuilt as the message list the server saw:
system = base_instructions, the user prompt, assistant turns (reasoning -> reasoning_content, function calls
-> tool_calls) and tool results. It is rendered with Ornith's own chat template and cut into windows of at
most MAX_TOKENS tokens that start at a turn boundary, so every window has assistant spans to supervise.
Output: SpecForge pre-formatted JSONL rows {"id", "text"}.

Paths are normalised to their contest-time equivalents (normalize_paths), which also removes the developer's
home directory, user name and other machine-local paths from the data.

Usage: build_drafter_data.py OUT.jsonl RUN_DIR [RUN_DIR ...]   (env TOKENIZER: tokenizer dir, default
/code/models/Ornith-1.5-9B)
"""
import glob
import json
import os
import random
import re
import sys

from transformers import AutoTokenizer

MAX_TOKENS = 8192
MAX_WINDOWS_PER_SESSION = 3
TOOLS = [
    {"type": "function", "function": {"name": "python", "description": "Run Python code in a persistent kernel.",
                                      "parameters": {"type": "object", "properties": {"code": {"type": "string"}},
                                                     "required": ["code"]}}},
    {"type": "function", "function": {"name": "submit_answer", "description": "Submit the final answer.",
                                      "parameters": {"type": "object", "properties": {"type": {"type": "string"},
                                                                                     "answer": {}}, "required": ["type"]}}},
]


# Ordered (pattern, replacement) rules: dev-machine paths -> the paths the same files have in the contest container.
# The personal values (user names, name fragments seen in truncated/misspelled paths, the repo folder name) come from
# the environment (SCRUB_NAMES, SCRUB_FRAGMENTS, SCRUB_REPO_SUFFIX; comma-separated) and are not shipped.
def _env_list(name):
    return [v for v in os.environ.get(name, "").split(",") if v]


def _path_rules():
    rules = []
    for suffix in _env_list("SCRUB_REPO_SUFFIX"):  # also matches the model's misspellings of the repo root
        repo = r"/home/[A-Za-z0-9_.-]*?/?[A-Za-z0-9]*" + re.escape(suffix)
        rules += [
            (re.compile(repo + r"/data/train(?![A-Za-z0-9_])"), "/data"),
            (re.compile(repo + r"/harness/runs/[^/\s'\"\\]+/work"), "/result/logs/work"),
            (re.compile(repo + r"/harness/runs/[^/\s'\"\\]+/result"), "/result"),
            (re.compile(repo + r"/harness"), "/code/src"),
            (re.compile(repo), "/code"),
        ]
    first = (_env_list("SCRUB_NAMES") or ["-"])[0]
    rules += [
        (re.compile(r"/home/" + re.escape(first[:2]) + r"[A-Za-z0-9]*(?=[/\s'\"\\)\]},:]|$)"), "/root"),
        (re.compile(r"/home/(?!user(?![A-Za-z0-9_]))[A-Za-z][A-Za-z0-9_.-]*"), "/home/user"),
    ]
    rules += [(re.compile(re.escape(name)), "user") for name in _env_list("SCRUB_NAMES")]
    rules += [(re.compile(r"[A-Za-z0-9]*" + re.escape(f)), "user") for f in _env_list("SCRUB_FRAGMENTS")]
    rules.append((re.compile(r"\b2026[01]\d[0-3]\d_[A-Za-z0-9_]+"), "project"))  # dated project folders in home listings
    rules += [(re.compile(re.escape(suffix[:-3]) + r"[A-Za-z0-9_]*"), "project") for suffix in _env_list("SCRUB_REPO_SUFFIX")]
    return rules


PATH_RULES = _path_rules()


def normalize_paths(text):
    for pattern, replacement in PATH_RULES:
        text = pattern.sub(replacement, text)
    return text


def output_text(output):
    if isinstance(output, str):
        return output
    if isinstance(output, list):
        return "".join(part.get("text", "") for part in output if isinstance(part, dict))
    return json.dumps(output, ensure_ascii=False)


def messages_of(path):
    system, messages, reasoning, pending_calls = None, [], [], []

    def flush_assistant(content=""):
        nonlocal reasoning, pending_calls
        if not (content or reasoning or pending_calls):
            return
        message = {"role": "assistant", "content": content}
        if reasoning:
            message["reasoning_content"] = "\n".join(reasoning)
        if pending_calls:
            message["tool_calls"] = pending_calls
        messages.append(message)
        reasoning, pending_calls = [], []

    for line in open(path, encoding="utf8"):
        event = json.loads(line)
        payload = event.get("payload") or {}
        if event.get("type") == "session_meta":
            system = payload.get("base_instructions")
            if isinstance(system, dict):
                system = system.get("text")
            continue
        if event.get("type") != "response_item":
            continue
        kind = payload.get("type")
        if kind == "reasoning":
            reasoning.append("".join(c.get("text", "") for c in payload.get("content") or []))
        elif kind == "function_call":
            try:
                arguments = json.loads(payload.get("arguments") or "{}")
            except ValueError:
                arguments = {"raw": payload.get("arguments")}
            pending_calls.append({"type": "function", "function": {"name": payload.get("name"), "arguments": arguments}})
        elif kind == "function_call_output":
            flush_assistant()
            messages.append({"role": "tool", "content": output_text(payload.get("output"))})
        elif kind == "message":
            text = "".join(c.get("text", "") for c in payload.get("content") or [] if isinstance(c, dict))
            role = payload.get("role")
            if role == "assistant":
                flush_assistant(text)
            elif role == "user":
                flush_assistant()
                messages.append({"role": "user", "content": text})
    flush_assistant()
    if system:
        messages.insert(0, {"role": "system", "content": system})
    return messages


def windows(tokenizer, messages, rng):
    """Token windows (as text) that start at a message boundary and end after an assistant turn."""
    # Character offsets of each message start in the rendered text (render prefixes incrementally).
    full = tokenizer.apply_chat_template(messages, tools=TOOLS, tokenize=False)
    # The template needs a user message, so prefixes before the first user turn map to offset 0.
    first_user = next(i for i, m in enumerate(messages) if m["role"] == "user")
    starts = []
    for i in range(1, len(messages) + 1):
        if i <= first_user:
            starts.append(0)
            continue
        prefix = tokenizer.apply_chat_template(messages[:i], tools=TOOLS, tokenize=False)
        starts.append(len(prefix))
    ids = tokenizer(full, add_special_tokens=False, return_offsets_mapping=True)
    offsets = [o[0] for o in ids["offset_mapping"]]
    if len(offsets) <= MAX_TOKENS:
        return [full]
    import bisect
    ends = [starts[i] for i, m in enumerate(messages) if m["role"] == "assistant"]
    out = []
    for end_char in rng.sample(ends, min(len(ends), MAX_WINDOWS_PER_SESSION * 3)):
        end_tok = bisect.bisect_right(offsets, end_char)
        begin_tok = max(0, end_tok - MAX_TOKENS)
        begin_char = offsets[begin_tok]
        # Move the start to the next message boundary so the window opens on a turn header.
        boundary = next((s for s in [0] + starts if s >= begin_char), None)
        if boundary is None or boundary >= end_char:
            continue
        out.append(full[boundary:end_char])
        if len(out) >= MAX_WINDOWS_PER_SESSION:
            break
    return out


def main():
    out_path, run_dirs = sys.argv[1], sys.argv[2:]
    tokenizer = AutoTokenizer.from_pretrained(os.environ.get("TOKENIZER", "/code/models/Ornith-1.5-9B"))
    rng = random.Random(0)
    paths = sorted(p for d in run_dirs for p in glob.glob(f"{d}/**/sessions/**/rollout-*.jsonl", recursive=True))
    rows = skipped = 0
    with open(out_path, "w", encoding="utf8") as handle:
        for n, path in enumerate(paths):
            try:
                messages = messages_of(path)
                if not any(m["role"] == "assistant" for m in messages):
                    skipped += 1
                    continue
                for k, text in enumerate(windows(tokenizer, messages, rng)):
                    handle.write(json.dumps({"id": f"{n}-{k}", "text": normalize_paths(text)}, ensure_ascii=False) + "\n")
                    rows += 1
            except Exception as error:  # A malformed rollout is skipped, not fatal.
                skipped += 1
                if skipped < 5:
                    print("skip", path, type(error).__name__, error, file=sys.stderr)
            if n % 2000 == 0:
                print(f"{n}/{len(paths)} sessions, {rows} rows", flush=True)
    print(f"done: {len(paths)} sessions, {rows} rows, {skipped} skipped -> {out_path}")


if __name__ == "__main__":
    main()
