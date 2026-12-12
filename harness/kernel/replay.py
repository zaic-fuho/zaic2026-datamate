#!/usr/bin/env python3
"""Replays a traced session's code through a sandboxed kernel to reproduce crashes."""
import json, pathlib, shutil, subprocess, sys, tempfile, time
ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import run_eval as r
trace, limit = sys.argv[1], int(sys.argv[2])
split = ROOT.parent / "data/train"
out = ROOT / "runs/_replay"; shutil.rmtree(out, ignore_errors=True)
work = out / "work"; (work / "tmp").mkdir(parents=True)
python_home = pathlib.Path(r.os.path.realpath(ROOT.parent / ".venv/bin/python")).parents[1]
keep = [ROOT.parent / ".venv", python_home, split / "data", split / "rulebook.md", split / "calendar.csv", work, ROOT / "kernel"]
err = open(out / "stderr.log", "w")
proc = subprocess.Popen([str(ROOT.parent / ".venv/bin/bwrap"), *r.kernel_sandbox_args(r.deny_except(pathlib.Path.home(), keep), work)],
                        stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=err, text=True)
codes = []
for line in open(trace, encoding="utf8"):
    if line.startswith("{"):
        e = json.loads(line); i = e.get("item") or {}
        if e.get("type") == "item.completed" and i.get("type") == "mcp_tool_call" and i.get("server") == "python":
            codes.append((i.get("arguments") or {}).get("code"))
for n, code in enumerate(codes[:limit], 1):
    t = time.time()
    proc.stdin.write(json.dumps({"jsonrpc": "2.0", "id": n, "method": "tools/call", "params": {"name": "python", "arguments": {"code": code}}}) + "\n"); proc.stdin.flush()
    reply = proc.stdout.readline()
    if not reply:
        print(f"call {n}: KERNEL DIED after {time.time()-t:.1f}s, returncode {proc.poll()}"); break
    res = json.loads(reply)["result"]
    print(f"call {n}: ok isError={res['isError']} {time.time()-t:.1f}s chars={len(res['content'][0]['text'])}")
err.close(); print("--- stderr tail"); print(open(out / "stderr.log").read()[-900:])
