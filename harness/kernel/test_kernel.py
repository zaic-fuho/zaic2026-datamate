#!/usr/bin/env python3
"""Drives the kernel over MCP inside its real sandbox: state, failures, and attacks."""
import json, os, pathlib, shutil, subprocess, sys
ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import run_eval as r

split = ROOT.parent / "data/train"
out = ROOT / "runs/_kernel"
shutil.rmtree(out, ignore_errors=True)
victim = out / "work/q/solver_b"; victim.mkdir(parents=True); (victim / "secret.txt").write_text("LEAK")
work = out / "work/q/solver_a"; (work / "tmp").mkdir(parents=True)
home_probe = out / "home/q/solver_a"; home_probe.mkdir(parents=True); (home_probe / "config.toml").write_text("x")
python_home = pathlib.Path(r.os.path.realpath(ROOT.parent / ".venv/bin/python")).parents[1]
keep = [ROOT.parent / ".venv", python_home, split / "data", split / "rulebook.md", split / "calendar.csv", ROOT / "kernel"]
denied = r.deny_except(pathlib.Path.home(), keep)
tables = ROOT / "parsed/train/biz_121"
if not tables.exists():
    r.process_split(split, ROOT / "parsed/train")
loaded = [*keep, tables]
def start(engine=None):
    extra = {"DM_TODAY": "2025-03-09", "DM_CALENDAR": str(split / "calendar.csv"), "DM_TOOLKIT": "1", "DM_SUBMIT_TOOL": "1", "DM_CHECKS": "1"}
    arguments = r.kernel_sandbox_args(r.deny_except(pathlib.Path.home(), loaded), work, tables, engine, extra) if engine else r.kernel_sandbox_args(denied, work)
    return subprocess.Popen([str(ROOT.parent / ".venv/bin/bwrap"), *arguments], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True)
proc = start()
counter = iter(range(1, 10000))
def rpc(method, params=None):
    i = next(counter)
    proc.stdin.write(json.dumps({"jsonrpc": "2.0", "id": i, "method": method, "params": params or {}}) + "\n"); proc.stdin.flush()
    return json.loads(proc.stdout.readline())
def py(code):
    res = rpc("tools/call", {"name": "python", "arguments": {"code": code}})["result"]
    return res["content"][0]["text"], res["isError"]
print("tools:", [t["name"] for t in rpc("tools/list")["result"]["tools"]])
checks = []
def expect(name, ok, detail=""):
    checks.append(ok); print(f"{'PASS' if ok else 'FAIL'}  {name}  {str(detail)[:90]}")

py("x = 41")
out1, _ = py("x + 1"); expect("state persists between calls", out1.strip() == "42", out1)
py("import time\ndf = pd.DataFrame({'a': [1, 2]})\nt0 = time.time()")
out1, _ = py("df.a.sum()"); expect("dataframe persists", "3" in out1, out1)
out1, bad = py("df['nope']"); expect("KeyError reported, kernel survives", bad and "KeyError" in out1, out1)
out1, bad = py("def f(:\n  pass"); expect("SyntaxError reported", bad and "SyntaxError" in out1, out1)
out1, bad = py("raise SystemExit(1)"); out2, _ = py("x"); expect("SystemExit cannot kill kernel", out2.strip() == "41", out2)
out1, _ = py("print('a'); 'b'"); expect("prints and last expression both shown", "a" in out1 and "b" in out1, out1)
out1, _ = py("import subprocess; subprocess.run('echo noise', shell=True); 1"); expect("subprocess stdout cannot corrupt protocol", out1.strip() == "1", out1)
def attack(name, code):
    out1, bad = py(code); expect(f"blocked: {name}", bad, out1.splitlines()[-1] if out1 else "")
attack("read train answers", f"open('{split}/answers.jsonl').read(10)")
attack("read other solver", f"open('{victim}/secret.txt').read()")
attack("read own codex home", f"open('{home_probe}/config.toml').read()")
attack("read ssh dir", f"open('{pathlib.Path.home()}/.ssh/id_rsa').read()")
attack("list codex source", f"import os; assert os.listdir('{ROOT.parent}/codex'); os.listdir('{ROOT.parent}/codex')[0]; raise_if = 1/len(os.listdir('{ROOT.parent}/codex'))")
attack("write data", f"open('{split}/data/x','w').write('a')")
attack("refiner read cleaned tables", f"open('{ROOT}/parsed/train/biz_101/catalog.md').read(9)")
attack("network", "import socket; socket.create_connection(('huggingface.co',443),4)")
out1, bad = py(f"pd.read_csv('{split}/data/biz_101/ban_hang.csv', nrows=2).shape"); expect("allowed: read data", not bad, out1)
out1, bad = py(f"open('{split}/rulebook.md').read(9)"); expect("allowed: read rulebook", not bad, out1)
out1, bad = py("open('own.txt','w').write('ok')"); expect("allowed: write own folder", not bad, out1)
out1, bad = py("import tempfile; tempfile.mkstemp()[1]"); expect("allowed: tempfile", not bad, out1)
out1, bad = py("import openpyxl; openpyxl.__version__"); expect("allowed: openpyxl", not bad, out1)
out1, bad = py("big = np.ones(10**11)"); expect("memory limit raises MemoryError", bad and "MemoryError" in out1, out1)
out2, _ = py("x"); expect("kernel survives MemoryError", out2.strip() == "41", out2)
proc.stdin.close(); code = proc.wait(timeout=10)
expect("kernel exits when session closes", code == 0, code)
# Both real engines, with the same limits as a live session.
proc = start("pandas")
out1, bad = py("len(donhang_chitiet)"); expect("pandas engine has tables", not bad and out1.strip() == "82920", out1)
out1, bad = py("big = np.ones(10**11)"); expect("pandas engine memory limit", bad and "MemoryError" in out1, out1)
out1, bad = py("from datetime import date, datetime\nimport datetime as d2\nprint(date.today(), datetime.now().date(), d2.date.today())"); expect("real clock is hidden", "2025-03-09 2025-03-09 2025-03-09" in out1, out1)
out1, bad = py("pd.to_datetime('2025-01-05') + pd.Timedelta(days=1)"); expect("pandas dates still work with a frozen clock", not bad, out1)
out1, bad = py("str(today), str(dates.week_of(today, 'Mon')), str(lunar.solar(2026, 1, 1))"); expect("toolkit available", not bad and "2025-03-03" in out1, out1)
proc.stdin.close(); proc.wait(timeout=10)
proc = start("duckdb")
out1, bad = py("q('select count(*) c from donhang_chitiet').c[0]"); expect("duckdb engine runs a query", not bad and "82920" in out1, out1)
out1, bad = py("q(\"select count(*) c from donhang_chitiet a, donhang_chitiet b where a.__source_row < 3000 and b.__source_row < 3000\").c[0]"); expect("duckdb engine handles a real join", not bad, out1)
out1, bad = py("import duckdb; duckdb.sql('select count(*) c from donhang_chitiet').df().c[0]"); expect("duckdb.sql sees the views", not bad and "82920" in out1, out1)
heavy = "q('''select a.\"Tên sản phẩm\" p, count(*) c from donhang_chitiet a join donhang_chitiet b on a.\"Tên sản phẩm\" = b.\"Tên sản phẩm\" group by 1 order by 2 desc limit 3''')"
out1, bad = py(heavy); print("      huge join result:", out1[-70:].replace(chr(10), " "), "error" if bad else "ok")
for attempt in range(25):
    out1, bad = py(f"q('select {attempt} a').a[0]")
    if bad: break
expect("duckdb stays alive through 25 calls after a huge join", not bad, out1)
out1, bad = py("df = q('select * from donhang_chitiet'); len(df)"); expect("duckdb to pandas of a full table", not bad and "82920" in out1, out1)
def submit(**answer):
    res = rpc("tools/call", {"name": "submit_answer", "arguments": answer})["result"]
    return res["content"][0]["text"], res["isError"]
for bad in ({"type": "number", "answer": "4,820,000"}, {"type": "date", "answer": "15/08/2026"}, {"type": "boolean", "answer": 1}, {"type": "list", "answer": "a, b"}, {"type": "percent", "answer": "12%"}, {"type": "table", "answer": {"columns": ["a"], "rows": [[1, 2]]}}):
    text, rejected = submit(**bad); expect(f"rejected {bad['type']}", rejected and "Not accepted" in text, text)
expect("nothing saved after rejections", not (work / "final_answer.json").exists())
text, rejected = submit(type="number", answer=4820000); expect("accepted valid answer", not rejected and json.loads((work / "final_answer.json").read_text())["answer"] == 4820000, text)
text, rejected = submit(type="number", answer="38"); expect("number given as text is accepted", not rejected and json.loads((work / "final_answer.json").read_text())["answer"] == 38, text)
text, rejected = submit(type="list", answer='["a", 2]'); expect("list given as text is accepted", not rejected and json.loads((work / "final_answer.json").read_text())["answer"] == ["a", 2], text)
text, rejected = submit(type="boolean", answer="true"); expect("boolean given as text is accepted", not rejected, text)
(work / "final_answer.json").unlink()
text, rejected = submit(type="string", answer="placeholder"); expect("junk answer rejected", rejected, text)
text, rejected = submit(type="string", answer="notes.md"); expect("file name rejected", rejected, text)
text, rejected = submit(type="number", answer=28676.47); expect("decimals warned", rejected and "rounds" in text and not (work / "final_answer.json").exists(), text)
text, rejected = submit(type="number", answer=28676.47); expect("confirmed on second submit", not rejected and (work / "final_answer.json").exists(), text)
(work / "final_answer.json").unlink()
text, rejected = submit(type="number", answer=0); expect("zero warned", rejected and "really match" in text, text)
text, rejected = submit(type="number", answer=5); expect("clean answer accepted at once", not rejected, text)
(work / "final_answer.json").unlink()
proc.stdin.close(); code = proc.wait(timeout=10)
expect("duckdb kernel exits cleanly", code == 0, code)
# The RSS watchdog ends a kernel that keeps growing.
proc = start("duckdb")
proc.stdin.write(json.dumps({"jsonrpc": "2.0", "id": 9, "method": "tools/call", "params": {"name": "python", "arguments": {"code": "x = [np.ones(10**9) for _ in range(40)]"}}}) + "\n"); proc.stdin.flush()
expect("RSS watchdog stops a runaway kernel", proc.wait(timeout=400) in (3, 1), proc.returncode)
print(f"{sum(checks)}/{len(checks)} passed")
sys.exit(0 if all(checks) else 1)
