#!/usr/bin/env python3
"""Contest entry point: answers every question in /data and writes /result/submission.jsonl.

Two passes, so that every question gets an answer before any gets the expensive checks: first one
solver per question (coverage), then with the time left the second solver, refiner and arbiter
(upgrade), whose decision replaces the single answer. On train a single solver keeps most of the
accuracy at under half the cost, while an unanswered question scores nothing. The submission file is
rewritten atomically on every change, and at the deadline a watchdog ends the process.
"""
import argparse
import concurrent.futures as cf
import json
import math
import os
import pathlib
import threading
import time

import run_eval
from preprocess import process_split

SUBMITTED = {"number", "percent", "string", "date", "boolean", "list", "table", "unanswerable"}


def submission_line(question_id, final):
    final = final or {}
    kind = final.get("type")
    if kind == "unanswerable":
        return {"id": question_id, "type": kind, "reason": str(final.get("reason", ""))[:300]}
    if kind in SUBMITTED and run_eval.valid_format(final):
        return {"id": question_id, "type": kind, "answer": final.get("answer")}
    return {"id": question_id, "type": "abstain"}


# Required share of agreeing attempts by a business's agreement tertile (lowest first). Businesses
# where independent attempts disagree most were answered worst on public, so they need one more
# agreeing attempt than the base threshold. Base 2 of 6 was the best fixed threshold on both train
# holdout (+0.937) and public (0.431). Shares copied from a 7-run greedy ensemble (5/7, 4/7, 3/7) were
# far too strict for sampled attempts within one run (0.333): calibrate to the run's own attempts.
ADAPTIVE_SHARES = (3 / 6, 2 / 6, 2 / 6)
# Since the data fixes, agreement is high almost everywhere, and the extra agreeing attempt only helps
# where a business's attempts really disagree: on public, businesses below 0.6 mean agreement were better
# at 3 of 6 (pubvote6c), businesses at or above 0.6 better at 2 of 6 (pubvote6c dev_008; all of pubvote6z,
# 0.729 at k2 vs 0.717 with the tertile rule). So the strict share applies below this absolute level.
STRICT_BELOW = 0.57  # Between the clearly low (0.50-0.54) and the borderline (~0.60) businesses of the two scored runs.


LONE_MAX_ATTEMPTS = 3


def budget_finals(votes, k=2):
    """The final answer per question, by the rule chosen on train with answers (not on public):
    k agreeing attempts and no tie; else the only answer if exactly one attempt answered; else abstain.
    With early stopping (2, then more only when unresolved) it scored 0.89 on the train holdout at
    2.8 attempts per question, the same as six attempts for every question."""
    finals = {}
    for qid, preds in votes.items():
        groups = run_eval.vote_groups(preds)
        if groups and len(groups[0]) >= k and not run_eval.tied(groups):
            finals[qid] = groups[0][0]
        elif len(groups) == 1 and len(groups[0]) == 1 and len(preds) <= LONE_MAX_ATTEMPTS and LONE_MAX_ATTEMPTS > 0:
            # A lone answer after a few attempts is usually right (train: 72-82% at 2 attempts); after many
            # failed attempts it marks a very hard question (and was right 33% at 3 on train).
            finals[qid] = groups[0][0]
        else:
            finals[qid] = {"type": "abstain"}
    return finals


def adaptive_finals(questions, votes, total):
    """Final answer per question from its saved attempts, with a vote threshold set per business.

    A business's agreement is the mean share of its attempts that join the largest agreeing group.
    Businesses are split into thirds by agreement; no answers are used.
    """
    groups = {qid: run_eval.vote_groups(preds) for qid, preds in votes.items()}
    # Each question is judged against its own number of attempts: a timed run may stop between waves.
    count = {qid: max(1, len(preds)) for qid, preds in votes.items()}
    share = {qid: (len(g[0]) / count[qid] if g else 0.0) for qid, g in groups.items()}
    by_business = {}
    for q in questions:
        if q["id"] in share:
            by_business.setdefault(q["business_id"], []).append(share[q["id"]])
    means = {b: sum(v) / len(v) for b, v in by_business.items()}
    ranked = sorted(means, key=means.get)
    tier = {b: 0 if means[b] < STRICT_BELOW else 1 for b in ranked}
    finals = {}
    for q in questions:
        g = groups.get(q["id"])
        if not g:
            continue
        need = max(1, math.ceil(ADAPTIVE_SHARES[tier[q["business_id"]]] * count[q["id"]] - 1e-9))
        finals[q["id"]] = g[0][0] if len(g[0]) >= need and not run_eval.tied(g) else {"type": "abstain"}
    return finals, {b: (round(means[b], 2), math.ceil(ADAPTIVE_SHARES[tier[b]] * total - 1e-9)) for b in ranked}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default="/data")
    parser.add_argument("--result", default="/result")
    parser.add_argument("--work", default="/result/work", help="must not be under /tmp")
    parser.add_argument("--dp-size", type=int, default=2)
    parser.add_argument("--workers", type=int, default=60, help="questions in flight")
    parser.add_argument("--budget-seconds", type=int, default=5 * 3600 + 30 * 60)
    # Public sessions run long (refiner median ~1430 s, p90 ~2775 s); 1200 s cut off half the refiners.
    parser.add_argument("--session-timeout", type=int, default=2700)
    parser.add_argument("--codex", default=str(run_eval.ROOT.parent / ".venv/bin/codex-exec"))
    parser.add_argument("--pybin", default=str(run_eval.ROOT.parent / ".venv/bin"))
    parser.add_argument("--base-url", default="http://127.0.0.1:8012/v1")
    parser.add_argument("--tokenizer", default="")
    parser.add_argument("--context-window", type=int, default=131072)  # = predict.sh / the dev servers
    parser.add_argument("--compact-limit", type=int, default=96000)
    # 2000: shorter tool output gave better and cheaper attempts. Budgeted public (38M): 4000 0.591, 2000
    # 0.641, 1000 0.595; budgeted train holdout (10.5M): 4000 0.840, 2000 0.877.
    parser.add_argument("--tool-limit", type=int, default=2000)
    parser.add_argument("--limit", type=int, default=0, help="first N questions, for testing")
    parser.add_argument("--reasoning-effort", default="")
    parser.add_argument("--one-pass", action="store_true", help="old behaviour: full pipeline per question")
    parser.add_argument("--votes", type=int, default=0, help="N independent sampled attempts per question, then vote")
    parser.add_argument("--resume", action="store_true", help="keep questions that already have a log in --result")
    # 3: under contest conditions (2x5090, 6 h, two-phase schedule, balanced 500) continues 3 scored 0.724 and
    # continues 1 0.676, although at an equal token budget without the schedule (H100) 1 had scored 0.708-0.722 vs 0.678.
    parser.add_argument("--continues", type=int, default=3, help="resume a session that stops without an answer")
    parser.add_argument("--greedy-first", action="store_true", help="attempt 0 decodes greedily (the others stay sampled)")
    parser.add_argument("--brief", action="store_true", help="explore each business first and add a verified brief")
    parser.add_argument("--instructions", default=None, help="instructions file (default harness/instructions.md)")
    parser.add_argument("--lone-max", type=int, default=3,
                        help="accept an answer only one attempt gave when at most this many attempts ran (0: never)")
    parser.add_argument("--budget-tokens", type=int, default=0,
                        help="stop at this many output tokens (all calls): simulates the contest machine on faster GPUs")
    # 0 (always confirm): train says short first answers are 93% right, public showed ~50% at the
    # margin (+63 right, +69 wrong vs always confirming at the same budget). The priority order stays.
    parser.add_argument("--confirm-tokens", type=int, default=0,
                        help="do not confirm a first attempt that answered (not unanswerable) in fewer output tokens; 0: always")
    # 0 (off): the finish turn rarely produces an answer (2/111 capped sessions; the model keeps reasoning)
    # and interrupting live sessions early loses attempts that would have finished. New attempts stop 120 s
    # before the deadline anyway. A token budget (simulation) still interrupts at its end.
    parser.add_argument("--finish-seconds", type=int, default=0,
                        help="ask live sessions to submit what they have this long before the deadline")
    parser.add_argument("--priority", choices=["spent", "risk"], default="spent",
                        help="order of further attempts: fewest tokens spent first, or likely-wrong answers first")
    parser.add_argument("--no-cheapest-first", dest="cheapest_first", action="store_false",
                        help="within a wave, keep question order instead of fewest tokens spent first")
    parser.add_argument("--adaptive", action="store_true",
                        help="old per-business thresholds (set from public scores) instead of the train-chosen rule")
    parser.add_argument("--no-early-stop", dest="early_stop", action="store_false",
                        help="give every question every wave, even when its first attempts already agree")
    parser.add_argument("--brief-arms", action="store_true", help="half the attempts skip the brief; answers need both arms")
    parser.add_argument("--brief-share", choices=["all", "rotate"], default="all",
                        help="every attempt sees all verified briefs, or one explorer's brief per attempt")
    # Off by default: a 24-run train sweep scored +0.033 +- 0.026 without it; public 0.697 vs 0.698.
    parser.add_argument("--rule-spotlight", dest="rule_spotlight", action="store_true", default=False,
                        help="quote the deciding rulebook rows next to each question")
    parser.add_argument("--no-rule-spotlight", dest="rule_spotlight", action="store_false", help=argparse.SUPPRESS)
    parser.add_argument("--no-align", dest="align", action="store_false",
                        help="skip reading each business's status labels against the rulebook once, up front")
    parser.add_argument("--vote-k", type=int, default=2, help="answer only when this many attempts agree")
    parser.add_argument("--wave", type=int, default=2, help="attempts per question per wave (anytime voting)")
    # Contest format (500 hard questions, 6 h incl. loading): the first part of the budget covers and confirms
    # every question; the rest refines the uncertain ones (no answer, ties, lone or narrow leads).
    parser.add_argument("--refine-after", type=float, default=0.67,
                        help="fraction of the budget after which attempts beyond --phase1-votes are preferred (0: off)")
    parser.add_argument("--phase1-votes", type=int, default=4,
                        help="before --refine-after, attempts numbered below this go first (work-conserving)")
    parser.add_argument("--ids-file", default="", help="only these question ids, one per line (for testing)")
    args = parser.parse_args()
    args.budget, args.refine, args.patches, args.tables = False, True, True, True
    args.instructions = str(pathlib.Path(args.instructions).resolve()) if args.instructions else str(run_eval.ROOT / "instructions.md")
    args.arbiter = args.dates = args.submit_tool = True
    args.solver_budget, args.refiner_budget, args.finalize_reserve = 0, 0, 0
    args.python = run_eval.ROOT.parent / ".venv/bin/python"
    args.bwrap = str(run_eval.ROOT.parent / ".venv/bin/bwrap")
    args.sandbox = run_eval.bwrap_works(args.bwrap)
    args.timeout = args.session_timeout
    args.deadline = time.time() + args.budget_seconds

    start = time.time()
    deadline = start + args.budget_seconds
    split, result, work = (pathlib.Path(p).resolve() for p in (args.data, args.result, args.work))
    (result / "logs").mkdir(parents=True, exist_ok=True)
    (work / "trace").mkdir(parents=True, exist_ok=True)
    questions = run_eval.load_jsonl(split / "questions.jsonl")
    dropped = [q for q in questions if not (isinstance(q, dict) and q.get("id"))]
    if dropped:  # A record without an id cannot be answered or written; report it instead of failing the run.
        print(f"skipped {len(dropped)} question records without an id: {str(dropped)[:200]}", flush=True)
        questions = [q for q in questions if isinstance(q, dict) and q.get("id")]
    if args.ids_file:
        keep = set(pathlib.Path(args.ids_file).read_text().split())
        questions = [q for q in questions if q["id"] in keep]
    questions = questions[: args.limit] if args.limit else questions
    print(f"{len(questions)} questions, sandbox={args.sandbox}", flush=True)

    # Crash safety: a complete all-abstain submission exists before any model work, so a failure anywhere later
    # still leaves a valid file (every answer recorded afterwards replaces its line).
    (result / "submission.jsonl").write_text(
        "".join(json.dumps(submission_line(q["id"], None), ensure_ascii=False) + "\n" for q in questions), encoding="utf8")
    args.tables_cache = work / "tables"
    try:
        process_split(split, args.tables_cache)
    except Exception as error:  # A malformed data file must not stop the run; attempts can read the raw files.
        print(f"table preprocessing failed ({type(error).__name__}: {error}); continuing with raw files", flush=True)
    print(f"tables ready after {time.time() - start:.0f}s", flush=True)
    if args.rule_spotlight:
        run_eval.SPOTLIGHT_URL = run_eval.server_urls(args)[0]
    if args.brief:
        import brief
        brief.SHARE = args.brief_share
        briefs = brief.build(split, args.tables_cache, work, args, run_eval.run_session, run_eval.server_urls(args)[0],
                             log=lambda m: print(m[:200], flush=True), businesses={q["business_id"] for q in questions})
        print(f"briefs for {len(briefs)} businesses after {time.time() - start:.0f}s", flush=True)
    if args.align:
        import align
        try:
            notes = align.align_split(split, args.tables_cache, run_eval.server_urls(args)[0], log=lambda m: print(m[:200], flush=True),
                                      businesses={q["business_id"] for q in questions})
            print(f"labels aligned for {len(notes)} businesses after {time.time() - start:.0f}s", flush=True)
        except Exception as error:  # Alignment only adds notes; without it the attempts read the rulebook themselves.
            print(f"label alignment failed ({type(error).__name__}: {error}); continuing without notes", flush=True)
    for question in questions:
        for role in run_eval.ROLE_INSTRUCTIONS:
            (work / "work" / question["id"] / role).mkdir(parents=True, exist_ok=True)

    lock = threading.Lock()
    rows = {}  # question id -> latest decision row
    submission_path = result / "submission.jsonl"

    def write_submission():
        lines = [submission_line(q["id"], rows[q["id"]].get("final")) for q in questions if q["id"] in rows]
        temporary = submission_path.with_suffix(".tmp")
        with open(temporary, "w", encoding="utf8") as handle:
            handle.writelines(json.dumps(line, ensure_ascii=False) + "\n" for line in lines)
        os.replace(temporary, submission_path)

    def record(question, row):
        with lock:
            rows[question["id"]] = row
            write_submission()
        log = {"id": question["id"], "final": submission_line(question["id"], row.get("final")),
               "stage": row.get("stage"), "elapsed": row.get("seconds"), "sessions": row.get("sessions"),
               "votes": row.get("votes"), "arms": row.get("arms")}
        (result / "logs" / f"{question['id']}.json").write_text(json.dumps(log, ensure_ascii=False, default=str), encoding="utf8")

    def finalize_votes():
        """Rewrites the submission with per-business thresholds once the attempts are in."""
        if not args.votes:
            return
        votes = {qid: row.get("votes") or [] for qid, row in rows.items()}
        if args.adaptive:
            finals, plan = adaptive_finals(questions, votes, args.votes)
        else:
            finals, plan = budget_finals(votes, args.vote_k), f"k={args.vote_k}, lone answer accepted, ties abstain"
        for qid, final in finals.items():
            if final.get("type") != "abstain" and not run_eval.arms_confirm(final, votes[qid], rows[qid].get("arms") or []):
                finals[qid] = {"type": "abstain"}
        for qid, final in finals.items():
            rows[qid] = {**rows[qid], "final": final}
        write_submission()
        print(f"adaptive vote thresholds (business: agreement, k): {plan}", flush=True)

    def stop_at_deadline():
        time.sleep(max(0, deadline - time.time()))
        with lock:
            finalize_votes()
            counts = {}
            for row in rows.values():
                counts[row.get("stage")] = counts.get(row.get("stage"), 0) + 1
            print(f"deadline reached with {len(rows)}/{len(questions)} answered, stages {counts}, "
                  f"counted output tokens {run_eval.BUDGET.used}", flush=True)
            for process in run_eval.LIVE_PROCESSES.copy():
                process.kill()
            os._exit(0)

    threading.Thread(target=stop_at_deadline, daemon=True).start()
    run_eval.BUDGET.limit = args.budget_tokens
    global LONE_MAX_ATTEMPTS
    LONE_MAX_ATTEMPTS = args.lone_max

    def finish_near_deadline():
        # Live sessions are asked to submit what they have shortly before the deadline.
        time.sleep(max(0, deadline - args.finish_seconds - time.time()))
        run_eval.BUDGET.finish.set()
        print(f"finish signal at {time.time() - start:.0f}s (tokens used {run_eval.BUDGET.used})", flush=True)

    if args.finish_seconds > 0:
        threading.Thread(target=finish_near_deadline, daemon=True).start()

    if args.resume:
        # A stopped run picks up where it left off: logged questions keep their saved attempts.
        for question in questions:
            path = result / "logs" / f"{question['id']}.json"
            if not path.exists():
                continue
            log = json.loads(path.read_text(encoding="utf8"))
            if args.votes and not log.get("votes"):
                continue
            rows[question["id"]] = {"final": log.get("final"), "stage": log.get("stage"), "seconds": log.get("elapsed"),
                                    "sessions": log.get("sessions"), "votes": log.get("votes"), "arms": log.get("arms")}
        print(f"resumed {len(rows)} questions", flush=True)
        done_before = set(rows)
        questions_to_run = [q for q in questions if q["id"] not in done_before]
    else:
        questions_to_run = questions

    def behind_schedule():
        """True when coverage lags: it should finish within the first half of the budget, and retries
        are then not worth their time."""
        used = (time.time() - start) / args.budget_seconds
        return used > 0.2 and len(rows) / len(questions) < used * 2

    args.behind_pace = behind_schedule

    def guarded(question, work_fn):
        if deadline - time.time() < 60:
            return
        try:
            work_fn()
        except Exception as error:  # One bad question must not end the run.
            print(f"{question['id']}: {type(error).__name__}: {error}", flush=True)
            if question["id"] not in rows:
                record(question, {"stage": f"error: {error}", "seconds": 0})

    if args.votes:
        # Anytime voting: waves of attempts. Every question gets its first wave before any gets a
        # second (the pool is first in, first out), so a deadline leaves every question answered and
        # the remaining time adds attempts. The final vote judges each question by its own attempts.
        wave = max(1, args.wave)
        numbers = list(range(args.votes))
        waves = [numbers[i:i + wave] for i in range(0, len(numbers), wave)]
        votes_lock = threading.Lock()

        def solve(item):
            index, question, attempt_numbers = item
            begun = time.time()

            def run():
                if deadline - time.time() < 120 or run_eval.BUDGET.exhausted():
                    return
                if args.early_stop and attempt_numbers[0] > 0:
                    # Settled questions get no more attempts: when two independent attempts already agree
                    # the extra budget goes to unresolved questions (train: 2 then +2 when unresolved
                    # scored like 6 for all, at 2.8 attempts per question).
                    with votes_lock:
                        so_far = (rows.get(question["id"]) or {}).get("votes") or []
                    settled = run_eval.vote_groups(so_far)
                    # Settled = the top answer has k votes AND leads every other answer by 2+ (a dissent asks
                    # for another attempt, an empty attempt does not). Train: stopping at the first two agreeing
                    # left 2-vs-1 finals (public proxy ~83% right vs 96% for 3-of-4); the margin rule recovers
                    # waves of two (0.890 / 0.900) at fewer attempts.
                    runner = len(settled[1]) if len(settled) > 1 else 0
                    if settled and len(settled[0]) >= args.vote_k and len(settled[0]) - runner >= 2:
                        closed.add(question["id"])
                        return
                    if args.confirm_tokens and len(so_far) == 1 and confident_first(question):
                        # A short, answered first attempt is not confirmed (train: <10k-token first attempts
                        # 93% right); the saved budget goes to 1-1 splits and to questions with no answer.
                        closed.add(question["id"])
                        return
                sessions = run_eval.run_attempts(index, question, split, work, args, attempt_numbers)
                with votes_lock:
                    previous = rows.get(question["id"]) or {}
                    votes = list(previous.get("votes") or []) + [s["pred"] for s in sessions.values()]
                    arms = list(previous.get("arms") or []) + [s.get("arm", "T") for s in sessions.values()]
                    merged = {**(previous.get("sessions") or {}),
                              **{t: {k: v for k, v in s.items() if k not in ("commands", "last")} for t, s in sessions.items()}}
                    groups = run_eval.vote_groups(votes)
                    top = groups[0] if groups else []
                    if args.adaptive:
                        final = top[0] if len(top) >= min(args.vote_k, len(votes)) else {"type": "abstain"}
                        if top and run_eval.tied(groups):
                            final = {"type": "abstain"}
                    else:
                        # The running submission uses the final rule, so a crash leaves the same answers.
                        final = budget_finals({question["id"]: votes}, args.vote_k)[question["id"]]
                    if top and final.get("type") != "abstain" and not run_eval.arms_confirm(top[0], votes, arms):
                        final = {"type": "abstain"}
                    row = {"final": final, "stage": f"vote{len(top)}of{len(votes)}", "votes": votes, "arms": arms, "sessions": merged,
                           "seconds": round((previous.get("seconds") or 0) + time.time() - begun, 1)}
                record(question, row)
            guarded(question, run)

        done = {qid: len((row.get("votes") or [])) for qid, row in rows.items()}
        items = []
        for w, numbers_in_wave in enumerate(waves):
            for question in questions:
                if done.get(question["id"], 0) <= numbers_in_wave[0]:
                    items.append((w, questions.index(question), question, numbers_in_wave))

        def spent(question):
            # Output tokens a question has used so far; a capped attempt reports none, so it counts the cap.
            sessions = (rows.get(question["id"]) or {}).get("sessions") or {}
            return sum((s.get("usage") or {}).get("output_tokens") or (run_eval.OUTPUT_TOKEN_CAP if s.get("exit") == -2 else 0)
                       for s in sessions.values())

        closed, running = set(), set()

        def answered_yet(question):
            votes = (rows.get(question["id"]) or {}).get("votes") or []
            return bool(run_eval.vote_groups(votes))

        def confident_first(question):
            row = rows.get(question["id"]) or {}
            votes, sessions = row.get("votes") or [], list((row.get("sessions") or {}).values())
            if len(votes) != 1 or not sessions or not run_eval.vote_groups(votes):
                return False
            first = run_eval.normalize_answer(votes[0]) if isinstance(votes[0], dict) else votes[0]
            tokens = (sessions[0].get("usage") or {}).get("output_tokens") or 0
            return first.get("type") != "unanswerable" and 0 < tokens < args.confirm_tokens

        def risk_first(question):
            # Lower sorts first: questions whose answers so far are likely wrong get their next attempt first.
            # Train holdout first attempts (900): table answers 41% right, list 75%, others 87-100%;
            # 20-40k-token attempts 63% right vs 92% under 10k.
            row = rows.get(question["id"]) or {}
            risk = 0
            for vote in row.get("votes") or []:
                kind = vote.get("type") if isinstance(vote, dict) else None
                risk = max(risk, {"table": 3, "list": 1}.get(kind, 0))
            tokens = spent(question) / max(1, len(row.get("votes") or []))
            risk += 2 if tokens >= 40000 else 1 if tokens >= 20000 else 0
            return -risk

        def priority(question):
            # 0: no answer yet, or the answers split with no leader; 1: a leader that needs confirming.
            groups = run_eval.vote_groups((rows.get(question["id"]) or {}).get("votes") or [])
            return 0 if not groups or run_eval.tied(groups) else 1

        pending, pick_lock = list(items), threading.Lock()
        refine_at = start + args.refine_after * args.budget_seconds

        def next_item():
            # Every question's first attempt goes first. After that, any question ready for its next attempt
            # (none running for it) is served: splits and unanswered questions before confirmations, then the
            # fewest tokens spent. A third attempt on a 1-1 split resolves it 83% of the time on train (+0.07).
            while True:
                with pick_lock:
                    pending[:] = [item for item in pending if item[2]["id"] not in closed]
                    if not pending or run_eval.BUDGET.exhausted() or deadline - time.time() < 120:
                        return None
                    ready = [k for k, item in enumerate(pending) if item[2]["id"] not in running]
                    if ready and args.refine_after and time.time() < refine_at:
                        # Phase 1: every question gets up to phase1_votes attempts before any gets more; an idle
                        # GPU still takes a later attempt, so the phase boundary never leaves capacity unused.
                        early = [k for k in ready if pending[k][3][0] < args.phase1_votes]
                        ready = early or ready
                    if ready:
                        first_wave = [k for k in ready if pending[k][0] == 0]
                        if first_wave:
                            best = first_wave[0]
                        elif args.cheapest_first:
                            with votes_lock:
                                order = risk_first if args.priority == "risk" else spent
                                best = min(ready, key=lambda k: (priority(pending[k][2]), order(pending[k][2]), pending[k][0]))
                        else:
                            best = min(ready, key=lambda k: pending[k][0])
                        item = pending.pop(best)
                        running.add(item[2]["id"])
                        return item[1:]
                time.sleep(1)

        def worker():
            while True:
                item = next_item()
                if item is None:
                    return
                try:
                    solve(item)
                finally:
                    running.discard(item[1]["id"])

        threads = [threading.Thread(target=worker) for _ in range(args.workers)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()
    elif args.one_pass:
        def solve(pair):
            index, question = pair
            guarded(question, lambda: record(question, run_eval.solve_question(index, question, split, work, args)))
        with cf.ThreadPoolExecutor(args.workers) as pool:
            list(pool.map(solve, enumerate(questions)))
    else:
        first = {}  # question id -> solver_a session from the coverage pass

        def cover(pair):
            index, question = pair
            begun = time.time()

            def run():
                session = run_eval.run_solver(index, question, "solver_a", split, work, args)
                first[question["id"]] = (session, begun)
                record(question, run_eval.single_answer(question, session, begun))
            guarded(question, run)

        def upgrade(pair):
            index, question = pair
            covering[question["id"]].result()  # Usually done long before; waits only for stragglers.
            if question["id"] not in first:
                return
            session, begun = first[question["id"]]

            def run():
                second = run_eval.run_solver(index, question, "solver_b", split, work, args)
                if deadline - time.time() < 30:
                    return  # Cut short by the deadline: keep the single answer.
                sessions = {"solver_a": session, "solver_b": second}
                row = run_eval.finish_question(index, question, sessions, split, work, args, begun)
                if deadline - time.time() >= 30:
                    row.pop("a", None), row.pop("b", None)
                    record(question, row)
            guarded(question, run)

        # Twice the question count in flight: each question now runs one session at a time. Upgrades
        # queue behind all coverage work (the pool is first in, first out), so no GPU waits for stragglers.
        with cf.ThreadPoolExecutor(args.workers * 2) as pool:
            covering = {q["id"]: pool.submit(cover, (i, q)) for i, q in enumerate(questions)}
            upgrades = [pool.submit(upgrade, (i, q)) for i, q in enumerate(questions)]
            cf.wait(list(covering.values()))
            print(f"coverage pass done after {time.time() - start:.0f}s", flush=True)
            cf.wait(upgrades)
    with lock:
        finalize_votes()
    print(f"done: {len(rows)} questions in {time.time() - start:.0f}s, counted output tokens {run_eval.BUDGET.used}",
          flush=True)


if __name__ == "__main__":
    main()
