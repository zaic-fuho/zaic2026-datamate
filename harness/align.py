"""Label alignment: reads each business's status-like labels against the current rulebook, once.

Independent attempts at a question each decide what a data label means (is "Đã hoàn hàng" a return,
is "Đang giao dịch" in delivery?), and they decide differently, which splits votes and moves totals
by a few orders. This step settles the meaning once per business: several independent readings of
the rulebook map every label of every low-cardinality text column that records order status to one
of the rulebook's statuses, and the majority mapping is added to the catalog as a note. Nothing is
hard-coded: the statuses come from the rulebook and the labels from the data, so new businesses and
rulebook changes are handled the same way.
"""
import collections
import concurrent.futures as cf
import json
import re
import urllib.request

# Nine readings: with five, a borderline label (dev_004 "Không giao được") had a majority in one run and
# none in the next, and the attempts that then decided it alone moved every revenue total.
READINGS = 9
TEXT_COLUMN = re.compile(r"^- (?P<column>.+?): text, (?P<count>\d+) distinct: (?P<labels>.+?)(?:; \d+% blank.*)?$")


def label_columns(catalog, most=15):
    """Text columns whose catalog line lists every distinct label (few labels, all shown)."""
    table, found = None, []
    for line in catalog.splitlines():
        if line.startswith("### "):
            table = line[4:].split("  ")[0].strip()
            continue
        match = TEXT_COLUMN.match(line.strip())
        if not match or table is None:
            continue
        count = int(match["count"])
        labels = [label.strip() for label in match["labels"].split(", ")]
        if 2 <= count <= most and len(labels) == count:
            found.append((table, match["column"], labels))
    return found


def status_rules(rulebook):
    """Rulebook lines that define order statuses, to ground the reading."""
    keep = [line for line in rulebook.splitlines() if re.search(r"trạng thái|huỷ|hủy|trả hàng|đang giao|hoàn thành", line, re.I)]
    return "\n".join(keep[:25])


def ask(url, prompt, seed, timeout=600):
    body = {
        "model": "dm", "messages": [{"role": "user", "content": prompt}], "max_tokens": 14000,
        "temperature": 0.6, "top_p": 0.95, "top_k": 20, "seed": seed,
        "chat_template_kwargs": {"enable_thinking": True},
    }
    request = urllib.request.Request(f"{url}/chat/completions", json.dumps(body).encode(), {"Content-Type": "application/json"})
    with urllib.request.urlopen(request, timeout=timeout) as response:
        import run_eval

        text = run_eval.chat_tokens(json.load(response))["choices"][0]["message"].get("content") or ""
    match = re.search(r"\{.*\}", text, re.S)
    return json.loads(match.group(0)) if match else {}


def fingerprints(folder, columns):
    """How each label's orders behave in the data, so a label is read by behaviour, not by its text.

    Per label: orders, lines, share of negative-amount lines, date span, and the share of its orders
    found in every other table linked by order code (deliveries, payments, debt...). All from the data.
    """
    import pandas as pd
    import preprocess

    if folder is None:
        return ""
    tables = {}
    for path in folder.glob("*.parquet"):
        if not path.stem.endswith("__excluded"):
            try:
                tables[path.stem] = pd.read_parquet(path)
            except Exception:
                continue
    out = []
    for table, column, labels in columns:
        frame = tables.get(table)
        if frame is None or column not in frame:
            continue
        plain = [c for c in frame.columns if "__" not in c]
        status = frame[f"{column}__filled"] if f"{column}__filled" in frame else frame[column]
        amounts = [c for c in plain if pd.api.types.is_numeric_dtype(frame[c]) and frame[c].notna().mean() > 0.5]
        dates = [c for c in frame.columns if pd.api.types.is_datetime64_any_dtype(frame[c])]
        date = max(dates, key=lambda c: frame[c].notna().sum()) if dates else None

        def texts(data):
            return [c for c in data.columns if not c.endswith(("__raw", "__addons", "__items", "__base", "__unit"))
                    and (pd.api.types.is_string_dtype(data[c]) or data[c].dtype == object)]

        # The order key is the text column whose values other tables refer to most (deliveries, debt...).
        values = {c: set(frame[c].dropna().astype(str)) for c in texts(frame) if c != column and not c.startswith(column)}
        others = {o: {c: set(d[c].dropna().astype(str)) for c in texts(d)} for o, d in tables.items()
                  if o != table and not o.startswith(table + "__")}
        best, key, linked = 0, None, {}
        for name, ids in values.items():
            if len(ids) < 20:
                continue
            links = {}
            for other, cols in others.items():
                hit = max(cols.items(), key=lambda kv: len(kv[1] & ids), default=(None, set()))
                if hit[0] and len(hit[1] & ids) > 0.05 * len(ids):
                    links[f"{other}.{hit[0]}"] = hit[1]
            score = sum(len(v & ids) for v in links.values())
            if score > best:
                best, key, linked = score, name, links
        rows = []
        for label in labels:
            part = frame[status.astype(str) == label]
            if not len(part):
                continue
            orders = set(part[key].dropna().astype(str)) if key else set()
            negative = (part[amounts] < 0).any(axis=1).mean() if amounts else 0
            span = f"{part[date].min():%Y-%m-%d}..{part[date].max():%Y-%m-%d}" if date and part[date].notna().any() else "?"
            seen = "; ".join(f"in {name} {len(orders & ids) / max(1, len(orders)):.0%}" for name, ids in linked.items())
            rows.append(f"  {label}: {len(orders) or len(part)} orders, {len(part)} lines, negative-amount lines {negative:.0%}, "
                        f"dates {span}{'; ' + seen if seen else ''}")
        if rows:
            out.append(f"- {table}.{column}:\n" + "\n".join(rows))
    return "\n".join(out)


def align_business(catalog, rulebook, url, folder=None):
    columns = label_columns(catalog)
    if not columns:
        return None
    listing = "\n".join(f'- table "{t}", column "{c}": ' + json.dumps(labels, ensure_ascii=False) for t, c, labels in columns)
    try:
        evidence = fingerprints(folder, columns)[:8000]
    except Exception:
        evidence = ""
    prompt = (
        "These are the rulebook's rules about order status for a small shop's data:\n"
        f"{status_rules(rulebook)}\n\n"
        "These columns of the shop's tables hold a few distinct text labels each:\n"
        f"{listing}\n\n"
        "Some of these columns record an order's status (possibly inside a notes column); most do not. "
        "For each column that records order status, map every one of its labels to exactly one status "
        "named by the rulebook, using the rulebook's own words. A notes label that does not mention a "
        "status follows what the rulebook says about such notes. Leave out columns that do not record "
        "order status. Every order has exactly one of the rulebook's statuses: there is no other class. "
        + (f"\n\nHow each label's orders behave in the data (use this: read a label by what its orders do, "
           f"for example whether they were ever delivered, paid or owed, not only by its words):\n{evidence}\n\n" if evidence else "")
        + "Reply with JSON only: {\"table.column\": {\"label\": \"status\", ...}, ...}"
    )
    votes = collections.defaultdict(collections.Counter)
    covered = collections.Counter()  # Readings that actually returned each column: the real denominator.
    readings, tries, seen = 0, 0, []

    def one(seed):
        try:
            return ask(url, prompt, seed)
        except Exception:
            return None

    # Readings run in parallel batches. Three identical first readings settle the business (most do);
    # otherwise reading continues to READINGS, retrying empty readings, which are never counted.
    with cf.ThreadPoolExecutor(3) as pool:
        while readings < READINGS and tries < 2 * READINGS:
            batch = list(range(tries, tries + min(3, READINGS - readings)))
            tries += len(batch)
            for mapping in pool.map(one, batch):
                if not mapping or readings >= READINGS:
                    continue
                readings += 1
                seen.append(json.dumps(mapping, sort_keys=True, ensure_ascii=False))
                for column, labels in mapping.items():
                    if isinstance(labels, dict):
                        covered[column] += 1
                        for label, status in labels.items():
                            votes[(column, label)][str(status).strip().lower()] += 1
            # Six identical readings settle it: three coincide for a 60/40 split label 28% of the time.
            if readings == 6 and len(set(seen)) == 1:
                break
    if not readings:
        return None
    lines = []
    by_column = collections.defaultdict(list)
    for (column, label), counter in votes.items():
        ranked = counter.most_common()
        status, count = ranked[0]
        seen = covered.get(column, readings)
        if count < 2:
            continue  # A label only one reading mentioned is not a reading of the data.
        # A clear reading is kept. A genuinely split one (the runner-up has at least half the leader's
        # readings) is marked AMBIGUOUS with both readings: one coin flip must not decide a whole business.
        runner = ranked[1][1] if len(ranked) > 1 else 0
        if runner * 2 >= count:
            options = " or ".join(f"{s} ({c}/{seen})" for s, c in ranked[:3])
            by_column[column].append(f"{label} → AMBIGUOUS: {options}; compute both readings and abstain if they differ")
            continue
        split = "" if count == seen else f" ({count}/{seen}" + "".join(f"; {s} {c}/{seen}" for s, c in ranked[1:3]) + ")"
        by_column[column].append(f"{label} → {status}{split}")
    for column, pairs in by_column.items():
        lines.append(f"{column}: " + "; ".join(pairs))
    if not lines:
        return None
    return (
        f"note: order status labels read against the rulebook ({readings} independent readings, the most common kept; "
        "a count in brackets means the readings were split, so check the rulebook when a question turns on that label): "
        + " | ".join(lines)
    )


def align_split(split, tables_cache, url, log=print, businesses=None):
    """Adds the label note to each business catalog under tables_cache; returns the notes."""
    rulebook = (split / "rulebook.md").read_text(encoding="utf8")
    notes = {}

    def one(folder):
        path = folder / "catalog.md"
        if not path.exists():
            return folder, None
        catalog = path.read_text(encoding="utf8")
        if "note: order status labels read against the rulebook" in catalog:
            return folder, None
        note = align_business(catalog, rulebook, url, folder)
        if note:
            path.write_text(catalog.rstrip() + "\n" + note + "\n", encoding="utf8")
        return folder, note

    folders = sorted(p for p in tables_cache.iterdir() if p.is_dir() and (not businesses or p.name in businesses))
    # Businesses are independent: read them in parallel (one at a time took 41 min for 13 on train).
    with cf.ThreadPoolExecutor(max(1, min(16, len(folders)))) as pool:
        for folder, note in pool.map(one, folders):
            if note:
                notes[folder.name] = note
                log(f"{folder.name}: {note[:300]}")
    return notes
