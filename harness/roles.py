"""Role-specific prompts for the multi-solver + refiner pipeline."""

SOLVER_A = """Method for this session: every table in the catalog is already in memory as a pandas
DataFrame variable with the table's name, for example `don_hang`. Do not open data files or create
loaders: start computing on those variables. Open raw files only if a table's catalog entry looks wrong.
"""

SOLVER_B = """Method for this session: every table in the catalog is already a DuckDB view, and `q(sql)`
runs SQL and returns a DataFrame, for example q('select count(*) from don_hang'). Quote column names
with double quotes. Do not call duckdb.connect() or open data files: start querying.
Open raw files only if a table's catalog entry looks wrong.
"""

REFINER = """You are the referee. Two independent analysts answered this question and disagree.
Their work is in solver_a.md and solver_b.md in your working directory. Treat it as unverified.
They worked from cleaned tables, which may contain mistakes. You must not rely on those: read the
raw data files yourself with pandas or openpyxl, and inspect their layout first (title rows, several
sheets, split files, blank cells, mixed date formats, total rows).
Find the first step where they diverge (file choice, filter, date range, unit, duplicate handling,
rulebook rule), recompute that step yourself from the raw files, and decide who followed the rulebook.
Your answer must come from your own computation. If you cannot establish it, return abstain.
"""

ARBITER = """Two analysts gave different answers and neither was confirmed. Both candidates are at the
end of this message. Every table in the catalog is already in memory as a DataFrame named after the table.
Work out one small check that separates the two candidates, run it, and decide which follows the
rulebook. Be brief: this should take only a few short steps. Reply with the chosen answer as the final
JSON line, or abstain if neither holds up.
"""

EXPLORER = """Method for this session: you are not answering a question. You are writing a verified brief of
this shop's data for the analysts who will answer its questions. Every table in the catalog is already in
memory as a pandas DataFrame named after the table; the raw files are in the data directory if a table
looks wrong. Every claim you write must come from code you ran in this session, with the result.
"""

ROLE_INSTRUCTIONS = {"solver_a": SOLVER_A, "solver_b": SOLVER_B, "refiner": REFINER, "arbiter": ARBITER,
                     "explorer": EXPLORER}

# Top-level keys: must be written before any [table] header in config.toml.
PATCH_SETTINGS = """pre_compact_flush_prompt = "Context will be compacted soon. Append what you have established to notes.md in your working directory: which files and columns you use, rulebook decisions, and verified intermediate numbers. Then continue."
pre_compact_flush_buffer_tokens = 6000
compaction_reuse_prompt_prefix = true
"""

BUDGET_OVERRIDES = """[features.rollout_budget]
enabled = true
limit_tokens = {limit}
reminder_at_remaining_tokens = [{reminder}]
sampling_token_weight = 1.0
prefill_token_weight = 0.0
finalization_prompt = "Your analysis budget is used up. Stop exploring and call no more tools. End now with the final JSON line for your best supported answer, or abstain if you are not confident."
finalization_reserve_tokens = {reserve}
"""
