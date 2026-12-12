# Team Fuho: Zalo AI Challenge 2026, DataMate

This README describes the Docker image built from this repository (`zaic2026_datamate_fuho:final`). Entry point:
`bash /code/predict.sh` (no arguments).

## Approach

### Reading data and computing answers

Every attempt at a question is an agent session: the Codex CLI
(`/code/bin/codex-exec`, built from source) driving Ornith-1.5-9B through a persistent, sandboxed Python kernel
(bubblewrap; `/data` read-only, network off; pandas, duckdb, openpyxl, sqlite3). The model reads the business
files and `README.md`, the split's `rulebook.md` and `calendar.csv`, writes and runs code, and submits a typed
answer (number, percent, string, date, boolean, list, table, unanswerable) through a submit tool. Before the first
question, each business's status labels are read against the rulebook once (label alignment) and shared with the
attempts. Instructions: `/code/src/instructions.md`; kernel and tools: `/code/src/kernel/`.

### Choosing answers (anytime voting)

Up to 8 independent sampled attempts per question (temperature 0.6, top-p
0.95, top-k 20, a fixed seed per attempt; all other model calls greedy). Every question gets its first attempt before
any gets a second. A question stops early once its leading answer has at least 2 votes and leads every other answer
by 2. For the first two thirds of the time budget a question's first 4 attempts go before anyone's 5th; the last
third refines the uncertain questions (no answer, ties, lone or narrow leads), most uncertain first. Final rule: an
answer that 2+ attempts agree on with no tie; a lone answer only when at most 3 attempts ran; otherwise abstain.
`submission.jsonl` is rewritten after every finished attempt, so a stop at any time keeps every answer so far.

### Time budget

6 h including loading: the harness gets 21600 s minus the time until the model server is ready
minus 600 s of safety margin. Model loading and CUDA-graph capture take about 3.5 min on 2x RTX 5090.

### Serving

Patched SGLang (`/code/sglang`, 0.5.24.dev674 on the v0.5.23 stack) serves Ornith-1.5-9B with:
FP8 weights (quantized at load, per-channel; GEMMs through cuBLAS, `SGLANG_FP8_NVJET=epilogue`), fp32 recurrent
(GDN) state, FP8 KV cache, DFlash2 speculative decoding (block 8, our trained drafter), one replica per GPU
(data parallel 2), hierarchical cache in host RAM, context 131072.

## Models

| Model | Role | Source / revision | License | Parameters |
|---|---|---|---|---|
| Ornith-1.5-9B | answering model (not fine-tuned) | https://huggingface.co/ornith-ai/Ornith-1.5-9B @ `489cb97981b8654bcfcf30ce1f94ed1b62e07b53` | MIT | 9.65B (incl. 0.46B unused vision tower, 0.24B MTP head) |
| Ornith-1.5-9B-DFlash2 | speculative-decoding draft model, trained by us | initialised from https://huggingface.co/ornith-ai/Ornith-1.5-9B-DFlash @ `21be3446a606afa67e20c33e68ca37396499248f` | MIT | 1.47B |

Total for inference: 11.1B parameters (limit 15B). Original release dates (both before 26 October 2026):
Ornith-1.5-9B 18 August 2026, Ornith-1.5-9B-DFlash 20 September 2026.
The draft model only proposes tokens; the answering model verifies every token, so outputs follow Ornith-1.5-9B.

## What we trained

Ornith-1.5-9B answers as released, quantized to FP8 at load. For speed we trained Ornith-1.5-9B-DFlash2, a
speculative-decoding draft model initialised from the weights of Ornith-1.5-9B-DFlash, on trajectory windows of
our own agent working on the provided TRAIN split. None of them overlap the test sets: we removed every row that
mentions the public test split.

## Data

The drafter was trained on self-generated data only: Ornith-1.5-9B's own agent sessions on the provided TRAIN split,
turned into training windows by the code in `/code/training_code/data_generation/`. No public or private test data
was used for training (Rule 6). Details and commands: `/code/training_code/README.md`.

## Layout

```
/code/predict.sh            entry point: /data -> /result/submission.jsonl, /result/logs/
/code/src/                  harness (predict.py, run_eval.py, instructions.md, kernel/)
/code/sglang/               patched SGLang (installed editable into /code/.venv)
/code/.venv -> /opt/sglang  Python environment of the base image lmsysorg/sglang:v0.5.23-cu130
/code/bin/codex-exec        Codex CLI (agent loop), built from /code/third_party/codex
/code/third_party/          source of our Codex fork + exact diffs of both forks (codex.patch, sglang.patch)
/code/models/               Ornith-1.5-9B, Ornith-1.5-9B-DFlash2
/code/training_code/        drafter training: source, configs, data generation (see its README)
/root/.cache/               prebuilt JIT kernels (flashinfer, Triton) for the RTX 5090
```

## Third-party components and our modifications

We forked two open-source projects at fixed upstream commits and changed them; `/code/third_party/README.md` lists
every change.

- Codex CLI (https://github.com/openai/codex @ `c90354172c`, Apache-2.0): source in `/code/third_party/codex`, diff
  `/code/third_party/codex.patch` (token-counted tool-output budgets, session budgets, compaction behaviour).
- SGLang (https://github.com/sgl-project/sglang @ `242d15673e`, Apache-2.0): the running copy `/code/sglang`, diff
  `/code/third_party/sglang.patch` (Responses-API defaults and per-attempt sampling, FP8 GEMMs via cuBLAS, seeded
  DFlash sampling).

## Output

- `/result/submission.jsonl`: one line per question (`id`, `type`, `answer`; `reason` for unanswerable).
- `/result/logs/q_<id>.json`: per question: `id`, final answer, elapsed time, every attempt (votes, tokens, tool
  calls); `/result/logs/work/`: the agent sessions (Codex homes with full rollouts: reasoning as generated, every
  executed code cell and its output) and tables; `/result/logs/sglang.log`: model server log.

## Run

```
docker run --rm --gpus '"device=0,1"' --network none --shm-size=64g --entrypoint bash \
  -v /path/to/test:/data:ro -v /path/to/output:/result zaic2026_datamate_fuho:final /code/predict.sh
```

Fixed defaults are set in `predict.sh` (model, seeds, temperatures, votes, batch limits); no arguments are needed.

## Reproducibility

Greedy decoding for all non-voting calls and a fixed seed per voting attempt. GPU batching can still change outputs
slightly between runs; to check, run the image twice on the same input and compare PA.
