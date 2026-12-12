# Winning Solution for Zalo AI Challenge 2026 - Datamate

By team Fuho.

An agent harness answers business-data questions with Ornith-1.5-9B: every attempt is a Codex CLI session that
reads the data through a sandboxed persistent Python kernel, and up to 8 sampled attempts per question are combined
by anytime voting. The model is served by a patched SGLang with FP8 weights and DFlash2, a speculative-decoding
draft model we trained. The approach, models and serving setup are described in [image/README.md](image/README.md);
drafter training in [training/README.md](training/README.md).

## Layout

| Path | What it is |
|---|---|
| `predict.sh` | Contest entry point: starts the model server, runs the harness on `/data`, writes `/result/submission.jsonl` |
| `harness/` | `predict.py` (pipeline and anytime voting), `run_eval.py` (agent sessions), `preprocess.py`, `score.py`, label alignment, rule spotlight, business brief, `instructions.md` |
| `harness/kernel/` | Persistent sandboxed Python kernel used by the agent, and its tests |
| `training/` | DFlash2 drafter training: `train.sh`, SpecForge configs, data-generation scripts |
| `image/` | Dockerfile and the scripts that assemble the build context |
| `third_party/` | Our forks, as submodules pinned to the commits the submission was built from |

## Forks

Each fork's `main` is the upstream commit we built on plus our commits on top.

| Fork | Upstream base | Changes |
|---|---|---|
| [zaic-fuho/codex](https://github.com/zaic-fuho/codex) | openai/codex `c90354172c` | token-counted tool-output budgets, rollout-budget finalization, pre-compaction save prompt, prefix-cache-friendly compaction, minimal tools for headless agents |
| [zaic-fuho/sglang](https://github.com/zaic-fuho/sglang) | sgl-project/sglang `242d15673e` | Responses API env defaults, `X-Sampling` per-attempt sampling, namespaced tool calls for every parser, cuBLAS FP8 GEMMs, seeded DFlash draft sampling |
| [zaic-fuho/SpecForge](https://github.com/zaic-fuho/SpecForge) | sgl-project/SpecForge `118e4e39` | `SPECFORGE_TRAINABLE_REGEX` to train a subset of draft parameters |

## Getting the code

```bash
git clone --recursive https://github.com/zaic-fuho/zaic2026-datamate.git
```

## Building the image

Weights are not in this repository: Ornith-1.5-9B and the DFlash base drafter are on Hugging Face (revisions in
[image/README.md](image/README.md)); Ornith-1.5-9B-DFlash2 is produced by `training/train.sh`.

```bash
# Agent loop binary
(cd third_party/codex/codex-rs && cargo build --release -p codex-exec) && strip third_party/codex/codex-rs/target/release/codex-exec
# Training folder shipped in the image (put the generated data/train_all.jsonl in OUT first)
image/stage_training.sh . /path/to/training_code /path/to/Ornith-1.5-9B-DFlash2 /path/to/Ornith-1.5-9B-DFlash
# Build context (models/Ornith-1.5-9B must be present), then the image
image/stage.sh . /path/to/context /path/to/Ornith-1.5-9B-DFlash2 third_party/codex/codex-rs/target/release/codex-exec /path/to/training_code
docker build -t zaic2026_datamate_fuho:final /path/to/context
```

Run it as in the contest:

```bash
docker run --gpus all -v /path/to/test:/data:ro -v /path/to/output:/result zaic2026_datamate_fuho:final /code/predict.sh
```
