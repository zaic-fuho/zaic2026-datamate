#!/bin/bash
# Contest entry point: serve the model on the two GPUs, answer /data, write /result/submission.jsonl.
set -u
START_EPOCH=$(date +%s)  # the contest clock (6 h) includes loading, so the harness budget is what remains
APP=${APP:-/code}
MODEL=${MODEL:-$APP/models/Ornith-1.5-9B}
DRAFT=${DRAFT:-$APP/models/Ornith-1.5-9B-DFlash2}
# DFlash speculative decoding; SPEC=0 turns it off.
SPECULATIVE=""
# QUANT=fp8 (default) quantizes the bf16 weights on load; QUANT=auto reads a pre-quantized checkpoint's own
# config (e.g. MODEL=.../Ornith-1.5-9B-NVFP4: ModelOpt mixed FP8 attention + W4A16 NVFP4 MLP).
QUANT_ARGS="--quantization ${QUANT:-fp8}"
[ "${QUANT:-fp8}" = auto ] && QUANT_ARGS=""
[ "${SPEC:-1}" = 1 ] && SPECULATIVE="--speculative-algorithm DFLASH --speculative-draft-model-path $DRAFT --speculative-dflash-block-size 8"
export PATH=$APP/.venv/bin:$PATH HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
# FP8 channelwise GEMMs through cuBLAS (nvjet) instead of the CUTLASS kernel: same per-token x per-channel numerics,
# MLP 288 -> 194 us/layer at 136 rows and +16-30% decode tok/s on the 5090 (sglang/.../quantization/fp8_utils.py).
export SGLANG_FP8_NVJET=${SGLANG_FP8_NVJET:-epilogue}
# DFlash2 drafter (ours, FP8 like the target): acceptance 4.64 vs 4.24 for the original DFlash on public-session
# prompts, +4% decode tok/s at 8 requests/GPU. MAMBA_SLOTS=40 keeps 8 requests/GPU with fp32 recurrent state
# (the larger drafter otherwise lowers the cap to 7).
export TRITON_CACHE_DIR=${TRITON_CACHE_DIR:-/root/.cache/triton}
# Greedy sampling: better scores on train, and the re-run must match (Rule 8).
export SGLANG_RESPONSES_TEMPERATURE=0
# Stops reasoning loops early; the harness then retries.
export SGLANG_RESPONSES_MAX_OUTPUT=${MAX_OUTPUT:-24000}  # what every dev score ran with
# Voting attempts sample (X-Sampling header) with their own seeds (X-Sampling-Seed); other calls stay greedy.
export SGLANG_RESPONSES_SAMPLE_TEMPERATURE=0.6 SGLANG_RESPONSES_SAMPLE_TOP_P=0.95 SGLANG_RESPONSES_SAMPLE_TOP_K=20
PORT=${PORT:-8012}
DATA=${DATA:-/data}
RESULT=${RESULT:-/result}
mkdir -p "$RESULT/logs"

# Its own process group, so stopping it also stops the DP workers.
# --allow-auto-truncate: a long session (input 110-122k + 24k completion > 131k) gets a shorter completion
# budget instead of a rejected request (seen 6-48 times per run). SERVER_PREFIX (empty by default) wraps only the server launch, e.g. an ncu command for kernel profiling.
# Not from $APP: its sglang/ source folder would shadow the installed package as an empty namespace package.
cd /
setsid ${SERVER_PREFIX:-} python -m sglang.launch_server --model-path "$MODEL" --served-model-name dm \
  --host 127.0.0.1 --port "$PORT" --dp-size "${DP_SIZE:-2}" --context-length "${CONTEXT:-131072}" \
  --mem-fraction-static "${MEM_FRACTION:-0.8}" --reasoning-parser qwen3 --tool-call-parser qwen3_coder \
  --kv-cache-dtype "${KV_DTYPE:-fp8_e4m3}" --enable-cache-report --random-seed 0 \
  $QUANT_ARGS $SPECULATIVE \
  --max-running-requests "${MAX_RUNNING:-24}" --max-mamba-cache-size "${MAMBA_SLOTS:-40}" --allow-auto-truncate ${EXTRA_SERVER_ARGS:-} --enable-hierarchical-cache --hicache-size "${HICACHE_GB:-64}" --sampling-backend pytorch > "$RESULT/logs/sglang.log" 2>&1 &
# HiCache keeps the context of sessions waiting for a GPU slot in host RAM (contest host: 512 GB)
# instead of recomputing it: prefill from cache 31% -> 89%, finished questions +37% in a 15 min test.
# FP8 weights + DFlash: 3850 vs 2130 generated tokens/s with bf16 on two GPUs capped to 32 GB cards.
SERVER=$!
trap 'kill -- -$SERVER 2>/dev/null; sleep 5; kill -9 -- -$SERVER 2>/dev/null' EXIT

for _ in $(seq 1 240); do
  curl -sf -m 3 "127.0.0.1:$PORT/health" >/dev/null 2>&1 && break
  kill -0 $SERVER 2>/dev/null || { echo "model server failed, see $RESULT/logs/sglang.log"; exit 1; }
  sleep 5
done

cd "$APP/src"
# Harness budget = TOTAL_SECONDS (contest: 6 h incl. loading) - time spent so far - SAFETY_SECONDS for the final
# write and shutdown. An explicit --budget-seconds in "$@" (dev runs) comes later on the command line and wins.
BUDGET=$(( ${TOTAL_SECONDS:-21600} - ($(date +%s) - START_EPOCH) - ${SAFETY_SECONDS:-600} ))
echo "server ready after $(( $(date +%s) - START_EPOCH ))s; harness budget ${BUDGET}s"
# Anytime voting: waves of WAVE (default 1) attempts per question up to VOTES; a wave skips questions whose
# attempts already agree (early stop); final rule budget_finals (2+ agree, no tie; else a lone answer).
# VOTES=0 falls back to the two-pass pipeline.
python predict.py --data "$DATA" --result "$RESULT" --work "$RESULT/logs/work" --base-url "http://127.0.0.1:$PORT/v1" \
  --tokenizer "$MODEL/tokenizer.json" --budget-seconds "$BUDGET" --votes "${VOTES:-8}" --wave "${WAVE:-1}" --context-window "${CONTEXT:-131072}" \
  --compact-limit "${COMPACT:-96000}" "$@"
