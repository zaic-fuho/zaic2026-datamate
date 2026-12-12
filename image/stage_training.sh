#!/bin/bash
# Assembles /code/training_code (guideline section 8) for the DFlash2 drafter into OUT: source (SpecForge + plugin
# from third_party/SpecForge, data-generation scripts), configs with /code paths, train.sh, README, requirements and
# data_manifest.json. The generated training data must already be in OUT/data/train_all.jsonl.
# Usage: stage_training.sh REPO OUT FINAL_DRAFTER_DIR BASE_DFLASH_DIR [PYTHON]
set -euo pipefail
REPO=$1; OUT=$2; FINAL=$3; BASE=$4; PY=${5:-python3}
mkdir -p "$OUT"/{src,configs,data_generation,logs,checkpoints}
rsync -a --delete --exclude .git --exclude '*.egg-info' --exclude __pycache__ \
  "$REPO/third_party/SpecForge/" "$OUT/src/SpecForge/"
cp "$REPO"/training/configs/*.yaml "$OUT/configs/"
cp "$REPO"/training/data_generation/*.py "$OUT/data_generation/"
cp "$REPO/training/train.sh" "$REPO/training/README.md" "$REPO/training/requirements.txt" "$OUT/"
chmod +x "$OUT/train.sh"
# The verification checkpoint is the shipped inference drafter (/code/models/Ornith-1.5-9B-DFlash2); only its
# config is copied here so the folder stays small.
cp "$FINAL/config.json" "$OUT/checkpoints/Ornith-1.5-9B-DFlash2.config.json"
"$PY" "$REPO/training/make_manifest.py" "$OUT" "$FINAL" "$BASE" > "$OUT/data_manifest.json"
du -sh "$OUT"/*; echo "TRAINING STAGED $OUT"
