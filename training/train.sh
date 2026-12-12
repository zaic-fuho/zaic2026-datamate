#!/bin/bash
# Reproduces the inference drafter /code/models/Ornith-1.5-9B-DFlash2 (DFlash2 speculative-decoding draft model for
# Ornith-1.5-9B). The target model Ornith-1.5-9B is NOT trained. Hardware used: 4 GPUs of an 8x H100 80 GB node
# (1 capture server + 3 trainer ranks; see configs/*.yaml "managed_local"); runtime ~2.5 h in total.
# Run inside this image after installing the pinned training dependencies (network needed only for that and for
# the public training-only base checkpoint):
#   /code/.venv/bin/python -m pip install -r /code/training_code/requirements.txt
#   /code/.venv/bin/python -m pip install --no-deps -e /code/training_code/src/SpecForge \
#       -e /code/training_code/src/SpecForge/plugins/sglang-spec-capture
set -euo pipefail
cd /code/training_code
export PATH=/code/.venv/bin:$PATH
mkdir -p work base

# 0. Training-only base checkpoint (public, MIT): the original DFlash drafter of Ornith-1.5-9B, fixed revision.
[ -f base/Ornith-1.5-9B-DFlash/model.safetensors ] || hf download ornith-ai/Ornith-1.5-9B-DFlash \
  --revision 21be3446a606afa67e20c33e68ca37396499248f --local-dir base/Ornith-1.5-9B-DFlash

# 1. Training data: data/train_all.jsonl, generated beforehand from TRAIN-split agent sessions with the scripts in
#    data_generation/ (see README.md).

# 2. DFlash2 initialised from the DFlash drafter (all 69 tensors copied; conv + candidate selector fresh).
python data_generation/init_dflash2_from_dflash.py base/Ornith-1.5-9B-DFlash work/dflash2_init

# 3. Stage 1: only the new DFlash2 modules train (backbone frozen), lr 5e-4, 600 steps.
SPECFORGE_TRAINABLE_REGEX='candidate_selector|attention_conv|mlp_conv' specforge train -c configs/B1-dflash2-new-modules.yaml
# 4. Stage 2: all parameters, lr 5e-5, 2400 steps, warm start from stage 1.
specforge train -c configs/B2-dflash2-full.yaml
# 5. Stage 3: all parameters, lr 3e-5, 6000 steps on fresh samples (seed 7), warm start from stage 2.
specforge train -c configs/B3-dflash2-cont.yaml

# 6. Export the final checkpoint as a Hugging Face model directory (= /code/models/Ornith-1.5-9B-DFlash2).
specforge export --to hf --checkpoint work/drafter_runB3/B3-dflash2-cont-step6000 \
  --draft-config work/dflash2_init/config.json --output-dir work/Ornith-1.5-9B-DFlash2 \
  --embedding-source /code/models/Ornith-1.5-9B --embedding-key model.language_model.embed_tokens.weight
