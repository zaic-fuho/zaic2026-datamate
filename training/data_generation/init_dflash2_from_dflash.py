#!/usr/bin/env python3
"""Initialises a DFlash2 draft from a DFlash draft (same backbone; the DFlash2 conv and candidate
selector start fresh), so the fine-tune can warm-start from a complete DFlash2 checkpoint.

SpecForge's warm start refuses missing non-embedding weights, so a DFlash checkpoint cannot be loaded into a
DFlash2 model directly. This builds the DFlash2 model, copies every matching tensor, reports the new ones,
and saves the result. Usage: init_dflash2_from_dflash.py SRC_DFLASH_DIR OUT_DIR
"""
import json
import pathlib
import shutil
import sys

import torch
from safetensors.torch import load_file, save_file
from transformers import AutoConfig

DFLASH2_FIELDS = {"conv_group_size": 16, "conv_kernel_size": 2, "selector_rank": 256, "selector_top_k": 16}


def main():
    src, out = pathlib.Path(sys.argv[1]), pathlib.Path(sys.argv[2])
    out.mkdir(parents=True, exist_ok=True)
    config = json.loads((src / "config.json").read_text())
    config["architectures"] = ["DFlash2DraftModel"]
    config.pop("auto_map", None)
    config["dflash_config"] = {**config["dflash_config"], **DFLASH2_FIELDS}
    (out / "config.json").write_text(json.dumps(config, indent=2))

    from specforge.modeling.auto import AutoDraftModel

    draft_config = AutoConfig.from_pretrained(out, trust_remote_code=True)
    model = AutoDraftModel.from_config(draft_config, torch_dtype=torch.bfloat16)
    state = load_file(str(src / "model.safetensors"))
    result = model.load_state_dict(state, strict=False)
    own = model.state_dict()
    copied = [k for k in state if k in own and own[k].shape == state[k].shape]
    print(f"copied {len(copied)} of {len(state)} source tensors")
    print("new (fresh init) tensors:", sorted(result.missing_keys))
    print("source tensors not used:", sorted(result.unexpected_keys))
    save_file({k: v.contiguous() for k, v in model.state_dict().items()}, str(out / "model.safetensors"))
    for name in ("generation_config.json",):
        if (src / name).exists():
            shutil.copy(src / name, out / name)
    print("saved", out)


if __name__ == "__main__":
    main()
