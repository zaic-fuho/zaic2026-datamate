#!/usr/bin/env python3
"""Writes data_manifest.json for /code/training_code: every file under it (path relative to /code, size, SHA-256),
dataset counts, the shipped drafter checkpoint, and the public base checkpoints. Usage: make_manifest.py OUT FINAL BASE_DFLASH_DIR"""
import hashlib
import json
import pathlib
import sys


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 24), b""):
            h.update(block)
    return h.hexdigest()


def entry(path, rel):
    return {"path": rel, "bytes": path.stat().st_size, "sha256": sha256(path)}


def main():
    out, final, base = pathlib.Path(sys.argv[1]), pathlib.Path(sys.argv[2]), pathlib.Path(sys.argv[3])
    files = [entry(p, "/code/training_code/" + str(p.relative_to(out)))
             for p in sorted(out.rglob("*")) if p.is_file() and p.name != "data_manifest.json"]
    rows = sum(1 for _ in open(out / "data/train_all.jsonl", encoding="utf8"))
    manifest = {
        "datasets": [{
            "path": "/code/training_code/data/train_all.jsonl", "split": "train", "rows": rows, "validation_rows": 0,
            "source": "self-generated: Ornith-1.5-9B agent rollouts (Codex CLI sessions with a sandboxed Python kernel) "
                      "on the provided TRAIN split only; never public/private test",
            "processing": "data_generation/build_drafter_data.py (rollout -> chat-template windows <= 8192 tokens, "
                          "<= 3 per session), data_generation/scrub_drafter_data.py (machine paths -> container paths), then "
                          "data_generation/filter_test_overlap.py (drops 77 rows that mention the public test split)",
        }],
        "checkpoints": [{
            "name": "Ornith-1.5-9B-DFlash2", "role": "inference draft model (speculative decoding), trained here",
            "files": [entry(p, "/code/models/Ornith-1.5-9B-DFlash2/" + p.name) for p in sorted(final.iterdir()) if p.is_file()],
        }],
        "base_models": [
            {"name": "Ornith-1.5-9B", "role": "inference target model (not trained; weights inside the image)",
             "url": "https://huggingface.co/ornith-ai/Ornith-1.5-9B",
             "revision": "489cb97981b8654bcfcf30ce1f94ed1b62e07b53", "license": "MIT",
             "local_path": "/code/models/Ornith-1.5-9B"},
            {"name": "Ornith-1.5-9B-DFlash", "role": "training-only base checkpoint (initialises the DFlash2 drafter)",
             "url": "https://huggingface.co/ornith-ai/Ornith-1.5-9B-DFlash",
             "revision": "21be3446a606afa67e20c33e68ca37396499248f", "license": "MIT",
             "required_files": [{"name": n, "bytes": (base / n).stat().st_size, "sha256": sha256(base / n)}
                                for n in ("config.json", "model.safetensors")]},
        ],
        "files": files,
    }
    print(json.dumps(manifest, indent=1))


if __name__ == "__main__":
    main()
