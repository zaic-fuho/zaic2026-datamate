#!/bin/bash
# Assembles the Docker build context for zaic2026_datamate_fuho:final in the guideline layout:
#   OUT/Dockerfile, OUT/jitcache/ (-> /root/.cache), OUT/code/{predict.sh,README.md,requirements.txt,src/,sglang/,
#   bin/codex-exec,models/,training_code/,third_party/}
# Usage: stage.sh SRC OUT DRAFTER_DIR CODEX_BIN TRAINING_DIR [JIT_CACHE_DIR]
#   SRC: repo checkout with submodules (predict.sh, harness/, third_party/, models/Ornith-1.5-9B, image/);
#   DRAFTER_DIR: final drafter (HF dir); CODEX_BIN: stripped codex-exec; TRAINING_DIR: the staged training_code/
#   (image/stage_training.sh).
# /code/third_party gets the Codex source, each fork's diff against its upstream base and a README listing our commits.
# Weights are hard-linked when on the same filesystem.
set -euo pipefail
SRC=$1; OUT=$2; DRAFTER=$3; CODEX=$4; TRAINING=$5; JIT=${6:-}
C=$OUT/code
rm -rf "$OUT"; mkdir -p "$C/src" "$C/models" "$C/bin" "$C/third_party" "$OUT/jitcache"
cp "$SRC/image/Dockerfile" "$OUT/Dockerfile"
cp "$SRC/predict.sh" "$SRC/image/README.md" "$SRC/image/requirements.txt" "$C/"
rsync -a --exclude __pycache__ "$SRC"/harness/*.py "$SRC/harness/instructions.md" "$C/src/"
rsync -a --exclude __pycache__ "$SRC/harness/kernel" "$C/src/"
rsync -a --exclude .git --exclude 'rust/target' --exclude 'rust/**/target' --exclude test --exclude docs --exclude __pycache__ --exclude '*.egg-info' \
  --exclude .claude --exclude .agents --exclude .github --exclude .devcontainer \
  "$SRC/third_party/sglang/" "$C/sglang/"
# Copy directory CONTENTS (hard links when on the same filesystem, else a real copy).
copy_dir() { mkdir -p "$2"; cp -al "$1/." "$2/" 2>/dev/null || cp -a "$1/." "$2/"; }
copy_dir "$SRC/models/Ornith-1.5-9B" "$C/models/Ornith-1.5-9B"
copy_dir "$DRAFTER" "$C/models/Ornith-1.5-9B-DFlash2"
for d in Ornith-1.5-9B Ornith-1.5-9B-DFlash2; do test -f "$C/models/$d/config.json" || { echo "missing $d/config.json"; exit 1; }; done
cp "$CODEX" "$C/bin/codex-exec"; chmod +x "$C/bin/codex-exec"
rsync -a "$TRAINING/" "$C/training_code/"
[ -n "$JIT" ] && rsync -a "$JIT/" "$OUT/jitcache/"

T=$C/third_party
rsync -a --exclude .git --exclude target "$SRC/third_party/codex/" "$T/codex/"
{
  echo "# Third-party components and our modifications"
  echo
  echo "Two open-source projects (Apache-2.0), each forked from a fixed upstream commit. \`codex/\` is our Codex source"
  echo "(\`/code/bin/codex-exec\` is built from it); our SGLang is \`/code/sglang\`. Each \`.patch\` is the fork's diff"
  echo "against its upstream base."
} > "$T/README.md"
for spec in codex:openai/codex:c90354172c sglang:sgl-project/sglang:242d15673e; do
  IFS=: read -r name upstream base <<< "$spec"
  git -C "$SRC/third_party/$name" diff "$base" HEAD > "$T/$name.patch"
  {
    echo
    echo "## $name"
    echo
    echo "Upstream https://github.com/$upstream at \`$base\`. Diff: \`$name.patch\`. Our commits:"
    echo
    git -C "$SRC/third_party/$name" log --reverse --format='- %s' "$base..HEAD"
  } >> "$T/README.md"
done
chmod +x "$C/predict.sh"
du -sh "$OUT" "$C"/* 2>/dev/null
echo "STAGED $OUT"
