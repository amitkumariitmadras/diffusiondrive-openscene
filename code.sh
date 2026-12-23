#!/usr/bin/env bash
# Build an explicit source-only export for GitHub, never copy the working tree.
set -euo pipefail
cd "$(dirname "$0")"
dest="${1:?provide a fresh export path}"
mkdir "$dest"
cp README.md LICENSE-weights LICENSE-DiffusionDrive requirements.txt prepare.py drive.py release.py run.sh train.sbatch code.sh .gitignore "$dest/"
for f in navsim/common/enums.py navsim/agents/diffusiondrive/transfuser_{backbone,config,features,model_v2}.py navsim/agents/diffusiondrive/modules/{blocks,conditional_unet1d,multimodal_loss}.py; do
  mkdir -p "$dest/$(dirname "$f")"
  cp "$f" "$dest/$f"
done
