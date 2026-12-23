#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export RUN="${RUN:-$HOME/dd-l40s-01}"
[[ "$RUN" = /* && "$RUN" != *" "* ]] || { echo 'Use an absolute RUN path without spaces'; exit 1; }
export PATH="$HOME/.local/bin:$PATH" PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
export HF_HOME="${HF_HOME:-$RUN/hf}" HF_HUB_DOWNLOAD_TIMEOUT=180 OMP_NUM_THREADS=2
umask 077
mkdir -p "$RUN"
py="$RUN/venv/bin/python"
case "${1:-help}" in
  setup)
    if [[ ! -x "$py" ]]; then uv venv --python 3.10 "$RUN/venv"; fi
    uv pip install --python "$py" --index https://download.pytorch.org/whl/cu124 torch==2.6.0 torchvision==0.21.0
    uv pip install --python "$py" -r requirements.txt
    uv pip check --python "$py"
    "$py" -c 'import drive, matplotlib; print("Torch",drive.torch.__version__)'
    ;;
  prepare) "$py" prepare.py ;;
  login) "$py" -c 'from huggingface_hub import login; login(add_to_git_credential=False)' ;;
  smoke|train|resume|benchmark|all)
    "$py" -c 'import torch; assert torch.cuda.device_count()==1,"Request one GPU through Slurm"; print(torch.cuda.get_device_name())'
    export HF_HUB_OFFLINE=1
    if [[ "$1" == all ]]; then
      for stage in smoke train benchmark; do "$py" drive.py "$stage"; done
    else "$py" drive.py "$1"; fi ;;
  infer) "$py" drive.py infer "$2" "$3" ;;
  package|upload|verify) "$py" release.py "$1" ;;
  *) echo "setup | prepare | smoke | train | resume | benchmark | all | infer WEIGHTS DATA | login | package | upload | verify"; exit 2 ;;
esac
