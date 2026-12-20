#!/usr/bin/env bash
# Ablation suite. Each run is independent; run on a CUDA box (or edit CONFIG for the Mac config).
# Usage: bash scripts/run_ablations.sh [configs/countdown_cuda.yaml]
set -euo pipefail
CONFIG="${1:-configs/countdown_cuda.yaml}"
run() { name=$1; shift; echo "=== $name ==="; python scripts/train.py --config "$CONFIG" --set output_dir=runs/$name "$@"; }

run base                                   # reference configuration
run no_kl         beta=0.0                 # does the KL anchor matter?
run kl_high       beta=0.2
run group_2       group_size=2             # group size: weaker baseline estimate
run group_16      group_size=16
run dapo_loss     loss_type=dapo           # token-level aggregation
run dr_grpo       loss_type=dr_grpo scale_rewards=false   # Dr. GRPO: no length/std normalisation
run clip_higher   clip_eps_high=0.28       # DAPO clip-higher
run inner_4       inner_epochs=4           # off-policy reuse: makes clipping actually active

python scripts/plot.py runs/base runs/no_kl runs/kl_high --out docs/ablation_kl.png
python scripts/plot.py runs/base runs/group_2 runs/group_16 --out docs/ablation_group.png
python scripts/plot.py runs/base runs/dapo_loss runs/dr_grpo --out docs/ablation_loss.png
python scripts/plot.py runs/base runs/clip_higher runs/inner_4 --out docs/ablation_clip.png
