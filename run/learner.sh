#!/usr/bin/env bash
set -e
export XLA_PYTHON_CLIENT_MEM_FRACTION=0.5
HILSERL_SITE_PACKAGES="${PWD}/.pixi/envs/hilserl/lib/python3.12/site-packages"
export LD_LIBRARY_PATH="${HILSERL_SITE_PACKAGES}/nvidia/cu13/lib:${HILSERL_SITE_PACKAGES}/nvidia/cudnn/lib:${LD_LIBRARY_PATH:-}"

pixi run -e hilserl python -m aic_serl.training.train_rlpd_aic \
  --learner \
  --checkpoint-path data/checkpoints/task1_rlpd_xyz3_pretrained \
  --demo-path data/demos_0614 \
  --training-starts 100 \
  --batch-size 256 \
  --wandb \
  "$@"
