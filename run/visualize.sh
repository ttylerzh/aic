#!/usr/bin/env bash
set -e

pixi run -e hilserl ros2 run aic_serl view_demo_aic \
    data/checkpoints/task1_rlpd_xyz3_20260621_010920/demo_buffer/all.pkl
