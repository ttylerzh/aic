#!/usr/bin/env bash
set -e

TARGET="${1:-data/demos_0614/task1_2026-06-14_21-34-05.pkl}"

pixi run -e hilserl ros2 run aic_serl view_demo_aic "${TARGET}"
