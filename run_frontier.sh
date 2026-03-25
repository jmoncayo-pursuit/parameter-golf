#!/bin/bash
set -euo pipefail
# H100 Frontier Execution (Int4 + Bayesian Cache + T3)
# Commit: 1896d0b

# Hyperparameters can be overridden here or via env vars
export RUN_ID=${RUN_ID:-frontier_t3_adaptation}
export EVAL_CACHE=${EVAL_CACHE:-1}
export COMPRESSOR=${COMPRESSOR:-lzma}
export VAL_LOSS_EVERY=${VAL_LOSS_EVERY:-0}
export MAX_WALLCLOCK_SECONDS=${MAX_WALLCLOCK_SECONDS:-600}

# Execution via torchrun
torchrun --standalone --nproc_per_node=8 train_gpt.py
