#!/usr/bin/env bash
# Reproduce the offline-GRPO training run. One B200, ~9 minutes of training after the download.
set -euo pipefail
cd "$(dirname "$0")/../.."

DATA="/tmp/halo-ft-qwen-data/train_scored_s8.jsonl"
mkdir -p /tmp/halo-ft-qwen-data
if [ ! -f "$DATA" ]; then
  curl -fL --retry 3 -o "$DATA" \
    https://huggingface.co/datasets/jalesfeva/gsm8k-halo-wc/resolve/main/train_scored_s8.jsonl
fi

export PYTHONPATH="$PWD"
halo launch grpo/offline competition/ft_qwen/grpo_qwen3_4b_gsm8k_offline.yaml -n 1
