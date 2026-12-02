#!/bin/sh
# The training command recorded in competition/submission.yaml. Run from the repo root.
set -eu
exec python -m torch.distributed.run --nproc_per_node=1 --master_addr=127.0.0.1 --master_port=29501 \
  scripts/training/sft.py competition/ft_invoice_id/sft_lora.yaml
