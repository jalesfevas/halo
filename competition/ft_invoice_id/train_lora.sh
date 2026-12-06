#!/bin/sh
# The training command recorded in competition/submission.yaml. Run from the repo root.
# The Halo image ships Halo 1.3.0 under /workspace; a judge's checkout can live anywhere,
# so put this checkout first on the import path. Without it the scripts come from the
# checkout but the `halo` package comes from the image, and sft.py fails with a signature
# mismatch (resolve_vlm_run() got an unexpected keyword argument).
set -eu
cd "$(dirname "$0")/../.."
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
exec python -m torch.distributed.run --nproc_per_node=1 --master_addr=127.0.0.1 --master_port=29501 \
  scripts/training/sft.py competition/ft_invoice_id/sft_lora.yaml
