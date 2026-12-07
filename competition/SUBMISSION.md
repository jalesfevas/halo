# Submission

## Track

- Track: ft-gpt-oss; model `openai/gpt-oss-20b`, revision `6cee5e81`
- Task: reconcile one Indonesian invoice against one bank-mutation list; exact match on a four-field JSON answer
- Best-use track: Modal · Team lead: @jalesfevas (solo) · Branch: `ft-gpt-oss`
- Code: https://github.com/jalesfevas/halo/tree/ft-gpt-oss · Adapter: https://huggingface.co/jalesfeva/gpt-oss-20b-invoice-id-lora · Data: https://huggingface.co/datasets/jalesfeva/halo-invoice-reconciliation-data
- Writeup: https://huggingface.co/spaces/jalesfeva/invoice-reconciliation · Post: https://x.com/jalesfevaz/status/2129999939497500854

## What changed and why

The base model wraps answers in Markdown fences, and when a payment might belong to the target invoice but its
reference cannot prove it, it counts what it can attribute instead of abstaining. A 37-row synthetic SFT set, 12 rows
on abstention and 5 on the look-alike-ID trap, teaches both behaviours. The adapter is attention-only LoRA
(`q/k/v/o`, r=32, alpha=64) trained through Halo's `scripts/training/sft.py` on one B200: 48 steps, LR 5e-5, 1024
tokens, completion-only loss. Base weights, Halo source and benchmark kit are unmodified.

## Result

Exact match, all four fields, no repair, greedy decoding, reasoning effort low, template date frozen to 2026-12-02:

- **held out, 160 unseen invoices — headline:** base **108/160 = 0.675**, adapter **138/160 = 0.8625**; three repeated
  runs of the same command (seeds 42, 43, 44) gave the same score; two produced byte-identical prediction files.
- first held-out set, 40 items: base 27/40, adapter 35/40; development set, 8 items (tuned against): 6/8 and 8/8.
- **fresh set, 160 items generated after training at seed 777, used once as sweep validation, never trained on:** base
  **80/160 = 0.500**, adapter **128/160 = 0.800**.

Training used `train.jsonl` as published, which counts one failed transfer as paid on `INV-TR-17`; a corrected file (`train_corrected.jsonl`) and its 127/160 retrain are published. The gain is format compliance, not reconciliation: stripping only the Markdown fences from the base output lifts it to
**141/160**, and the base with three worked examples scores **151/160** and beats the adapter.

## How to reproduce

```bash
bash competition/ft_invoice_id/run_command.sh              # 1× B200, ~3 min (wraps train_lora.sh)
python competition/ft_invoice_id/eval_submission.py --model both   # 1× B200, ~11 min: 108/160 and 138/160
```

`--adapter-path` scores any local adapter after validation. The scorer never sees a repaired answer; every per-item
prediction, fixture and ablation is published in the dataset repo. Modal ran every GPU job; no local GPU was used.

## Platforms used

**Modal**: every GPU job — the SFT run, each 160-item evaluation on both sides, the second-generator probe and the
seed sweep, each on 1× B200; about 11 minutes per evaluation.

## Limits

All sets are synthetic and written by me, so 0.8625 measures generalisation across this generator's distribution, not
real-world invoice understanding. The adapter is prompt-sensitive (28/40 with examples), rupiah only, one invoice per prompt,
no PDF parsing; refunds and reversals appear only as ambiguity cases. Training is not bit-reproducible: a rerun
scored 34/40, and a retrain after correcting one label scored **127/160** against the submitted 138/160; the submitted adapter predates that correction; both files are published. Only attention adapts. Outside the rule block, nine of the 25 stress items treat open look-alikes as `tidak_cukup_bukti`, while one headline item
treats a closed look-alike as `kurang`.

## What it builds on

Nothing. The ledger, prompts, training rows and scorer are original; no third-party dataset, code or model output is
reused.

## Acknowledgment

Rules read and accepted by: @jalesfevas, 2026-12-02.
