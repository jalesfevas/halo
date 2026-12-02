# Submission

<!-- One page at most. This file says in words what submission.yaml says in fields, so keep the two in step:
update this file in the same commit as the manifest, and state no number here that the manifest does not hold. -->

## Track

- Track: ft-gpt-oss
- Model: openai/gpt-oss-20b
- Task: reconcile one Indonesian invoice against one bank-mutation list; exact match on a canonical JSON answer.
- Best-use tracks: none
- Team lead: @jalesfevas (solo)
- Branch of the public fork that holds the final code: ft-gpt-oss

## What changed and why

The base model gets two things wrong on this task. It sometimes wraps the answer in a Markdown code fence, and when a successful payment might belong to the target invoice but its reference cannot prove it, it counts what it can attribute and answers a balance instead of abstaining. I built a 37-row synthetic SFT set whose prompts carry the same answer contract as the evaluation prompts, with 12 rows on the abstention rule and 5 on the look-alike-ID trap that made it emit two candidate IDs. The adapter is attention-only LoRA (`q/k/v/o`, r=32, alpha=64) trained with Halo's own `scripts/training/sft.py` on one B200; no Halo source, benchmark kit or base weight is modified.

## Result

Exact match over the frozen 8-item development set, all four JSON fields required, no repair of the model's text:

- base model, no adapter: **6/8 = 0.750**
- base model + adapter: **8/8 = 1.000**

Conditions: `openai/gpt-oss-20b` at revision `6cee5e81`, MXFP4 dequantized to bfloat16, greedy decoding, reasoning effort low, at most 1,024 new tokens, Harmony template fetched at that revision with the system date frozen to 2026-12-02. One B200, 48 optimizer steps, final training loss 0.674.

Per item, base → adapter: `dev-05` was an `invalid` fenced answer and is now bare JSON; `dev-06` named two candidate invoices and now names only the target; `dev-07` computed a balance where the evidence is ambiguous and now abstains. The other five were already correct and stayed correct.

## How to reproduce

```bash
bash competition/ft_invoice_id/train_lora.sh
```

One B200, about four minutes (the 13 GB checkpoint download dominates; the 48 steps take ~30 s). The adapter lands in `checkpoints/ft-invoice-lora`. Generation and scoring are separate so the scorer never sees repaired output: `baseline_modal.py --submit` generates on Modal, `evaluate.py --gold dev.gold.jsonl --pred predictions.jsonl` scores on CPU.

## What it builds on

Nothing. The ledger, prompts, training rows and scorer were written for this submission; no third-party dataset, code or model output is reused.

## Limits

The development set has 8 items and the training set 37, both synthetic and authored by me, so 8/8 is a dev score on a small hand-built distribution, not evidence of general invoice understanding. One greedy run per side, not three seeds. Training is not bit-reproducible: two runs of the same config produced different adapter bytes and the same 8/8 score, so a judge's rerun could in principle land on a different single-item outcome. The task is narrow: rupiah only, one invoice per prompt, no refunds, no multi-currency, no PDF parsing. Expert weights are frozen; only attention projections adapt. The adapter is published at https://huggingface.co/jalesfeva/gpt-oss-20b-invoice-id-lora and this writeup at https://huggingface.co/spaces/jalesfeva/invoice-reconciliation.

## Acknowledgment

- Rules read and accepted by: @jalesfevas, 2026-12-02
