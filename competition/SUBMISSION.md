# Submission

<!-- One page at most. This file says in words what submission.yaml says in fields, so keep the two in step:
update this file in the same commit as the manifest, and state no number here that the manifest does not hold. -->

## Track

- Track: ft-gpt-oss
- Model: openai/gpt-oss-20b, revision `6cee5e81`
- Task: reconcile one Indonesian invoice against one bank-mutation list; exact match on a canonical JSON answer.
- Best-use track: Modal
- Team lead: @jalesfevas (solo)
- Branch of the public fork that holds the final code: `ft-gpt-oss`

## What changed and why

The base model gets two things wrong here: it sometimes wraps the answer in a Markdown code fence, and when a successful payment might belong to the target invoice but its reference cannot prove it, it counts what it can attribute and answers a balance instead of abstaining. I wrote a 37-row synthetic SFT set with the same answer contract as the evaluation prompts — 12 rows on the abstention rule, 5 on the look-alike-ID trap. The adapter is attention-only LoRA (`q/k/v/o`, r=32, alpha=64) trained with Halo's `scripts/training/sft.py` on one B200; no Halo source, benchmark kit or base weight is modified.

## Result

Exact match, all four fields, no repair:

- **held-out, 40 unseen invoices** — the headline number: base **27/40 = 0.675**, adapter **35/40 = 0.875** (+0.200).
- development set, 8 items — tuned against, reported only as a tuning score: base 6/8, adapter 8/8.

The 40-item set was written after training and shares no prompt or invoice id with the training rows.

Conditions: `openai/gpt-oss-20b` at revision `6cee5e81`, MXFP4 dequantized to bfloat16, greedy decoding, reasoning effort low, at most 1,024 new tokens, Harmony template fetched at that revision with the system date frozen to 2026-12-02. One B200, 48 optimizer steps, final training loss 0.674. Each side was run three times in one job and the three prediction files are identical byte for byte; logs are under `competition/ft_invoice_id/results/`.

## Stress test on hard abstain cases

A 25-item set where every gold is `tidak_cukup_bukti`, each harder than the held-out set: base **6/25 = 0.240**, adapter **19/25 = 0.760**. Five answerable controls run in the same batch so blanket abstention cannot score: adapter **5/5**, base 4/5. Every adapter failure is an abstention miss — no format, nominal or `invoice_id` error.

## How to reproduce

```bash
bash competition/ft_invoice_id/train_lora.sh
```

One B200, about four minutes (the 13 GB download dominates). The adapter lands outside the checkout, in `/tmp/halo-ft-invoice-lora`. Scoring is one command: `python competition/ft_invoice_id/eval_submission.py --model both` loads the base model, scores it, applies the public adapter, and scores again — 27/40 and 35/40 in 5.7 minutes on one B200, with `evaluate.py` doing the scoring so the reported numbers cannot drift. `build_eval_new.py` regenerates the held-out file and `test_eval_new.py` proves it shares no prompt or invoice id with the training rows.

## What it builds on

Nothing. The ledger, prompts, training rows and scorer were written for this submission; no third-party dataset, code or model output is reused.

## Platforms used

**Modal**: every GPU job — the SFT run (1× B200), every evaluation pass (1× B200), and the optimization track's benchmarks (2× B200). No local GPU was used at any point.

## Limits

Both sets are synthetic and written by me, so 0.875 measures generalisation across this generator's distribution, not real-world invoice understanding. The held-out abstention cases are the weak spot: 7 of 11 are right. Training is not bit-reproducible: a rerun of the reproduce command trained a different adapter, which scores 34/40 = 0.850 on the same held-out set (it fixes the fenced answer on eval-09 and misses abstention on eval-11 and eval-30). The task is narrow: rupiah only, one invoice per prompt, no refunds, no multi-currency, no PDF parsing. Expert weights are frozen; only attention adapts. Adapter: https://huggingface.co/jalesfeva/gpt-oss-20b-invoice-id-lora — writeup: https://huggingface.co/spaces/jalesfeva/invoice-reconciliation.

## Acknowledgment

- Rules read and accepted by: @jalesfevas, 2026-12-02
