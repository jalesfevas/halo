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
- Code: https://github.com/jalesfevas/halo/tree/ft-gpt-oss
- Post: https://x.com/jalesfevaz/status/2129036202439582040

## What changed and why

The base model wraps answers in Markdown fences, and when a payment might belong to the target invoice but its reference cannot prove it, it counts what it can attribute instead of abstaining. I wrote a 37-row synthetic SFT set with the same answer contract as the evaluation prompts — 12 rows on the abstention rule, 5 on the look-alike-ID trap. The adapter is attention-only LoRA (`q/k/v/o`, r=32, alpha=64) trained with Halo's `scripts/training/sft.py` on one B200; no Halo source, benchmark kit or base weight is modified.

## Result

Exact match, all four fields, no repair:

- **held-out, 160 unseen invoices — headline:** base **108/160 = 0.675**, adapter **138/160 = 0.8625**. Three repeated runs of the same command (seeds 42, 43 and 44) gave byte-identical predictions on both sides. Generated at seed 20261205 after training; `test_eval_large.py` proves disjointness.
- first held-out set, 40 unseen invoices: base 27/40 = 0.675, adapter 35/40 = 0.875.
- development set, 8 items (tuned against, not evidence of generalisation): base 6/8, adapter 8/8.

Conditions: `openai/gpt-oss-20b` at revision `6cee5e81`, MXFP4 dequantized to bfloat16, greedy decoding, reasoning effort low, at most 1,024 new tokens, Harmony template fetched at that revision with the system date frozen to 2026-12-02. One B200, 48 optimizer steps, final training loss 0.674.

**Fresh-items check.** 160 items generated after training at seed 777 (sha256 da5e9cc5…), never used: base **80/160 = 0.500**, adapter **128/160 = 0.800**. Two reruns of the 160-item evaluation gave byte-identical predictions on both sides. The 160 fresh items and the predictions of every candidate are published in the dataset repo (`eval_fresh.jsonl`, `predictions/sweep/`).

**What the gain is made of.** Removing only the Markdown fences from the base model's output — no other repair — lifts it from 108/160 to **141/160**, above the adapter's 138/160. On the 120 items where the base already emits parseable JSON it is correct on **108** against the adapter's **104**. The adapter therefore buys format compliance (40 fenced answers down to 1) and, once that is controlled, only a marginal abstention difference: base with fences stripped already answers 30 of the 48 abstention items correctly against the adapter's 31, so the net +1 is noise. On content it is behind: measured on the same items and the same parse path, its answers are slightly worse.

Failure table for the 160 items, by gold status:

| gold status | items | base correct | adapter correct |
|---|---|---|---|
| `tidak_cukup_bukti` | 48 | 14 | 31 |
| `lunas` | 63 | 54 | 63 |
| `kurang` | 42 | 33 | 37 |
| `lebih` | 7 | 7 | 7 |

The adapter misses 17 abstentions and abstains on 5 answerable items; the base misses 34 and never over-abstains. A worked example of the rule, with English gloss: invoice `INV-2026-0142` for Rp 2.400.000, mutations include a transfer of Rp 2.400.000 whose reference reads `BYR INV-2026-0143` — the amount matches but the reference names a different invoice, and that invoice is still open with the same amount, so ownership cannot be proven and the answer is `tidak_cukup_bukti`, not `lunas`. If the look-alike invoice were closed, the transfer would be ignored and the answer would be `kurang` with `terbayar_rp: 0`.

**Prompting baselines that beat the adapter.** Same 160 items, same scorer, no training:

| baseline | exact match |
|---|---|
| base model + three worked examples in the prompt | **151/160 = 0.94375** |
| base model + "answer with one JSON object, no code fences" | **143/160 = 0.89375** |
| base model, Markdown fences stripped after generation (diagnostic only) | 141/160 = 0.88125 |
| submitted adapter, zero-shot, strict parse | 138/160 = 0.8625 |
| base model, zero-shot, strict parse | 108/160 = 0.675 |

Read plainly: the task is dominated by output-format compliance. Only the three-example baseline is a statistically clear win (McNemar 13–0, p = 0.0002); the strict-instruction (143/160, p = 0.33) and fence-stripped (141/160, p = 0.63) variants are within noise. The adapter is a working fix, but it is not the best one and it is not worth its cost against a three-example prompt. The fine-tune is submitted because the track asks for one, not because it wins on merit; raw runs are in `results/baselines_160.json`.

**Ablation: the twelve abstention rows carry the result.** Retraining the same recipe on 25 rows — the 37-row set minus the 12 whose gold status is `tidak_cukup_bukti` — scores **98/160 = 0.6125** against 138/160 for the full set. Abstention collapses from 31/48 to 13/48, and format control goes with it (47 fenced answers instead of 1). Twelve rows out of thirty-seven carry forty of the 138 correct items.

**Second writer, and what it costs the claim.** An independently written generator (`gen2`, 80 items, ids `FKT/2026/NNNN`, mutation wording `MASUK/KELUAR`, dotted amounts, `dd/mm/yyyy`) scores base **47/80 = 0.5875**, adapter **54/80 = 0.675**. The adapter keeps its arithmetic: every `lunas`, `kurang` and `lebih` row is correct (40/40), one duplicate-id row is missed, and 3 of 10 closed look-alike rows are right. It emits no fenced answer. Its abstention collapses to **2/20**, exactly the base model's 2/20. With fences stripped and nothing else repaired the base scores 60/80 here, so even on this set the adapter does not beat a repaired base. The 31/48 abstention on the headline set is style-specific: it learned the shape of my note, not the rule. Two levers were tried against that:
 
| attempt | result |
|---|---|
| 20 harder abstain rows (refunds, reversals, duplicate ids, closed look-alikes, fees), 57 rows total | validation 120/160, below the published adapter's 128, so per the pre-registration it was **not adopted and not scored on the headline set** |
| operational framing on the 160 items | 1.64 s per output net of model load, ≈27 GPU-minutes per 1,000 invoices. Under the policy "auto-post when status is not `tidak_cukup_bukti`": the adapter posts 123/160 rows at **87.0%** exact match (16 wrong auto-posts) and routes 36 rows (22.5%) to a human; the base model posts 106 rows at **88.7%** (12 wrong) and leaves 54 rows to a human, 40 of them because its answer was unparseable. The adapter buys coverage, not precision. |

That is the honest boundary of this submission: the adapter is a format-and-abstention-shape fix that transfers only within the generator family it was trained on, and a three-example prompt on the base model still beats it on that family (151/160).

**Few-shot probe.** The same 40 questions as the first held-out set, with three worked examples from the training rows prepended (`build_eval_fewshot.py` reuses `eval_new.jsonl` and renames the ids `fs-01..fs-40`; answers unchanged): base **34/40 = 0.85**, adapter **28/40 = 0.70**. Examples help the base model and hurt the adapter; the protocol is zero-shot.

## Stress test on hard abstain cases

A 25-item set where every gold answer is `tidak_cukup_bukti`: base **6/25 = 0.240**, adapter **19/25 = 0.760**. Five answerable controls run in the same batch: adapter **5/5**, base 4/5. Every adapter failure is an abstention miss — no format, nominal or `invoice_id` error. Nine of the 25 items turn on an open look-alike reference (the amount matches but the reference names an invoice that is still open, e.g. target `INV-EVH-03` and a transfer referencing `INV-EVH-030`); this set reads those as ambiguous and expects abstention, while the headline set labels one such case `kurang`, because there the look-alike invoice is closed. The stress number is therefore convention-dependent: stated against the headline set's reading it would be lower. It is reported as a probe of selective abstention, not as a second headline.

## How to reproduce

```bash
bash competition/ft_invoice_id/train_lora.sh
python competition/ft_invoice_id/eval_submission.py --model both
python competition/ft_invoice_id/eval_submission.py --model adapter --adapter-path /path/to/adapter   # score any local adapter
```

One B200: ~4 minutes training (13 GB download dominates), ~11 for both sides. The adapter lands in `/tmp/halo-ft-invoice-lora`; the eval scores the base, applies the public adapter, scores again, and calls `evaluate.py`, so the numbers cannot drift. `--adapter-path` is validated before any model loads: a missing directory or a folder without `adapter_config.json` stops with a message naming the expected layout instead of falling through to the Hub. `build_eval_large.py --seed N` regenerates the headline set or a fresh one; `test_eval_large.py` proves disjointness; `build_eval_fewshot.py` builds the probe.

## What it builds on

Nothing. The ledger, prompts, training rows and scorer are original; no third-party dataset, code or model output is reused.

## Platforms used

**Modal**: every GPU job — the SFT run (1× B200, 5 minutes), every evaluation pass (1× B200, 11 minutes for both sides on 160 items; 5.7 minutes on the 40-item set), and the optimization track's benchmarks (2× B200). No local GPU was used at any point.

## Limits

All sets are synthetic, so 0.8625 measures generalisation across this generator's distribution, not real-world invoice understanding. The held-out abstention cases are the weak spot; the adapter is also prompt-sensitive, dropping to 28/40 with examples in the prompt. Training is not bit-reproducible: a rerun of the reproduce command trained a different adapter that scores 34/40 = 0.850 on the first 40-item set, and a retrain on the label-corrected 37-row set scored **127/160 = 0.79375** against the submitted **138/160** — 13 of the 14 lost items are abstention cases. The submitted adapter was trained before that one-label correction; both training files are published (`train_v1_trained_on.jsonl` and `train.jsonl`) with per-item predictions for the retrain under `predictions/retrain_v2/`. The task is narrow: rupiah only, one invoice per prompt, no multi-currency, no PDF parsing; refunds and reversals appear only as ambiguity cases. Expert weights are frozen; only attention adapts. Two label conventions are not in the rule block: the 25-item stress set treats nine open look-alike references as `tidak_cukup_bukti`, while one headline item (`large-004`) treats a closed look-alike as `kurang`; refunds and reversals appear only as ambiguity cases, with no refund rule and no refund training row. Adapter: https://huggingface.co/jalesfeva/gpt-oss-20b-invoice-id-lora — writeup: https://huggingface.co/spaces/jalesfeva/invoice-reconciliation.

## Acknowledgment

- Rules read and accepted by: @jalesfevas, 2026-12-02
