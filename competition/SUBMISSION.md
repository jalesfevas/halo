# Submission

<!-- One page at most. This file says in words what submission.yaml says in fields, so keep the two in step. -->

## Track

- Track: ft-gpt-oss; model `openai/gpt-oss-20b`, revision `6cee5e81`
- Task: reconcile one Indonesian invoice against one bank-mutation list; exact match on a four-field JSON answer
- Best-use track: Modal · Team lead: @jalesfevas (solo)
- Code: https://github.com/jalesfevas/halo/tree/ft-gpt-oss · Post: https://x.com/jalesfevaz/status/2129036202439582040

## What changed and why

The base model wraps answers in Markdown fences, and when a payment might belong to the target invoice but its
reference cannot prove it, it counts what it can attribute instead of abstaining. I wrote a 37-row synthetic SFT set
with the same answer contract as the evaluation prompts — 12 rows on abstention, 5 on the look-alike-ID trap. The
adapter is attention-only LoRA (`q/k/v/o`, r=32, alpha=64) trained through Halo's `scripts/training/sft.py` on one
B200: 48 steps, LR 5e-5, 1024 tokens, completion-only loss, final loss 0.674. Base weights, Halo source and benchmark
kit are unmodified.

## Result

Exact match, all four fields, no repair, greedy decoding, reasoning effort low, template date frozen to 2026-12-02:

- **held out, 160 unseen invoices — headline:** base **108/160 = 0.675**, adapter **138/160 = 0.8625**; three
  repeated runs of the same command (seeds 42, 43, 44) gave byte-identical predictions on both sides.
- first held-out set, 40 items: base 27/40, adapter 35/40. Development set, 8 items (tuned against): 6/8 and 8/8.
- **fresh set, 160 items generated after training at seed 777, never used:** base **80/160 = 0.500**, adapter
  **128/160 = 0.800**. Items and per-item predictions are published.

**What the gain is made of.** Stripping only the Markdown fences from the base output, with no other repair, lifts it
to **141/160**, above the adapter; on the 120 items where the base already emits parseable JSON it is correct 108
times against the adapter's 104. The adapter buys format compliance (40 fenced answers down to 1) and, once that is
controlled, only +1 on abstention (base stripped 30/48, adapter 31/48). It is a format fix, not a better reconciler.
A worked example, with English gloss: invoice `INV-2026-0142` for Rp 2.400.000, transfer Rp 2.400.000 referencing
`BYR INV-2026-0143`, which is still open with the same amount — answer `tidak_cukup_bukti`; were that look-alike
closed, the answer would be `kurang` with `terbayar_rp: 0`.

| gold status | items | base | adapter |
|---|---|---|---|
| `tidak_cukup_bukti` | 48 | 14 | 31 |
| `lunas` | 63 | 54 | 63 |
| `kurang` | 42 | 33 | 37 |
| `lebih` | 7 | 7 | 7 |

**Cheaper baselines.** Base with three worked examples scores **151/160** and beats the adapter (McNemar 13–0,
p = 0.0002). The strict "JSON only, no fences" instruction (143/160, p = 0.33) and fence-stripped base (141/160,
p = 0.63) are within noise. Raw runs: `results/baselines_160.json`.

**Ablation.** The same recipe on 25 rows — the 37-row set minus its 12 abstention rows — scores **98/160 = 0.6125**,
with abstention 13/48 and 47 fenced answers: twelve rows carry forty of the 138 correct items. A 12-row subset
(4 abstain, 8 answerable) already reaches **134/160**, so size is nearly flat from 12 to 37 rows; composition, not row
count, carries the result (`results/curve_12rows.json`).

**Second writer.** An independently written generator (80 items, `FKT/2026/NNNN`, `MASUK`/`KELUAR`, dotted amounts,
`dd/mm/yyyy`) scores base 47/80 and adapter 54/80. All 40 `lunas`/`kurang`/`lebih` rows are right, one duplicate-id row
is missed, 7 of 10 closed look-alike rows are wrong, and abstention is **2/20 for both sides** — the headline
abstention is tied to the first writer's phrasing. With fences stripped the base scores 60/80 here. Adding 20 harder
abstain rows (57-row file) scored 120/160 on validation, so a pre-registered rule (adopt only if validation ≥ 128 and
test ≥ 145) kept the submitted adapter; it was not scored on the headline set.

**Operational shape.** 1.64 s per output net of model load, ≈27 GPU-minutes per 1,000 invoices. Under the policy
"auto-post when status is not `tidak_cukup_bukti`": adapter posts 123/160 at **87.0%** (16 wrong) and routes 36 rows
to a human; base posts 106 at **88.7%** (12 wrong). The adapter buys coverage, not precision.

## Stress test on hard abstain cases

25 items where every gold answer is `tidak_cukup_bukti`: base **6/25 = 0.240**, adapter **19/25 = 0.760**. Five
answerable controls in the same batch: adapter **5/5**, base 4/5. All adapter failures are abstention misses. Nine
items turn on an open look-alike reference that this set reads as ambiguous, while the headline set labels one
comparable case `kurang` because that invoice is closed; the number is convention-dependent and reported as recall.

## How to reproduce

```bash
bash competition/ft_invoice_id/run_command.sh              # 1× B200, ~3 min (wraps train_lora.sh)
python competition/ft_invoice_id/eval_submission.py --model both   # 1× B200, ~11 min: 108/160 and 138/160
```

`--adapter-path` scores any local adapter and is validated before a model loads; `--reasoning-effort` and `--max-new`
exist for harness-variation runs, and the reported numbers use the defaults (low, 1024). Two harness-variation attempts
(effort high, 512 tokens) ended without output and are recorded as failed runs in `results/harness_attempts.json`. The
scorer never sees a repaired answer. Modal ran every GPU job (SFT, every evaluation, the sweep); no local GPU was used.
The 40-item, 160-item and fresh sets, the stress cases, the controls and every per-item prediction file are published in
the dataset repo.

## Platforms used

**Modal**: every GPU job in this submission — the SFT run (1× B200, 91–181 s), each 160-item evaluation on both sides
(1× B200, about 11 minutes), the 80-item second-generator probe, and the seed sweep (four trainings and eight
evaluation passes, 1× B200 each). No local GPU was used. Times are wall-clock per job.

## Limits

All sets are synthetic and written by me, so 0.8625 measures generalisation across this generator's distribution, not
real-world invoice understanding. The adapter is prompt-sensitive (28/40 with examples), rupiah only, one invoice per
prompt, no PDF parsing; refunds and reversals appear only as ambiguity cases, with no refund rule or training row.
Training is not bit-reproducible: a rerun scored 34/40, and a retrain after correcting one label in `INV-TR-17` scored
**127/160** against the submitted 138/160, with 13 of the 14 lost items being abstention cases; the submitted adapter
was trained before that correction and both files are published. Only attention adapts. Two label conventions are not
in the rule block: the stress set treats nine open look-alike references as `tidak_cukup_bukti`, while one headline
item (`large-004`) treats a closed look-alike as `kurang`.

## What it builds on

Nothing. The ledger, prompts, training rows and scorer are original; no third-party dataset, code or model output is
reused.

## Acknowledgment

Rules read and accepted by: @jalesfevas, 2026-12-02.
