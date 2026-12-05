"""Deterministic 160-item held-out set from a seeded ledger generator (seed 20261205).

The 40-item set was hand-authored. This one generates cases from a seed: every prompt is written from a ledger the
script also uses to compute the answer, so the two cannot drift. It is a different seed and a different id range
(`INV-LG-*`), and no prompt, invoice id or transaction id is shared with train, dev, eval_new, the stress set or the
controls.
"""
import json
import random
from pathlib import Path

ROOT = Path(__file__).parent
from build_dev import RULES

SEED = 20261205
COUNT = 160
SENDERS = ['Ayu', 'Bima', 'Citra', 'Dewi', 'Eko', 'Fajar', 'Gita', 'Hadi', 'Indra', 'Joko',
           'Kartika', 'Lestari', 'Made', 'Nadia', 'Oki', 'Putri', 'Raka', 'Sari', 'Tono', 'Umi']
BANKS = ['BCA', 'Mandiri', 'BRI', 'BNI', 'CIMB', 'Permata', 'Danamon']
KIND_WEIGHTS = [('single', 22), ('install', 18), ('partial', 12), ('none', 8), ('over', 7),
                ('pending', 7), ('failed', 6), ('dup_tx', 5), ('lookalike_ref', 6),
                ('unref_twin', 9), ('partial_unref', 8), ('three_twins', 5), ('wrong_prefix', 6),
                ('refund', 5), ('unknown_sender', 5), ('reversal', 4)]


def rupiah(n: int) -> str:
    return f'Rp{n:,}'.replace(',', '.')


def build(seed: int = SEED, count: int = COUNT) -> list[dict]:
    rng = random.Random(seed)
    tx = 0

    def next_tx() -> str:
        nonlocal tx
        tx += 1
        return f'L{tx:03d}'

    rows = []
    for i in range(1, count + 1):
        inv = f'INV-LG-{i:03d}'
        twin = f'{inv}0'                      # a look-alike number that really exists in this set when i*10 <= count
        total = rng.choice([30_000, 42_000, 64_000, 88_000, 95_000, 120_000, 150_000, 175_000, 240_000,
                            275_000, 300_000, 310_000, 340_000, 400_000, 450_000, 480_000, 500_000,
                            550_000, 630_000, 640_000, 700_000, 720_000, 755_000, 820_000, 875_000,
                            950_000, 1_000_000, 1_150_000, 1_250_000, 1_300_000, 1_450_000, 1_500_000,
                            1_600_000, 1_750_000, 1_800_000, 2_000_000, 2_200_000, 2_400_000,
                            2_500_000, 3_600_000, 4_000_000, 5_000_000, 6_000_000, 9_999_999])
        kind = rng.choices([k for k, _ in KIND_WEIGHTS], weights=[w for _, w in KIND_WEIGHTS], k=1)[0]
        sender = rng.choice(SENDERS)
        bank = rng.choice(BANKS)
        paid = None
        ambiguous = kind in ('unref_twin', 'partial_unref', 'three_twins', 'wrong_prefix', 'refund',
                             'unknown_sender', 'reversal')

        if kind == 'single':
            t = next_tx()
            paid = total
            note = f'Tagihan {inv} {rupiah(total)}. {t} sukses {rupiah(total)} referensi {inv}.'
        elif kind == 'install':
            k = rng.choice([2, 3, 4])
            base = total // k
            parts = [base] * (k - 1) + [total - base * (k - 1)]
            ids = [next_tx() for _ in range(k)]
            paid = sum(parts)
            listed = ', '.join(f'{t} {rupiah(p)}' for t, p in zip(ids, parts))
            note = f'{inv} {rupiah(total)} dicicil {k} kali ({listed}), semuanya sukses referensi {inv}.'
        elif kind == 'partial':
            part = rng.choice([total // 3, total // 2, total - rng.choice([10_000, 25_000, 50_000])])
            part = max(1_000, part // 1_000 * 1_000)
            part = min(part, total - 1_000) if total > 1_000 else part
            t = next_tx()
            paid = part
            note = f'Tagihan {inv} {rupiah(total)}. {t} sukses {rupiah(part)} referensi {inv}; belum ada transfer lain.'
        elif kind == 'none':
            t = next_tx()
            paid = 0
            note = (f'{inv} {rupiah(total)}. Tidak ada mutasi yang menyebut nomor ini; '
                    f'{t} {rupiah(total)} sukses referensi {twin} milik pelanggan lain.')
        elif kind == 'over':
            extra = rng.choice([1_000, 5_000, 10_000])
            t = next_tx()
            paid = total + extra
            note = f'Target {inv} {rupiah(total)} dibayar {t} sukses {rupiah(total + extra)} referensi {inv}.'
        elif kind == 'pending':
            part = rng.choice([total // 2, total // 3])
            t1, t2 = next_tx(), next_tx()
            paid = part
            note = (f'{inv} {rupiah(total)}. {t1} sukses {rupiah(part)} referensi {inv}; '
                    f'{t2} {rupiah(total - part)} referensi {inv} masih tertunda di bank.')
        elif kind == 'failed':
            t1, t2 = next_tx(), next_tx()
            paid = total
            note = (f'Tagihan {inv} {rupiah(total)}. {t1} dan {t2} sama-sama {rupiah(total)} referensi {inv}; '
                    f'{t2} berstatus gagal dan tidak dibukukan.')
        elif kind == 'dup_tx':
            t = next_tx()
            paid = total
            note = (f'{inv} {rupiah(total)}. Ekspor bank: {t} sukses {rupiah(total)} ref {inv}. '
                    f'Salinan riwayat aplikasi mencatat transaksi bank yang sama, ID {t}.')
        elif kind == 'lookalike_ref':
            t = next_tx()
            paid = 0
            note = (f'{inv} {rupiah(total)}. {t} sukses {rupiah(total)} referensi {twin}, '
                    f'invoice lain dengan nomor serupa; target tidak dibayar.')
        elif kind == 'unref_twin':
            t = next_tx()
            note = (f'Dua tagihan terbuka bernilai sama, {inv} dan {twin}, masing-masing {rupiah(total)}. '
                    f'{t} masuk {rupiah(total)} dari {sender} tanpa nomor referensi dan pengirim tidak menjawab.')
        elif kind == 'partial_unref':
            part = rng.choice([total // 2, total // 3]) // 1_000 * 1_000
            part = max(1_000, min(part, total - 1_000))
            t1, t2 = next_tx(), next_tx()
            note = (f'Target {inv} {rupiah(total)}. {t1} sukses {rupiah(part)} referensi {inv}. '
                    f'{t2} sukses {rupiah(total - part)} dari pelanggan yang sama tanpa referensi; '
                    f'pelanggan juga punya {twin} dan tidak tahu {t2} untuk yang mana.')
        elif kind == 'three_twins':
            t = next_tx()
            note = (f'Tagihan {inv} {rupiah(total)}. Tiga tagihan terbuka bernilai sama: {inv}, {twin}, dan '
                    f'{inv}1. {t} {rupiah(total)} masuk tanpa referensi; tidak ada bukti milik yang mana.')
        elif kind == 'wrong_prefix':
            t = next_tx()
            short = inv[:-1]
            note = (f'Target {inv} {rupiah(total)}. {t} sukses {rupiah(total)} dengan referensi “{short}” '
                    f'yang tidak lengkap; ada dua tagihan berawalan itu, {inv} dan {inv}1.')
        elif kind == 'refund':
            t1, t2 = next_tx(), next_tx()
            note = (f'{inv} {rupiah(total)}. {t1} sukses {rupiah(total)} referensi {inv}; '
                    f'{t2} pengembalian dana {rupiah(total)} dari bank tanpa referensi, tidak jelas untuk tagihan mana.')
        elif kind == 'unknown_sender':
            t = next_tx()
            note = (f'Target {inv} {rupiah(total)}. {t} sukses {rupiah(total)} dari pengirim tak dikenal, '
                    f'tanpa referensi; dua pelanggan dengan nama {sender} sama-sama punya tagihan {rupiah(total)}.')
        else:  # reversal
            t1, t2 = next_tx(), next_tx()
            note = (f'Tagihan {inv} {rupiah(total)}. {t1} sukses {rupiah(total)} referensi {inv}; '
                    f'{t2} {rupiah(total)} tercatat sebagai pembalikan bank tanpa nomor referensi.')

        if ambiguous:
            answer = {'invoice_id': inv, 'terbayar_rp': None, 'sisa_rp': None, 'status': 'tidak_cukup_bukti'}
        else:
            assert paid is not None
            residual = total - paid
            status = 'lunas' if residual == 0 else ('lebih' if residual < 0 else 'kurang')
            answer = {'invoice_id': inv, 'terbayar_rp': paid, 'sisa_rp': residual, 'status': status}
        rows.append({'id': f'large-{i:03d}', 'prompt': RULES + '\n\n' + note, 'answer': answer,
                     'kind': kind})
    return rows


if __name__ == '__main__':
    import argparse

    ap = argparse.ArgumentParser(description='Generate the seeded held-out set.')
    ap.add_argument('--seed', type=int, default=SEED, help='generator seed; the default reproduces eval_large.jsonl')
    ap.add_argument('--count', type=int, default=COUNT)
    ap.add_argument('--out', type=Path, default=ROOT / 'eval_large.jsonl',
                    help='a different path writes a fresh set without touching the published one')
    args = ap.parse_args()
    data = build(seed=args.seed, count=args.count)
    out = args.out
    out.write_text(''.join(json.dumps({k: r[k] for k in ('id', 'prompt', 'answer')}, ensure_ascii=False) + '\n'
                           for r in data), encoding='utf-8')
    by_status, by_kind = {}, {}
    for r in data:
        by_status[r['answer']['status']] = by_status.get(r['answer']['status'], 0) + 1
        by_kind[r['kind']] = by_kind.get(r['kind'], 0) + 1
    print(json.dumps({'rows': len(data), 'by_status': by_status, 'by_kind': by_kind}, indent=1))
