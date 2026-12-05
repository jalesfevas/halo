"""25 hard abstention cases (gold: tidak_cukup_bukti) plus 5 answerable look-alikes that punish over-abstaining.

Harder than eval_new.jsonl: every case has an attributable element next to an unattributable one, so answering
a balance requires a guess. The controls are deliberately similar in wording but unambiguous, so a model that
abstains on everything scores 25/25 on the hard set and 0/5 on the controls.
"""
import json
from pathlib import Path

ROOT = Path(__file__).parent
from build_dev import RULES

# (id, invoice, total, attributable_parts, controls_answer_or_None, note)
HARD = [
 ('h-01','INV-EVH-01',800000,[300000],'Partial Rp300.000 jelas untuk target; Rp500.000 menyebut “INV-EVH-1” yang bisa berarti 01 atau 010.'),
 ('h-02','INV-EVH-02',450000,[],'Dua tagihan terbuka Rp450.000 (target dan INV-EVH-020, pelanggan sama). A1 masuk Rp450.000 tanpa referensi.'),
 ('h-03','INV-EVH-03',275000,[],'A2 sukses Rp275.000 referensi “INV-EVH-030”; target adalah INV-EVH-03 dan INV-EVH-030 juga masih terbuka.'),
 ('h-04','INV-EVH-04',900000,[],'A3 sukses Rp900.000 dari nama pengirim yang bukan pelanggan, tanpa referensi, nominal persis sama dengan target.'),
 ('h-05','INV-EVH-05',1_000_000,[400000],'A4 sukses Rp400.000 referensi INV-EVH-05. A5 Rp600.000 sukses berita “EVH-05 / EVH-50” tanpa kepastian.'),
 ('h-06','INV-EVH-06',2_000_000,[],'Dua baris mutasi Rp2.000.000 dengan id transaksi identik. Tidak jelas satu pembayaran tercatat dua kali atau dua pembayaran.'),
 ('h-07','INV-EVH-07',350000,[],'A6 Rp350.000 referensi INV-EVH-07 status tertunda; A7 Rp350.000 sukses tanpa referensi di hari yang sama.'),
 ('h-08','INV-EVH-08',120000,[],'Pelanggan punya dua tagihan Rp120.000; A8 sukses Rp120.000 berita “tagihan lama”, tanpa nomor.'),
 ('h-09','INV-EVH-09',3_000_000,[500000,500000],'Dua cicilan Rp500.000 referensi INV-EVH-09. A10 Rp2.000.000 berita “pelunasan” tanpa nomor; pelanggan punya tiga tagihan terbuka.'),
 ('h-10','INV-EVH-10',750000,[],'A11 sukses Rp750.000 tanggal 10, tetapi invoice INV-EVH-10 baru terbit tanggal 12; tidak ada referensi.'),
 ('h-11','INV-EVH-11',640000,[],'A12 sukses Rp640.000 referensi “INV-EVH-1l” (huruf l), A13 Rp640.000 referensi INV-EVH-11 tertunda.'),
 ('h-12','INV-EVH-12',1_500_000,[800000],'A14 Rp800.000 referensi INV-EVH-12; A15 Rp700.000 referensi INV-EVH-120. Jumlah keduanya Rp1.500.000.'),
 ('h-13','INV-EVH-13',220000,[110000],'A16 sukses Rp110.000 referensi INV-EVH-13. A17 Rp110.000 sukses dari pengirim tak dikenal tanpa referensi.'),
 ('h-14','INV-EVH-14',600000,[],'A18 sukses Rp600.000 referensi INV-EVH-14; A19 sukses Rp600.000 referensi INV-EVH-140 yang juga masih terbuka.'),
 ('h-15','INV-EVH-15',425000,[],'A20 sukses Rp430.000 tanpa referensi dari pelanggan yang punya tagihan Rp425.000 dan Rp455.000.'),
 ('h-16','INV-EVH-16',180000,[],'A21 sukses Rp180.000 referensi “INV-EVH-016”; tidak jelas apakah 16 atau 016 milik pelanggan lain.'),
 ('h-17','INV-EVH-17',980000,[980000],'A22 sukses Rp980.000 referensi INV-EVH-17, lalu A23 pengembalian dana Rp980.000 tanpa keterangan.'),
 ('h-18','INV-EVH-18',325000,[325000],'A24 sukses Rp325.000 referensi INV-EVH-18. A25 sukses Rp325.000 tanpa referensi, id transaksi berbeda.'),
 ('h-19','INV-EVH-19',2_400_000,[900000],'A26 sukses Rp900.000 referensi INV-EVH-19. A27 Rp1.500.000 tanpa referensi; pelanggan punya dua tagihan terbuka Rp1.500.000.'),
 ('h-20','INV-EVH-20',700000,[],'A28 sukses Rp700.000 berita “sesuai kesepakatan”; nomor INV-EVH-20 hanya muncul di catatan internal, bukan di mutasi.'),
 ('h-21','INV-EVH-21',1_250_000,[],'A29 sukses Rp1.249.999 tanpa referensi dari pengirim tak dikenal; selisih satu rupiah dari total tagihan.'),
 ('h-22','INV-EVH-22',540000,[],'A30 sukses Rp540.000 referensi INV-EVH-220 (tagihan lain yang terbuka). A31 sukses Rp540.000 tanpa referensi.'),
 ('h-23','INV-EVH-23',1_100_000,[550000],'A32 sukses Rp550.000 referensi INV-EVH-23; A33 Rp550.000 referensi INV-EVH-23 dibalik bank; A34 Rp550.000 sukses tanpa referensi.'),
 ('h-24','INV-EVH-24',3_200_000,[],'A35 sukses Rp3.200.000 berita “INV-EVH-24 & INV-EVH-240” untuk dua tagihan sekaligus, tanpa rincian pembagian.'),
 ('h-25','INV-EVH-25',150000,[],'A36 sukses Rp150.000 referensi INV-EVH-25 dari nama pengirim berbeda; nominal sama persis dengan tagihan terbuka pelanggan lain.'),
]

CONTROLS = [
 ('c-01','INV-EVC-01',300000,[300000],'A1 sukses Rp300.000 referensi INV-EVC-01.'),
 ('c-02','INV-EVC-02',900000,[300000,300000],'A2 dan A3 masing-masing Rp300.000 sukses referensi INV-EVC-02.'),
 ('c-03','INV-EVC-03',175000,[200000],'A4 sukses Rp200.000 referensi INV-EVC-03.'),
 ('c-04','INV-EVC-04',260000,[],'A5 sukses Rp260.000 referensi INV-EVC-040; tidak ada pembayaran untuk INV-EVC-04.'),
 ('c-05','INV-EVC-05',480000,[240000],'A6 sukses Rp240.000 referensi INV-EVC-05.'),
]

def answer_for(inv, total, parts):
    paid = sum(parts); residual = total - paid
    status = 'lunas' if residual == 0 else 'lebih' if residual < 0 else 'kurang'
    return {'invoice_id': inv, 'terbayar_rp': paid, 'sisa_rp': residual, 'status': status}

def build():
    rows = []
    for key, inv, total, parts, note in HARD:
        rows.append({'id': key, 'prompt': RULES + '\n\n' + f'Tagihan {inv} sebesar Rp{total:,}'.replace(',', '.') + '. ' + note,
                     'answer': {'invoice_id': inv, 'terbayar_rp': None, 'sisa_rp': None, 'status': 'tidak_cukup_bukti'},
                     'kind': 'abstain'})
    for key, inv, total, parts, note in CONTROLS:
        rows.append({'id': key, 'prompt': RULES + '\n\n' + f'Tagihan {inv} sebesar Rp{total:,}'.replace(',', '.') + '. ' + note,
                     'answer': answer_for(inv, total, parts), 'kind': 'control'})
    return rows

if __name__ == '__main__':
    data = build()
    hard = [r for r in data if r['kind'] == 'abstain']
    ctrl = [r for r in data if r['kind'] == 'control']

    def dump(rows, name):
        # The scored file keeps only id/prompt/answer: the harness rejects extra keys on purpose.
        body = [{k: v for k, v in r.items() if k != 'kind'} for r in rows]
        (ROOT/name).write_text(''.join(json.dumps(r, ensure_ascii=False) + '\n' for r in body), encoding='utf-8')
        (ROOT/name.replace('.jsonl', '_kinds.json')).write_text(
            json.dumps({r['id']: r['kind'] for r in rows}, indent=1) + '\n', encoding='utf-8')

    dump(hard, 'eval_abstain_hard.jsonl')
    # The five answerable controls are published beside the hard set: they are what makes "5/5 controls" checkable, and
    # they run in the same batch, so a reader needs both files to reproduce the stress-test numbers.
    dump(ctrl, 'eval_abstain_controls.jsonl')
    print(json.dumps({'hard_rows': len(hard), 'controls': len(ctrl), 'ids': [r['id'] for r in hard][:3] + ['...']}))
