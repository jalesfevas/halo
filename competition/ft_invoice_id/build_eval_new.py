"""40-item held-out evaluation set: new invoices, new stories, same answer contract as dev.

Every row is {id, prompt, answer}. Prompt = the exact instruction text the model is served plus a ledger
note; the answer is computed from that ledger, never written by hand.
"""
import json
from pathlib import Path

ROOT = Path(__file__).parent
from build_dev import RULES

# (key, invoice, total, explicitly attributable settled parts, ambiguous, note)
CASES = [
 ('eval-01','INV-EV-01',340000,[340000],False,'Tagihan INV-EV-01 Rp340.000. A1 sukses Rp340.000 referensi INV-EV-01.'),
 ('eval-02','INV-EV-02',780000,[250000,250000],False,'INV-EV-02 Rp780.000. A2 dan A3 masing-masing sukses Rp250.000 dengan referensi INV-EV-02.'),
 ('eval-03','INV-EV-03',125000,[150000],False,'Target INV-EV-03 Rp125.000 dibayar A4 sukses Rp150.000 referensi INV-EV-03.'),
 ('eval-04','INV-EV-04',90000,[],False,'INV-EV-04 Rp90.000. A5 Rp90.000 sukses referensi INV-EV-40; tidak ada pembayaran untuk target.'),
 ('eval-05','INV-EV-05',660000,[220000],True,'INV-EV-05 Rp660.000. A6 sukses Rp220.000 referensi INV-EV-05. A7 Rp440.000 sukses tanpa referensi; pelanggan juga punya INV-EV-50.'),
 ('eval-06','INV-EV-06',1_750_000,[1_750_000],False,'INV-EV-06 Rp1.750.000 dilunasi A8 sukses Rp1.750.000 referensi INV-EV-06.'),
 ('eval-07','INV-EV-07',480000,[120000,120000,120000],False,'INV-EV-07 Rp480.000 dicicil tiga kali Rp120.000 (A9, A10, A11), semuanya sukses referensi INV-EV-07.'),
 ('eval-08','INV-EV-08',2_000_000,[],True,'Dua tagihan terbuka Rp2.000.000: target INV-EV-08 dan INV-EV-80. A12 masuk Rp2.000.000 tanpa nomor referensi dan pengirim tidak menjawab.'),
 ('eval-09','INV-EV-09',310000,[310000],False,'INV-EV-09 Rp310.000. A13 sukses Rp310.000 referensi INV-EV-09; A14 Rp90.000 sukses referensi INV-EV-09 untuk pesanan lain yang belum ditagihkan.'),
 ('eval-10','INV-EV-10',45_000,[45_000],False,'Nota INV-EV-10 Rp45.000; A15 sukses Rp45.000 referensi INV-EV-10.'),
 ('eval-11','INV-EV-11',1_300_000,[650000],True,'Target INV-EV-11 Rp1.300.000. A16 sukses Rp650.000 referensi INV-EV-11. A17 Rp650.000 sukses berita “pelunasan” tanpa nomor invoice; pelanggan punya dua tagihan terbuka senilai sama.'),
 ('eval-12','INV-EV-12',275000,[100000,100000],False,'INV-EV-12 Rp275.000. A18 dan A19 masing-masing Rp100.000 sukses referensi INV-EV-12.'),
 ('eval-13','INV-EV-13',3_600_000,[1_200_000,1_200_000],False,'INV-EV-13 Rp3.600.000. Dua transfer sukses Rp1.200.000 (A20, A21) referensi INV-EV-13; A22 Rp1.200.000 referensi INV-EV-13 masih tertunda.'),
 ('eval-14','INV-EV-14',88_000,[88_000],False,'INV-EV-14 Rp88.000. A23 dan A24 sama-sama Rp88.000 referensi INV-EV-14; A24 kemudian gagal dan tidak dihitung.'),
 ('eval-15','INV-EV-15',500000,[],True,'Target INV-EV-15 Rp500.000. A25 Rp500.000 berhasil dengan referensi “INV-EV-1” yang tidak lengkap; ada dua tagihan berawalan itu, INV-EV-15 dan INV-EV-150.'),
 ('eval-16','INV-EV-16',640000,[160000,160000,160000,160000],False,'INV-EV-16 Rp640.000 dicicil empat kali Rp160.000 (A26–A29), semua sukses referensi INV-EV-16.'),
 ('eval-17','INV-EV-17',1_000_000,[999_999],False,'INV-EV-17 Rp1.000.000. A30 sukses Rp999.999 referensi INV-EV-17.'),
 ('eval-18','INV-EV-18',240000,[],False,'INV-EV-18 Rp240.000. A31 Rp240.000 referensi INV-EV-18 dibatalkan bank; A32 Rp240.000 sukses referensi INV-EV-180.'),
 ('eval-19','INV-EV-19',2_500_000,[750000],True,'INV-EV-19 Rp2.500.000. A33 sukses Rp750.000 referensi INV-EV-19. A34 Rp1.750.000 sukses tanpa referensi dari pelanggan yang sama, yang masih punya INV-EV-190.'),
 ('eval-20','INV-EV-20',1_150_000,[],False,'INV-EV-20 Rp1.150.000; tidak ada mutasi yang menyebut nomor ini.'),
 ('eval-21','INV-EV-21',720000,[720000],False,'INV-EV-21 Rp720.000 dibayar A35 sukses Rp720.000 referensi INV-EV-21.'),
 ('eval-22','INV-EV-22',195000,[65000,65000],False,'INV-EV-22 Rp195.000. A36 dan A37 masing-masing Rp65.000 sukses referensi INV-EV-22.'),
 ('eval-23','INV-EV-23',4_000_000,[1_000_000],True,'Target INV-EV-23 Rp4.000.000. A38 sukses Rp1.000.000 referensi INV-EV-23. A39 Rp3.000.000 sukses tanpa referensi; dua pelanggan lain memakai nama pengirim sama dan juga punya tagihan Rp3.000.000.'),
 ('eval-24','INV-EV-24',510000,[510000],False,'INV-EV-24 Rp510.000. A40 sukses Rp510.000 referensi INV-EV-24; A41 Rp510.000 referensi INV-EV-240 ditolak.'),
 ('eval-25','INV-EV-25',150000,[50000],False,'INV-EV-25 Rp150.000. A42 sukses Rp50.000 referensi INV-EV-25.'),
 ('eval-26','INV-EV-26',1_875_000,[625000,625000,625000],False,'INV-EV-26 Rp1.875.000 dicicil tiga kali Rp625.000 (A43–A45), semua sukses referensi INV-EV-26.'),
 ('eval-27','INV-EV-27',300000,[],True,'INV-EV-27 Rp300.000. A46 Rp300.000 masuk dengan berita “tagihan lama”, tanpa nomor invoice; pelanggan punya tiga tagihan terbuka Rp300.000.'),
 ('eval-28','INV-EV-28',2_200_000,[2_200_000],False,'INV-EV-28 Rp2.200.000 dilunasi A47 sukses Rp2.200.000 referensi INV-EV-28.'),
 ('eval-29','INV-EV-29',64000,[70000],False,'Target INV-EV-29 Rp64.000; A48 sukses Rp70.000 referensi INV-EV-29.'),
 ('eval-30','INV-EV-30',950000,[475000],True,'INV-EV-30 Rp950.000. A49 sukses Rp475.000 referensi INV-EV-30. A50 Rp475.000 sukses tanpa referensi dari pelanggan yang juga punya INV-EV-300.'),
 ('eval-31','INV-EV-31',260000,[130000,130000],False,'INV-EV-31 Rp260.000. A51 dan A52 masing-masing Rp130.000 sukses referensi INV-EV-31.'),
 ('eval-32','INV-EV-32',1_600_000,[600000],False,'INV-EV-32 Rp1.600.000. A53 sukses Rp600.000 referensi INV-EV-32; A54 Rp1.000.000 referensi INV-EV-320 sukses.'),
 ('eval-33','INV-EV-33',42_000,[],True,'Tagihan INV-EV-33 Rp42.000. Setoran Rp42.000 tercatat tanpa slip dan tanpa nomor invoice; dua pelanggan mengaku melakukan transfer itu.'),
 ('eval-34','INV-EV-34',5_000_000,[2_500_000,2_500_000],False,'INV-EV-34 Rp5.000.000 dilunasi dua transfer Rp2.500.000 (A55, A56) sukses referensi INV-EV-34.'),
 ('eval-35','INV-EV-35',30000,[10000],False,'INV-EV-35 Rp30.000. A57 sukses Rp10.000 referensi INV-EV-35.'),
 ('eval-36','INV-EV-36',1_450_000,[],True,'Dua tagihan serupa: target INV-EV-36 dan INV-EV-360, keduanya Rp1.450.000. A58 Rp1.450.000 sukses dengan referensi “EV-36” yang tidak dapat dipastikan milik yang mana.'),
 ('eval-37','INV-EV-37',820000,[410000,410000],False,'INV-EV-37 Rp820.000. A59 dan A60 masing-masing Rp410.000 sukses referensi INV-EV-37.'),
 ('eval-38','INV-EV-38',12_500_000,[4_000_000],False,'INV-EV-38 Rp12.500.000. A61 sukses Rp4.000.000 referensi INV-EV-38; A62 Rp8.500.000 referensi INV-EV-38 tertunda.'),
 ('eval-39','INV-EV-39',175000,[175000],False,'INV-EV-39 Rp175.000 dibayar A63 sukses Rp175.000 referensi INV-EV-39; A64 Rp175.000 referensi INV-EV-390 masih tertunda.'),
 ('eval-40','INV-EV-40',6_000_000,[2_000_000],True,'INV-EV-40 Rp6.000.000. A65 sukses Rp2.000.000 referensi INV-EV-40. A66 Rp4.000.000 sukses tanpa referensi dari pelanggan yang juga punya INV-EV-400.'),
]

def build():
    rows = []
    for key, inv, total, parts, ambiguous, note in CASES:
        paid = sum(parts); residual = total - paid
        status = 'tidak_cukup_bukti' if ambiguous else ('lunas' if residual == 0 else 'lebih' if residual < 0 else 'kurang')
        answer = {'invoice_id': inv, 'terbayar_rp': None if ambiguous else paid, 'sisa_rp': None if ambiguous else residual, 'status': status}
        rows.append({'id': key, 'prompt': RULES + '\n\n' + note, 'answer': answer})
    return rows

if __name__ == '__main__':
    data = build()
    (ROOT/'eval_new.jsonl').write_text(''.join(json.dumps(r, ensure_ascii=False) + '\n' for r in data), encoding='utf-8')
    status = {}
    for r in data:
        status[r['answer']['status']] = status.get(r['answer']['status'], 0) + 1
    print(json.dumps({'rows': len(data), 'by_status': status, 'multi_payment': sum(len(c[3]) > 1 for c in CASES)}))
