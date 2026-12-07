"""Deterministic SFT set: bare JSON answers and the abstention rule. No dev-set overlap."""
import json
from pathlib import Path

ROOT = Path(__file__).parent
from build_dev import RULES  # the exact instruction text the model is served at inference

# (key, invoice, total, explicitly attributable settled parts, ambiguous, note)
CASES = [
 ('tr-01','INV-TR-01',175000,[175000],False,'Tagihan INV-TR-01 Rp175.000. Mutasi T1 sukses Rp175.000, berita “INV-TR-01”.'),
 ('tr-02','INV-TR-02',640000,[240000,200000],False,'INV-TR-02 sebesar Rp640.000. T2 kredit Rp240.000 untuk INV-TR-02; T3 kredit Rp200.000 untuk INV-TR-02. T4 Rp200.000 untuk INV-TR-02 masih tertunda.'),
 ('tr-03','INV-TR-03',90_000,[],False,'Nota INV-TR-03 Rp90.000. T5 Rp90.000 sukses untuk INV-TR-30; T6 Rp90.000 untuk INV-TR-03 ditolak bank.'),
 ('tr-04','INV-TR-04',1_500_000,[1_500_000],False,'Tagihan INV-TR-04 Rp1.500.000. Satu transfer T7 Rp1.500.000 sukses, referensi INV-TR-04.'),
 ('tr-05','INV-TR-05',300000,[450000],False,'Target INV-TR-05 Rp300.000. T8 sukses Rp450.000 dengan referensi INV-TR-05.'),
 ('tr-06','INV-TR-06',880000,[],True,'Dua tagihan terbuka masing-masing Rp880.000: INV-TR-06 dan INV-TR-60. T9 masuk Rp880.000 tanpa nomor invoice dan pengirim tidak menjawab.'),
 ('tr-07','INV-TR-07',2_000_000,[500000,500000],False,'INV-TR-07 Rp2.000.000. T10 dan T11 masing-masing Rp500.000 sukses untuk INV-TR-07.'),
 ('tr-08','INV-TR-08',120000,[120000],False,'INV-TR-08 Rp120.000. Ekspor bank mencatat T12 sukses Rp120.000 ref INV-TR-08; salinan riwayat aplikasi mencatat transaksi bank yang sama.'),
 ('tr-09','INV-TR-09',755000,[255000,250000,250000],False,'Tagihan INV-TR-09 Rp755.000. Tiga transfer sukses ke INV-TR-09: Rp255.000, Rp250.000, dan Rp250.000.'),
 ('tr-10','INV-TR-10',450000,[300000],True,'INV-TR-10 Rp450.000. T13 Rp300.000 sukses untuk INV-TR-10. T14 Rp150.000 sukses dari pelanggan yang sama tanpa referensi; pelanggan juga punya INV-TR-100 dan tidak tahu T14 untuk yang mana.'),
 ('tr-11','INV-TR-11',99_999,[100_000],False,'INV-TR-11 senilai Rp99.999. T15 sukses Rp100.000 untuk INV-TR-11.'),
 ('tr-12','INV-TR-12',1_000_000,[],False,'INV-TR-12 Rp1.000.000. Hanya ada T16 Rp1.000.000 untuk INV-TR-120; tidak ada pembayaran untuk target.'),
 ('tr-13','INV-TR-13',320000,[160000,160000],False,'INV-TR-13 Rp320.000 dibayar dua kali Rp160.000, T17 dan T18, keduanya sukses dengan referensi INV-TR-13.'),
 ('tr-14','INV-TR-14',2_400_000,[800000],False,'Tagihan INV-TR-14 Rp2.400.000. T19 sukses Rp800.000 ref INV-TR-14; T20 Rp1.600.000 ref INV-TR-14 masih tertunda di bank.'),
 ('tr-15','INV-TR-15',550000,[],True,'Target INV-TR-15 Rp550.000. T21 Rp550.000 berhasil masuk dengan berita “bayar nota kemarin”, tanpa nomor invoice; pelanggan punya tiga tagihan terbuka senilai sama.'),
 ('tr-16','INV-TR-16',1750000,[750000,1000000],False,'INV-TR-16 Rp1.750.000. T22 Rp750.000 dan T23 Rp1.000.000 sukses, keduanya untuk INV-TR-16.'),
 ('tr-17','INV-TR-17',240000,[480000],False,'INV-TR-17 Rp240.000. T24 dan T25 sama-sama Rp240.000 untuk INV-TR-17; T25 berstatus gagal dan tidak mengurangi tagihan.'),
 ('tr-18','INV-TR-18',30000,[],False,'Nota INV-TR-18 Rp30.000; tidak ada mutasi yang menyebut INV-TR-18.'),
 ('tr-19','INV-TR-19',1_234_567,[1_200_000],False,'INV-TR-19 Rp1.234.567. T26 sukses Rp1.200.000 ref INV-TR-19; T27 sukses Rp34.567 ref INV-TR-190.'),
 ('tr-20','INV-TR-20',700000,[350000],True,'INV-TR-20 Rp700.000. T28 Rp350.000 sukses ref INV-TR-20. T29 Rp350.000 sukses tanpa referensi dari pelanggan yang sama, yang juga punya INV-TR-200.'),
 ('tr-21','INV-TR-21',4_500_000,[1_500_000,1_500_000,1_500_000],False,'INV-TR-21 Rp4.500.000 dilunasi tiga transfer Rp1.500.000: T30, T31, T32, semuanya sukses ref INV-TR-21.'),
 ('tr-22','INV-TR-22',60000,[20000],False,'INV-TR-22 Rp60.000. T33 sukses Rp20.000 ref INV-TR-22.'),
 ('tr-23','INV-TR-23',875000,[],True,'INV-TR-23 Rp875.000. T34 Rp875.000 masuk tanpa referensi dari pengirim berbeda nama; dua pelanggan memakai nama pengirim yang sama dan keduanya punya tagihan Rp875.000.'),
 ('tr-24','INV-TR-24',2_250_000,[2_250_000,500000],False,'INV-TR-24 Rp2.250.000. T35 sukses Rp2.250.000 ref INV-TR-24; T36 Rp500.000 sukses ref INV-TR-24 untuk pesanan lain yang belum ditagih.'),
 ('tr-25','INV-TR-25',150000,[100000,50000],False,'INV-TR-25 Rp150.000. T37 Rp100.000 dan T38 Rp50.000, keduanya sukses ref INV-TR-25.'),
 ('tr-26','INV-TR-26',1_800_000,[900000],False,'INV-TR-26 Rp1.800.000. T39 sukses Rp900.000 ref INV-TR-26; T40 Rp900.000 ref INV-TR-26 dibatalkan.'),
 ('tr-27','INV-TR-27',400000,[],True,'Tagihan INV-TR-27 Rp400.000. Satu setoran tunai Rp400.000 tercatat di rekening, slip tanpa nomor invoice, dan pelanggan menyebut “yang bulan lalu” padahal ada dua tagihan Rp400.000.'),
 ('tr-28','INV-TR-28',9_999_999,[9_999_999],False,'INV-TR-28 Rp9.999.999 dibayar satu transfer T41 Rp9.999.999 ref INV-TR-28.'),
 # "exactly one invoice_id": several look-alike IDs exist, the answer still names the target alone.
 ('tr-29','INV-TR-29',500000,[],True,'Dua tagihan terbuka bernomor serupa: target INV-TR-29 dan INV-TR-290, keduanya Rp500.000. T42 masuk Rp500.000 tanpa referensi dan pengirim tidak menjawab.'),
 ('tr-30','INV-TR-30',275000,[275000],False,'INV-TR-30 Rp275.000. T43 sukses Rp275.000 ref INV-TR-300; T44 sukses Rp275.000 ref INV-TR-30.'),
 ('tr-31','INV-TR-31',640000,[],True,'Target INV-TR-31 Rp640.000. Tiga tagihan serupa Rp640.000 beredar: INV-TR-31, INV-TR-310 dan INV-TR-311. T45 Rp640.000 masuk tanpa nomor referensi.'),
 ('tr-32','INV-TR-32',1_250_000,[500000],False,'INV-TR-32 Rp1.250.000. T46 sukses Rp500.000 ref INV-TR-32; T47 Rp750.000 ref INV-TR-32 dibatalkan; T48 sukses Rp500.000 ref INV-TR-320.'),
 ('tr-33','INV-TR-33',180000,[180000],False,'INV-TR-33 Rp180.000. T49 sukses Rp180.000 ref INV-TR-33; T50 Rp180.000 ref INV-TR-330 masih tertunda.'),
 # Attributable money on top of one ambiguous transfer is still insufficient evidence: abstain.
 ('tr-34','INV-TR-34',950000,[350000],True,'Target INV-TR-34 Rp950.000. T51 sukses Rp350.000 ref INV-TR-34. T52 sukses Rp600.000 dari pelanggan yang sama tanpa referensi; pelanggan juga punya INV-TR-340 dan tidak tahu T52 untuk yang mana.'),
 ('tr-35','INV-TR-35',1_100_000,[100000,200000],True,'INV-TR-35 Rp1.100.000. T53 Rp100.000 dan T54 Rp200.000 sukses ref INV-TR-35. T55 Rp800.000 sukses tanpa referensi dari pelanggan yang sama yang masih punya INV-TR-350.'),
 ('tr-36','INV-TR-36',260000,[60000],True,'Target INV-TR-36 Rp260.000. T56 sukses Rp60.000 ref INV-TR-36. T57 Rp200.000 sukses dengan berita “sisa kemarin”, tanpa nomor invoice; pelanggan punya dua tagihan terbuka.'),
 ('tr-37','INV-TR-37',3_000_000,[1_000_000],True,'INV-TR-37 Rp3.000.000. T58 sukses Rp1.000.000 ref INV-TR-37. T59 Rp2.000.000 sukses tanpa referensi dari pengirim bernama sama dengan dua pelanggan lain yang juga punya tagihan Rp2.000.000.'),
 # tr-38..57: hard cases the first adapter missed — refunds, reversals, duplicate ids, look-alike refs, fees.
 ('tr-38','INV-TR-38',500000,[],False,'INV-TR-38 Rp500.000. T60 sukses Rp500.000 ref INV-TR-38; T61 keluar Rp500.000 sebagai pengembalian dana untuk transaksi T60, sehingga tidak ada pembayaran yang tersisa.'),
 ('tr-39','INV-TR-39',750000,[],True,'INV-TR-39 Rp750.000. Dua baris mutasi memakai ID transaksi T62 yang sama, masing-masing Rp750.000 ref INV-TR-39; tidak bisa dipastikan apakah itu satu transaksi tercatat dua kali atau dua pembayaran.'),
 ('tr-40','INV-TR-40',1_200_000,[1_200_000],False,'INV-TR-40 Rp1.200.000. T64 sukses Rp1.200.000 ref INV-TR-40; T65 keluar Rp50.000 adalah biaya administrasi bank, bukan pembayaran tagihan.'),
 ('tr-41','INV-TR-41',300000,[],False,'Target INV-TR-41 Rp300.000. T66 sukses Rp300.000 ref INV-TR-410; INV-TR-410 sudah ditutup dan bukan tagihan target.'),
 ('tr-42','INV-TR-42',890000,[],True,'INV-TR-42 Rp890.000. T67 masuk Rp890.000 ref INV-TR-42, lalu T68 reversal keluar Rp890.000 dengan referensi yang sama; tidak jelas pembayaran batal atau dana dikembalikan.'),
 ('tr-43','INV-TR-43',450000,[450000],False,'INV-TR-43 Rp450.000. T69 sukses Rp450.000 ref INV-TR-43; T70 sukses Rp450.000 ref INV-TR-430 yang sudah ditutup.'),
 ('tr-44','INV-TR-44',2_000_000,[],True,'INV-TR-44 Rp2.000.000. T71 masuk Rp2.000.000 tanpa nomor invoice; dua tagihan terbuka bernilai sama, INV-TR-44 dan INV-TR-440, dan pengirim tidak menjawab.'),
 ('tr-45','INV-TR-45',600000,[600000],False,'INV-TR-45 Rp600.000. T72 sukses Rp600.000 ref INV-TR-45; T73 Rp600.000 ref INV-TR-45 gagal di bank.'),
 ('tr-46','INV-TR-46',1_250_000,[],False,'Target INV-TR-46 Rp1.250.000. T74 sukses Rp1.250.000 ref INV-TR-460, tagihan lain yang sudah ditutup; tidak ada pembayaran untuk target.'),
 ('tr-47','INV-TR-47',175000,[100000],True,'INV-TR-47 Rp175.000. T75 sukses Rp100.000 ref INV-TR-47. T76 Rp75.000 sukses tanpa referensi dari pelanggan yang sama, yang juga punya INV-TR-470.'),
 ('tr-48','INV-TR-48',320000,[],True,'Tagihan INV-TR-48 Rp320.000. Setoran tunai Rp320.000 tercatat tanpa slip dan tanpa nomor invoice; pelanggan punya dua tagihan terbuka Rp320.000.'),
 ('tr-49','INV-TR-49',2_400_000,[2_400_000],False,'INV-TR-49 Rp2.400.000. T77 sukses Rp2.400.000 ref INV-TR-49; T78 Rp2.400.000 ref INV-TR-490 ditolak bank.'),
 ('tr-50','INV-TR-50',980000,[500000],False,'INV-TR-50 Rp980.000. T79 sukses Rp500.000 ref INV-TR-50; T80 sukses Rp480.000 ref INV-TR-500 yang sudah ditutup.'),
 ('tr-51','INV-TR-51',700000,[],True,'INV-TR-51 Rp700.000. T81 sukses Rp700.000 ref INV-TR-51 lalu dikembalikan penuh lewat T82; setelah itu T83 masuk Rp700.000 tanpa referensi dan tidak jelas untuk tagihan mana.'),
 ('tr-52','INV-TR-52',150000,[200000],False,'INV-TR-52 Rp150.000. Satu transfer T84 sukses Rp200.000 ref INV-TR-52.'),
 ('tr-53','INV-TR-53',330000,[],True,'INV-TR-53 Rp330.000. Dua transfer Rp165.000 masuk tanpa referensi; ada dua tagihan terbuka Rp330.000 dan pengirim tidak menjawab.'),
 ('tr-54','INV-TR-54',510000,[510000],False,'INV-TR-54 Rp510.000. Mutasi T85 dan salinannya tercatat dua kali dengan ID transaksi yang sama, Rp510.000 ref INV-TR-54; yang dihitung sekali.'),
 ('tr-55','INV-TR-55',80000,[],True,'Tagihan INV-TR-55 Rp80.000. T86 masuk Rp80.000 dari pengirim tidak dikenal tanpa referensi; dua pelanggan punya tagihan Rp80.000.'),
 ('tr-56','INV-TR-56',2_750_000,[2_750_000],False,'INV-TR-56 Rp2.750.000. T87 sukses Rp2.750.000 ref INV-TR-56; T88 Rp275.000 ref INV-TR-560 yang sudah ditutup.'),
 ('tr-57','INV-TR-57',410000,[],True,'INV-TR-57 Rp410.000. T89 masuk Rp410.000 dengan berita “INV-TR-57 / INV-TR-570”; INV-TR-570 masih terbuka dan nominalnya sama, jadi pemilik dana tidak dapat dipastikan.'),
]

BASE = CASES[:37]  # v1, the rows the submitted adapter was trained on; tr-38..57 are the hard-rows experiment
CORRECTED = {'tr-17': [240000]}  # failed T25 no longer counted; retrain on this scored 127/160


def build(hard: bool = False, corrected: bool = False):
    rows = []
    for key, inv, total, parts, ambiguous, note in (CASES if hard else BASE):
        if corrected:
            parts = CORRECTED.get(key, parts)
        paid = sum(parts); residual = total - paid
        status = 'tidak_cukup_bukti' if ambiguous else ('lunas' if residual == 0 else 'lebih' if residual < 0 else 'kurang')
        answer = {'invoice_id': inv, 'terbayar_rp': None if ambiguous else paid, 'sisa_rp': None if ambiguous else residual, 'status': status}
        rows.append({'prompt': [{'role': 'user', 'content': RULES + '\n\n' + note}, {'role': 'assistant', 'content': json.dumps(answer, separators=(',', ':'))}]})
    return rows

if __name__ == '__main__':
    import sys
    hard = '--hard' in sys.argv
    corrected = '--corrected' in sys.argv
    data = build(hard, corrected)
    name = 'train_hard57.jsonl' if hard else ('train_corrected.jsonl' if corrected else 'train.jsonl')
    (ROOT/name).write_text(''.join(json.dumps(r, ensure_ascii=False) + '\n' for r in data), encoding='utf-8')
    print(json.dumps({'file': name, 'rows': len(data), 'abstain': sum(1 for r in data if '"tidak_cukup_bukti"' in r['prompt'][1]['content']), 'max_answer_chars': max(len(r['prompt'][1]['content']) for r in data)}))
