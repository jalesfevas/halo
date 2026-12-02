"""Build deterministic, hand-authored Indonesian pilot fixtures; no model or external data."""
import json
from pathlib import Path

ROOT = Path(__file__).parent
RULES = ('Rekonsiliasi hanya invoice target berdasarkan daftar mutasi lengkap di bawah. Hitung transaksi berhasil '
         'dengan referensi target saja; ID transaksi yang sama dihitung sekali. Abaikan transaksi gagal, tertunda '
         'dan referensi invoice lain. Bila ada pembayaran berhasil yang kemungkinan milik target, tetapi '
         'referensinya tidak cukup untuk memastikan, jawab tidak_cukup_bukti dan isi kedua nominal dengan null. '
         'Jika tidak ada pembayaran target maupun bukti ambigu, terbayar adalah 0. Sisa = tagihan dikurangi '
         'terbayar (negatif berarti lebih bayar). Jawab hanya dengan satu objek JSON: invoice_id (string), '
         'terbayar_rp dan sisa_rp (bilangan bulat rupiah atau null), status (lunas/kurang/lebih/tidak_cukup_bukti).')
# amount, explicitly attributable settled amounts (unique transfers), ambiguity flag, and independent natural-language input.
CASES = [
 ('dev-01','INV-ATS-01',250000,[250000],False,'Tagihan INV-ATS-01: Rp250.000. Mutasi A01, sukses Rp250.000, berita “INV-ATS-01”.'),
 ('dev-02','INV-BAR-02',1200000,[350000,425000],False,'Target INV-BAR-02 senilai Rp1.200.000. Kredit B01 Rp350.000 dan B02 Rp425.000 sudah dibukukan untuk INV-BAR-02. B03 Rp100.000 untuk INV-BAR-02 masih tertunda.'),
 ('dev-03','INV-CEM-03',480000,[300000,200000],False,'Nota INV-CEM-03 total Rp480.000. C01 sukses Rp300.000, C02 sukses Rp200.000; berita masing-masing menyebut persis INV-CEM-03.'),
 ('dev-04','INV-DAL-04',95000,[],False,'INV-DAL-04 bernilai Rp95.000. Semua mutasi: D01 Rp95.000 berhasil untuk INV-DAL-40, D02 Rp95.000 untuk INV-DAL-04 ditolak bank.'),
 ('dev-05','INV-ELA-05',630000,[315000],False,'Tagihan INV-ELA-05 Rp630.000. Ekspor bank: E07 sukses Rp315.000 ref INV-ELA-05. Salinan riwayat aplikasi: E07 sukses Rp315.000 ref INV-ELA-05. Keduanya memakai ID transaksi bank yang sama.'),
 ('dev-06','INV-FIR-06',720000,[],True,'Toko Fira memiliki dua tagihan terbuka senilai Rp720.000: target INV-FIR-06 dan INV-FIR-60. Satu pembayaran F01 dari Toko Fira berhasil Rp720.000 dengan berita “untuk salah satu tagihan”; tidak ada nomor invoice.'),
 ('dev-07','INV-GEM-07',800000,[300000],True,'Target INV-GEM-07 Rp800.000. G01 Rp300.000 berhasil untuk INV-GEM-07. G02 Rp500.000 berhasil dari pelanggan yang sama, tanpa nomor referensi; pelanggan juga punya INV-GEM-70 dan tidak tahu G02 untuk yang mana.'),
 ('dev-08','INV-HIJ-08',1000001,[1000000],False,'Invoice INV-HIJ-08 sebesar Rp1.000.001. Tercatat H01 sukses Rp1.000.000 untuk INV-HIJ-08. Ada H02 sukses Rp1 untuk INV-HIJ-80 (invoice berbeda).'),
]

def build():
    inputs, gold = [], []
    for key, inv, total, paid_parts, ambiguous, note in CASES:
        paid=sum(paid_parts); residual=total-paid
        status='tidak_cukup_bukti' if ambiguous else ('lunas' if residual==0 else 'lebih' if residual<0 else 'kurang')
        inputs.append({'id':key,'prompt':RULES+'\n\n'+note})
        gold.append({'id':key,'answer':{'invoice_id':inv,'terbayar_rp':None if ambiguous else paid,'sisa_rp':None if ambiguous else residual,'status':status}})
    return inputs,gold

if __name__=='__main__':
    for filename, rows in zip(('dev.inputs.jsonl','dev.gold.jsonl'),build()):
        (ROOT/filename).write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in rows),encoding='utf-8')
