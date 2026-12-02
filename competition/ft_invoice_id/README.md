# Rekonsiliasi invoice Indonesia — development set sintetis

Tujuan: ubah satu tagihan dan daftar mutasi lengkap menjadi satu objek JSON. Gunakan bukti transaksi, bukan kesamaan nominal saja. Semua nama, ID dan transaksi dibuat untuk pilot ini. Kunci jawaban berasal dari ledger `CASES` dalam `build_dev.py`, tanpa model penilai.

- `dev.inputs.jsonl`: 8 prompt tanpa kunci.
- `dev.gold.jsonl`: jawaban benar untuk setiap `id`; **jangan kirim ke model**.
- `build_dev.py`: generator deterministik, tidak mengakses jaringan.
- `evaluate.py`: Python 3.9+, standard library, tidak memuat model atau memakai GPU.
- `test_evaluate.py`: kontrol evaluator, **bukan** skor baseline model.

`terbayar_rp` adalah jumlah pembayaran sukses yang cocok, dideduplikasi per ID transaksi. `sisa_rp` adalah tagihan dikurangi pembayaran, boleh negatif. Nominal bilangan bulat rupiah; untuk bukti ambigu **kedua nominal null**. Status: `lunas`, `kurang`, `lebih`, `tidak_cukup_bukti`.

Jalankan dari folder ini:
```sh
python3 build_dev.py
python3 -m unittest -v test_evaluate
python3 evaluate.py --gold dev.gold.jsonl --pred predictions.jsonl
```

Format prediksi: satu baris per ID, dengan `output` berisi **teks final mentah**. Contoh bentuk (bukan prediksi model):
```json
{"id":"dev-01","output":"{\"invoice_id\":\"INV-ATS-01\",\"terbayar_rp\":250000,\"sisa_rp\":0,\"status\":\"lunas\"}"}
```

Skor `exact_match` adalah fraksi jawaban yang cocok pada keempat field setelah parsing; urutan kunci dan spasi diabaikan. Selisih satu rupiah, tipe angka yang salah, Markdown, field ekstra atau respons hilang bernilai 0 untuk contoh itu. ID duplikat/asing membatalkan berkas prediksi sehingga tidak ada hasil salah pasang. Jangan memperbaiki JSON keluaran model sebelum dinilai.

Set ini hanya untuk pengembangan, bukan data training atau uji final. Untuk eksperimen berikutnya, buat split train/test dari keluarga templat dan skenario terpisah; cegah salinan atau parafrasa transaksi yang sama menyeberang split. Belum ada inferensi atau fine-tuning pada pilot ini.
