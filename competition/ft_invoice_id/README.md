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

Set ini hanya untuk pengembangan, bukan data training atau uji final. Untuk eksperimen berikutnya, buat split train/test dari keluarga templat dan skenario terpisah; cegah salinan atau parafrasa transaksi yang sama menyeberang split. Setelah pilot ini, SFT-LoRA dijalankan (bagian berikut) dan dievaluasi pada set held-out 160 item.

## Baseline inferensi (protokol awal)

`python3 baseline_modal.py --plan` hanya memeriksa input dan menampilkan protokol; tidak butuh SDK, jaringan, bobot, atau GPU. `python3 -m unittest -v test_evaluate test_baseline` menguji evaluator, parser kanal final, dan pemblokiran job saat benchmark masih aktif.

Runner menargetkan model dasar `openai/gpt-oss-20b`, revisi `6cee5e81ee83917806bbde320786a8fb61efebee`, di image resmi Halo `blackwell-1.3.0`, 1× B200 Modal. Bobot MXFP4 didekuantisasi ke BF16; decoding greedy, seed 42, reasoning `low`, batas 1.024 token baru. Template Harmony asli dipakai dengan tanggal sistem yang dibekukan untuk reproduksibilitas. Hanya teks kanal `final` lengkap yang dikirim ke evaluator; tidak ada perbaikan JSON, model penilai, endpoint OpenAI, atau fallback GPU lokal. Format generasi terputus/tanpa final dicatat dan menghasilkan output kosong. Ini satu baseline dev, bukan evaluasi final tiga seed.

**Eksekusi di kemudian hari, hanya setelah otorisasi:** di lingkungan dengan Modal SDK/CLI 1.6.3 yang terautentikasi, `python baseline_modal.py --submit --opt-receipt <receipt-input-benchmark> --save-receipt <berkas-baru>` memverifikasi input opt melalui API sebelum deploy/spawn. Jika status tidak diketahui/masih aktif atau hasil untuk input sukses belum dapat diverifikasi, tidak ada submit. Receipt opt adalah JSON asli dengan ID lengkap `app`, `function`, dan `call` (bukan token). Jangan mengirim ulang jika ada receipt parsial; periksa riwayat input terlebih dahulu. Fungsi privat tanpa endpoint/schedule, nol minimum container, satu input, nol retry, timeout 30 menit. Hanya `dev.inputs.jsonl` dan kode core yang dimount, tidak ada file kunci jawaban.

Simpan receipt di luar repo. Pada sukses, cek `<run_id>/run.json` (`state: complete`), unduh `<run_id>/predictions.jsonl` dari volume yang tercantum di receipt, dan jalankan `evaluate.py` dengan `dev.gold.jsonl` di CPU. Berkas `.partial.jsonl` bukan hasil final. `run.json` menyimpan versi, hash, pengaturan model, dan status kanal per item; tidak merekam teks analisis model.

## SFT-LoRA (dijalankan)

`train.jsonl` berisi 37 percakapan hasil `build_train.py`, dengan ID invoice `INV-TR-*` yang tidak dipakai dev set. Dua belas contoh menguji absen (`tidak_cukup_bukti`, dua nominal `null`); seluruh jawaban berupa JSON murni tanpa pagar kode. `test_train.py` menjaga tidak ada prompt atau ID yang sama dengan dev, memastikan setiap jawaban lolos validator, dan memastikan saldo konsisten.

`sft_lora.yaml` melatih adapter pada `q_proj/k_proj/v_proj/o_proj` (r=32, alpha=64), 48 langkah, LR 5e-5 konstan, `max_length` 1.024, `train_on_completions_only`. Base model tidak diubah; hanya adapter yang belajar. Checkout yang dipakai adalah `base_commit` dari manifest, jadi hasilnya bukan efek patch optimasi. Jalankan di Modal dengan `PYTHONPATH` menunjuk checkout, karena image membawa Halo 1.3.0 di `/workspace` yang tidak cocok dengan skrip checkout ini.

Hasil terukur: loss latih akhir 0,674; evaluasi delapan item dev memakai `baseline_core.generate_remote(adapter=...)` memberi **8/8 = 1,000**, naik dari 0,75. Pada set held-out 160 item: base 108/160 = 0,675, adapter 138/160 = 0,8625; pada set held-out 40 item pertama: base 27/40, adapter 35/40. Angka lengkap dan berkas hasil ada di `results/`.

## Set tambahan dan opsi penilai

`eval_fresh.jsonl` adalah 160 item seed 777 yang dibuat setelah latihan, dipakai sekali sebagai validasi sweep dan tidak pernah untuk training; skornya base 80/160, adapter 128/160. `eval_general.jsonl` adalah smoke test 40 item (instruksi, matematika, pengetahuan, JSON) dengan kunci di field `gold`; skornya tidak dihitung oleh `evaluate.py`. Keduanya hanya fixture evaluasi, dan sha `eval_fresh.jsonl` terdaftar di `EVAL_SHAS` sehingga `eval_submission.py` menolak set yang berubah.

`eval_submission.py --adapter-path <dir>` menilai adapter lokal (dipakai untuk kandidat sweep) tanpa mengubah adapter publik yang dipin di `ADAPTER_REV`. Path divalidasi sebelum model dimuat: direktori tidak ada, atau tidak berisi `adapter_config.json` dan `adapter_model.*`, berhenti dengan pesan yang menyebut susunan yang diharapkan, bukan jatuh ke jalur Hub.

## Komposisi gain

Membuang hanya pagar Markdown dari keluaran base, tanpa perbaikan lain, menaikkannya dari 108/160 ke **141/160** — di atas adapter. Pada 120 item yang sudah berupa JSON valid, base benar 108 kali dan adapter 104. Jadi adapter memberi kepatuhan format (40 jawaban berpagar menjadi 1) dan abstain (14/48 ke 31/48 pada `tidak_cukup_bukti`), bukan akurasi rekonsiliasi. Rincian per status gold ada di `results/gain_decomposition.json`, dan analisis kegagalan set 160 di `results/failures_160.json`.
