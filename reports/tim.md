# Laporan tim — <Nama tim>

Satu dokumen bersama, enam bagian. Angka di bagian Hasil ditarik dari `results/*/metrics.json`
(tabel otomatis: `reports/hasil_komparasi.md` dari `python run_all.py`).

## Ringkasan
Apa yang dibandingkan, pada kasus apa, dan satu kalimat temuan utama.

## Protokol
Apa yang membuat perbandingan antar-model adil: split beku (seed 2026), metrik, anggaran
komputasi, jumlah seed, cara data uji dievaluasi (sekali, oleh siapa, kapan).

## Hasil
Tabel komparasi lima model (+ baseline): val_acc dan val_macro_f1 rerata ± sb dari 3 seed,
jumlah parameter, durasi, test_acc (sekali). Satu analisis kesalahan per model (kelas yang
sering tertukar).

## Analisis
Mengapa hasilnya berbeda: penjelasan mekanistik yang diuji (bukan hanya "A lebih baik dari
B"); bedakan fakta eksperimen, interpretasi, dan dugaan.

## Rekomendasi
Model mana yang layak untuk anggaran komputasi ini, dengan alasan dari bukti dan batas
berlakunya.

## Pembagian kerja
| Anggota | NIM | Jalur | Tugas sampingan | Bagian laporan yang ditulis |
|---|---|---|---|---|

Komponen yang tidak tersedia (bila ada): siapa, mengapa, dan dampaknya pada komparasi.

## Lampiran: purwarupa inferensi (kartu 26)

| Jalur | Format | Ukuran berkas (KB) | Latensi satu contoh, CPU (ms) | Akurasi validasi (3 seed) |
|---|---|---:|---:|---|
| AE, protokol baru | ONNX (`models/123450092/artefak/ae.onnx`) | 6.532,7 | 0,259 (median), 0,284 (p95) | 0,1042 ± 0,0180 (n_val 64) |

Catatan pemilihan jalur: di protokol Sprint 2 (3 seed, n_val 64) akurasi AE setara tebakan acak (0,091) perbandingan seluruh jalur di protokol yang sama ada di reports/hasil_komparasi.md, sehingga purwarupa ini menunjukkan alur ekspor ONNX dan inferensi, bukan keunggulan akurasi. Latensi median 0,259 ms (hanya model, tanpa ekstraksi log-mel, bervariasi antar-run) dan ukuran 6.532,7 KB. Pemilihan jalur purwarupa final menunggu hasil `run_all.py` 3 seed dan keputusan tim. Tabel contoh inferensi dan perintah reproduksi ada di README bagian "Purwarupa inferensi (jalur AE)".