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
| AE, geser -2 | ONNX (`models/123450092/artefak/ae.onnx`) | 6.532,7 | 0,131 (median), 0,163 (p95) | 0,1799 ± 0,0242 (n_val 63) |

Alasan pemilihan: akurasi di atas pembanding non-DL (Random Forest MFCC + delta, 0,1111 ± 0,0311) dan tebakan acak (0,091) setelah koreksi geser label, dengan latensi di bawah 1 ms dan ukuran beberapa MB sehingga layak di CPU laptop. Batas: bukan jalur dengan akurasi tertinggi pada seed 1 (Transformer dan TL 0,2121 tanpa geser), n_val berbeda (63 vs 66), dan latensi hanya mencakup model (tanpa ekstraksi log-mel). Tabel contoh inferensi dan perintah reproduksi ada di README bagian "Purwarupa inferensi (jalur AE)".