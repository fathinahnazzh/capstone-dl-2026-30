# Catatan model 123450092

Jalur AE (autoencoder dua tahap), Sprint 1, satu seed (seed 1).
enc: Linear 6.464 -> 256 -> 64. dec: Linear 64 -> 256 -> 6.464.
kepala: Linear 64 -> 11. Tahap 1 melatih enc dan dec untuk membangun ulang
input (MSE, tanpa label, 40 epoch). Tahap 2 melatih enc dan kepala untuk
klasifikasi (cross-entropy, 40 epoch). 11 kelas: angka 0-9 dan `lain`.
Batch 64.

## Alasan optimizer

Memakai Adam (lr 1e-3) di kedua tahap.
- Data latih kecil (sekitar 330 jendela) dengan 6.464 fitur. Adam menyesuaikan
  langkah tiap parameter, sehingga biasanya konvergen lebih cepat daripada SGD
  biasa dan tidak perlu banyak penyetelan.
- Anggaran komputasi 20 menit CPU: satu run selesai dalam 24,1 detik.
- Alasan ini berdasarkan kebiasaan umum dan belum diuji. Perbandingan dengan
  SGD dijadwalkan sebagai ablation di Sprint 2.

## Regularisasi

Sprint 1: belum ada regularisasi tambahan (tanpa dropout, tanpa weight decay,
tanpa early stopping). Pembatas kapasitas hanya bottleneck berukuran 64.
Dropout dan weight decay direncanakan diuji di Sprint 2, karena akurasi masih
dekat tebakan acak dan ada dugaan overfit (contoh latih sedikit). Dugaan ini
belum diuji.

## Pencarian hyperparameter (tabel)

Belum dikerjakan (Sprint 2). Sprint 1 hanya satu konfigurasi:

| Dimensi z | Epoch (T1/T2) | lr | Batch | Dropout | val_acc | val_macro_f1 |
|---|---|---|---|---|---|---|
| 64 | 40 / 40 | 1e-3 | 64 | 0 | 0,121212 | 0,117384 |

Hasil: n_val 66, seed 1, durasi 24,1 detik, cpu laptop.
Tebakan acak untuk 11 kelas sekitar 0,09, jadi hasil masih mendekati acak.

## Ablation (>= 2)

Belum dikerjakan (Sprint 2). Rencana: (A1) tanpa tahap 1, (A2) enc dibekukan
pada tahap 2, (A3) Adam diganti SGD.

## Hasil 3 seed konfigurasi akhir

Belum dikerjakan (Sprint 2). Sprint 1 baru seed 1:
val_acc 0,121212 dan macro-F1 0,117384.

data_hash: af5a352a52c42d82a633df8eae6c1129 (dihitung ulang dengan
manifest.data_hash dan sama dengan metrics.json).

Pembanding non-DL: baseline di results/baseline val_acc 0,100, macro-F1 0,018.
Transformer (123450072) val_acc 0,100, macro-F1 0,019. Keduanya berhash
0f31d578... dengan n_val 60, berbeda dari jalur ini (n_val 66), sehingga
perbandingan belum setara. Menunggu baseline dan Transformer dijalankan ulang
dengan data yang sama.