# Catatan model 123450092

Jalur AE (autoencoder dua tahap), Sprint 1 (seed 1) dan Sprint 2 (ablation). (sprint 2)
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

## Temuan diagnostik (sprint 2)

- Prediksi pada data validasi tersebar ke 11 kelas (tidak collapse ke satu
  angka), tetapi akurasi tetap mendekati tebakan acak.
- Masukan sudah terstandardisasi di data.py (rata-rata 0, simpangan baku 1,
  min -7,48, maks 6,42), jadi skala masukan bukan penyebab hasil rendah.
- Data Sprint 1 memakai pemasangan label tanpa geser (G0): angka diambil dari
  baris label.csv yang sama dengan waktu audionya. Belum ada opsi geser label
  di data.py. Sprint 2 memakai data Sprint 1 apa adanya.
- Validasi hanya satu penutur (P06) dengan 66 data, jadi satu data benar
  mengubah akurasi sekitar 0,015. Selisih kecil antar varian tidak dapat
  dibedakan dari variasi acak.
- Hasil LOO (V1) menunjukkan P06 termasuk penutur dengan skor tertinggi, jadi
  angka Sprint 1 pada satu penutur terlalu optimistis. Rata-rata enam penutur
  (0,0859) berada di bawah tebakan acak.

## Ablation (>= 2) (sprint 2)

Dijalankan dengan satu seed (seed 1), data Sprint 1, tanpa `--final`.

Ablation 1: augmentasi (pilihan pembimbing nomor 2)

| Varian | Perubahan | Seed | val_acc | val_macro_f1 | Kesimpulan |
|---|---|---|---|---|---|
| F0 | tanpa augmentasi (Sprint 1) | 1 | 0,121212 | 0,117384 | Dapat direproduksi (sama dengan Sprint 1); mendekati tebakan acak (0,091). |
| F1 | + augmentasi log-mel pada tahap 2 (geser waktu ±10 frame, masking frekuensi dan waktu, bising 0,05) | 1 | 0,090909 | 0,082124 | Tidak membantu; selisih 2 dari 66 data, tidak dapat dibedakan dari tebakan acak pada satu seed. |

Perintah: `python models/123450092/run.py --seed 1` (F0) dan
`python models/123450092/run.py --seed 1 --aug ya` (F1).

Ablation 2: validasi satu penutur vs LOO (pilihan pembimbing nomor 3)

| Varian | Perubahan | Seed | Akurasi per penutur | Kesimpulan |
|---|---|---|---|---|
| V0 | validasi satu penutur P06 (Sprint 1) | 1 | 0,1212 | Skor satu penutur; hanya 8 dari 66 data benar. |
| V1 | LOO enam penutur latih+val (P03 sampai P08), data uji tidak disentuh | 1 | 0,0859 ± 0,0298 | Rata-rata di bawah tebakan acak (0,091); P06 ternyata salah satu penutur dengan skor tertinggi, jadi validasi satu penutur terlalu optimistis. Variasi antar penutur sebanding dengan derau acak. |

Akurasi per penutur V1: P03 0,0758; P04 0,1212; P05 0,0455; P06 0,1212;
P07 0,0758; P08 0,0758. Putaran yang menahan P06 menghasilkan 0,1212, sama
dengan F0, sehingga kode LOO terverifikasi. Dua kali run memberi hasil
identik.

Perintah: `python models/123450092/run.py --seed 1 --loo ya` (sekitar 52 detik;
mode ini tidak menulis metrics.json).

Keterbatasan V1: normalisasi di data.muat() dihitung dari lima penutur latih
awal, sehingga pada putaran yang menahan salah satu dari mereka ada kebocoran
statistik ringan. Penutur P01 dan P02 tidak dipakai karena termasuk penutur
uji.

Rencana awal Sprint 1 (A1 tanpa tahap 1, A2 enc dibekukan pada tahap 2,
A3 Adam diganti SGD) belum dikerjakan dan belum tentu dipakai, karena bukan
bagian dari pilihan ablation pembimbing untuk kasus tim.

Geser label 0 vs +2 (pilihan pembimbing nomor 1) belum dikerjakan karena
data.py belum punya opsi geser dan arah geser menunggu konfirmasi pembimbing.

## Hasil 3 seed konfigurasi akhir

Belum dikerjakan (Sprint 2). Konfigurasi akhir akan dijalankan dengan seed 1,
2, 3 dan dilaporkan sebagai rerata ± simpangan baku.
Sprint 1 baru seed 1: val_acc 0,121212 dan macro-F1 0,117384.

data_hash: af5a352a52c42d82a633df8eae6c1129 (dihitung ulang dengan
manifest.data_hash dan sama dengan metrics.json).

Pembanding non-DL: baseline di results/baseline val_acc 0,100, macro-F1 0,018.
Transformer (123450072) val_acc 0,100, macro-F1 0,019. Keduanya berhash
0f31d578... dengan n_val 60, berbeda dari jalur ini (n_val 66), sehingga
perbandingan belum setara. Menunggu baseline dan Transformer dijalankan ulang
dengan data yang sama.