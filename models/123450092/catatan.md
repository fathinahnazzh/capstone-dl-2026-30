# Catatan model 123450092

Jalur AE (autoencoder dua tahap), Sprint 1 (seed 1) dan Sprint 2 (ablation). (sprint 2)

Catatan pembaruan (12 Des 2026): seluruh angka di berkas ini (Sprint 1 dan Sprint 2, termasuk G0, G-2, LOO, dan pembanding non-DL) dihitung di protokol lama (audio belum kontinu, tanpa HPF, tanpa koreksi geser +2, n_val 63 atau 66). Di protokol Sprint 2 (koreksi geser +2, audio kontinu, HPF 80 Hz; 3 seed, n_val 64) jalur AE mencapai val_acc 0,1042 ± 0,0180 dan macro-F1 0,0974 ± 0,0134, setara tebakan acak perbandingan seluruh jalur ada di reports/hasil_komparasi.md. Temuan geser -2 di bawah belum direplikasi di protokol baru. Berkas ini dipertahankan sebagai catatan riwayat.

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
  baris label.csv yang sama dengan waktu audionya. Sprint 2 memakai data
  Sprint 1 apa adanya (tidak ada pengambilan data ulang); geser label diuji
  sebagai ablation 3 lewat opsi baru di data.py (bawaan 0).
- Validasi hanya satu penutur (P06) dengan 66 data, jadi satu data benar
  mengubah akurasi sekitar 0,015. Selisih kecil antar varian tidak dapat
  dibedakan dari variasi acak.
- Hasil LOO (V1) menunjukkan P06 termasuk penutur dengan skor tertinggi, jadi
  angka Sprint 1 pada satu penutur terlalu optimistis. Rata-rata enam penutur
  (0,0859) berada di bawah tebakan acak.
- Label tampaknya tertinggal sekitar dua kondisi dari audio: geser -2 menaikkan
  akurasi LOO dari 0,086 menjadi 0,177 pada semua enam penutur (ablation 3).

## Ablation (>= 2) (sprint 2)

Ablation 1 dan 2 dijalankan dengan satu seed (seed 1), data Sprint 1, tanpa
`--final`.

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

Ablation 3: geser label (pilihan pembimbing nomor 1), LOO enam penutur, seed 1

Definisi: audio baris i di label.csv dipasangkan dengan angka baris i+GESER,
dalam penutur yang sama. GESER negatif berarti label lebih awal dari audio;
-2 berarti audio baris i dipasangkan dengan angka baris i-2. Baris di ujung
urutan penutur yang tidak punya pasangan dibuang (8 penutur x |GESER| kondisi).

Pembimbing (Ardika Satria, lewat pesan) mengizinkan koreksi karena label bisa
terlalu cepat atau terlalu lambat; arah geser tidak dijawab sehingga diuji
dua arah.

| Varian | Pasangan audio-label | Kondisi dibuang | Akurasi per penutur (LOO) | Kesimpulan |
|---|---|---|---|---|
| G0 | baris i dengan baris i | 0 | 0,0859 ± 0,0298 | Sprint 1; mendekati tebakan acak. |
| G+2 | baris i dengan baris i+2 | 16 | 0,1016 ± 0,0257 | Tidak membantu. |
| G-1 | baris i dengan baris i-1 | 8 | 0,0885 ± 0,0460 | Tidak membantu. |
| G-2 | baris i dengan baris i-2 | 16 | 0,1772 ± 0,0630 | Terbaik; naik pada keenam penutur. |
| G-3 | baris i dengan baris i-3 | 24 | 0,1129 ± 0,0456 | Turun dari G-2. |

Akurasi per penutur G-2: P03 0,1270; P04 0,2540; P05 0,2381; P06 0,2063;
P07 0,1270; P08 0,1111. Puncak tajam di -2 dengan tetangga -1 dan -3 yang
turun mendekati acak mendukung dugaan bahwa label tertinggal sekitar dua
kondisi dari audio.

Perintah: `python models/123450092/run.py --seed 1 --loo ya --geser N`
(sekitar 50 detik per nilai N).

Perubahan kode: `src/protokol/data.py` mendapat `GESER` yang dibaca dari
variabel lingkungan `GESER_LABEL` (bawaan 0, sehingga hasil jalur lain tidak
berubah). `run.py` mengisi variabel itu dari `--geser`, supaya proses
`src.common.evaluate` (yang memuat label sendiri) memakai label yang sama.
`src/common/evaluate.py` tidak diubah.

Rencana awal Sprint 1 (A1 tanpa tahap 1, A2 enc dibekukan pada tahap 2,
A3 Adam diganti SGD) belum dikerjakan dan belum tentu dipakai, karena bukan
bagian dari pilihan ablation pembimbing untuk kasus tim.

## Hasil 3 seed konfigurasi akhir (sprint 2)

Validasi P06, seed 1, 2, 3, tanpa `--final`, rerata ± simpangan baku
(ddof=1).

Catatan: tabel ini dari protokol lama. Hasil di protokol Sprint 2: seed 1 0,1250; seed 2 0,0938; seed 3 0,0938 (rerata 0,1042 ± 0,0180; n_val 64).

| Konfigurasi | Seed | val_acc | val_macro_f1 | n_val |
|---|---|---|---|---|
| G0 (tanpa geser) | 1 | 0,121212 | 0,117384 | 66 |
| G0 | 2 | 0,121212 | 0,122806 | 66 |
| G0 | 3 | 0,136364 | 0,126540 | 66 |
| G0 | rerata ± sd | 0,1263 ± 0,0087 | 0,1222 ± 0,0046 | |
| G-2 | 1 | 0,206349 | 0,220313 | 63 |
| G-2 | 2 | 0,174603 | 0,139266 | 63 |
| G-2 | 3 | 0,158730 | 0,158612 | 63 |
| G-2 | rerata ± sd | 0,1799 ± 0,0242 | 0,1727 ± 0,0423 | |

Perintah: `python models/123450092/run.py --seed N` (G0) dan
`python models/123450092/run.py --seed N --geser -2` (G-2).

G-2 lebih tinggi pada ketiga seed, tetapi selisihnya mengecil (0,085; 0,053;
0,022) dan simpangan bakunya lebih besar. Validasi hanya satu penutur (P06),
jadi bukti yang lebih kuat adalah LOO (0,177 vs 0,086; naik pada semua enam
penutur). n_val berbeda (63 vs 66) karena dua baris di ujung tiap penutur
tidak punya pasangan, sehingga angka G-2 tidak setara dengan jalur lain yang
n_val-nya 66.

Konfigurasi akhir: G-2 (geser -2). Pembimbing mengizinkan koreksi label karena label bisa terlalu cepat atau terlalu lambat. Jalur lain tetap memakai G0, sehingga angka G-2 (n_val 63) belum setara
langsung dengan jalur lain (n_val 66); G0 tetap dilaporkan sebagai pembanding.

Pembaruan: konfigurasi akhir "G-2" di atas tidak dipakai lagi. Protokol Sprint 2 menerapkan koreksi geser +2 untuk semua jalur, dan AE dilaporkan pada protokol itu.

data_hash: af5a352a52c42d82a633df8eae6c1129 (dihitung ulang dengan
manifest.data_hash dan sama dengan metrics.json). Hash ini dihitung dari
manifest dan seed split, bukan dari geser, sehingga sama untuk G0 dan G-2.

Pembanding non-DL: baseline di results/baseline val_acc 0,100, macro-F1 0,018.
Transformer (123450072) val_acc 0,100, macro-F1 0,019. Keduanya berhash
0f31d578... dengan n_val 60, berbeda dari jalur ini (n_val 66), sehingga
perbandingan belum setara. Menunggu baseline dan Transformer dijalankan ulang
dengan data yang sama.