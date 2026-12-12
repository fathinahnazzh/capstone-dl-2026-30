# Capstone Deep Learning — starter tim

Template repositori tim untuk **Capstone Deep Learning: Satu Kasus, Lima Keluarga Model**
(Program Studi Sains Data ITERA, Data Science Workbench). Satu tim = satu repositori yang
dibuat dari template ini; setiap anggota memiliki satu keluarga model dan satu folder.

**Kasus dan dataset tiap tim berbeda.** Keduanya ditetapkan tim pengajar (dosen pengampu bersama
pembimbing) dan tercatat di kartu *Kasus tim* pada Papan Tim Workbench beserta tautan
datasetnya. Starter ini tidak memuat dataset apa pun; yang dibakukan adalah **cara
mengevaluasi dan melaporkan**, sehingga lima model tim dibandingkan secara adil dan hasilnya
dapat direproduksi.

## Struktur

```text
src/common/        milik starter — jangan diubah: evaluate (penilai), split (split beku), manifest (data_hash), baseline
src/protokol/      milik tim, DIBEKUKAN setelah Sprint 0 dengan persetujuan pembimbing: data.py (pemuat kasus tim), PROTOKOL.md
data/              dataset kasus tim (tidak di-commit; lihat data/MANIFEST.json)
models/<nim>/      milik satu anggota — kode model, run.py
results/<nim>/     berkas hasil anggota: pred_val.npy, pred_test.npy, metrics.json
reports/individu/<nim>.md   laporan perorangan (≤ 1200 kata)
reports/tim.md     laporan tim (6 bagian)
AI_LOG.md          catatan pemakaian AI tim
run_all.py         satu perintah: jalankan semua model dan rakit tabel komparasi
```

## Sprint 0: membekukan protokol tim

Penjaga Data \& Evaluasi mengerjakan ini bersama tim, lalu meminta persetujuan pembimbing
lewat *pull request* ke `main`:

1. Unduh dataset dari tautan di kartu *Kasus tim* ke `data/` (folder ini tidak di-commit).
   Isi `data/MANIFEST.json` dengan tautan sumber dan daftar berkas; `src.common.manifest`
   menghitung `data_hash` dari isi berkas itu, sehingga semua anggota memakai data yang sama.
2. Isi `src/protokol/data.py`: fungsi `muat()` mengembalikan `X_train, y_train, X_val, y_val,
   X_test, y_test` memakai split beku dari `src.common.split` (seed 2026). Contoh lengkap
   untuk Fashion-MNIST ada di `src/protokol/contoh_fashion_mnist.py`.
3. Tulis `src/protokol/PROTOKOL.md`: jenis tugas (`klasifikasi` atau `regresi`), metrik utama,
   ukuran split, anggaran komputasi, dan aturan evaluasi data uji (sekali, di sprint terakhir).
4. Jalankan baseline untuk memastikan jalur evaluasi hidup:

   ```bash
   python -m pip install -r requirements.txt
   python -m src.common.baseline --seed 2026
   ```

   Hasilnya di `results/baseline/metrics.json`: batas bawah yang harus dilampaui setiap model.

Setelah *pull request* protokol digabung, `src/protokol/` tidak diubah lagi sampai akhir;
perubahan hanya lewat *pull request* yang disetujui pembimbing.

## Sprint 1 dan seterusnya: model tiap anggota

1. Salin `models/TEMPLATE/` menjadi `models/<nim>/`, isi `run.py` sesuai `models/README.md`.
2. Jalankan tiga seed pada konfigurasi akhir:

   ```bash
   python models/<nim>/run.py --seed 1 && python models/<nim>/run.py --seed 2 && python models/<nim>/run.py --seed 3
   ```

   Setiap run menulis `results/<nim>/metrics.json` lewat `src.common.evaluate`; Local Runner
   memeriksanya (skema `metrik/seed/data_hash`, isi sama dengan HEAD) saat *Periksa artefak*
   ditekan di aplikasi DSWorkbench.
3. Perintah reproduksi tim (dinilai pada sprint terakhir): `python run_all.py`.

## Reproduksi demo Tim 30

Alur: data meja -> pemotong -> setiap jalur -> tabel komparasi.

1. Ambil kode dan pasang paket:

   ```bash
   git clone https://github.com/fathinahnazzh/capstone-dl-2026-30.git
   cd capstone-dl-2026-30
   pip install -r requirements.txt
   ```

2. Ambil data (tidak ada di Git): unduh `tim30_web-20261123-100451-1bd7.tar`
   dari folder Drive "data capstone", ekstrak, lalu taruh `audio-0001.wav`
   sampai `audio-0033.wav` di `data/audio/`.
3. Cek data (hash harus `af5a352a52c42d82a633df8eae6c1129`):

   ```bash
   python -c "from src.common import manifest, split; print(manifest.data_hash(f'split:{split.SEED_SPLIT}'.encode()))"
   ```

4. Pemotong (bentuk data latih dan validasi):

   ```bash
   python -c "from src.protokol import data; Xtr,ytr,Xva,yva,_,_=data.muat(); print(Xtr.shape, Xva.shape)"
   ```

5. Satu jalur (contoh): `python models/<nim>/run.py --seed 1`
6. Semua jalur dan tabel komparasi (tanpa `--final`):

   ```bash
   python run_all.py
   ```

   Tabel ada di `reports/hasil_komparasi.md`.

## Yang dibakukan untuk semua tim

- Split latih/validasi beku dari data latih dengan seed 2026 (`src/common/split.py`); data uji
  hanya dievaluasi **sekali** oleh Penjaga Data pada sprint terakhir (`--final`).
- Metrik: klasifikasi → akurasi dan macro-F1; regresi → RMSE, MAE, R². Metrik utama ditulis di
  `PROTOKOL.md`. Hasil konfigurasi akhir dilaporkan sebagai rerata ± simpangan baku dari 3 seed.
- Anggaran komputasi ≤ 20 menit pelatihan per run di CPU laptop (atau sesuai yang disetujui
  pembimbing untuk kasus tim); catat `--durasi` dan `--perangkat`.
- `data_hash` dihitung dari berkas di `data/MANIFEST.json` dan split; jangan diisi manual.

## Jalur model

| Jalur | Keluarga | Modul |
|---|---|---|
| `cnn` | CNN (1D/2D sesuai data) | 05 |
| `tl` | Transfer learning / fine-tuning model pralatih | 06 |
| `rnn` | RNN → LSTM/GRU | 07–08 |
| `trf` | Transformer encoder | 09 |
| `ae` | Autoencoder → representasi untuk klasifikasi/regresi/anomali | — |

Pembimbing boleh menyesuaikan pilihan jalur dengan sifat data kasus tim. Syarat semua model:
optimizer dengan alasan tertulis, ≥ 1 regularisasi, tuning hyperparameter dengan catatan
pencarian, ≥ 2 ablation, 3 seed pada konfigurasi akhir.

## Purwarupa inferensi (jalur AE)

Tujuan: satu ucapan menjadi angka 0 sampai 9 (atau kelas `lain`). Purwarupa ini mengubah log-mel 64 x 101 (sudah dinormalisasi oleh `src.protokol.data.muat()`) menjadi satu kelas. Belum ada jalur dari suara mikrofon ke log-mel; masukan diambil dari data validasi.

**Jalur terpilih:** autoencoder dua tahap (encoder + kepala klasifikasi; dekoder dibuang saat ekspor), dengan koreksi geser label -2 (audio baris i dipasangkan dengan angka baris i-2).

**Alasan pemilihan (akurasi dan latensi/ukuran):**
- Akurasi: val_acc 0,1799 ± 0,0242 dan macro-F1 0,1727 ± 0,0423 (3 seed, validasi satu penutur P06, n_val 63), di atas pembanding non-DL Random Forest MFCC + delta (0,1111 ± 0,0311) dan tebakan acak (0,091). Akurasi LOO enam penutur 0,1772 ± 0,0630. Perbandingan belum setara penuh: n_val berbeda (63 vs 66) dan jalur lain belum memakai koreksi geser.
- Latensi dan ukuran: median 0,131 ms per contoh (p95 0,163 ms) di CPU laptop dan 6.532,7 KB (1.672.203 parameter), sehingga layak dijalankan di CPU.
- Batas: AE bukan jalur dengan akurasi tertinggi pada seed 1 (Transformer dan TL 0,2121 pada hasil komparasi tanpa geser), akurasinya masih rendah untuk 11 kelas, dan modelnya lebih besar daripada model non-DL.

**Artefak** (`models/123450092/`):
- `artefak/ae.onnx`: model ONNX (masukan `log_mel` berukuran 1 x 6464, keluaran `logit` 11 kelas).
- `artefak/ringkasan.json`: ukuran, latensi, dan pemeriksaan keselarasan dengan model PyTorch.
- `ekspor.py`: melatih ulang (seed 1, geser -2), mengekspor ke ONNX, dan mengukur ukuran dan latensi.
- `inferensi.py`: memuat ONNX dan mencetak prediksi vs label.

**Reproduksi:**

```bash
pip install onnx onnxruntime
python models/123450092/ekspor.py
python models/123450092/inferensi.py
```

**Ukuran dan latensi** (CPU laptop, satu contoh, 200 pengulangan setelah pemanasan; hanya model, tidak termasuk ekstraksi log-mel):

| Ukuran berkas | Parameter | Latensi median | Latensi p95 |
|---|---|---|---|
| 6.532,7 KB | 1.672.203 | 0,131 ms | 0,163 ms |

**Contoh inferensi** (data validasi penutur P06, bukan data uji; lima kelas pertama menurut urutan validasi, tidak dipilih dari yang benar saja):

| No | Indeks val | Penutur | Label | Prediksi | Benar |
|---|---|---|---|---|---|
| 1 | 0 | P06 | dua | lain | tidak |
| 2 | 1 | P06 | delapan | dua | tidak |
| 3 | 2 | P06 | tujuh | lima | tidak |
| 4 | 3 | P06 | enam | enam | ya |
| 5 | 7 | P06 | empat | enam | tidak |

1 dari 5 contoh benar. Ini contoh kecil dan sejalan dengan akurasi validasi sekitar 0,2; bukan ukuran akurasi.

**Batas purwarupa:** validasi hanya satu penutur (P06); geser -2 membuat n_val 63 (bukan 66); data uji tidak dipakai.

**Catatan geser:** arahan kasus menyebut koreksi "geser +2", sedangkan di sini koreksi terbaik adalah -2 menurut definisi kode (audio baris i dipasangkan dengan angka baris i-2), sehingga tandanya mungkin berlawanan dengan istilah pada arahan kasus. Opsi geser tersedia lewat `--geser N` pada `models/123450092/run.py` dan variabel lingkungan `GESER_LABEL` pada `src/protokol/data.py` (bawaan 0, jalur lain tidak berubah).

Lisensi: MIT. Repo ini masuk Galeri Capstone sebagai portofolio setelah semester berakhir.