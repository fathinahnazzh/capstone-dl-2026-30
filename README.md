# Capstone DL Tim 30: Pengenalan Angka Lisan 0–9

**Kasus:** mengenali angka lisan untuk menyetel kecepatan/durasi alat (PWM kipas 0–255) dengan suara.
**Pertanyaan:** seberapa baik jalur CNN, Transformer, TL, dan AE mengenali 11 kelas (angka 0–9 dan `lain`) dari rekaman meja?

## Data dan protokol
- Sumber: rekaman meja 5 V, sesi 23 Nov 2026 (`web-20261123-100451-1bd7`), 33 potongan audio; 8 partisipan × 60 kondisi = 480 kondisi.
- Label: kolom `angka` di `data/label.csv`, digeser +2 baris dalam penutur yang sama.
- Pemisahan per penutur (seed 2026): 5 latih, 1 validasi, 2 uji.
- Praproses: 16 kHz mono, high-pass 80 Hz, jendela 1 detik, log-mel 64 x 101.
- Rincian: [PROTOKOL.md](src/protokol/PROTOKOL.md).

## Hasil (validasi, 3 seed, rerata ± sb)
| Jalur | val_acc | macro-F1 |
|---|---|---|
| CNN | 0,1198 ± 0,0325 | 0,0481 ± 0,0195 |
| Transformer | 0,1094 ± 0,0469 | 0,0791 ± 0,0466 |
| TL | 0,1615 ± 0,0325 | 0,1386 ± 0,0280 |
| AE | 0,1042 ± 0,0180 | 0,0974 ± 0,0134 |

Pembanding (1 seed): Random Forest 0,0938; MLP 0,0625. Tabel lengkap: [hasil_komparasi.md](reports/hasil_komparasi.md).

**Batas berlaku:** akurasi masih rendah (tebakan acak 0,091), validasi hanya satu penutur, data uji belum dipakai, dan hasil hanya berlaku untuk rekaman meja ini.

## Cara menjalankan ulang
```bash
git clone https://github.com/fathinahnazzh/capstone-dl-2026-30.git
cd capstone-dl-2026-30
python -m venv .venv && source .venv/bin/activate   # Windows: .\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
# taruh audio-0001.wav s.d. audio-0033.wav di data/audio/ (lihat Reproduksi demo)
python -m pytest -q
python run_all.py --seeds 1 2 3
```

## Anggota
| Nama | NIM | Jalur | Peran |
|---|---|---|---|
| Romauli Oktavia Silaban | 123450014 | CNN | Analis Utama |
| Fathinah Nur Azizah | 123450072 | Transformer | Anggota |
| Lia Hana Ichisasmita | 123450089 | Transfer learning | Penjaga Data & Evaluasi |
| Nadia Faraj Alyafaatin Simbolon | 123450092 | Autoencoder | Reproduksi & Demo |

Purwarupa: [Purwarupa inferensi](#purwarupa-inferensi-jalur-ae) · [Laporan tim](reports/tim.md) · [Pemakaian AI](AI_LOG.md)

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

**Jalur terpilih:** autoencoder dua tahap (encoder + kepala klasifikasi; dekoder dibuang saat ekspor), dilatih di protokol Sprint 2 (koreksi geser +2, audio kontinu, HPF 80 Hz).

**Catatan pemilihan jalur (diperbarui setelah protokol Sprint 2):**
- Akurasi: di protokol baru (3 seed, n_val 64) val_acc 0,1042 ± 0,0180 dan macro-F1 0,0974 ± 0,0134, setara tebakan acak (0,091) perbandingan seluruh jalur di protokol yang sama ada di reports/hasil_komparasi.md. Angka lama 0,1799 ± 0,0242 (geser -2, n_val 63) berasal dari protokol lama dan belum direplikasi di protokol baru.
- Latensi dan ukuran: median 0,259 ms per contoh (p95 0,284 ms, bervariasi antar-run) di CPU laptop dan 6.532,7 KB (1.672.203 parameter).
- Batas: karena akurasinya setara tebakan acak, purwarupa ini menunjukkan alur ekspor ONNX dan inferensi, bukan keunggulan akurasi. Pemilihan jalur purwarupa final menunggu hasil `run_all.py` 3 seed dan keputusan tim.

**Artefak** (`models/123450092/`):
- `artefak/ae.onnx`: model ONNX (masukan `log_mel` berukuran 1 x 6464, keluaran `logit` 11 kelas).
- `artefak/ringkasan.json`: ukuran, latensi, dan pemeriksaan keselarasan dengan model PyTorch.
- `ekspor.py`: melatih ulang (seed 1, protokol bawaan), mengekspor ke ONNX, dan mengukur ukuran dan latensi.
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
| 6.532,7 KB | 1.672.203 | 0,259 ms | 0,284 ms |

**Contoh inferensi** (data validasi penutur P06, bukan data uji; lima kelas pertama menurut urutan validasi, tidak dipilih dari yang benar saja):

| No | Indeks val | Penutur | Label | Prediksi | Benar |
|---|---|---|---|---|---|
| 1 | 0 | P06 | tujuh | lain | tidak |
| 2 | 1 | P06 | lain | lain | ya |
| 3 | 2 | P06 | enam | dua | tidak |
| 4 | 4 | P06 | delapan | nol | tidak |
| 5 | 6 | P06 | empat | lain | tidak |

1 dari 5 contoh benar. Ini contoh kecil dan sejalan dengan akurasi validasi sekitar 0,1; bukan ukuran akurasi.

**Batas purwarupa:** validasi hanya satu penutur (P06); n_val 64 setelah 17 kondisi dibuang pada protokol baru; data uji tidak dipakai.

**Catatan geser:** protokol Sprint 2 sudah menerapkan koreksi geser +2 pada `src.protokol.data`. Temuan lama bahwa geser -2 terbaik (0,1799) berasal dari protokol sebelum audio dibuat kontinu dan belum direplikasi. Opsi geser tersedia lewat `--geser N` pada `models/123450092/run.py`.

Lisensi: MIT. Repo ini masuk Galeri Capstone sebagai portofolio setelah semester berakhir.