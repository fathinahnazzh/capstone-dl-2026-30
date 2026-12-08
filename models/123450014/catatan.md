# Catatan CNN — NIM 123450014

## Protokol dan batas eksperimen

Memakai `src.protokol.data.muat()` apa adanya; split beku per penutur (seed 2026), tanpa mengambil data ulang dan tanpa `--final`. Data sumber tidak disentuh. Hash MANIFEST yang dihitung dengan `split:2026` adalah `af5a352a52c42d82a633df8eae6c1129`. Runner mempertahankan CNN dua blok konvolusi Sprint 1.

G1 mengurutkan kondisi menurut urutan rekaman (baris label untuk tiap penutur), menetapkan target contoh ke label kondisi dua posisi sesudahnya, dan membuang dua kondisi kata terakhir per penutur karena tidak memiliki pasangan +2. Kelas `lain` tetap pada targetnya. Validasi tetap memakai label beku dari protokol. F1 menggunakan log-mel, delta dan delta-delta, ditambah time shift hingga lima frame dan noise fitur kecil pada training.

## Ablation (seed 1)

| Varian | Geser label | Fitur/augmentasi | Akurasi validasi per penutur | Macro-F1 validasi | Status |
|---|---|---|---:|---:|---|
| G0F0 | Tidak | Log-mel dasar, tanpa augmentasi | — | — | Belum dijalankan: dependensi tidak tersedia |
| G1F0 | +2 per penutur | Log-mel dasar, tanpa augmentasi | — | — | Belum dijalankan: dependensi tidak tersedia |
| G0F1 | Tidak | Delta/delta-delta + augmentasi | — | — | Belum dijalankan: dependensi tidak tersedia |
| G1F1 | +2 per penutur | Delta/delta-delta + augmentasi | — | — | Belum dijalankan: dependensi tidak tersedia |

**Kesimpulan G0 vs G1:** belum dapat disimpulkan sebelum eksperimen dijalankan di Python environment Workbench.

**Kesimpulan F0 vs F1:** belum dapat disimpulkan sebelum eksperimen dijalankan di Python environment Workbench.

## Konfigurasi akhir (seed 1, 2, 3)

Konfigurasi akhir belum dipilih karena hasil ablation belum tersedia. Setelah empat varian seed 1 selesai, jalankan tiga seed pada varian terbaik dan isi tabel ini dari `metrics.json` masing-masing run.

| Metrik | Seed 1 | Seed 2 | Seed 3 | Rerata ± simpangan baku |
|---|---:|---:|---:|---:|
| Akurasi validasi per penutur | — | — | — | — |
| Macro-F1 validasi | — | — | — | — |

## Reproduksi di environment dengan `requirements.txt`

```powershell
python models/123450014/run.py --seed 1 --variant G0F0 --out results/123450014/ablation/G0F0_seed1.json
python models/123450014/run.py --seed 1 --variant G1F0 --out results/123450014/ablation/G1F0_seed1.json
python models/123450014/run.py --seed 1 --variant G0F1 --out results/123450014/ablation/G0F1_seed1.json
python models/123450014/run.py --seed 1 --variant G1F1 --out results/123450014/ablation/G1F1_seed1.json
```

Sesudah memilih varian terbaik berdasarkan validasi, jalankan dengan `--seed 1`, `--seed 2`, `--seed 3` tanpa `--out` agar `results/123450014/metrics.json` menjadi hasil seed terakhir. Runner tidak menyediakan opsi `--final`.

## Konvensi pelatihan

- Optimizer: Adam, learning rate `1e-3`, weight decay `1e-4`; cocok sebagai titik awal stabil untuk dataset kecil.
- Regularisasi: weight decay, batch normalization, early stopping (patience 6); F1 menambahkan augmentasi waktu dan noise.
- Budget: maksimum 40 epoch, batch 32; waktu aktual harus dicatat setelah dijalankan.
- Pencarian hiperparameter/hasil aktual: belum tercatat, menunggu training di Workbench.
