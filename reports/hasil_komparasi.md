# Hasil komparasi (dibangkitkan run_all.py)

| NIM | Model | seed | akurasi per penutur (validasi) | val_macro_f1 | test_acc | durasi (s) | perangkat |
|---|---|---:|---:|---:|---:|---:|---|
| baseline | MLP starter | 1 | 0.0625 | 0.0426 | — | 5 | cpu laptop |
| baseline-nondl | Random Forest MFCC | 2026 | 0.0938 | 0.0823 | — | 3 | cpu laptop |
| 123450014 | cnn | 1 | 0.1562 | 0.0700 | — | 24 | cpu laptop |
| 123450014 | cnn | 2 | 0.0938 | 0.0417 | — | 18 | cpu laptop |
| 123450014 | cnn | 3 | 0.1094 | 0.0327 | — | 29 | cpu laptop |
| 123450072 | trf | 1 | 0.0625 | 0.0280 | — | 20 | cpu laptop |
| 123450072 | trf | 2 | 0.1094 | 0.0898 | — | 28 | cpu laptop |
| 123450072 | trf | 3 | 0.1562 | 0.1194 | — | 29 | cpu laptop |
| 123450089 | tl | 1 | 0.1250 | 0.1064 | — | 108 | cpu laptop |
| 123450089 | tl | 2 | 0.1875 | 0.1526 | — | 102 | cpu laptop |
| 123450089 | tl | 3 | 0.1719 | 0.1569 | — | 126 | cpu laptop |
| 123450092 | ae | 1 | 0.1250 | 0.1120 | — | 29 | cpu laptop |
| 123450092 | ae | 2 | 0.0938 | 0.0855 | — | 21 | cpu laptop |
| 123450092 | ae | 3 | 0.0938 | 0.0948 | — | 21 | cpu laptop |

## Ringkasan rerata ± sb (dihitung dari tabel di atas, ddof=1)

| NIM | Model | jumlah seed | val_acc | val_macro_f1 |
|---|---|---:|---:|---:|
| baseline | MLP starter | 1 | 0.0625 (1 seed, sb tidak tersedia) | 0.0426 (1 seed, sb tidak tersedia) |
| baseline-nondl | Random Forest MFCC | 1 | 0.0938 (1 seed, sb tidak tersedia) | 0.0823 (1 seed, sb tidak tersedia) |
| 123450014 | cnn | 3 | 0.1198 ± 0.0325 | 0.0481 ± 0.0195 |
| 123450072 | trf | 3 | 0.1094 ± 0.0469 | 0.0791 ± 0.0466 |
| 123450089 | tl | 3 | 0.1615 ± 0.0325 | 0.1386 ± 0.0280 |
| 123450092 | ae | 3 | 0.1042 ± 0.0180 | 0.0974 ± 0.0134 |

Nilai dihitung dari angka 4 desimal pada tabel; tebakan acak untuk 11 kelas sekitar 0,091. Tanpa `--final` (data uji tidak disentuh).
