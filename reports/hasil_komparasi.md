# Hasil komparasi (dibangkitkan run_all.py)

| NIM | Model | seed | akurasi per penutur (validasi) | val_macro_f1 | test_acc | durasi (s) | perangkat |
|---|---|---:|---:|---:|---:|---:|---|
| baseline | MLP starter | 1 | 0.0909 | 0.0531 | — | 9 | cpu laptop |
| baseline-nondl | Random Forest MFCC | 2026 | 0.0455 | 0.0278 | — | 6 | cpu laptop |
| 123450014 | cnn | 1 | 0.1364 | 0.0586 | — | 33 | cpu laptop |
| 123450072 | trf | 1 | 0.2121 | 0.1560 | — | 23 | cpu laptop |
| 123450089 | tl | 1 | 0.2121 | 0.1879 | — | 81 | cpu laptop |
| 123450092 | ae | 1 | 0.1212 | 0.1176 | — | 27 | cpu laptop |
