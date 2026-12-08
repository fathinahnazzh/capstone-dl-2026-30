# Hasil komparasi (dibangkitkan run_all.py)

| NIM | Model | seed | akurasi per penutur (validasi) | val_macro_f1 | test_acc | durasi (s) | perangkat |
|---|---|---:|---:|---:|---:|---:|---|
| baseline | MLP starter | 1 | 0.0909 | 0.0531 | — | 9 | cpu laptop |
| baseline-nondl | Random Forest MFCC | 2026 | 0.0455 | 0.0278 | — | 6 | cpu laptop |
| 123450014 | cnn | 1 | 0.1364 | 0.0586 | — | 33 | cpu laptop |
| 123450072 | trf | 1 | 0.2121 | 0.1560 | — | 23 | cpu laptop |
| 123450089 | tl | 1 | 0.2121 | 0.1879 | — | 81 | cpu laptop |
| 123450092 | ae | 1 | 0.1212 | 0.1176 | — | 27 | cpu laptop |

## Baseline non-DL Sprint 2 (lower bound validasi)

| Model pembanding | Split validasi | Akurasi per penutur (rerata ± SD, 3 seed) | Macro-F1 (rerata ± SD, 3 seed) | Catatan |
|---|---|---:|---:|---|
| Random Forest MFCC + delta/delta-delta | P06, 66 contoh; split beku `src.protokol.data` | 0,1111 ± 0,0311 | 0,0957 ± 0,0296 | Lower bound non-DL; fitur dipilih dari ablation seed 1 |

Detail ablation dan nilai tiap seed: `models/123450014/catatan_baseline.md` dan `results/baseline/metrics.json`.
