# Pembanding Non-DL / Baseline — Sprint 2 DoD A

## Protokol

Random Forest dilatih pada data Sprint 1 melalui `src.protokol.data.muat()`. Evaluasi memakai split validasi beku yang sama dengan jalur DL: penutur validasi `P06` (66 contoh). Tidak ada pengambilan data baru dan tidak ada pemanggilan `--final`. Hash dari MANIFEST + `split:2026` adalah `af5a352a52c42d82a633df8eae6c1129`.

Pembanding menggunakan 300 pohon, `class_weight="balanced"`, dan Random Forest `random_state` mengikuti seed. Ablation hanya mengubah representasi fitur; pembobotan kelas dan model tetap sama. Statistik dihitung dari MFCC hasil DCT log-mel 64 pita: MFCC dasar memakai mean/std 13 koefisien; varian delta menambahkan mean/std delta dan delta-delta, total 78 fitur.

## Ablation fitur (seed 1)

| Varian | Representasi | Akurasi validasi per penutur | Macro-F1 validasi | Durasi |
|---|---|---:|---:|---:|
| F0 | MFCC mean/std (26 fitur) | 0,060606 | 0,044722 | 3,1 dtk |
| F1 | MFCC + delta + delta-delta mean/std (78 fitur) | 0,075758 | 0,058790 | 3,2 dtk |

**Kesimpulan:** pada seed 1 dan penutur validasi P06, statistik delta/delta-delta menaikkan akurasi 1,52 poin persentase dan macro-F1 1,41 poin persentase; F1 dipilih untuk tiga seed akhir.

## Konfigurasi akhir F1, tiga seed

| Seed | Akurasi | Macro-F1 | Akurasi per penutur (P06) |
|---:|---:|---:|---:|
| 1 | 0,075758 | 0,058790 | 0,075758 |
| 2 | 0,151515 | 0,131214 | 0,151515 |
| 3 | 0,106061 | 0,097156 | 0,106061 |
| **Rerata ± simpangan baku** | **0,111111 ± 0,031133** | **0,095720 ± 0,029584** | **0,111111 ± 0,031133** |

Simpangan baku memakai `ddof=0` atas tiga seed. Metrik tiap seed, hasil ablation, dan ringkasan tersimpan di `results/baseline/metrics.json`; salinan run per seed ada di `results/baseline/seeds/` dan ablation seed 1 di `results/baseline/ablation/`. File `pred_test.npy` yang telah ada tidak digunakan atau diubah.

## Reproduksi

```powershell
python models/123450014/run_baseline_sprint2.py
```

Runner menguji dua fitur pada seed 1, memilih berdasarkan akurasi per penutur (macro-F1 sebagai tie-break), lalu menjalankan seed 1, 2, dan 3. Tidak ada argumen `--final` pada runner Sprint 2 ini.
