# Catatan model 123450089

## Alasan optimizer
Menggunakan **AdamW** dengan strategi pelatihan dua tahap (*two-stage transfer learning*):
1. **Tahap 1 — Warm-up Classifier Head (5 epoch, `lr = 1.5e-3`, `weight_decay = 1e-4`):** Melatih lapisan klasifikasi baru terlebih dahulu sementara *backbone* `MobileNetV2` dibekukan agar gradien awal yang besar tidak merusak bobot pralatih.
2. **Tahap 2 — Fine-Tuning Seluruh Lapisan (10 epoch, `lr = 3e-4`, `weight_decay = 1e-4` + `CosineAnnealingLR` menuju `1e-5`):** Menyesuaikan seluruh fitur konvolusi secara halus ke domain spektrogram audio dengan peluruhan laju belajar kosinus agar konvergensi stabil pada dataset berukuran kecil.

## Regularisasi
Untuk mencegah *overfitting* dan *model collapse* pada evaluasi lintas penutur (*cross-speaker*), diterapkan empat teknik regularisasi tanpa memperbesar kapasitas model:
1. **Dropout (`p = 0.35`):** Ditempatkan sebelum lapisan linear akhir pada *classifier head* untuk mengurangi ketergantungan pada fitur spesifik penutur latih.
2. **Weight Decay (`1e-4` pada AdamW):** Membatasi besar bobot parameter selama *warm-up* maupun *fine-tuning*.
3. **SpecAugment & Geser Waktu Acak:** *Frequency masking* (maksimal 6 pita mel), *time masking* (maksimal 10 frame), dan pergeseran waktu acak ($\pm 80\text{ ms}$) saat pelatihan untuk menyimulasikan variasi artikulasi dan derau kipas.
4. **Class-Weighted Cross-Entropy + Label Smoothing (`0.05`):** Menggunakan bobot terbalik akar frekuensi kelas untuk menyeimbangkan kelas minoritas (`lain`) sekaligus melembutkan target probabilitas agar model tidak terlalu percaya diri pada satu kelas mayoritas.

## Pencarian hyperparameter (tabel)
Pencarian dilakukan pada data latih/validasi lintas penutur (`seed = 1`, tanpa menyentuh data uji `--final`):

| Konfigurasi / Eksperimen | Fitur Input (3 Kanal) | Augmentasi & Loss | Jadwal Learning Rate | `val_acc` | `val_macro_f1` |
| :--- | :--- | :--- | :--- | :---: | :---: |
| **Baseline Sprint 1** | Duplikasi `[Log-mel] × 3` | Tanpa aug, CE standar | Head `1e-3` (5 ep) -> FT `2e-4` (10 ep) | 0.196970 | 0.165342 |
| **Kandidat A (F0)** | Duplikasi `[Log-mel] × 3` | Tanpa aug, Weighted CE + LS `0.05` | Head `1.5e-3` (5 ep) -> FT `3e-4` Cosine (10 ep) | 0.151515 | 0.139012 |
| **Kandidat B (F1 — Terpilih)** | `[Log-mel, Delta, Delta-Delta]` | SpecAugment + Time-Shift, Weighted CE + LS `0.05` | Head `1.5e-3` (5 ep) -> FT `3e-4` Cosine (10 ep) | 0.166667 | **0.179461** |

*Catatan pemilihan:* **Kandidat B (`F1`)** dipilih sebagai konfigurasi akhir karena menghasilkan `val_macro_f1` tertinggi (`0.179461`), yang menandakan prediksi lebih merata di seluruh 11 kelas dan tidak terjebak pada satu kelas dominan.

## Ablation (>= 2)

### 1. Pergeseran Label Protokol (`G0` vs `G1`, `seed = 1`)
| Varian | Keterangan | `val_acc` | `val_macro_f1` | Durasi (detik) |
| :--- | :--- | :---: | :---: | :---: |
| **G0** | Label tanpa geser (kondisi sebelum koreksi protokol) | 0.106061 | 0.086625 | 310.6 |
| **G1** | Label dengan geser `+2` (protokol terkoreksi + fitur `F1`) | **0.166667** | **0.179461** | 302.7 |

**Kesimpulan:** Koreksi pergeseran label `+2` wajib diterapkan karena menyelaraskan jendela audio dengan ucapan aktual sehingga `val_macro_f1` meningkat lebih dari dua kali lipat (`0.086625` menjadi `0.179461`).

### 2. Representasi Kanal & Augmentasi (`F0` vs `F1`, `seed = 1`)
| Varian | Keterangan | `val_acc` | `val_macro_f1` | Durasi (detik) |
| :--- | :--- | :---: | :---: | :---: |
| **F0** | 3 kanal duplikasi Log-mel dasar, tanpa augmentasi | 0.151515 | 0.139012 | 289.9 |
| **F1** | `[Log-mel, Delta, Delta-Delta]` + SpecAugment & geser waktu | **0.166667** | **0.179461** | 302.7 |

**Kesimpulan:** Penambahan turunan temporal (`Delta` & `Delta-Delta`) beserta augmentasi spektrogram meningkatkan keragaman prediksi lintas kelas sehingga `val_macro_f1` naik sebesar `+0.040449` dibandingkan representasi dasar.

## Hasil 3 seed konfigurasi akhir
Konfigurasi akhir (**`F1` / `G1`**) dievaluasi pada data primer meja (`data_hash`: `67c00655551f5afaa8ef4530681282ea`, tanpa `--final`, `n_val = 66`, `n_test = 0`):

| Seed | `val_acc` | `val_macro_f1` | Durasi (detik) |
| :---: | :---: | :---: | :---: |
| **1** | 0.166667 | 0.179461 | 302.7 |
| **2** | 0.166667 | 0.111389 | 281.0 |
| **3** | 0.121212 | 0.090729 | 280.1 |
| **Rerata ± Simpangan Baku** | **0.151515 ± 0.021428** | **0.127193 ± 0.037892** | **287.9 ± 10.4** |

**Batas Data (Sprint 1 apa adanya):** Dataset tim hanya mencakup 8 partisipan (5 latih, 1 validasi, 2 uji) dengan 60 kondisi per partisipan sehingga perbedaan karakteristik vokal dan jarak mikrofon antar penutur membatasi akurasi validasi *cross-speaker* di kisaran `15.15% ± 2.14%` (di atas tebakan acak 11 kelas `9.09%`, namun belum cukup untuk generalisasi tinggi tanpa tambahan variasi penutur baru).