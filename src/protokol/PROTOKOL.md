# Protokol evaluasi tim — Tim 30 (Pengenalan Angka Lisan 0–9)

Diisi Penjaga Data & Evaluasi pada Sprint 0, diperbarui bersama koreksi protokol Sprint 2,
digabung ke `main` lewat *pull request* yang disetujui pembimbing, lalu **dibekukan**.
Perubahan setelah itu hanya lewat *pull request* baru yang disetujui pembimbing.

| Butir | Isi |
|---|---|
| Kasus (dari kartu Kasus tim) | Pengenalan angka lisan 0–9 untuk menyetel kecepatan/durasi alat (PWM kipas 0–255) dengan suara |
| Sumber dataset | Rekaman web meja 5 V Tim 30, sesi 23 Nov 2026 (`tim30/web-20261123-100451-1bd7`, 33 potongan audio 60 detik mono PCM 16 bit pada laju efektif ±47,9 kHz) dan `label.csv` dari sesi komputer meja (`8 partisipan × 60 kondisi = 480 kondisi`), memakai data Sprint 1 apa adanya tanpa pengambilan data ulang |
| Jenis tugas (`TUGAS`) | `klasifikasi` (11 kelas: `nol`, `satu`, `dua`, `tiga`, `empat`, `lima`, `enam`, `tujuh`, `delapan`, `sembilan`, serta kelas `lain` dari potongan tanpa ucapan) |
| Target / label | Kolom `angka` dari `data/label.csv` (`0`–`9`) dengan koreksi pergeseran `+2` baris dalam penutur yang sama, dan kelas `lain` (`10`) |
| Ukuran data latih / validasi / uji | 5 partisipan latih / 1 partisipan validasi / 2 partisipan uji (setelah geser `+2` baris dalam penutur yang sama, 2 baris akhir tiap partisipan dibuang karena tidak memiliki pasangan label; ~315 latih / ~64 validasi / ~128 uji) |
| Cara split | Pemisahan per partisipan (`P01`–`P08`) menggunakan `SEED_SPLIT = 2026` di `src/protokol/data.py` (`N_UJI = 2`, `N_VAL = 1`, sisa latih). Seluruh jendela satu penutur berada pada lipatan yang sama (tidak pernah terbagi antara latih, validasi, dan uji) |
| Metrik utama untuk komparasi | **Akurasi per penutur** (rata-rata akurasi klasifikasi yang dihitung terpisah pada setiap penutur uji), dilengkapi **Macro-F1** pada validasi untuk mendeteksi *collapse* ke satu kelas |
| Praproses yang sama untuk semua model | 1. Penyambungan audio kontinu (`Audio(kontinu=True)`) lintas potongan 60 detik pada sesi yang berurutan; 2. Resample dari laju efektif (~47,9 kHz) ke 16 kHz mono; 3. Penyaringan *high-pass* Butterworth orde-2 pada `80 Hz` untuk meredam dengung kipas 5 V; 4. Buang `1,0` detik pertama tiap kondisi (masa peralihan, `MARGIN = 0,25` detik); 5. Geser indeks label `+2` baris dalam penutur yang sama; 6. Ambil 1 jendela berdurasi `1,0` detik yang dipusatkan pada energi ucapan (dan potongan energi terendah untuk kelas `lain`); 7. Ekstraksi Log-mel 64 pita (`N_FFT=512`, `HOP=160` -> `(64, 101)`); 8. Normalisasi standar ($\mu, \sigma$) dihitung **hanya dari data latih** lalu diterapkan ke validasi dan uji |
| Sakelar ablation sebelum vs sesudah | Bawaan (`koreksi=True` / `PROTOKOL_SPRINT2=1`): memakai seluruh koreksi Sprint 2 (`GESER=+2`, `Audio(kontinu=True)`, filter *high-pass* `80 Hz`). Mode sebelum koreksi (`koreksi=False` atau env `PROTOKOL_SPRINT2=0`): mengembalikan perilaku Sprint 1 (`GESER=0`, `kontinu=False`, tanpa filter) |
| Anggaran komputasi per run | ≤ 20 menit CPU laptop |
| Evaluasi data uji | Sekali, oleh Penjaga Data, pada sprint terakhir (`--final`). Data uji (`--final`) tidak disentuh selama Sprint 1 dan Sprint 2 |
| `data_hash` saat dibekukan | `af5a352a52c42d82a633df8eae6c1129` (lokal tim; target pembekuan server `bee9d36a50600007d006782c8769400e` bila berkas CSV/audio server diperbarui) |

---

## Perubahan Protokol dari Sprint 1 ke Sprint 2

1. **Penyelarasan Indeks Label (`GESER = +2`):**
   * **Sprint 1:** Audio pada baris ke-$i$ dipasangkan langsung dengan `label.csv` baris ke-$i$ (`GESER = 0`), sehingga sebagian besar jendela audio tertinggal 2 kondisi di belakang label pengucapan dan pencocokan label hanya mencapai ~0,39.
   * **Sprint 2:** Audio pada baris ke-$i$ dipasangkan dengan label pada baris ke-$(i + 2)$ **hanya jika masih berasal dari penutur (`partisipan`) yang sama**; pasangan yang melewati batas penutur dibuang agar tidak terjadi kebocoran lintas penutur.
2. **Penyambungan Audio Kontinu (`Audio(kontinu=True)`):**
   * **Sprint 1:** Setiap berkas `.wav` 60 detik diindeks terpisah hanya berdasarkan `t_mulai_host`, sehingga kondisi yang melintasi batas antar berkas rekaman rentan terpotong atau bergeser akibat *jitter* stempel waktu host pada laju efektif ±47,9 kHz.
   * **Sprint 2:** Kelas `Audio(kontinu=True)` menyambungkan ujung sampel berkas yang berurutan secara kontinu saat jeda antar potongan < 2,0 detik sehingga pemotongan `ambil(a, b)` mulus lintas batas berkas.
3. **Filter *High-Pass* `80 Hz` pada Praproses:**
   * **Sprint 1:** Sinyal hasil *resampling* langsung dipotong tanpa penyaringan frekuensi rendah, sehingga dengung mekanik kipas 5 V mendominasi energi RMS dan menggeser pusat jendela ucapan.
   * **Sprint 2:** Ditambahkan filter *high-pass* Butterworth orde-2 pada `80 Hz` sebelum deteksi energi ucapan dan ekstraksi Log-mel 64 pita.
4. **Satu Sakelar Ablation & Pengujian Otomatis (`pytest`):**
   * **Sprint 2:** Menambahkan parameter `muat(koreksi=False)` serta variabel lingkungan `PROTOKOL_SPRINT2=0` agar setiap jalur model dapat menjalankan *ablation* wajib **sebelum vs sesudah koreksi** secara deterministik, disertai suite pengujian `tests/test_protokol.py` untuk menjamin pemisahan penutur bebas kebocoran.

Disetujui pembimbing pada: *(Tautan Pull Request Sprint 2)*