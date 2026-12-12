# AI_LOG — 30

Satu baris per pemakaian AI yang bermakna (ChatGPT, Claude, Copilot, Bravais, dan sejenisnya).
Ringkas dan jujur; transkrip penuh tidak diminta. Yang dinilai bukan "pakai AI atau tidak",
melainkan "mengerti atau tidak" — isi kolom terakhir dengan apa yang Anda ubah dari keluarannya.



| Tanggal | Siapa (NIM) | Alat | Untuk apa | Apa yang diubah dari keluaran |
| :---- | :---- | :---- | :---- | :---- |
| 2026-11 (awal)  | 123450072 | Claude | Menulis run.py jalur Transformer (patch waktu log-mel, AdamW, cosine) dan langkah git untuk Sprint 1 | Menempel kodenya ke repo lewat GitHub dan menjalankannya sendiri. Kode awal tidak bisa jalan karena data.py tim kosong, jadi diuji dulu dengan data tiruan buatan sendiri.  |
| 2026-11-24  | 123450072 | Claude | Mendiagnosis error git (branch salah, path folder data, hasil ekstrak .tar) dan membaca BACA.txt rekaman web  | Dikoreksi dengan menunjukkan path asli dan isi folder, lalu menjalankan ulang perintahnya. |
| 2026-11-25  | 123450072 | Claude | Menulis draf data.py (resample 48 ke 16 kHz, log-mel 64 pita, split per partisipan, penutur()) dan skrip pembuat MANIFEST.json | Draf tidak diuji Claude. Saya jalankan sendiri dan melaporkan 250 kondisi terbuang, lalu memperbaiki audio\_index dan label. Versi akhir di main berbeda dari draf (ada GESER\_LABEL dari tim). |
| 2026-11-28  | 123450072 | Claude | Merapikan konflik merge di cabang anggota lain dan membaca metrics.json baseline vs Random Forest | Tidak memakai saran memilih satu sisi untuk semua berkas. Saya memeriksa hash dan isi tiap metrics.json dulu. |
| 2026-11 s.d. 12-12  | 123450072 | Claude |  Menyusun catatan.md sesuai template, teks Log Sprint 1, dan PDF panduan kendala run.py untuk teman | Angka tabel dan bagian hasil saya kosongkan lalu isi dari metrics.json sendiri. |
| 2026-12 (Sprint 2\)  | 123450072 | Claude |  Menulis run.py Sprint 2 (flag ablation, LOO, 3 seed, agregat) dan rencana kerja tugas tim | Kode tidak diuji Claude karena torch tidak terpasang di sandbox. Saya jalankan sendiri dan ablation A0 sampai A2 ada di results/. |
| 2026-12-04  | 123450092 | Claude	 | Memahami isi kartu tugas dan menyusun komentar bukti untuk kartu 10, 17, dan 18 (hasil run, PR 14, tautan) | Angka saya cek ke metrics.json dan commit PR sendiri, tautan diganti milik saya. Saran awal soal nomor kartu di deskripsi PR keliru, lalu saya koreksi setelah melihat kartu 18\. |
| 2026-12-06 s.d. 12-08 | 123450092 | Claude	 | Menulis perubahan run.py jalur AE (augmentasi, validasi LOO, opsi \--geser), opsi GESER\_LABEL di data.py, serta merapikan catatan.md dan komentar kartu 22 | Kode saya jalankan sendiri karena Claude tidak bisa menjalankannya. Dugaan Claude bahwa masukan belum dinormalisasi salah setelah saya cek. Run geser \-2 sempat gagal (n\_val 63 vs 66), lalu diperbaiki lewat GESER\_LABEL (bawaan 0, hasil lama tetap 0,1212). Angka saya catat dari keluaran terminal. |
| 2026-12-11 s.d. 12-12 | 123450092 | Claude	 | Menulis ekspor.py dan inferensi.py (ONNX, ukuran, latensi), serta draf bagian README dan lampiran tim.md untuk kartu 26 | Saya jalankan sendiri dan memakai angka dari keluaran saya (6.532,7 KB; 0,131 ms). Isi README sempat tertukar dan saya perbaiki. Alasan pemilihan saya tulis apa adanya, termasuk bahwa AE bukan jalur paling akurat. |
| 2026-12-12 | 123450092 | Claude	 | Memeriksa repo untuk kartu 25 dan 27 (data\_hash, cabang, run\_all.py) dan menyusun pesan ke anggota tim | Temuan saya cocokkan dengan keluaran terminal sendiri sebelum dilaporkan ke tim. |
| 2026-11-26 | 123450089 | Gemini | Menulis `run.py` jalur Transfer Learning (`MobileNetV2` 2 tahap: *warm-up head* dan *fine-tuning* seluruh lapisan dengan AdamW \+ CosineAnnealingLR) dan draf `catatan.md` Sprint 1   | Draf awal memaikai 3 kanal duplikasi Log-mel dan cross-entropy standar. Saya menjalan sendiri lalu mengganti input menjadi 3 kanal \[Log-mel, Delta, Delta-Delta\] |
| 2026-12-10 | 123450089 | Gemini | Merancang eksperimen hyperparameter (F0 vs F1), ablation pergeseran serta evaluasi 3 seeed  | Menjalankan seluruh pelaithan secara lokal (seed \= 1, 2, 3). Dan mencocokan data\_hash |
| 2026-12-12 | 123450089 | Gemini | Menulis pembaruan protokol sprint 2 dan dkomentasi [PROTOKOL.md](http://PROTOKOL.md) dan ujji test | Saya jalankan sendiri dan menemukan bug pada penutur(() lalu memperbaikinya dan memverifikasi hingga lulus |
| 2026-11-24 s.d. 11-26 | 123450014 | Claude | Meminta bantuan menyusun draf awal protokol data dan jalur Transformer Sprint 1 | Saya meninjau dan menyesuaikan draf dengan struktur repo serta kondisi data tim. |
| 2026-11-29 | 123450014 | Claude | Meminta bantuan merapikan catatan validasi CNN Sprint 1 dan perbandingan dengan baseline | Saya mencocokkan angka dan isi catatan dengan hasil yang tersimpan di repo |
| 2026-12-09 | 123450014 | GPT | Meminta bantuan merancang sebagian opsi ablation untuk CNN Sprint 2 | Saya meninjau rancangan dan menyesuaikannya dengan protokol data serta kebutuhan eksperimen tim. |
| 2026-12-09 | 123450014 | GPT | Meminta bantuan menyusun kerangka skrip dan catatan baseline non-DL Sprint 2 | Saya meninjau hasil dan dokumentasinya, lalu mencocokkan angka dengan berkas metrik di repo. |

