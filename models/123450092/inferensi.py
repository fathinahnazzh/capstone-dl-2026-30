"""inferensi.py jalur autoencoder (ae) - Tim 30: memuat ae.onnx lalu menampilkan prediksi vs label
pada contoh data VALIDASI (bukan data uji).

    python models/123450092/inferensi.py [--n 5] [--geser N]

Tanpa --geser, protokol bawaan src/protokol/data.py berlaku (geser +2, audio kontinu, HPF 80 Hz);
opsi ini harus sama dengan yang dipakai saat ekspor.

Aturan pemilihan contoh (tetap, tanpa memilih yang benar saja): n contoh pertama dengan kelas
berbeda menurut urutan data validasi. Masukan adalah log-mel 64 x 101 yang sudah dinormalisasi
oleh src.protokol.data.muat(), diratakan menjadi 6464 nilai.
"""
from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path

import numpy as np

AKAR = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(AKAR))
BERKAS = Path(__file__).resolve().parent / "artefak" / "ae.onnx"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=5, help="jumlah contoh (3 sampai 5)")
    # lama: ap.add_argument("--geser", type=int, default=-2, help="harus sama dengan geser saat ekspor")
    ap.add_argument("--geser", type=int, default=None,
                    help="harus sama dengan saat ekspor; tanpa opsi = protokol bawaan")  # sprint 2
    a = ap.parse_args()

    # lama: os.environ["GESER_LABEL"] = str(a.geser)
    if a.geser is not None:  # sprint 2: tanpa --geser, jangan mematikan koreksi protokol bawaan
        os.environ["GESER_LABEL"] = str(a.geser)  # harus sebelum src.protokol.data di-import
    from src.protokol import data  # noqa: E402
    import onnxruntime as ort  # noqa: E402

    _, _, Xva, yva, _, _ = data.muat()
    _, g_va, _ = data.penutur()
    sess = ort.InferenceSession(str(BERKAS), providers=["CPUExecutionProvider"])

    pilih, terlihat = [], set()
    for i, lab in enumerate(np.asarray(yva)):
        if int(lab) not in terlihat:
            terlihat.add(int(lab))
            pilih.append(i)
        if len(pilih) == a.n:
            break

    geser_txt = a.geser if a.geser is not None else "bawaan protokol"  # sprint 2
    # lama: print(f"Model: {BERKAS.name}, geser {a.geser}, data validasi n={len(yva)} (bukan data uji)")
    print(f"Model: {BERKAS.name}, geser {geser_txt}, data validasi n={len(yva)} (bukan data uji)")
    print()
    print("| No | Indeks val | Penutur | Label | Prediksi | Benar | Latensi (ms) |")
    print("|---|---|---|---|---|---|---|")
    benar = 0
    for no, i in enumerate(pilih, 1):
        x = np.asarray(Xva[i], dtype=np.float32).reshape(1, -1)
        t0 = time.perf_counter()
        logit = sess.run(None, {"log_mel": x})[0]
        ms = (time.perf_counter() - t0) * 1000.0
        p = int(logit.argmax(1)[0])
        ok = p == int(yva[i])
        benar += ok
        print(f"| {no} | {i} | {g_va[i]} | {data.KATA[int(yva[i])]} | {data.KATA[p]} | {'ya' if ok else 'tidak'} | {ms:.2f} |")
    print()
    print(f"{benar} dari {len(pilih)} contoh benar (contoh kecil, bukan ukuran akurasi).")


if __name__ == "__main__":
    main()