"""Satu perintah reproduksi tim.

    python run_all.py [--seeds 1 2 3] [--final] [--hanya <nim> ...]

Menjalankan baseline dosen dan ``models/<nim>/run.py`` setiap anggota untuk tiap seed, lalu
merakit ``reports/hasil_komparasi.md`` dari ``results/*/metrics.json`` (hanya seed terakhir
yang tersimpan di metrics.json; sebaran antar-seed dicatat dari keluaran tiap run).
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np

AKAR = Path(__file__).resolve().parent


def jalankan(perintah: list[str]) -> None:
    print("$", " ".join(perintah), flush=True)
    env = os.environ.copy()
    env["PYTHONIOENCODING"] = "utf-8"
    subprocess.run(perintah, check=True, cwd=AKAR, env=env)


def catat_akurasi_penutur(nim: str) -> dict:
    """Tambahkan metrik utama per penutur validasi ke hasil evaluator baku."""
    from src.protokol import data

    _, _, _, y_val, _, _ = data.muat()
    _, grup_val, _ = data.penutur()
    pred = np.asarray(np.load(AKAR / "results" / nim / "pred_val.npy")).astype(np.int64)
    if len(pred) != len(y_val) or len(grup_val) != len(y_val):
        raise ValueError(f"{nim}: jumlah prediksi/penutur tidak sama dengan validasi")
    skor = {}
    grup_val = np.asarray(grup_val).astype(str)
    for penutur in sorted(set(grup_val)):
        mask = grup_val == penutur
        skor[penutur] = float(np.mean(np.asarray(y_val)[mask] == pred[mask]))
    path = AKAR / "results" / nim / "metrics.json"
    hasil = json.loads(path.read_text("utf-8"))
    hasil["metrik"]["val_acc_per_penutur"] = round(float(np.mean(list(skor.values()))), 6)
    for penutur, nilai in skor.items():
        hasil["metrik"][f"val_acc_{penutur}"] = round(nilai, 6)
    path.write_text(json.dumps(hasil, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return hasil


def baca_hasil_valid(nim: str, hash_data: str) -> dict:
    path = AKAR / "results" / nim / "metrics.json"
    if not path.exists():
        raise FileNotFoundError(f"hasil {nim} tidak ditemukan: {path}")
    hasil = json.loads(path.read_text("utf-8"))
    if hasil.get("data_hash") != hash_data:
        raise ValueError(f"{nim}: data_hash {hasil.get('data_hash')} tidak cocok dengan MANIFEST ({hash_data})")
    if not isinstance(hasil.get("metrik"), dict) or "val_acc" not in hasil["metrik"]:
        raise ValueError(f"{nim}: skema metrik validasi tidak lengkap")
    return hasil


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="+", default=[1, 2, 3])
    ap.add_argument("--final", action="store_true")
    ap.add_argument("--hanya", nargs="*", default=None, help="NIM tertentu saja")
    ap.add_argument("--tanpa-baseline", action="store_true")
    a = ap.parse_args()

    if not a.tanpa_baseline:
        jalankan([sys.executable, "-m", "src.common.baseline", "--seed", str(a.seeds[0])])
        jalankan([sys.executable, "-m", "src.protokol.baseline", "--seed", "2026", "--nim", "baseline-nondl"])
        for nim in ("baseline", "baseline-nondl"):
            catat_akurasi_penutur(nim)
    from src.common import manifest, split
    hash_data = manifest.data_hash(f"split:{split.SEED_SPLIT}".encode())
    anggota = sorted(p for p in (AKAR / "models").iterdir() if p.is_dir() and (p / "run.py").exists()
                     and p.name != "TEMPLATE" and (a.hanya is None or p.name in a.hanya))
    ringkas: dict[str, list[dict]] = {}
    for m in anggota:
        for s in a.seeds:
            perintah = [sys.executable, str(m / "run.py"), "--seed", str(s)]
            if a.final and s == a.seeds[-1]:
                perintah.append("--final")
            jalankan(perintah)
            catat_akurasi_penutur(m.name)
            hasil = baca_hasil_valid(m.name, hash_data)
            ringkas.setdefault(m.name, []).append(hasil)

    baris = ["| NIM | Model | seed | akurasi per penutur (validasi) | val_macro_f1 | test_acc | durasi (s) | perangkat |", "|---|---|---:|---:|---:|---:|---:|---|"]
    for nim, nama in [("baseline", "MLP starter"), ("baseline-nondl", "Random Forest MFCC")]:
        try:
            h = baca_hasil_valid(nim, hash_data)
        except FileNotFoundError:
            continue
        mt = h["metrik"]
        val_utama = mt.get("val_acc_per_penutur", mt["val_acc"])
        baris.append(f"| {nim} | {nama} | {h['seed']} | {val_utama:.4f} | {mt.get('val_macro_f1', float('nan')):.4f} | — | {h.get('durasi_detik', 0):.0f} | {h.get('perangkat', '')} |")
    for nim, daftar in ringkas.items():
        for h in daftar:
            mt = h["metrik"]
            val_utama = mt.get("val_acc_per_penutur", mt["val_acc"])
            test_acc = mt.get("test_acc")
            test_str = f"{test_acc:.4f}" if test_acc is not None and np.isfinite(test_acc) else "—"
            baris.append(f"| {nim} | {h.get('model', '')} | {h['seed']} | {val_utama:.4f} | {mt['val_macro_f1']:.4f} | "
                         f"{test_str} | {h.get('durasi_detik', 0):.0f} | {h.get('perangkat', '')} |")
    (AKAR / "reports").mkdir(exist_ok=True)
    out = AKAR / "reports" / "hasil_komparasi.md"
    out.write_text("# Hasil komparasi (dibangkitkan run_all.py)\n\n" + "\n".join(baris) + "\n", encoding="utf-8")
    print("tabel komparasi ->", out.relative_to(AKAR))


if __name__ == "__main__":
    main()
