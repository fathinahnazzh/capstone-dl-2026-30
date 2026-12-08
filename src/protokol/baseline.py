"""Pembanding Random Forest atas ringkasan mean/std MFCC untuk protokol Tim 30.

Jalankan smoke test simulasi dengan ``python -m src.protokol.baseline --seed 2026``.
Untuk evaluasi final satu kali pada penutur uji gunakan ``--final`` setelah data primer ada.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
from sklearn.ensemble import RandomForestClassifier

AKAR = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(AKAR))


def _fitur_mfcc(X: np.ndarray, n_koef: int = 13) -> np.ndarray:
    """DCT log-mel menjadi statistik MFCC, opsional bersama delta/delta-delta."""
    X = np.asarray(X, dtype=np.float32)
    if X.ndim == 4 and X.shape[1] == 1:
        X = X[:, 0]
    if X.ndim == 2:
        X = X.reshape(len(X), 64, -1)
    if X.ndim != 3:
        raise ValueError(f"bentuk fitur tidak didukung: {X.shape}")
    if X.shape[1] != 64 and X.shape[2] == 64:
        X = X.transpose(0, 2, 1)
    if X.shape[1] != 64:
        raise ValueError(f"sumbu mel harus berukuran 64: {X.shape}")

    mel = X.shape[1]
    frekuensi = np.arange(mel, dtype=np.float32)
    koefisien = np.arange(n_koef, dtype=np.float32)[:, None]
    dct = np.cos(np.pi / mel * (frekuensi + 0.5) * koefisien)
    dct[0] *= np.sqrt(1 / mel)
    dct[1:] *= np.sqrt(2 / mel)
    mfcc = np.einsum("km,nmt->nkt", dct, X, optimize=True)
    return np.concatenate([mfcc.mean(axis=2), mfcc.std(axis=2)], axis=1)


def _fitur_mfcc_delta(X: np.ndarray, n_koef: int = 13) -> np.ndarray:
    """MFCC mean/std ditambah statistik delta dan delta-delta temporal."""
    X = np.asarray(X, dtype=np.float32)
    if X.ndim == 4 and X.shape[1] == 1:
        X = X[:, 0]
    if X.ndim == 2:
        X = X.reshape(len(X), 64, -1)
    if X.ndim != 3:
        raise ValueError(f"bentuk fitur tidak didukung: {X.shape}")
    if X.shape[1] != 64 and X.shape[2] == 64:
        X = X.transpose(0, 2, 1)
    if X.shape[1] != 64:
        raise ValueError(f"sumbu mel harus berukuran 64: {X.shape}")

    mel = X.shape[1]
    frekuensi = np.arange(mel, dtype=np.float32)
    koefisien = np.arange(n_koef, dtype=np.float32)[:, None]
    dct = np.cos(np.pi / mel * (frekuensi + 0.5) * koefisien)
    dct[0] *= np.sqrt(1 / mel)
    dct[1:] *= np.sqrt(2 / mel)
    mfcc = np.einsum("km,nmt->nkt", dct, X, optimize=True)
    delta = np.gradient(mfcc, axis=2)
    delta2 = np.gradient(delta, axis=2)
    return np.concatenate([a.mean(axis=2) for a in (mfcc, delta, delta2)] +
                          [a.std(axis=2) for a in (mfcc, delta, delta2)], axis=1)


def _akurasi_per_penutur(y: np.ndarray, pred: np.ndarray, penutur: np.ndarray) -> dict[str, float]:
    skor = {}
    for nama in sorted(set(np.asarray(penutur).astype(str))):
        mask = np.asarray(penutur).astype(str) == nama
        skor[nama] = float(np.mean(np.asarray(y)[mask] == np.asarray(pred)[mask]))
    return skor


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--final", action="store_true", help="evaluasi penutur uji satu kali")
    ap.add_argument("--perangkat", default="cpu laptop")
    ap.add_argument("--nim", default="baseline", help="gunakan baseline-sim untuk smoke run simulasi")
    ap.add_argument("--fitur", choices=("mfcc", "mfcc-delta"), default="mfcc",
                    help="mfcc: mean/std; mfcc-delta: tambah delta/delta-delta mean/std")
    ap.add_argument("--out", default=None, help="path metrics output selain results/<nim>/metrics.json")
    a = ap.parse_args()

    from src.protokol import data

    t0 = time.time()
    Xtr, ytr, Xva, yva, Xte, yte = data.muat()
    ekstrak = _fitur_mfcc if a.fitur == "mfcc" else _fitur_mfcc_delta
    Xtr = ekstrak(Xtr)
    Xva = ekstrak(Xva)
    Xte = ekstrak(Xte) if Xte is not None else None
    model = RandomForestClassifier(n_estimators=300, class_weight="balanced",
                                   random_state=a.seed, n_jobs=-1)
    model.fit(Xtr, np.asarray(ytr, dtype=np.int64))
    pred_val = model.predict(Xva)
    hasil_dir = AKAR / "results" / a.nim
    hasil_dir.mkdir(parents=True, exist_ok=True)
    path_val = hasil_dir / "pred_val.npy"
    np.save(path_val, pred_val.astype(np.int64))

    perintah = [sys.executable, "-m", "src.common.evaluate", "--nim", a.nim,
                "--model", "random_forest_mfcc_mean_std", "--seed", str(a.seed), "--pred-val", str(path_val),
                "--durasi", f"{time.time() - t0:.1f}", "--perangkat", a.perangkat]
    if a.out:
        perintah += ["--out", str(Path(a.out) if Path(a.out).is_absolute() else AKAR / a.out)]
    if a.fitur == "mfcc-delta":
        perintah[perintah.index("random_forest_mfcc_mean_std")] = "random_forest_mfcc_delta_delta_stats"
    if a.final:
        if Xte is None or yte is None:
            raise ValueError("--final memerlukan data uji dari src.protokol.data.muat().")
        pred_test = model.predict(Xte)
        path_test = hasil_dir / "pred_test.npy"
        np.save(path_test, pred_test.astype(np.int64))
        perintah += ["--pred-test", str(path_test)]
    env = os.environ.copy()
    env["PYTHONIOENCODING"] = "utf-8"
    subprocess.run(perintah, check=True, cwd=AKAR, env=env)

    if hasattr(data, "penutur"):
        _, grup_val, _ = data.penutur()
        akurasi_val = _akurasi_per_penutur(np.asarray(yva), pred_val, grup_val)
        path_metrics = Path(a.out) if a.out else hasil_dir / "metrics.json"
        if not path_metrics.is_absolute():
            path_metrics = AKAR / path_metrics
        hasil = json.loads(path_metrics.read_text("utf-8"))
        hasil["metrik"]["val_acc_per_penutur"] = round(float(np.mean(list(akurasi_val.values()))), 6)
        for nama, nilai in akurasi_val.items():
            hasil["metrik"][f"val_acc_{nama}"] = round(nilai, 6)
        path_metrics.write_text(json.dumps(hasil, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    if a.final and hasattr(data, "penutur"):
        _, _, grup_test = data.penutur()
        akurasi = _akurasi_per_penutur(np.asarray(yte), pred_test, grup_test)
        path_metrics = Path(a.out) if a.out else hasil_dir / "metrics.json"
        if not path_metrics.is_absolute():
            path_metrics = AKAR / path_metrics
        hasil = json.loads(path_metrics.read_text("utf-8"))
        hasil["metrik"]["test_acc_per_penutur"] = float(np.mean(list(akurasi.values())))
        for nama, nilai in akurasi.items():
            hasil["metrik"][f"test_acc_{nama}"] = nilai
        path_metrics.write_text(json.dumps(hasil, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        print("Akurasi per penutur uji:", json.dumps(akurasi, ensure_ascii=False))


if __name__ == "__main__":
    main()
