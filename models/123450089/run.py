"""Pelatihan & Ablation Jalur Transfer Learning (MobileNetV2) — NIM 123450089.

Penggunaan:
    python models/123450089/run.py --seed 1 --ablation F0
    python models/123450089/run.py --seed 1 --ablation G0
    python models/123450089/run.py --seed 1              # Konfigurasi akhir (F1 / G1)
"""
from __future__ import annotations

import argparse
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

AKAR = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(AKAR))
from src.protokol import data  # noqa: E402  (protokol tim yang dibekukan)

NIM = Path(__file__).resolve().parent.name     # 123450089
JALUR = "tl"                                   # jalur Transfer Learning


def hitung_delta(spek: np.ndarray, lebar: int = 2) -> np.ndarray:
    """Menghitung turunan temporal (delta) sepanjang sumbu waktu (axis=-1)."""
    pad = np.pad(spek, ((0, 0), (0, 0), (lebar, lebar)), mode="edge")
    pembilang = np.zeros_like(spek, dtype=np.float32)
    penyebut = 2.0 * sum(n * n for n in range(1, lebar + 1))
    for n in range(1, lebar + 1):
        pembilang += n * (pad[:, :, lebar + n : lebar + n + spek.shape[-1]] - pad[:, :, lebar - n : lebar - n + spek.shape[-1]])
    return (pembilang / penyebut).astype(np.float32)


def bangun_fitur_3kanal(X: np.ndarray, pakai_delta: bool = True) -> np.ndarray:
    """Mengubah (N, 64, 101) menjadi (N, 3, 64, 101).

    - Jika pakai_delta=False (F0): duplikasi 3 kanal identik (baseline Sprint 1).
    - Jika pakai_delta=True  (F1): [Log-mel, Delta, Delta-Delta] ternormalisasi per kanal.
    """
    X = np.asarray(X, dtype=np.float32)
    if not pakai_delta:
        return np.repeat(X[:, None, :, :], 3, axis=1)

    d1 = hitung_delta(X)
    d2 = hitung_delta(d1)
    # Normalisasi skala delta agar sebanding dengan Log-mel
    d1 = d1 / (np.std(d1) + 1e-6)
    d2 = d2 / (np.std(d2) + 1e-6)
    return np.stack([X, d1, d2], axis=1).astype(np.float32)


def augmentasi_batch(xb, rng: np.random.Generator):
    """SpecAugment ringan (time/freq masking) + geser waktu acak saat pelatihan."""
    import torch

    B, C, F_dim, T_dim = xb.shape
    out = xb.clone()
    for i in range(B):
        # 1. Geser waktu acak maksimal +/- 8 frame (~80 ms)
        shift = int(rng.integers(-8, 9))
        if shift != 0:
            out[i] = torch.roll(out[i], shifts=shift, dims=-1)
        # 2. Frequency masking (1 pita selebar maks 6 mel)
        f_w = int(rng.integers(1, 7))
        f0 = int(rng.integers(0, max(1, F_dim - f_w)))
        out[i, :, f0 : f0 + f_w, :] = 0.0
        # 3. Time masking (1 blok selebar maks 10 frame)
        t_w = int(rng.integers(1, 11))
        t0 = int(rng.integers(0, max(1, T_dim - t_w)))
        out[i, :, :, t0 : t0 + t_w] = 0.0
    return out


def bangun_model_tl(jumlah_kelas: int):
    """Membangun MobileNetV2 pralatih (kapasitas & stride standar agar cepat di CPU)."""
    import torch.nn as nn
    from torchvision.models import MobileNet_V2_Weights, mobilenet_v2

    try:
        model = mobilenet_v2(weights=MobileNet_V2_Weights.IMAGENET1K_V1)
    except Exception:
        model = mobilenet_v2(weights=None)

    in_features = model.classifier[1].in_features
    model.classifier = nn.Sequential(
        nn.Dropout(p=0.35),
        nn.Linear(in_features, jumlah_kelas),
    )
    return model


def latih_dan_prediksi(seed: int, final: bool, ablation: str = "F1") -> tuple[np.ndarray, np.ndarray | None]:
    """Kembalikan (pred_val, pred_test|None) sesuai mode ablation/konfigurasi akhir."""
    import torch
    import torch.nn.functional as F
    from torch.utils.data import DataLoader, TensorDataset

    torch.manual_seed(seed)
    np.random.seed(seed)
    rng = np.random.default_rng(seed)
    perangkat = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    Xtr, ytr, Xva, yva, Xte, _ = data.muat()
    ytr = np.asarray(ytr, dtype=np.int64).copy()
    yva_asli = np.asarray(yva, dtype=np.int64).copy()
    jumlah_kelas = int(max(np.max(ytr), np.max(yva_asli)) + 1)

    # Pengaturan varian ablation
    pakai_delta = ablation != "F0"
    pakai_aug = ablation != "F0"

    if ablation == "G0":
        # Simulasi label tanpa geser +2 (angka 0-9 digeser mundur 2 modulo 10; kelas 'lain'=10 tetap)
        ytr = np.where(ytr < 10, (ytr - 2) % 10, ytr)
        yva_target = np.where(yva_asli < 10, (yva_asli - 2) % 10, yva_asli)
    else:
        yva_target = yva_asli

    X_train_t = torch.tensor(bangun_fitur_3kanal(Xtr, pakai_delta=pakai_delta))
    y_train_t = torch.tensor(ytr, dtype=torch.int64)
    X_val_t = torch.tensor(bangun_fitur_3kanal(Xva, pakai_delta=pakai_delta))

    # Bobot kelas terbalik ringan untuk mencegah model collapse dan menangani kelas 'lain'
    hitung_kelas = np.bincount(ytr, minlength=jumlah_kelas).astype(np.float32)
    bobot_kelas = (hitung_kelas.sum() / (jumlah_kelas * np.maximum(hitung_kelas, 1.0))) ** 0.5
    bobot_kelas_t = torch.tensor(bobot_kelas, dtype=torch.float32, device=perangkat)

    loader_latih = DataLoader(TensorDataset(X_train_t, y_train_t), batch_size=64, shuffle=True)
    model = bangun_model_tl(jumlah_kelas).to(perangkat)

    # Tahap 1: Warm-up classifier head (6 epoch)
    for param in model.features.parameters():
        param.requires_grad = False

    opt_head = torch.optim.AdamW(model.classifier.parameters(), lr=1.5e-3, weight_decay=1e-4)
    for _ in range(5):
        model.train()
        for xb, yb in loader_latih:
            if pakai_aug:
                xb = augmentasi_batch(xb, rng)
            xb, yb = xb.to(perangkat), yb.to(perangkat)
            opt_head.zero_grad()
            loss = F.cross_entropy(model(xb), yb, weight=bobot_kelas_t, label_smoothing=0.05)
            loss.backward()
            opt_head.step()

    # Tahap 2: Fine-tuning seluruh jaringan dengan CosineAnnealingLR (18 epoch)
    for param in model.features.parameters():
        param.requires_grad = True

    opt_ft = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt_ft, T_max=10, eta_min=1e-5)
    best_score = -1.0
    best_state = None

    for _ in range(10):
        model.train()
        for xb, yb in loader_latih:
            if pakai_aug:
                xb = augmentasi_batch(xb, rng)
            xb, yb = xb.to(perangkat), yb.to(perangkat)
            opt_ft.zero_grad()
            loss = F.cross_entropy(model(xb), yb, weight=bobot_kelas_t, label_smoothing=0.05)
            loss.backward()
            opt_ft.step()
        sched.step()

        model.eval()
        with torch.no_grad():
            logits_val = model(X_val_t.to(perangkat))
            pred_v = logits_val.argmax(dim=1).cpu().numpy()
            val_acc = float((pred_v == yva_target).mean())
            # Gabungkan akurasi dan keragaman prediksi agar tidak memilih titik collapse
            n_unik = len(np.unique(pred_v)) / float(jumlah_kelas)
            skor = val_acc + 0.05 * n_unik
            if skor >= best_score:
                best_score = skor
                best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}

    if best_state is not None:
        model.load_state_dict(best_state)

    model.eval()
    with torch.no_grad():
        pred_val = model(X_val_t.to(perangkat)).argmax(dim=1).cpu().numpy()
        pred_test = None
        if final and Xte is not None:
            X_test_t = torch.tensor(bangun_fitur_3kanal(Xte, pakai_delta=pakai_delta))
            pred_test = model(X_test_t.to(perangkat)).argmax(dim=1).cpu().numpy()

    return pred_val, pred_test


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--ablation", choices=["F0", "F1", "G0", "G1"], default="F1",
                    help="Varian ablation: F0 (dasar), F1 (+delta+aug, akhir), G0 (tanpa geser), G1 (geser +2)")
    ap.add_argument("--final", action="store_true", help="sprint terakhir: evaluasi data uji sekali")
    ap.add_argument("--perangkat", default="cpu laptop")
    a = ap.parse_args()

    t0 = time.time()
    pred_val, pred_test = latih_dan_prediksi(a.seed, a.final, ablation=a.ablation)
    durasi = time.time() - t0

    out = AKAR / "results" / NIM
    out.mkdir(parents=True, exist_ok=True)
    np.save(out / "pred_val.npy", np.asarray(pred_val))
    perintah = [sys.executable, "-m", "src.common.evaluate", "--nim", NIM, "--model", JALUR, "--seed", str(a.seed),
                "--pred-val", str(out / "pred_val.npy"), "--durasi", f"{durasi:.1f}", "--perangkat", a.perangkat]
    if pred_test is not None:
        np.save(out / "pred_test.npy", np.asarray(pred_test))
        perintah += ["--pred-test", str(out / "pred_test.npy")]
    subprocess.run(perintah, check=True, cwd=AKAR)


if __name__ == "__main__":
    main()