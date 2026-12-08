"""CNN 2D ringan untuk data log-mel Tim 30.

Contoh:
  python models/123450014/run.py --seed 1 --variant G0F0
  python models/123450014/run.py --seed 1 --variant G1F1 --out results/123450014/ablation/G1F1.json

G1 menggeser target dua kondisi ke depan per penutur (urutan CSV = urutan waktu),
tanpa mengubah berkas sumber. F1 menambah delta/delta-delta dan augmentasi ringan.
"""
from __future__ import annotations

import argparse
import json
import pathlib
import subprocess
import sys
import time

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.protokol import data  # noqa: E402

NIM = "123450014"


def fitur_f1(X: np.ndarray) -> np.ndarray:
    """Tiga kanal log-mel, delta temporal, dan delta-delta temporal."""
    d1 = np.gradient(X, axis=2).astype(np.float32)
    d2 = np.gradient(d1, axis=2).astype(np.float32)
    return np.stack((X, d1, d2), axis=1).astype(np.float32)


def geser_target(y: np.ndarray, grup: np.ndarray, offset: int = 2) -> tuple[np.ndarray, np.ndarray]:
    """Target kondisi i menjadi label kondisi i+offset bagi penutur yang sama.

    Dua kondisi terakhir tiap penutur tidak dipakai untuk training karena tidak punya
    pasangan +2. Kelas 'lain' dipertahankan karena bukan kondisi kata berlabel layar.
    """
    out = np.asarray(y, dtype=np.int64).copy()
    valid = np.ones(len(out), dtype=bool)
    grup = np.asarray(grup).astype(str)
    for p in sorted(set(grup)):
        idx = np.flatnonzero((grup == p) & (out != 10))
        if len(idx):
            out[idx[:-offset]] = out[idx[offset:]]
            valid[idx[-offset:]] = False
    return out, valid


class CNNModel:
    @staticmethod
    def buat(torch, n_channel: int, n_classes: int):
        nn = torch.nn
        return nn.Sequential(
            nn.Conv2d(n_channel, 16, kernel_size=3, padding=1),
            nn.BatchNorm2d(16), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(16, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32), nn.ReLU(), nn.MaxPool2d(2),
            nn.AdaptiveAvgPool2d((1, 1)), nn.Flatten(), nn.Linear(32, n_classes),
        )


def latih(seed: int, variant: str):
    import torch
    import torch.nn.functional as F

    torch.manual_seed(seed)
    np.random.seed(seed)
    Xtr, ytr, Xva, yva, _, _ = data.muat()
    gtr, gva, _ = data.penutur()
    ytr = np.asarray(ytr, dtype=np.int64)
    yva = np.asarray(yva, dtype=np.int64)
    train_valid = np.ones(len(ytr), dtype=bool)
    use_shift, use_f1 = variant[1] == "1", variant[3] == "1"
    if use_shift:
        ytr, train_valid = geser_target(ytr, gtr)
    if use_f1:
        Xtr, Xva = fitur_f1(Xtr), fitur_f1(Xva)
    else:
        Xtr, Xva = Xtr[:, None], Xva[:, None]

    xt = torch.as_tensor(Xtr[train_valid], dtype=torch.float32)
    yt = torch.as_tensor(ytr[train_valid], dtype=torch.long)
    xv = torch.as_tensor(Xva, dtype=torch.float32)
    model = CNNModel.buat(torch, int(Xtr.shape[1]), int(max(ytr.max(), yva.max())) + 1)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-4)
    best_loss, best_state, wait, best_epoch = float("inf"), None, 0, 0
    batch, patience = 32, 6
    for epoch in range(1, 41):
        model.train()
        order = torch.randperm(len(xt))
        for start in range(0, len(xt), batch):
            ids = order[start:start + batch]
            xb = xt[ids]
            if use_f1:
                # Time translation without wraparound, plus low-level feature noise.
                shift = int(torch.randint(-5, 6, ()).item())
                if shift:
                    xb = torch.roll(xb, shifts=shift, dims=3)
                    if shift > 0:
                        xb[:, :, :, :shift] = 0
                    else:
                        xb[:, :, :, shift:] = 0
                xb = xb + 0.015 * torch.randn_like(xb)
            opt.zero_grad()
            loss = F.cross_entropy(model(xb), yt[ids])
            loss.backward()
            opt.step()
        model.eval()
        with torch.no_grad():
            val_loss = float(F.cross_entropy(model(xv), torch.as_tensor(yva)).item())
        if val_loss < best_loss:
            best_loss, best_epoch, wait = val_loss, epoch, 0
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        else:
            wait += 1
            if wait >= patience:
                break
    if best_state is not None:
        model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        pred = model(xv).argmax(dim=1).cpu().numpy()
    return pred.astype(np.int64), best_epoch


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--variant", choices=("G0F0", "G1F0", "G0F1", "G1F1"), default="G1F1")
    ap.add_argument("--out", default=None, help="path metrics terpisah; default results/<nim>/metrics.json")
    ap.add_argument("--perangkat", default="cpu laptop")
    a = ap.parse_args()
    t0 = time.time()
    pred, epoch = latih(a.seed, a.variant)
    durasi = time.time() - t0
    out_pred = ROOT / "results" / NIM / "pred_val.npy"
    out_pred.parent.mkdir(parents=True, exist_ok=True)
    np.save(out_pred, pred)
    out_metrics = pathlib.Path(a.out) if a.out else ROOT / "results" / NIM / "metrics.json"
    if not out_metrics.is_absolute():
        out_metrics = ROOT / out_metrics
    cmd = [sys.executable, "-m", "src.common.evaluate", "--nim", NIM, "--model", "cnn",
           "--seed", str(a.seed), "--pred-val", str(out_pred), "--durasi", f"{durasi:.1f}",
           "--perangkat", a.perangkat, "--out", str(out_metrics)]
    subprocess.run(cmd, check=True, cwd=ROOT)
    # Rerata akurasi per penutur pada split validasi beku.
    _, gv, _ = data.penutur()
    _, _, _, yv, _, _ = data.muat()
    scores = {p: float(np.mean(np.asarray(yv)[np.asarray(gv).astype(str) == p] == pred[np.asarray(gv).astype(str) == p]))
              for p in sorted(set(np.asarray(gv).astype(str)))}
    result = json.loads(out_metrics.read_text(encoding="utf-8"))
    result["metrik"]["val_acc_per_penutur"] = float(np.mean(list(scores.values())))
    for p, value in scores.items():
        result["metrik"][f"val_acc_{p}"] = value
    result["varian"] = a.variant
    result["epoch_terbaik"] = epoch
    result["akurasi_per_penutur"] = scores
    out_metrics.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps({"varian": a.variant, "seed": a.seed, "acc_penutur": result["metrik"]["val_acc_per_penutur"],
                      "macro_f1": result["metrik"]["val_macro_f1"], "durasi_detik": round(durasi, 1)}))


if __name__ == "__main__":
    main()
