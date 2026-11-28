"""run.py jalur autoencoder (ae) - Tim 30, pengenalan angka lisan 0-9 dan lain.

    python models/123450092/run.py --seed 1 [--final]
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

NIM = Path(__file__).resolve().parent.name     # nama folder = NIM
JALUR = "ae"                                   # cnn | tl | rnn | trf | ae


def latih_dan_prediksi(seed: int, final: bool) -> tuple[np.ndarray, np.ndarray | None]:
    """Autoencoder: encoder dilatih dulu untuk membangun ulang input, lalu dilatih lagi untuk klasifikasi."""
    import torch

    torch.manual_seed(seed)
    np.random.seed(seed)
    Xtr, ytr, Xva, _, Xte, _ = data.muat()
    # ---- MODEL: autoencoder dua tahap ----
    def ke_tensor(X):
        return torch.tensor(np.asarray(X, dtype=np.float32)).reshape(len(X), -1)
    X, y = ke_tensor(Xtr), torch.tensor(np.asarray(ytr)).long()

    nn, F = torch.nn, torch.nn.functional
    n_kelas = 11                                             # angka 0-9 dan lain (sesuai PROTOKOL)
    d_in, d_lat = X.shape[1], 64
    enc = nn.Sequential(nn.Linear(d_in, 256), nn.ReLU(), nn.Linear(256, d_lat))
    dec = nn.Sequential(nn.Linear(d_lat, 256), nn.ReLU(), nn.Linear(256, d_in))
    kepala = nn.Linear(d_lat, n_kelas)

    # Tahap 1: latih autoencoder untuk membangun ulang input (tanpa label)
    opt = torch.optim.Adam(list(enc.parameters()) + list(dec.parameters()), lr=1e-3)  # Adam: konvergen cepat pada data kecil
    for _ in range(40):
        perm = torch.randperm(len(X))
        for i in range(0, len(X), 64):
            b = X[perm[i:i + 64]]
            opt.zero_grad()
            F.mse_loss(dec(enc(b)), b).backward()
            opt.step()

    # Tahap 2: tambah lapisan klasifikasi di atas encoder, lalu latih dengan label
    opt = torch.optim.Adam(list(enc.parameters()) + list(kepala.parameters()), lr=1e-3)
    for _ in range(40):
        perm = torch.randperm(len(X))
        for i in range(0, len(X), 64):
            idx = perm[i:i + 64]
            opt.zero_grad()
            F.cross_entropy(kepala(enc(X[idx])), y[idx]).backward()
            opt.step()

    enc.eval()
    kepala.eval()
    with torch.no_grad():
        pred_val = kepala(enc(ke_tensor(Xva))).argmax(1).numpy()
        pred_test = kepala(enc(ke_tensor(Xte))).argmax(1).numpy() if final and Xte is not None else None
    return pred_val, pred_test


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--final", action="store_true", help="sprint terakhir: evaluasi data uji sekali")
    ap.add_argument("--perangkat", default="cpu laptop")
    a = ap.parse_args()
    t0 = time.time()
    pred_val, pred_test = latih_dan_prediksi(a.seed, a.final)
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
