"""run.py jalur autoencoder (ae) - Tim 30, pengenalan angka lisan 0-9 dan lain.

    python models/123450092/run.py --seed 1 [--final]
    python models/123450092/run.py --seed 1 [--aug ya] [--loo ya] [--geser N]   # sprint 2

Tanpa --geser, protokol bawaan src/protokol/data.py berlaku (geser +2, audio kontinu, HPF 80 Hz).
--geser 0 mematikan seluruh koreksi (protokol Sprint 1); --geser N lain memakai geser N dengan koreksi lain tetap aktif.
"""
from __future__ import annotations

import argparse
import os  # sprint 2: meneruskan GESER_LABEL ke proses anak (src.common.evaluate)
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


# sprint 2: augmentasi log-mel untuk tahap klasifikasi (varian F1)
def augmentasi(b):
    """b: (B, 64*101). Geser waktu (±10 frame), masking frekuensi dan waktu, bising kecil."""
    import torch
    B = b.shape[0]
    m = b.reshape(B, 64, 101).clone()
    for j in range(B):
        mu = m[j].mean()
        m[j] = torch.roll(m[j], int(torch.randint(-10, 11, (1,))), dims=1)
        f0 = int(torch.randint(0, 57, (1,)))
        m[j, f0:f0 + int(torch.randint(0, 8, (1,)))] = mu
        t0 = int(torch.randint(0, 91, (1,)))
        m[j, :, t0:t0 + int(torch.randint(0, 11, (1,)))] = mu
    m = m + 0.05 * m.std() * torch.randn_like(m)
    return m.reshape(B, -1)


# lama: def latih_dan_prediksi(seed: int, final: bool) -> tuple[np.ndarray, np.ndarray | None]:
def latih_dan_prediksi(seed: int, final: bool, aug: bool = False, bagi=None) -> tuple[np.ndarray, np.ndarray | None]:  # sprint 2: tambah aug dan bagi
    """Autoencoder: encoder dilatih dulu untuk membangun ulang input, lalu dilatih lagi untuk klasifikasi."""
    import torch

    torch.manual_seed(seed)
    np.random.seed(seed)
    # lama: Xtr, ytr, Xva, _, Xte, _ = data.muat()
    Xtr, ytr, Xva, _, Xte, _ = data.muat() if bagi is None else bagi  # sprint 2: bagi dipakai oleh LOO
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
            bx = augmentasi(X[idx]) if aug else X[idx]       # sprint 2: augmentasi hanya bila --aug ya
            opt.zero_grad()
            # lama: F.cross_entropy(kepala(enc(X[idx])), y[idx]).backward()
            F.cross_entropy(kepala(enc(bx)), y[idx]).backward()  # sprint 2: pakai bx
            opt.step()

    enc.eval()
    kepala.eval()
    with torch.no_grad():
        pred_val = kepala(enc(ke_tensor(Xva))).argmax(1).numpy()
        pred_test = kepala(enc(ke_tensor(Xte))).argmax(1).numpy() if final and Xte is not None else None
    return pred_val, pred_test


# sprint 2: validasi silang antar penutur (LOO) pada penutur latih + validasi saja (data uji tidak disentuh)
def loo(seed: int, aug: bool = False) -> dict:
    Xtr, ytr, Xva, yva, _, _ = data.muat()
    g_tr, g_va, _ = data.penutur()
    X = np.concatenate([Xtr, Xva])
    y = np.concatenate([ytr, yva])
    g = np.concatenate([g_tr, g_va])
    hasil = {}
    for p in sorted(set(g)):
        m = (g == p)
        pred, _ = latih_dan_prediksi(seed, False, aug, bagi=(X[~m], y[~m], X[m], None, None, None))
        hasil[str(p)] = float((pred == y[m]).mean())
    return hasil


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--final", action="store_true", help="sprint terakhir: evaluasi data uji sekali")
    ap.add_argument("--perangkat", default="cpu laptop")
    ap.add_argument("--aug", choices=["tidak", "ya"], default="tidak",
                    help="ablation sprint 2: augmentasi log-mel pada tahap klasifikasi")  # sprint 2
    ap.add_argument("--loo", choices=["tidak", "ya"], default="tidak",
                    help="ablation sprint 2: validasi silang antar penutur (tidak menulis metrics.json)")  # sprint 2
    # lama: ap.add_argument("--geser", type=int, default=0, help="... 0 = tanpa geser")
    ap.add_argument("--geser", type=int, default=None,
                    help="ablation sprint 2: geser label (baris). Tanpa opsi ini protokol bawaan berlaku "
                         "(geser +2, audio kontinu, HPF 80 Hz); 0 = protokol Sprint 1")  # sprint 2
    a = ap.parse_args()
    # lama: data.GESER = a.geser
    # lama: os.environ["GESER_LABEL"] = str(a.geser)   # (bawaan 0 ini mematikan koreksi protokol baru)
    if a.geser is not None:  # sprint 2: hanya bila diminta; diwarisi proses anak (src.common.evaluate)
        os.environ["GESER_LABEL"] = str(a.geser)
    if a.loo == "ya":  # sprint 2
        t_loo = time.time()
        hasil = loo(a.seed, a.aug == "ya")
        for p, s in hasil.items():
            print(f"{p}: akurasi {s:.4f}")
        skor = np.array(list(hasil.values()))
        print(f"LOO rata-rata akurasi per penutur: {skor.mean():.4f} ± {skor.std(ddof=1):.4f} "
              f"({len(skor)} penutur, durasi {time.time() - t_loo:.1f} s)")
        return
    t0 = time.time()
    # lama: pred_val, pred_test = latih_dan_prediksi(a.seed, a.final)
    pred_val, pred_test = latih_dan_prediksi(a.seed, a.final, a.aug == "ya")  # sprint 2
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