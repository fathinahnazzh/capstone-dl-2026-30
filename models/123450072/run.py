"""run.py jalur Transformer (trf) - Sprint 2: ablation, LOO, dan 3 seed.

Contoh (dari akar repo, NIM = 123450072):
  # satu varian ablation, satu seed, hasil di results/<nim>/runs/<tag>/
  python models/<nim>/run.py --seed 1 --tag A0-dasar
  python models/<nim>/run.py --seed 1 --tag A1-specaug --specaug
  python models/<nim>/run.py --seed 1 --tag A2-tanpa-pos --nopos
  # validasi silang per penutur (leave-one-speaker-out) pada latih+val
  python models/<nim>/run.py --seed 1 --tag V1-loo --loo
  # konfigurasi akhir, 3 seed (tanpa --tag), lalu rangkuman rerata +- simpangan baku
  python models/<nim>/run.py --seed 1 [opsi konfigurasi akhir]
  python models/<nim>/run.py --agregat

JANGAN memakai --final di Sprint 2 (data uji hanya sekali di sprint terakhir).
"""
from __future__ import annotations

import argparse
import json
import math
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

AKAR = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(AKAR))
from src.protokol import data  # noqa: E402  (protokol tim yang dibekukan)
from src.common.evaluate import akurasi, macro_f1  # noqa: E402

NIM = Path(__file__).resolve().parent.name
JALUR = "trf"
N_MEL = 64


def siapkan(X) -> np.ndarray:
    """Ubah ke (N, T, 64) float32, apa pun urutan sumbunya."""
    X = np.asarray(X, dtype=np.float32)
    if X.ndim == 4:
        X = X[:, 0]
    if X.ndim == 2:
        X = X.reshape(len(X), N_MEL, -1)
    if X.shape[1] == N_MEL and X.shape[2] != N_MEL:
        X = X.transpose(0, 2, 1)
    assert X.shape[2] == N_MEL, f"bentuk masukan tak terduga: {X.shape}"
    return X


def latih_prediksi(Xtr, ytr, Xevs, n_kelas, seed, cfg):
    """Latih satu model; kembalikan (daftar prediksi per Xev, akurasi latih)."""
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    torch.manual_seed(seed)
    np.random.seed(seed)

    mu = Xtr.mean(axis=(0, 1), keepdims=True)           # statistik data latih saja
    sd = Xtr.std(axis=(0, 1), keepdims=True) + 1e-6
    Xtr = (Xtr - mu) / sd
    Xevs = [(X - mu) / sd for X in Xevs]

    T, P = Xtr.shape[1], cfg.patch
    T_pad = int(math.ceil(T / P) * P)
    n_patch = T_pad // P

    class Net(nn.Module):
        def __init__(self):
            super().__init__()
            self.embed = nn.Linear(P * N_MEL, cfg.dmodel)
            self.cls = nn.Parameter(torch.zeros(1, 1, cfg.dmodel))
            self.pos = nn.Parameter(torch.zeros(1, n_patch + 1, cfg.dmodel))
            nn.init.trunc_normal_(self.pos, std=0.02)
            if cfg.nopos:                                # ablation: tanpa positional embedding
                self.pos.data.zero_()
                self.pos.requires_grad_(False)
            lapis = nn.TransformerEncoderLayer(
                d_model=cfg.dmodel, nhead=cfg.head, dim_feedforward=cfg.ff,
                dropout=cfg.dropout, batch_first=True, norm_first=True)
            self.enc = nn.TransformerEncoder(lapis, num_layers=cfg.layer)
            self.norm = nn.LayerNorm(cfg.dmodel)
            self.kepala = nn.Linear(cfg.dmodel, n_kelas)

        def forward(self, x):
            x = F.pad(x, (0, 0, 0, T_pad - x.shape[1]))
            x = x.reshape(x.shape[0], n_patch, P * N_MEL)
            x = self.embed(x)
            x = torch.cat([self.cls.expand(len(x), -1, -1), x], dim=1) + self.pos
            x = self.enc(x)
            return self.kepala(self.norm(x[:, 0]))

    def spec_augment(x):                                 # x: (B, T, 64), sudah ternormalisasi
        x = x.clone()
        for i in range(len(x)):
            f = int(torch.randint(0, cfg.mask_f + 1, (1,)))
            f0 = int(torch.randint(0, N_MEL - f + 1, (1,)))
            x[i, :, f0:f0 + f] = 0.0
            t = int(torch.randint(0, cfg.mask_t + 1, (1,)))
            t0 = int(torch.randint(0, x.shape[1] - t + 1, (1,)))
            x[i, t0:t0 + t, :] = 0.0
        return x

    model = Net()
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.wd)
    langkah = int(math.ceil(len(Xtr) / cfg.batch))
    total, hangat = cfg.epoch * langkah, cfg.warmup * langkah

    def faktor(s):
        if s < hangat:
            return (s + 1) / max(1, hangat)
        return 0.5 * (1 + math.cos(math.pi * (s - hangat) / max(1, total - hangat)))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, faktor)
    Xt, yt = torch.tensor(Xtr), torch.tensor(np.asarray(ytr).astype(np.int64))
    for _ in range(cfg.epoch):
        model.train()
        idx = torch.randperm(len(Xt))
        for i in range(0, len(Xt), cfg.batch):
            b = idx[i:i + cfg.batch]
            xb = spec_augment(Xt[b]) if cfg.specaug else Xt[b]
            opt.zero_grad()
            loss = F.cross_entropy(model(xb), yt[b])
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()

    def prediksi(X):
        model.eval()
        keluar = []
        with torch.no_grad():
            for i in range(0, len(X), 256):
                keluar.append(model(torch.tensor(X[i:i + 256])).argmax(1).numpy())
        return np.concatenate(keluar)

    acc_latih = akurasi(np.asarray(ytr).astype(np.int64), prediksi(Xtr))
    return [prediksi(X) for X in Xevs], acc_latih


def per_penutur(y, p, g) -> dict:
    return {str(s): round(akurasi(y[g == s], p[g == s]), 4) for s in sorted(set(g))}


def parse_kw(items):
    kw = {}
    for it in items or []:
        k, v = it.split("=", 1)
        try:
            v = int(v)
        except ValueError:
            try:
                v = float(v)
            except ValueError:
                pass
        kw[k] = v
    return kw


def agregat():
    runs = sorted((AKAR / "results" / NIM / "runs").glob("seed*/ringkas.json"))
    if not runs:
        raise SystemExit("belum ada results/<nim>/runs/seed*/ringkas.json")
    R = [json.loads(p.read_text("utf-8")) for p in runs]
    hasil = {"seed": [r["seed"] for r in R], "data_hash": sorted({r.get("data_hash") for r in R})}
    for k in ("val_acc", "val_macro_f1", "rata_penutur"):
        v = np.array([r[k] for r in R], dtype=float)
        hasil[k] = {"rerata": round(float(v.mean()), 4), "std": round(float(v.std(ddof=1)) if len(v) > 1 else 0.0, 4)}
    (AKAR / "results" / NIM / "agregat.json").write_text(json.dumps(hasil, indent=2) + "\n", "utf-8")
    print(json.dumps(hasil, indent=2))
    for k in ("val_acc", "val_macro_f1", "rata_penutur"):
        print(f"{k}: {hasil[k]['rerata']:.4f} +- {hasil[k]['std']:.4f}  (n={len(R)})")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--seed", type=int)
    ap.add_argument("--tag", default="", help="nama varian ablation; kosong = konfigurasi akhir (seed<N>)")
    ap.add_argument("--final", action="store_true", help="JANGAN dipakai di Sprint 2")
    ap.add_argument("--perangkat", default="cpu laptop")
    ap.add_argument("--agregat", action="store_true", help="rangkum seed1..3 jadi rerata +- std")
    ap.add_argument("--loo", action="store_true", help="validasi silang per penutur (latih+val)")
    ap.add_argument("--data-arg", action="append", default=[], metavar="K=V",
                    help="argumen untuk data.muat()/penutur(), mis. geser=0 (hanya bila data.py mendukung)")
    # hiperparameter / ablation
    ap.add_argument("--epoch", type=int, default=60)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--wd", type=float, default=1e-2)
    ap.add_argument("--warmup", type=int, default=5, help="epoch pemanasan lr")
    ap.add_argument("--patch", type=int, default=4)
    ap.add_argument("--layer", type=int, default=2)
    ap.add_argument("--dmodel", type=int, default=64)
    ap.add_argument("--head", type=int, default=4)
    ap.add_argument("--ff", type=int, default=128)
    ap.add_argument("--dropout", type=float, default=0.1)
    ap.add_argument("--specaug", action="store_true")
    ap.add_argument("--mask-f", type=int, default=8)
    ap.add_argument("--mask-t", type=int, default=10)
    ap.add_argument("--nopos", action="store_true", help="ablation: tanpa positional embedding")
    a = ap.parse_args()

    if a.agregat:
        agregat()
        return
    if a.seed is None:
        ap.error("--seed wajib")
    if a.final:
        print("PERINGATAN: --final tidak boleh dipakai di Sprint 2.", file=sys.stderr)

    kw = parse_kw(a.data_arg)
    Xtr, ytr, Xva, yva, Xte, _ = data.muat(**kw)
    Xtr, Xva = siapkan(Xtr), siapkan(Xva)
    ytr, yva = np.asarray(ytr).astype(np.int64), np.asarray(yva).astype(np.int64)
    n_kelas = int(max(ytr.max(), yva.max())) + 1
    pen = getattr(data, "penutur", None)
    gt, gv, _ = pen(**kw) if pen else (None, None, None)

    nama = a.tag or f"seed{a.seed}"
    out = AKAR / "results" / NIM / "runs" / nama
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    cfg_dict = {k: v for k, v in vars(a).items() if k not in ("agregat", "perangkat")}

    # ---------------------------------------------------------------- LOO
    if a.loo:
        assert gt is not None, "data.penutur() tidak tersedia; LOO butuh daftar penutur"
        X = np.concatenate([Xtr, Xva]); y = np.concatenate([ytr, yva]); g = np.concatenate([gt, gv])
        hasil = {}
        for s in sorted(set(g)):
            m = g == s
            (p,), acc_l = latih_prediksi(X[~m], y[~m], [X[m]], n_kelas, a.seed, a)
            hasil[str(s)] = round(akurasi(y[m], p), 4)
            print(f"LOO tahan {s}: acc {hasil[str(s)]:.4f} (acc latih {acc_l:.3f})")
        v = np.array(list(hasil.values()))
        ringkas = {"mode": "loo", "per_penutur": hasil, "rata_penutur": round(float(v.mean()), 4),
                   "std_penutur": round(float(v.std(ddof=1)), 4), "seed": a.seed,
                   "durasi_detik": round(time.time() - t0, 1), "konfigurasi": cfg_dict}
        (out / "ringkas.json").write_text(json.dumps(ringkas, indent=2) + "\n", "utf-8")
        print(f"LOO rata-rata: {ringkas['rata_penutur']:.4f} +- {ringkas['std_penutur']:.4f}")
        return

    # ------------------------------------------------- latih -> validasi
    evs = [Xva] + ([siapkan(Xte)] if (a.final and Xte is not None) else [])
    preds, acc_latih = latih_prediksi(Xtr, ytr, evs, n_kelas, a.seed, a)
    pred_val = preds[0]
    pred_test = preds[1] if len(preds) > 1 else None
    durasi = time.time() - t0

    np.save(out / "pred_val.npy", pred_val)
    ringkas = {"mode": "val", "seed": a.seed, "val_acc": round(akurasi(yva, pred_val), 4),
               "val_macro_f1": round(macro_f1(yva, pred_val), 4), "acc_latih": round(acc_latih, 4),
               "sebaran_prediksi": np.bincount(pred_val, minlength=n_kelas).tolist(),
               "durasi_detik": round(durasi, 1), "konfigurasi": cfg_dict}
    if gv is not None:
        pp = per_penutur(yva, pred_val, gv)
        ringkas["per_penutur"] = pp
        ringkas["rata_penutur"] = round(float(np.mean(list(pp.values()))), 4)
    else:
        ringkas["rata_penutur"] = ringkas["val_acc"]

    if not kw:                                            # evaluate memakai data.muat() bawaan
        perintah = [sys.executable, "-m", "src.common.evaluate", "--nim", NIM, "--model", JALUR,
                    "--seed", str(a.seed), "--pred-val", str(out / "pred_val.npy"),
                    "--durasi", f"{durasi:.1f}", "--perangkat", a.perangkat,
                    "--out", str(out / "metrics.json")]
        if pred_test is not None:
            np.save(out / "pred_test.npy", pred_test)
            perintah += ["--pred-test", str(out / "pred_test.npy")]
        subprocess.run(perintah, check=True, cwd=AKAR)
        ringkas["data_hash"] = json.loads((out / "metrics.json").read_text("utf-8"))["data_hash"]
        if not a.tag:                                     # konfigurasi akhir -> berkas utama
            utama = AKAR / "results" / NIM
            shutil.copy(out / "metrics.json", utama / "metrics.json")
            shutil.copy(out / "pred_val.npy", utama / "pred_val.npy")
    else:
        print("catatan: --data-arg dipakai, evaluate dilewati; metrik hanya di ringkas.json")

    (out / "ringkas.json").write_text(json.dumps(ringkas, indent=2) + "\n", "utf-8")
    print(json.dumps({k: ringkas[k] for k in ("val_acc", "val_macro_f1", "acc_latih", "rata_penutur", "sebaran_prediksi")}))
    if len(set(ringkas["sebaran_prediksi"]) - {0}) <= 1 or ringkas["val_acc"] <= 0.12:
        print("PERINGATAN: akurasi ~ tebakan acak / prediksi runtuh ke satu kelas.", file=sys.stderr)


if __name__ == "__main__":
    main()