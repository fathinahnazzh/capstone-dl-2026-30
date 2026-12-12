"""ekspor.py jalur autoencoder (ae) - Tim 30: latih ulang (konfigurasi akhir sprint 2),
ekspor ke ONNX, lalu ukur ukuran berkas (KB) dan latensi satu contoh di CPU.

    python models/123450092/ekspor.py [--seed 1] [--geser -2]

Pelatihan sama dengan run.py (tanpa augmentasi), jadi dengan seed dan geser yang sama
prediksi validasi harus sama dengan results/123450092/pred_val.npy.
Keluaran: models/123450092/artefak/ae.onnx dan models/123450092/artefak/ringkasan.json
"""
from __future__ import annotations

import argparse
import json
import os
import platform
import statistics
import sys
import time
from pathlib import Path

import numpy as np

AKAR = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(AKAR))
NIM = Path(__file__).resolve().parent.name
KELUAR = Path(__file__).resolve().parent / "artefak"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--geser", type=int, default=None,
                    help="tanpa opsi ini: protokol bawaan (geser +2, audio kontinu, HPF 80 Hz); 0 = protokol Sprint 1")
    ap.add_argument("--ulang", type=int, default=200, help="jumlah pengulangan ukur latensi")
    a = ap.parse_args()

    if a.geser is not None:  # tanpa --geser, protokol bawaan berlaku (jangan mematikan koreksi)
        os.environ["GESER_LABEL"] = str(a.geser)  # harus sebelum src.protokol.data di-import
    from src.protokol import data  # noqa: E402
    import torch  # noqa: E402
    import onnxruntime as ort  # noqa: E402

    torch.manual_seed(a.seed)
    np.random.seed(a.seed)
    Xtr, ytr, Xva, yva, _, _ = data.muat()

    def ke_tensor(X):
        return torch.tensor(np.asarray(X, dtype=np.float32)).reshape(len(X), -1)

    X, y = ke_tensor(Xtr), torch.tensor(np.asarray(ytr)).long()
    nn, F = torch.nn, torch.nn.functional
    d_in, d_lat, n_kelas = X.shape[1], 64, 11
    enc = nn.Sequential(nn.Linear(d_in, 256), nn.ReLU(), nn.Linear(256, d_lat))
    dec = nn.Sequential(nn.Linear(d_lat, 256), nn.ReLU(), nn.Linear(256, d_in))
    kepala = nn.Linear(d_lat, n_kelas)

    # Tahap 1: rekonstruksi tanpa label (sama dengan run.py)
    opt = torch.optim.Adam(list(enc.parameters()) + list(dec.parameters()), lr=1e-3)
    for _ in range(40):
        perm = torch.randperm(len(X))
        for i in range(0, len(X), 64):
            b = X[perm[i:i + 64]]
            opt.zero_grad()
            F.mse_loss(dec(enc(b)), b).backward()
            opt.step()

    # Tahap 2: klasifikasi di atas encoder (sama dengan run.py, tanpa augmentasi)
    opt = torch.optim.Adam(list(enc.parameters()) + list(kepala.parameters()), lr=1e-3)
    for _ in range(40):
        perm = torch.randperm(len(X))
        for i in range(0, len(X), 64):
            idx = perm[i:i + 64]
            opt.zero_grad()
            F.cross_entropy(kepala(enc(X[idx])), y[idx]).backward()
            opt.step()

    model = nn.Sequential(enc, kepala).eval()  # hanya jalur inferensi: encoder + kepala (dekoder dibuang)
    n_param = sum(p.numel() for p in model.parameters())
    with torch.no_grad():
        logit_torch = model(ke_tensor(Xva)).numpy()
    pred_torch = logit_torch.argmax(1)

    KELUAR.mkdir(parents=True, exist_ok=True)
    onnx_path = KELUAR / "ae.onnx"
    contoh = torch.zeros(1, d_in)
    kw = dict(input_names=["log_mel"], output_names=["logit"],
              dynamic_axes={"log_mel": {0: "batch"}, "logit": {0: "batch"}}, opset_version=17)
    try:
        torch.onnx.export(model, contoh, str(onnx_path), dynamo=False, **kw)
    except TypeError:  # torch lama tidak punya argumen dynamo
        torch.onnx.export(model, contoh, str(onnx_path), **kw)

    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    xv = ke_tensor(Xva).numpy()
    logit_ort = sess.run(None, {"log_mel": xv})[0]
    pred_ort = logit_ort.argmax(1)
    selisih = float(np.abs(logit_ort - logit_torch).max())

    # Latensi satu contoh (batch 1) di CPU: pemanasan dulu, lalu ukur
    satu = xv[:1]
    for _ in range(20):
        sess.run(None, {"log_mel": satu})
    waktu = []
    for _ in range(a.ulang):
        t0 = time.perf_counter()
        sess.run(None, {"log_mel": satu})
        waktu.append((time.perf_counter() - t0) * 1000.0)
    waktu.sort()

    y_val = np.asarray(yva)
    ringkasan = {
        "nim": NIM, "model": "ae", "seed": a.seed,
        "geser": a.geser if a.geser is not None else "bawaan protokol",
        "n_val": int(len(y_val)),
        "val_acc_onnx": round(float((pred_ort == y_val).mean()), 6),
        "pred_torch_sama_onnx": bool((pred_torch == pred_ort).all()),
        "selisih_logit_maks": round(selisih, 8),
        "jumlah_parameter": int(n_param),
        "ukuran_kb": round(os.path.getsize(onnx_path) / 1024.0, 1),
        "latensi_ms_median": round(statistics.median(waktu), 3),
        "latensi_ms_p95": round(waktu[int(0.95 * (len(waktu) - 1))], 3),
        "ulang": a.ulang, "perangkat": "cpu laptop",
        "versi": {"onnxruntime": ort.__version__, "torch": torch.__version__,
                  "python": platform.python_version()},
    }
    ref = AKAR / "results" / NIM / "pred_val.npy"
    if ref.exists():
        r = np.load(ref)
        ringkasan["sama_dengan_results_pred_val"] = bool(r.shape == pred_ort.shape and (r == pred_ort).all())
    (KELUAR / "ringkasan.json").write_text(json.dumps(ringkasan, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(ringkasan, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()