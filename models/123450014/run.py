"""Jalur CNN 123450014 untuk klasifikasi angka lisan dengan split penutur Tim 30."""
from __future__ import annotations
import sys
import pathlib
import time

# Menambahkan direktori root proyek ke sistem path
root_dir = pathlib.Path(__file__).resolve().parents[2]
if str(root_dir) not in sys.path:
    sys.path.insert(0, str(root_dir))

import argparse
import json
import os
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim

# Import modul protokol tim
from src.protokol import data
from src.common import evaluate

class CNNModel(nn.Module):
    """Arsitektur CNN 2D untuk masukan Log-mel 64 pita."""
    def __init__(self, num_classes: int = 10):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1, 16, kernel_size=3, padding=1),
            nn.BatchNorm2d(16),
            nn.ReLU(),
            nn.MaxPool2d(2, 2), # Ukuran 64xT menjadi 32x(T/2)
            
            nn.Conv2d(16, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.MaxPool2d(2, 2)  # Ukuran menjadi 16x(T/4)
        )
        self.classifier = nn.Sequential(
            nn.AdaptiveAvgPool2d((1, 1)),
            nn.Flatten(),
            nn.Linear(32, num_classes)
        )

    def forward(self, x):
        x = self.features(x)
        x = self.classifier(x)
        return x

def latih_dan_prediksi(seed: int, epochs: int = 30, patience: int = 6, final_run: bool = False):
    torch.manual_seed(seed)
    np.random.seed(seed)

    # 1. Memuat data via protokol tim (bisa diganti data simulasi jika dataset belum ada)
    Xtr, ytr, Xva, yva, Xte, yte = data.muat()

    # Pastikan bentuk masukan sesuai (Batch, Channel=1, Tinggi=64 pita, Lebar waktu)
    # Jika menggunakan data dummy/simulasi, sesuaikan tipenya ke float32
    Xtr_t = torch.tensor(Xtr[:, None, :, :], dtype=torch.float32)
    ytr_t = torch.tensor(ytr, dtype=torch.long)
    Xva_t = torch.tensor(Xva[:, None, :, :], dtype=torch.float32)

    train_dataset = torch.utils.data.TensorDataset(Xtr_t, ytr_t)
    train_loader = torch.utils.data.DataLoader(train_dataset, batch_size=32, shuffle=True)

    # 2. Inisialisasi model untuk seluruh ID kelas, termasuk kelas "lain" (10).
    model = CNNModel(num_classes=int(np.max(ytr)) + 1)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=0.001)

    # 3. Latih dengan validasi dan early stopping; data uji tidak disentuh.
    best_loss, best_state, menunggu, epoch_terbaik = float("inf"), None, 0, 0
    for epoch in range(1, epochs + 1):
        model.train()
        for batch_X, batch_y in train_loader:
            optimizer.zero_grad()
            loss = criterion(model(batch_X), batch_y)
            loss.backward()
            optimizer.step()

        model.eval()
        with torch.no_grad():
            loss_val = float(criterion(model(Xva_t), torch.tensor(yva, dtype=torch.long)).item())
        if loss_val < best_loss:
            best_loss, epoch_terbaik, menunggu = loss_val, epoch, 0
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        else:
            menunggu += 1
            if menunggu >= patience:
                break

    if best_state is not None:
        model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        pred_val = model(Xva_t).argmax(dim=1).numpy()
    pred_test = None
    if final_run and Xte is not None:
        Xte_t = torch.tensor(Xte[:, None, :, :], dtype=torch.float32)
        with torch.no_grad():
            pred_test = model(Xte_t).argmax(dim=1).numpy()
    return pred_val, pred_test, epoch_terbaik

def main():
    parser = argparse.ArgumentParser(description="CNN Model Runner - NIM 123450014")
    parser.add_argument("--seed", type=int, default=1, help="Random seed")
    parser.add_argument("--final", action="store_true", help="Evaluasi split uji (hanya Sprint terakhir)")
    args = parser.parse_args()

    NIM = "123450014"
    print(f"[*] Melatih CNN NIM {NIM} pada data protokol (seed {args.seed}); split uji ditahan...")
    
    t0 = time.time()
    pred_val, pred_test, epoch_terbaik = latih_dan_prediksi(args.seed, final_run=args.final)

    # 5. Menyimpan hasil keluaran melalui modul evaluasi / direktori target
    out_dir = root_dir / "results" / NIM
    out_dir.mkdir(parents=True, exist_ok=True)

    np.save(out_dir / "pred_val.npy", np.asarray(pred_val, dtype=np.int64))
    print(f"[+] Sukses menyimpan: {out_dir / 'pred_val.npy'}")
    if args.final and pred_test is not None:
        np.save(out_dir / "pred_test.npy", np.asarray(pred_test, dtype=np.int64))
        print(f"[+] Sukses menyimpan: {out_dir / 'pred_test.npy'}")

    perintah = [sys.executable, "-m", "src.common.evaluate", "--nim", NIM, "--model", "cnn",
                "--seed", str(args.seed), "--pred-val", str(out_dir / "pred_val.npy"),
                "--durasi", f"{time.time() - t0:.1f}", "--perangkat", "cpu laptop"]
    if args.final and pred_test is not None:
        perintah += ["--pred-test", str(out_dir / "pred_test.npy")]
    import subprocess
    env = os.environ.copy()
    env["PYTHONIOENCODING"] = "utf-8"
    subprocess.run(perintah, check=True, cwd=root_dir, env=env)

    # Metrik utama Sprint 1 adalah akurasi validasi per penutur. Simpan bersama
    # metrik baku evaluator tanpa mengevaluasi data uji.
    _, grup_val, _ = data.penutur()
    _, _, Xva, yva, _, _ = data.muat()
    y_pred = np.asarray(pred_val, dtype=np.int64)
    skor = {}
    for penutur in sorted(set(np.asarray(grup_val).astype(str))):
        mask = np.asarray(grup_val).astype(str) == penutur
        skor[penutur] = float(np.mean(np.asarray(yva)[mask] == y_pred[mask]))
    path_metrics = out_dir / "metrics.json"
    hasil = json.loads(path_metrics.read_text(encoding="utf-8"))
    hasil["metrik"]["val_acc_per_penutur"] = round(float(np.mean(list(skor.values()))), 6)
    for penutur, nilai in skor.items():
        hasil["metrik"][f"val_acc_{penutur}"] = round(nilai, 6)
    hasil["epoch_terbaik"] = epoch_terbaik
    if args.final and pred_test is not None:
        _, _, grup_test = data.penutur()
        _, _, _, _, _, y_test = data.muat()
        skor_test = {}
        for penutur in sorted(set(np.asarray(grup_test).astype(str))):
            mask = np.asarray(grup_test).astype(str) == penutur
            skor_test[penutur] = float(np.mean(np.asarray(y_test)[mask] == pred_test[mask]))
        hasil["metrik"]["test_acc_per_penutur"] = round(float(np.mean(list(skor_test.values()))), 6)
        for penutur, nilai in skor_test.items():
            hasil["metrik"][f"test_acc_{penutur}"] = round(nilai, 6)
    path_metrics.write_text(json.dumps(hasil, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print("[+] Akurasi validasi per penutur:", json.dumps(skor, ensure_ascii=False))

if __name__ == "__main__":
    main()
