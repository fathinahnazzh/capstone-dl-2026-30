"""Jalankan ablation fitur MFCC dan 3 seed konfigurasi non-DL terbaik.

Pakai interpreter environment proyek:
  python models/123450014/run_baseline_sprint2.py

Skrip ini hanya memanggil baseline validasi; tidak meneruskan opsi --final.
"""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from src.common import manifest, split  # noqa: E402

NIM = "baseline"
OUT = ROOT / "results" / NIM
EXPECTED_HASH = manifest.data_hash(f"split:{split.SEED_SPLIT}".encode())


def jalankan(seed: int, fitur: str, path: Path) -> dict:
    cmd = [sys.executable, "-m", "src.protokol.baseline", "--seed", str(seed),
           "--nim", NIM, "--fitur", fitur, "--out", str(path)]
    print("$", " ".join(cmd), flush=True)
    subprocess.run(cmd, cwd=ROOT, check=True)
    hasil = json.loads(path.read_text(encoding="utf-8"))
    if hasil.get("n_test") != 0:
        raise ValueError(f"run validasi seharusnya n_test=0, ditemukan {hasil.get('n_test')}")
    if hasil.get("data_hash") != EXPECTED_HASH:
        raise ValueError(f"data_hash run tidak sesuai MANIFEST: {hasil.get('data_hash')} != {EXPECTED_HASH}")
    return hasil


def rerata_sd(values: list[float]) -> dict[str, float]:
    return {"mean": float(np.mean(values)), "std": float(np.std(values, ddof=0))}


def main() -> None:
    ablation_dir = OUT / "ablation"
    seed_dir = OUT / "seeds"
    ablation_dir.mkdir(parents=True, exist_ok=True)
    seed_dir.mkdir(parents=True, exist_ok=True)

    ablasi = {}
    for fitur in ("mfcc", "mfcc-delta"):
        ablasi[fitur] = jalankan(1, fitur, ablation_dir / f"{fitur}_seed1.json")

    # Pemilihan konfigurasi berdasarkan metrik utama split validasi, lalu macro-F1.
    terbaik = max(("mfcc", "mfcc-delta"), key=lambda f: (
        ablasi[f]["metrik"]["val_acc_per_penutur"], ablasi[f]["metrik"]["val_macro_f1"]))
    seeds = []
    for seed in (1, 2, 3):
        seeds.append(jalankan(seed, terbaik, seed_dir / f"{terbaik}_seed{seed}.json"))

    keys = ("val_acc", "val_macro_f1", "val_acc_per_penutur")
    ringkasan = {key: rerata_sd([float(h["metrik"][key]) for h in seeds]) for key in keys}
    penutur_keys = sorted(k for k in seeds[0]["metrik"] if k.startswith("val_acc_P"))
    ringkasan.update({k: rerata_sd([float(h["metrik"][k]) for h in seeds]) for k in penutur_keys})

    # Simpan satu metrik standar dari seed terakhir, sekaligus jejak ketiga seed dan ringkasannya.
    final = dict(seeds[-1])
    final["konfigurasi_terpilih"] = terbaik
    final["seed_results"] = seeds
    final["ringkasan_3_seed"] = ringkasan
    final["ablation_seed1"] = {
        fitur: {"metrik": hasil["metrik"], "durasi_detik": hasil.get("durasi_detik")}
        for fitur, hasil in ablasi.items()
    }
    (OUT / "metrics.json").write_text(json.dumps(final, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps({"konfigurasi_terpilih": terbaik, "ringkasan_3_seed": ringkasan}, indent=2))


if __name__ == "__main__":
    main()
