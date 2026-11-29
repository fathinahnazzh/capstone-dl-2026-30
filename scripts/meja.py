"""Pemotong audio (1 detik, 16 kHz) dan penyusun protokol dataset — Tim 30.

Penggunaan:
    python meja.py --simulasi jalankan ../rencana/t30-angka-lisan.yaml
    python meja.py jalankan ../rencana/t30-angka-lisan.yaml
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np

SR_TARGET = 16000          # 16 kHz sesuai protokol masukan model
DURASI_JENDELA = 1.0       # 1 detik
PANJANG_JENDELA = int(SR_TARGET * DURASI_JENDELA)  # 16.000 sampel
BUANG_AWAL_DETIK = 1.0     # buang 1 detik pertama untuk menghindari derau awal

KELAS_TARGET = ["0", "1", "2", "3", "4", "5", "6", "7", "8", "9", "lain"]


def baca_yaml_sederhana(path_yaml: Path) -> dict:
    """Membaca konfigurasi rencana YAML (menggunakan PyYAML jika ada, atau parser cadangan)."""
    if not path_yaml.exists():
        return {
            "tim": "tim30",
            "tugas": "klasifikasi",
            "sr": SR_TARGET,
            "durasi_jendela": DURASI_JENDELA,
            "kelas": KELAS_TARGET,
            "jumlah_partisipan": 8,
            "ulangan": 3,
            "taraf_kipas": ["mati", "hidup"],
        }
    try:
        import yaml  # type: ignore
        with path_yaml.open("r", encoding="utf-8") as f:
            return yaml.safe_load(f) or {}
    except ImportError:
        konfig: dict = {}
        with path_yaml.open("r", encoding="utf-8") as f:
            for baris in f:
                baris = baris.strip()
                if not baris or baris.startswith("#") or ":" not in baris:
                    continue
                k, v = baris.split(":", 1)
                konfig[k.strip()] = v.strip().strip('"').strip("'")
        return konfig


def muat_audio_16k(path_wav: Path) -> np.ndarray:
    """Memuat berkas WAV mono dan melakukan resampling ke 16 kHz."""
    import wave

    with wave.open(str(path_wav), "rb") as wf:
        n_kanal = wf.getnchannels()
        sampwidth = wf.getsampwidth()
        sr_asal = wf.getframerate()
        n_frame = wf.getnframes()
        raw = wf.readframes(n_frame)

    if sampwidth == 2:
        data = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
    elif sampwidth == 4:
        data = np.frombuffer(raw, dtype=np.int32).astype(np.float32) / 2147483648.0
    else:
        raise ValueError(f"Lebar sampel tidak didukung ({sampwidth} byte): {path_wav}")

    if n_kanal > 1:
        data = data.reshape(-1, n_kanal).mean(axis=1)

    if sr_asal != SR_TARGET:
        panjang_baru = int(round(len(data) * SR_TARGET / sr_asal))
        x_lama = np.linspace(0.0, 1.0, num=len(data), endpoint=False)
        x_baru = np.linspace(0.0, 1.0, num=panjang_baru, endpoint=False)
        data = np.interp(x_baru, x_lama, data).astype(np.float32)

    return data


def simpan_audio_16k(path_wav: Path, sinyal: np.ndarray) -> None:
    """Menyimpan array float32 [-1, 1] menjadi WAV mono 16-bit 16 kHz."""
    import wave

    path_wav.parent.mkdir(parents=True, exist_ok=True)
    klip = np.clip(sinyal, -1.0, 1.0)
    pcm16 = (klip * 32767.0).astype(np.int16)
    with wave.open(str(path_wav), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(SR_TARGET)
        wf.writeframes(pcm16.tobytes())


def potong_jendela_ucapan(sinyal: np.ndarray, ambil_senyap: bool = False) -> np.ndarray:
    """Memotong satu jendela tepat 1 detik (16.000 sampel).

    - Jika `ambil_senyap=False`: memusatkan jendela 1 detik pada puncak energi ucapan
      setelah membuang 1,0 detik awal.
    - Jika `ambil_senyap=True` (kelas 'lain'): mengambil jendela 1 detik dengan energi
      terendah (potongan tanpa ucapan).
    """
    offset_awal = int(BUANG_AWAL_DETIK * SR_TARGET)
    if len(sinyal) > offset_awal + PANJANG_JENDELA:
        segmen = sinyal[offset_awal:]
    else:
        segmen = sinyal

    if len(segmen) <= PANJANG_JENDELA:
        pad = PANJANG_JENDELA - len(segmen)
        return np.pad(segmen, (0, pad), mode="constant").astype(np.float32)

    # Hitung energi bergerak dengan hop 10 ms (160 sampel)
    hop = 160
    energi_kuadrat = segmen ** 2
    jumlah_frame = (len(segmen) - PANJANG_JENDELA) // hop + 1
    energi_jendela = np.array(
        [energi_kuadrat[i * hop : i * hop + PANJANG_JENDELA].mean() for i in range(jumlah_frame)],
        dtype=np.float32,
    )

    if ambil_senyap:
        # Pilih jendela tanpa ucapan (energi rata-rata minimum)
        idx_terbaik = int(np.argmin(energi_jendela))
    else:
        # Pilih jendela yang berpusat di sekitar puncak energi ucapan
        idx_terbaik = int(np.argmax(energi_jendela))

    mulai = idx_terbaik * hop
    potongan = segmen[mulai : mulai + PANJANG_JENDELA]
    return potongan.astype(np.float32)


def buat_data_simulasi(akar_data: Path, rencana: dict) -> None:
    """Menghasilkan audio simulasi 16 kHz beserta index dan label untuk pengujian protokol."""
    rng = np.random.default_rng(2026)
    dir_audio = akar_data / "audio"
    dir_audio.mkdir(parents=True, exist_ok=True)

    jumlah_p = int(rencana.get("jumlah_partisipan", 8))
    ulangan = int(rencana.get("ulangan", 3))
    taraf_kipas = rencana.get("taraf_kipas", ["mati", "hidup"])
    if isinstance(taraf_kipas, str):
        taraf_kipas = ["mati", "hidup"]

    t_penuh = np.linspace(0, 3.0, SR_TARGET * 3, endpoint=False, dtype=np.float32)
    baris_index = []
    baris_label = []
    berkas_manifest = ["data/audio_index.csv", "data/label.csv"]

    nomor_file = 1
    for p_idx in range(1, jumlah_p + 1):
        pid = f"P{p_idx:02d}"
        # 1. Simulasi 10 angka (0-9) x 2 taraf kipas x 3 ulangan = 60 kondisi per partisipan
        for angka_idx in range(10):
            label_str = str(angka_idx)
            freq_dasar = 220.0 + angka_idx * 45.0 + p_idx * 12.0
            for kipas in taraf_kipas:
                level_derau = 0.005 if kipas == "mati" else 0.035
                for rep in range(1, ulangan + 1):
                    nama_wav = f"audio-{nomor_file:04d}.wav"
                    rel_wav = f"data/audio/{nama_wav}"

                    # Bangun sinyal 3 detik: 1s awal + 0.5s ucap di tengah + derau latar
                    sinyal = rng.normal(0.0, level_derau, size=len(t_penuh)).astype(np.float32)
                    pusat = int(1.8 * SR_TARGET)
                    dur_ucap = int(0.45 * SR_TARGET)
                    t_ucap = np.arange(dur_ucap, dtype=np.float32) / SR_TARGET
                    amplop = np.hanning(dur_ucap).astype(np.float32)
                    ucapan = 0.35 * amplop * np.sin(2.0 * np.pi * freq_dasar * t_ucap)
                    sinyal[pusat : pusat + dur_ucap] += ucapan

                    simpan_audio_16k(dir_audio / nama_wav, sinyal)
                    baris_index.append([nama_wav, rel_wav, pid, SR_TARGET, 3.0])
                    baris_label.append([nama_wav, pid, label_str, kipas, rep])
                    berkas_manifest.append(rel_wav)
                    nomor_file += 1

        # 2. Simulasi kelas 'lain' (potongan tanpa ucapan: 6 sampel per partisipan)
        for rep_lain in range(1, 7):
            nama_wav = f"audio-{nomor_file:04d}.wav"
            rel_wav = f"data/audio/{nama_wav}"
            kipas = taraf_kipas[rep_lain % len(taraf_kipas)]
            level_derau = 0.005 if kipas == "mati" else 0.035
            sinyal_senyap = rng.normal(0.0, level_derau, size=len(t_penuh)).astype(np.float32)

            simpan_audio_16k(dir_audio / nama_wav, sinyal_senyap)
            baris_index.append([nama_wav, rel_wav, pid, SR_TARGET, 3.0])
            baris_label.append([nama_wav, pid, "lain", kipas, rep_lain])
            berkas_manifest.append(rel_wav)
            nomor_file += 1

    with (akar_data / "audio_index.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["berkas", "path", "partisipan", "sr", "durasi_detik"])
        w.writerows(baris_index)

    with (akar_data / "label.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["berkas", "partisipan", "label", "kipas", "ulangan"])
        w.writerows(baris_label)

    manifest_obj = {
        "sumber": "Data simulasi protokol Tim 30 (16 kHz, jendela 1 detik)",
        "berkas": berkas_manifest,
        "catatan": f"Simulasi {len(baris_label)} jendela (480 angka + 48 kelas 'lain').",
    }
    (akar_data / "MANIFEST.json").write_text(
        json.dumps(manifest_obj, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )


def jalankan_pemotongan(akar_data: Path, dir_keluaran: Path) -> None:
    """Memotong seluruh audio pada audio/ menjadi jendela 1 detik (16 kHz) sesuai label.csv."""
    path_label = akar_data / "label.csv"
    if not path_label.exists():
        raise FileNotFoundError(f"Berkas label tidak ditemukan: {path_label}")

    dir_keluaran.mkdir(parents=True, exist_ok=True)
    jumlah_ucapan = 0
    jumlah_lain = 0

    with path_label.open("r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for idx, baris in enumerate(reader, start=1):
            nama_wav = baris["berkas"]
            label = baris["label"].strip().lower()
            path_sumber = akar_data / "audio" / nama_wav
            if not path_sumber.exists():
                raise FileNotFoundError(f"Audio sumber hilang: {path_sumber}")

            sinyal_16k = muat_audio_16k(path_sumber)
            adalah_lain = label == "lain"
            potongan_1s = potong_jendela_ucapan(sinyal_16k, ambil_senyap=adalah_lain)

            assert len(potongan_1s) == PANJANG_JENDELA, "Panjang jendela wajib 16.000 sampel (1 detik)"
            simpan_audio_16k(dir_keluaran / f"win_{idx:04d}_{label}.wav", potongan_1s)

            if adalah_lain:
                jumlah_lain += 1
            else:
                jumlah_ucapan += 1

    print(
        f"[SELESAI] Pemotongan 1 detik (16 kHz) berhasil: "
        f"{jumlah_ucapan} jendela ucapan + {jumlah_lain} jendela kelas 'lain' "
        f"(total {jumlah_ucapan + jumlah_lain} jendela) -> {dir_keluaran}"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Pemotong audio 1 detik (16 kHz) dan protokol Tim 30.")
    parser.add_argument(
        "--simulasi",
        action="store_true",
        help="Bangkitkan dan uji pemotong pada data simulasi sebelum data meja tersedia.",
    )
    parser.add_argument(
        "perintah",
        choices=["jalankan"],
        help="Sub-perintah eksekusi pemotong dan protokol.",
    )
    parser.add_argument(
        "rencana",
        type=Path,
        help="Path menuju berkas YAML rencana eksperimen (mis. ../rencana/t30-angka-lisan.yaml).",
    )
    args = parser.parse_args()

    konfig_rencana = baca_yaml_sederhana(args.rencana)
    akar_repo = Path(__file__).resolve().parent
    # Jika diletakkan di subfolder (mis. scripts/meja.py), naik satu tingkat ke akar repo
    if not (akar_repo / "src").exists() and (akar_repo.parent / "src").exists():
        akar_repo = akar_repo.parent

    if args.simulasi:
        akar_data = akar_repo / "data_simulasi"
        dir_keluaran = akar_data / "potongan_1s"
        print(f"[SIMULASI] Membaca rencana: {args.rencana} ({konfig_rencana.get('tim', 'tim30')})")
        buat_data_simulasi(akar_data, konfig_rencana)
        jalankan_pemotongan(akar_data, dir_keluaran)
    else:
        akar_data = akar_repo / "data"
        dir_keluaran = akar_data / "potongan_1s"
        print(f"[DATA MEJA] Membaca rencana: {args.rencana}")
        jalankan_pemotongan(akar_data, dir_keluaran)


if __name__ == "__main__":
    main()