"""Pemuat data tim 30: angka lisan 0-9 + kelas 'lain' -> log-mel 64 pita, 1 detik.

muat(koreksi=None) -> (X_train, y_train, X_val, y_val, X_test, y_test), X berbentuk (N, 64, 101).

Dua mode data:
1. NYATA   : bila data/label.csv ada. Membaca data/audio_index.csv + data/audio/*.wav
               (rekaman web, laju efektif ~47,9 kHz), menyambung audio secara kontinu,
               memotong per kondisi, menyaring dengung <80 Hz, resample ke 16 kHz,
               membuang 1 detik pertama, menggeser label +2 baris dalam penutur yang sama,
               memusatkan jendela 1 detik pada ucapan, dan normalisasi standar dari data latih.
2. TIRUAN  : bila label.csv tidak ada. Data acak berstruktur HANYA untuk uji asap run.py.

Sakelar protokol Sprint 2 (sebelum vs sesudah koreksi):
- Bawaan (sesudah koreksi): geser label +2, Audio(kontinu=True), filter high-pass 80 Hz.
- Sebelum koreksi (Sprint 1): panggil muat(koreksi=False) atau set env PROTOKOL_SPRINT2=0.
"""
from __future__ import annotations

import os
import sys
import wave
from math import gcd
from pathlib import Path

import numpy as np

from src.common import manifest

TUGAS = "klasifikasi"

DATA = manifest.AKAR / "data"
KOLOM = dict(partisipan="partisipan", angka="angka", kipas="kipas",
             t0="t_mulai_host", t1="t_selesai_host")
KATA = ["nol", "satu", "dua", "tiga", "empat", "lima", "enam", "tujuh", "delapan", "sembilan", "lain"]

SR = 16000
N_MEL, N_FFT, HOP = 64, 512, 160
BUANG_AWAL = 1.0      # detik pertama kondisi dibuang (peralihan)
MARGIN = 0.25         # detik; menutup ketidaktelitian jam (~250 ms) dan latensi mikrofon
GESER_SPRINT2 = 2     # koreksi Sprint 2: geser label +2 baris dalam penutur yang sama
HPF_CUTOFF = 80.0     # Hz; filter high-pass untuk meredam dengung kipas 5 V
DURASI_KONDISI = 2.5
N_UJI, N_VAL = 2, 1   # jumlah partisipan untuk uji dan validasi
SEED_SPLIT = 2026


def _status_koreksi(koreksi: bool | None = None) -> bool:
    """Menentukan mode protokol: True = sesudah koreksi (Sprint 2), False = sebelum koreksi (Sprint 1)."""
    if koreksi is not None:
        return bool(koreksi)
    env_p = os.environ.get("PROTOKOL_SPRINT2", "").strip().lower()
    if env_p in {"0", "false", "no", "sprint1", "sebelum"}:
        return False
    if env_p in {"1", "true", "yes", "sprint2", "sesudah"}:
        return True
    if "GESER_LABEL" in os.environ:
        return int(os.environ["GESER_LABEL"]) != 0
    return True


# ----------------------------------------------------------------- log-mel
def _mel(f):
    return 2595.0 * np.log10(1.0 + np.asarray(f) / 700.0)


def _mel_inv(m):
    return 700.0 * (10 ** (np.asarray(m) / 2595.0) - 1.0)


def _bank(sr=SR, n_fft=N_FFT, n_mel=N_MEL, fmin=50.0, fmax=8000.0) -> np.ndarray:
    f = np.linspace(0, sr / 2, n_fft // 2 + 1)
    hz = _mel_inv(np.linspace(_mel(fmin), _mel(fmax), n_mel + 2))
    fb = np.zeros((n_mel, len(f)), np.float32)
    for i in range(n_mel):
        lo, c, up = hz[i], hz[i + 1], hz[i + 2]
        fb[i] = np.maximum(0, np.minimum((f - lo) / (c - lo), (up - f) / (up - c)))
    return fb


_FB = _bank()
_WIN = np.hanning(N_FFT).astype(np.float32)


def log_mel(x: np.ndarray) -> np.ndarray:
    """x: 16000 sampel float -> (64, 101) log-mel."""
    x = np.pad(x.astype(np.float32), (N_FFT // 2, N_FFT // 2), mode="reflect")
    n = 1 + (len(x) - N_FFT) // HOP
    idx = np.arange(N_FFT)[None, :] + HOP * np.arange(n)[:, None]
    spek = np.abs(np.fft.rfft(x[idx] * _WIN, axis=1)) ** 2
    return np.log(spek @ _FB.T + 1e-6).T.astype(np.float32)


# ------------------------------------------------------------------- audio
def _resample(x: np.ndarray, sr: int) -> np.ndarray:
    if sr == SR:
        return x
    from scipy.signal import resample_poly
    g = gcd(SR, sr)
    return resample_poly(x, SR // g, sr // g).astype(np.float32)


def _filter_highpass(x: np.ndarray, sr: int = SR, cutoff: float = HPF_CUTOFF) -> np.ndarray:
    """Filter high-pass orde-2 untuk membuang dengung mekanik rendah tanpa mengubah panjang sinyal."""
    if len(x) < 16:
        return x
    from scipy.signal import butter, sosfiltfilt
    sos = butter(2, cutoff, btype="highpass", fs=sr, output="sos")
    return sosfiltfilt(sos, x).astype(np.float32)


def _baca_wav(p: Path) -> np.ndarray:
    with wave.open(str(p), "rb") as w:
        assert w.getnchannels() == 1 and w.getsampwidth() == 2, f"{p.name}: harus mono 16 bit"
        return np.frombuffer(w.readframes(w.getnframes()), np.int16).astype(np.float32) / 32768.0


class Audio:
    """Pemuat potongan dari audio_index.csv; mendukung penyambungan kontinu lintas berkas 60 dtk."""

    def __init__(self, kontinu: bool = True, akar_data: Path | None = None):
        import pandas as pd
        self.kontinu = bool(kontinu)
        self.akar_data = akar_data or DATA
        self.idx = pd.read_csv(self.akar_data / "audio_index.csv").sort_values("t_mulai_host").reset_index(drop=True)
        self.cache: dict[str, np.ndarray] = {}
        self._segmen = self._bangun_peta_waktu()

    def _bangun_peta_waktu(self) -> list[dict]:
        segmen: list[dict] = []
        t_akhir_sebelumnya: float | None = None
        sr_sebelumnya: int | None = None

        for r in self.idx.itertuples():
            sr = int(r.sample_rate)
            n = int(r.jumlah_sampel)
            ts_raw = float(r.t_mulai_host)
            durasi = n / sr

            # Mode kontinu: bila berkas berikutnya berasal dari sesi yang sama (jeda < 2 dtk),
            # sambungkan tepat di ujung sampel berkas sebelumnya agar tidak terjadi celah/tumpang-tindih jam host.
            if (
                self.kontinu
                and t_akhir_sebelumnya is not None
                and sr_sebelumnya == sr
                and abs(ts_raw - t_akhir_sebelumnya) < 2.0
            ):
                ts = t_akhir_sebelumnya
            else:
                ts = ts_raw

            segmen.append({
                "berkas": r.berkas,
                "sr": sr,
                "n": n,
                "ts": ts,
                "te": ts + durasi,
            })
            t_akhir_sebelumnya = ts + durasi
            sr_sebelumnya = sr
        return segmen

    def ambil(self, a: float, b: float) -> np.ndarray:
        bagian, sr_pakai = [], None
        for seg in self._segmen:
            sr, n, ts, te = seg["sr"], seg["n"], seg["ts"], seg["te"]
            if te < a or ts > b:
                continue
            berkas = seg["berkas"]
            if berkas not in self.cache:
                self.cache[berkas] = _baca_wav(self.akar_data / "audio" / berkas)
            i0 = max(0, round((a - ts) * sr))
            i1 = min(n, round((b - ts) * sr))
            if i1 > i0:
                bagian.append(self.cache[berkas][i0:i1])
                sr_pakai = sr
        if not bagian or sr_pakai is None:
            return np.zeros(0, np.float32)
        return _resample(np.concatenate(bagian), sr_pakai)


# Alias kompatibilitas bila modul lain memanggil _Audio
_Audio = Audio


def _jendela_ucapan(x: np.ndarray) -> np.ndarray | None:
    """Jendela 1 detik yang dipusatkan pada energi ucapan; None bila sinyal terlalu pendek."""
    if len(x) < 0.8 * SR:
        return None
    if len(x) < SR:
        x = np.pad(x, (0, SR - len(x)))
    fr = 800  # 50 ms
    n = len(x) // fr
    rms = np.sqrt((x[: n * fr].reshape(n, fr) ** 2).mean(1))
    aktif = rms > 0.5 * rms.max()
    pusat = (np.arange(n)[aktif] * fr + fr // 2).mean()
    mulai = int(np.clip(pusat - SR // 2, 0, len(x) - SR))
    return x[mulai: mulai + SR]


def _jendela_tanpa_ucapan(x: np.ndarray) -> np.ndarray | None:
    """Potongan 1 detik berenergi terendah (tanpa ucapan) untuk kelas 'lain'."""
    if len(x) < SR:
        return None
    fr = 800  # 50 ms
    n_jendela = SR // fr
    n = len(x) // fr
    rms = np.sqrt((x[: n * fr].reshape(n, fr) ** 2).mean(1))
    energi_blok = np.convolve(rms, np.ones(n_jendela), mode="valid")
    mulai = int(np.argmin(energi_blok)) * fr
    return x[mulai: mulai + SR]


# ---------------------------------------------------------------- mode nyata
def _muat_nyata(koreksi: bool = True):
    import pandas as pd
    lab = pd.read_csv(DATA / "label.csv")
    k = KOLOM
    geser = int(os.environ.get("GESER_LABEL", str(GESER_SPRINT2))) if koreksi else 0
    audio = Audio(kontinu=koreksi)
    X, y, g = [], [], []
    dibuang = 0

    records = lab.to_dict("records")
    angka_baris = [rr[k["angka"]] for rr in records]
    penutur_baris = [str(rr[k["partisipan"]]) for rr in records]

    for idx_baris, r in enumerate(records):
        t0 = float(r[k["t0"]])
        t1 = float(r.get(k["t1"], t0 + DURASI_KONDISI))
        # Buang 1 detik pertama setiap kondisi (peralihan)
        x = audio.ambil(t0 + BUANG_AWAL - MARGIN, t1 + MARGIN)
        if koreksi and len(x) > 0:
            x = _filter_highpass(x, sr=SR, cutoff=HPF_CUTOFF)

        w = _jendela_ucapan(x)
        if w is None:
            dibuang += 1
            continue

        sumber = idx_baris + geser
        if not (0 <= sumber < len(records)) or penutur_baris[sumber] != penutur_baris[idx_baris]:
            dibuang += 1
            continue

        a = angka_baris[sumber]
        a = KATA.index(str(a).strip().lower()) if str(a).strip().lower() in KATA else int(a)
        partisipan = str(r[k["partisipan"]])
        X.append(log_mel(w)); y.append(a); g.append(partisipan)

        # Kelas 'lain' diambil dari potongan tanpa ucapan (1 tiap 10 kondisi agar seimbang)
        if idx_baris % 10 == 0:
            w_lain = _jendela_tanpa_ucapan(x)
            if w_lain is not None:
                X.append(log_mel(w_lain)); y.append(KATA.index("lain")); g.append(partisipan)

    if dibuang:
        mode_str = f"koreksi=True, geser=+{geser}" if koreksi else "koreksi=False, geser=0"
        print(f"[data.py] {dibuang} kondisi dibuang ({mode_str}).", file=sys.stderr)
    return np.stack(X), np.asarray(y, np.int64), np.asarray(g)


# -------------------------------------------------------------- mode tiruan
def _muat_tiruan(koreksi: bool = True):
    print("[data.py] PERINGATAN: label.csv tidak ada -> memakai DATA TIRUAN (hanya uji asap).",
          file=sys.stderr)
    rng = np.random.default_rng(0 if koreksi else 1)
    X, y, g = [], [], []
    for p in range(8):
        for ang in range(10):
            for _ in range(6):                     # 10 angka x 2 kipas x 3 ulangan = 60 per partisipan
                x = rng.normal(size=(N_MEL, 101)).astype(np.float32)
                x[ang * 6: ang * 6 + 6, 30:70] += 2.0
                X.append(x); y.append(ang); g.append(f"P{p + 1:02d}")
        for _ in range(6):                         # 6 sampel kelas 'lain' per partisipan
            x_lain = rng.normal(scale=0.5, size=(N_MEL, 101)).astype(np.float32)
            X.append(x_lain); y.append(10); g.append(f"P{p + 1:02d}")
    return np.stack(X), np.asarray(y, np.int64), np.asarray(g)


# -------------------------------------------------------------------- muat
_CACHE: dict[bool, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}


def _semua(koreksi: bool | None = None):
    pakai_koreksi = _status_koreksi(koreksi)
    if pakai_koreksi not in _CACHE:
        _CACHE[pakai_koreksi] = (
            _muat_nyata(koreksi=pakai_koreksi)
            if (DATA / "label.csv").exists()
            else _muat_tiruan(koreksi=pakai_koreksi)
        )
    return _CACHE[pakai_koreksi]


def _masker(g):
    orang = np.array(sorted(set(g)))
    orang = orang[np.random.default_rng(SEED_SPLIT).permutation(len(orang))]
    uji, val = orang[:N_UJI], orang[N_UJI: N_UJI + N_VAL]
    m_uji, m_val = np.isin(g, uji), np.isin(g, val)
    m_tr = ~(m_uji | m_val)
    assert m_tr.any() and m_val.any() and m_uji.any(), "partisipan terlalu sedikit untuk split"

    # Pemeriksaan ketat: tidak ada satuan pemisahan yang muncul di latih dan uji sekaligus
    set_tr, set_val, set_uji = set(g[m_tr]), set(g[m_val]), set(g[m_uji])
    assert set_tr.isdisjoint(set_uji), f"Kebocoran penutur latih & uji: {set_tr & set_uji}"
    assert set_tr.isdisjoint(set_val), f"Kebocoran penutur latih & val: {set_tr & set_val}"
    assert set_val.isdisjoint(set_uji), f"Kebocoran penutur val & uji: {set_val & set_uji}"
    return m_tr, m_val, m_uji


def muat(koreksi: bool | None = None):
    """Memuat data terpisah per penutur dan ternormalisasi dari statistik latih.

    Parameter
    ---------
    koreksi : bool | None
        True  -> protokol Sprint 2 (geser label +2, Audio(kontinu=True), filter high-pass 80 Hz).
        False -> protokol Sprint 1 sebelum koreksi (geser 0, kontinu=False, tanpa filter).
        None  -> membaca variabel lingkungan PROTOKOL_SPRINT2 (bawaan True).
    """
    X, y, g = _semua(koreksi=koreksi)
    m_tr, m_val, m_uji = _masker(g)

    X_train, y_train = X[m_tr], y[m_tr]
    X_val, y_val = X[m_val], y[m_val]
    X_test, y_test = X[m_uji], y[m_uji]

    # Normalisasi dihitung HANYA dari data latih (per pita mel)
    mean_tr = X_train.mean(axis=(0, 2), keepdims=True)
    std_tr = X_train.std(axis=(0, 2), keepdims=True) + 1e-6

    X_train = (X_train - mean_tr) / std_tr
    X_val = (X_val - mean_tr) / std_tr
    X_test = (X_test - mean_tr) / std_tr

    return X_train, y_train, X_val, y_val, X_test, y_test


def penutur(koreksi: bool | None = None):
    """ID penutur tiap sampel (latih, val, uji); urutan sama dengan muat()."""
    _, _, g = _semua(koreksi=koreksi)
    m_tr, m_val, m_uji = _masker(g)
    return g[m_tr], g[m_val], g[m_uji]


def akurasi_per_penutur(y_true: np.ndarray, y_pred: np.ndarray, g_test: np.ndarray) -> float:
    """Metrik utama: rata-rata akurasi yang dihitung terpisah per penutur uji."""
    skor = []
    for p in sorted(set(g_test)):
        mask = (g_test == p)
        skor.append(float((y_true[mask] == y_pred[mask]).mean()))
    return float(np.mean(skor))


if __name__ == "__main__":
    X_tr, y_tr, X_va, y_va, X_te, y_te = muat()
    g_tr, g_va, g_te = penutur()
    assert set(g_tr).isdisjoint(set(g_te)), "Gagal: penutur bocor!"
    print(f"OK! Latih: {X_tr.shape} {sorted(set(g_tr))} | Val: {X_va.shape} {sorted(set(g_va))} | Uji: {X_te.shape} {sorted(set(g_te))}")