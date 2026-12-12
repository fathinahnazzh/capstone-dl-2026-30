"""Pengujian otomatis protokol pemotong dan pemisah data Tim 30 (Sprint 2)."""
from __future__ import annotations

import wave
from pathlib import Path

import numpy as np
import pandas as pd

from src.protokol import data


def _tulis_wav(path: Path, sinyal: np.ndarray, sr: int = 16000) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    pcm16 = (np.clip(sinyal, -1.0, 1.0) * 32767.0).astype(np.int16)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(pcm16.tobytes())


def test_split_penutur_tanpa_kebocoran():
    """Tidak ada satuan pemisahan (penutur) yang muncul di latih, validasi, dan uji sekaligus."""
    X_tr, y_tr, X_va, y_va, X_te, y_te = data.muat(koreksi=True)
    g_tr, g_va, g_te = data.penutur(koreksi=True)

    assert len(X_tr) == len(y_tr) == len(g_tr) > 0
    assert len(X_va) == len(y_va) == len(g_va) > 0
    assert len(X_te) == len(y_te) == len(g_te) > 0

    set_tr, set_va, set_te = set(g_tr), set(g_va), set(g_te)
    assert set_tr.isdisjoint(set_va), f"Bocor latih-val: {set_tr & set_va}"
    assert set_tr.isdisjoint(set_te), f"Bocor latih-uji: {set_tr & set_te}"
    assert set_va.isdisjoint(set_te), f"Bocor val-uji: {set_va & set_te}"
    assert len(set_va) == data.N_VAL
    assert len(set_te) == data.N_UJI


def test_dimensi_dan_normalisasi_latih():
    """Bentuk tensor (N, 64, 101) dan normalisasi berasal dari statistik latih."""
    X_tr, y_tr, X_va, y_va, X_te, y_te = data.muat(koreksi=True)
    for arr in (X_tr, X_va, X_te):
        assert arr.ndim == 3 and arr.shape[1:] == (64, 101)
        assert np.isfinite(arr).all()
    assert set(np.unique(y_tr)).issubset(set(range(11)))
    assert abs(float(X_tr.mean())) < 1e-4


def test_pemotong_dan_audio_kontinu(tmp_path: Path):
    """Pemotong jendela 1 detik dan Audio(kontinu=True) menyambung potongan berurutan tanpa celah."""
    sr = 16000
    t1 = np.sin(2 * np.pi * 440.0 * np.arange(sr * 2) / sr).astype(np.float32) * 0.5
    t2 = np.sin(2 * np.pi * 880.0 * np.arange(sr * 2) / sr).astype(np.float32) * 0.5
    _tulis_wav(tmp_path / "audio" / "a1.wav", t1, sr=sr)
    _tulis_wav(tmp_path / "audio" / "a2.wav", t2, sr=sr)

    # Beri jitter 0.25 detik pada t_mulai_host berkas kedua; mode kontinu harus menyambungnya di t=2.0s
    idx_df = pd.DataFrame([
        {"berkas": "a1.wav", "sample_rate": sr, "jumlah_sampel": len(t1), "t_mulai_host": 100.0},
        {"berkas": "a2.wav", "sample_rate": sr, "jumlah_sampel": len(t2), "t_mulai_host": 102.25},
    ])
    idx_df.to_csv(tmp_path / "audio_index.csv", index=False)

    aud = data.Audio(kontinu=True, akar_data=tmp_path)
    potongan = aud.ambil(101.5, 102.5)
    assert len(potongan) == sr
    jendela = data._jendela_ucapan(potongan)
    assert jendela is not None and len(jendela) == sr


def test_sakelar_sebelum_vs_sesudah_koreksi(monkeypatch):
    """Sakelar PROTOKOL_SPRINT2 dan parameter koreksi mengubah perilaku secara terukur."""
    assert data._status_koreksi(True) is True
    assert data._status_koreksi(False) is False

    monkeypatch.setenv("PROTOKOL_SPRINT2", "0")
    assert data._status_koreksi(None) is False

    monkeypatch.setenv("PROTOKOL_SPRINT2", "1")
    assert data._status_koreksi(None) is True