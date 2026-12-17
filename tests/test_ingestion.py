"""Tests for audio ingestion helpers (ingestion.py) — offline only.

No network access: cache-key computation is pure; normalization and validation
are exercised on synthetic in-memory/tmp WAV files written with soundfile.
"""

from __future__ import annotations

import numpy as np
import pytest
import soundfile as sf

from youtube_music_analyzer.ingestion import (
    _compute_cache_key,
    normalize_audio,
    validate_audio,
)


class TestComputeCacheKey:
    def test_deterministic(self):
        k1 = _compute_cache_key("https://example.com/v", 22050, 1)
        k2 = _compute_cache_key("https://example.com/v", 22050, 1)
        assert k1 == k2

    def test_length_and_hex(self):
        key = _compute_cache_key("https://example.com/v", 22050, 1)
        assert len(key) == 16
        int(key, 16)  # parses as hex

    def test_varies_with_inputs(self):
        base = _compute_cache_key("https://example.com/v", 22050, 1)
        assert base != _compute_cache_key("https://example.com/other", 22050, 1)
        assert base != _compute_cache_key("https://example.com/v", 44100, 1)
        assert base != _compute_cache_key("https://example.com/v", 22050, 2)


class TestNormalizeAudio:
    def test_peak_normalized_to_minus_0_1dbfs(self):
        audio = np.array([0.0, 0.5, -0.25])
        out = normalize_audio(audio)
        assert np.max(np.abs(out)) == pytest.approx(0.988, abs=1e-3)

    def test_silence_unchanged(self):
        audio = np.zeros(100)
        out = normalize_audio(audio)
        assert np.allclose(out, 0.0)


class TestValidateAudio:
    def test_valid_wav(self, tmp_path, sr):
        t = np.arange(int(1.5 * sr)) / sr
        audio = 0.3 * np.sin(2 * np.pi * 220.0 * t)
        wav_path = tmp_path / "test.wav"
        sf.write(str(wav_path), audio, sr)

        info = validate_audio(wav_path)
        assert info["sample_rate"] == sr
        assert info["channels"] == 1
        # soundfile writes PCM_16 by default for float input → bit depth parsed from subtype
        assert info["bit_depth"] >= 16
        assert info["is_silent"] is False
        assert info["duration_s"] == pytest.approx(1.5, abs=0.05)
        assert info["rms_level"] > 0.0
        assert info["file_size_bytes"] > 0

    def test_silent_wav_flagged(self, tmp_path, sr):
        audio = np.zeros(int(1.0 * sr))
        wav_path = tmp_path / "silence.wav"
        sf.write(str(wav_path), audio, sr)

        info = validate_audio(wav_path)
        assert info["is_silent"] is True