"""Tests for tempo tracking (tempo_tracker.py) — pure helpers + a smoke test.

Exact BPM values are intentionally NOT asserted on synthetic audio; only
structural invariants and the autocorrelation/peak-finding primitives.
"""

from __future__ import annotations

import numpy as np
import pytest

from youtube_music_analyzer.tempo_tracker import (
    _autocorr,
    _find_peaks,
    analyze_tempo,
)


class TestAutocorr:
    def test_shape_and_lag_zero_peak(self):
        t = np.arange(2000) / 22050.0
        x = np.sin(2 * np.pi * 5.0 * t)
        r = _autocorr(x)
        assert len(r) == len(x)
        # Autocorrelation of any real signal is maximal at lag 0
        assert int(np.argmax(r)) == 0

    def test_constant_signal_is_zero(self):
        x = np.ones(500) * 3.0
        r = _autocorr(x)
        assert np.allclose(r, 0.0)


class TestFindPeaks:
    def test_finds_clear_peaks(self):
        env = np.zeros(100)
        env[20] = 1.0
        env[60] = 0.8
        peaks, heights = _find_peaks(env, min_frac=0.25, min_sep=2)
        assert set(peaks.tolist()) == {20, 60}
        assert len(heights) == 2

    def test_empty_envelope_returns_empty(self):
        peaks, heights = _find_peaks(np.zeros(10))
        assert len(peaks) == 0
        assert len(heights) == 0

    def test_min_separation_keeps_taller_peak(self):
        env = np.zeros(50)
        env[10] = 1.0
        env[11] = 0.9   # too close to index 10 — should be dropped
        peaks, _ = _find_peaks(env, min_frac=0.25, min_sep=5)
        assert list(peaks) == [10]


class TestAnalyzeTempoSmoke:
    def test_structure_only(self, click_track):
        audio, sr = click_track
        result = analyze_tempo(audio, sr)
        assert isinstance(result["global_bpm"], float)
        assert result["global_bpm"] > 0.0
        assert 0.0 <= result["bpm_confidence"] <= 1.0
        assert isinstance(result["tempo_changes"], list)
        assert len(result["tempo_changes"]) >= 0  # structure only; may be empty