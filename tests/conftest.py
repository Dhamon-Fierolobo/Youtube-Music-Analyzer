"""Shared fixtures for the YouTube Music Analyzer test suite.

All tests run fully offline on synthetic audio — no network access and no
YouTube downloads are required.
"""

from __future__ import annotations

import numpy as np
import pytest

SAMPLE_RATE = 22050


@pytest.fixture(scope="session")
def sr() -> int:
    return SAMPLE_RATE


@pytest.fixture(scope="session")
def sine_audio(sr):
    """4 seconds of a 220 Hz tone with a slow amplitude envelope."""
    t = np.arange(int(4 * sr)) / sr
    audio = 0.5 * np.sin(2 * np.pi * 220.0 * t)
    return audio, sr


@pytest.fixture(scope="session")
def click_track(sr):
    """6 seconds of a steady ~120 BPM click track (quarter-note pulses)."""
    duration = 6.0
    audio = np.zeros(int(duration * sr), dtype=np.float64)
    beat_interval = 0.5  # 120 BPM
    t = 0.0
    while t < duration:
        start = int(t * sr)
        n = min(int(0.05 * sr), len(audio) - start)
        if n > 0:
            audio[start : start + n] += np.hanning(n) * (np.random.default_rng(42).standard_normal(n) * 0.3 + 1.0)
        t += beat_interval
    return audio, sr
