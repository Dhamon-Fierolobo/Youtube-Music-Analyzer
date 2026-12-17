"""Tests for sound signature extraction (sound_signature_extractor.py) — offline.

Runs on short synthetic audio; asserts structural invariants only, never exact
feature values (they depend on librosa internals and are not stable across versions).
"""

from __future__ import annotations

import numpy as np
import pytest

from youtube_music_analyzer.sound_signature_extractor import (
    DESCRIPTOR_VECTOR_SIZE,
    compute_descriptor_vector,
    compute_overall_timbre,
)

EXPECTED_TIMBRE_KEYS = {"brightness", "warmth", "fullness", "air", "harshness", "smoothness"}


class TestComputeOverallTimbre:
    def test_returns_six_keys_in_unit_range(self, sine_audio):
        audio, sr = sine_audio
        timbre = compute_overall_timbre(audio, sr)
        assert set(timbre.keys()) == EXPECTED_TIMBRE_KEYS
        for value in timbre.values():
            assert 0.0 <= value <= 1.0


class TestComputeDescriptorVector:
    def test_length_and_range(self, sine_audio):
        audio, sr = sine_audio
        vector = compute_descriptor_vector(audio, sr)
        assert len(vector) == DESCRIPTOR_VECTOR_SIZE
        for value in vector:
            assert 0.0 <= value <= 1.0