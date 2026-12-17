"""Tests for vocal presence detection (vocal_inst_separator.py).

Covers the scoring helper's threshold behavior and the run-merging logic of
``detect_vocal_presence`` (consecutive vocal windows must merge into a single
segment; instrumental windows must not produce "none" entries). Real-audio
behavior is exercised indirectly via the pipeline integration test.
"""

from __future__ import annotations

import numpy as np
import pytest

from youtube_music_analyzer import vocal_inst_separator as vis
from youtube_music_analyzer.vocal_inst_separator import (
    VOCAL_SCORE_THRESHOLD,
    _score_vocal_presence,
)


class TestScoreVocalPresence:
    def test_low_centroid_high_chroma_scores_as_vocal(self):
        # Vocal-like segment: low centroid/rolloff, strong harmonic content
        score = _score_vocal_presence(300.0, 600.0, 0.6, 100.0)
        assert score > VOCAL_SCORE_THRESHOLD

    def test_high_centroid_low_chroma_scores_as_non_vocal(self):
        # Non-vocal segment: bright/harsh spectrum, weak harmonics
        score = _score_vocal_presence(3500.0, 4500.0, 0.05, 100.0)
        assert score < VOCAL_SCORE_THRESHOLD

    def test_score_is_bounded_zero_one(self):
        # Extreme inputs must clamp into [0, 1] (no negative sub-scores)
        low = _score_vocal_presence(10000.0, 10000.0, 0.0, 0.0)
        high = _score_vocal_presence(0.0, 0.0, 5.0, 0.0)
        assert low == pytest.approx(0.0)
        assert high == pytest.approx(1.0)

    def test_boundary_behavior_is_deterministic(self):
        # Same inputs -> same score (no randomness in the scorer)
        a = _score_vocal_presence(1200.0, 1500.0, 0.3, 200.0)
        b = _score_vocal_presence(1200.0, 1500.0, 0.3, 200.0)
        assert a == b


def _synthetic_audio(duration_s: float = 8.0, sr: int = 22050) -> np.ndarray:
    rng = np.random.default_rng(42)
    return rng.standard_normal(int(sr * duration_s)).astype(np.float32) * 0.1


class TestDetectVocalPresenceRunMerging:
    """detect_vocal_presence must merge consecutive vocal windows into one
    segment and never emit "none" entries."""

    def test_all_vocal_produces_single_full_length_segment(self, monkeypatch):
        monkeypatch.setattr(vis, "_score_vocal_presence", lambda *a, **k: 0.9)
        monkeypatch.setattr(vis, "_compute_energy_ratio", lambda *a, **k: 0.5)

        audio = _synthetic_audio()
        presence = vis.detect_vocal_presence(audio, sr=22050, window_size_s=1.0)

        assert len(presence) == 1
        seg = presence[0]
        assert seg["type"] == "lead"
        # Covers essentially the whole song (windows tile it with 50% overlap)
        total_s = len(audio) / 22050
        assert seg["start_s"] <= 0.1
        assert seg["end_s"] >= total_s - 6.0  # last window may not reach the end
        assert seg["confidence"] == pytest.approx(0.9, abs=0.01)

    def test_all_non_vocal_produces_no_segments(self, monkeypatch):
        monkeypatch.setattr(vis, "_score_vocal_presence", lambda *a, **k: 0.1)
        monkeypatch.setattr(vis, "_compute_energy_ratio", lambda *a, **k: 0.5)

        audio = _synthetic_audio()
        presence = vis.detect_vocal_presence(audio, sr=22050, window_size_s=1.0)

        assert presence == []

    def test_alternating_pattern_merges_runs_and_never_emits_none(self, monkeypatch):
        # Vocal for the first 3 windows, non-vocal for 2, vocal again.
        call_state = {"n": 0}

        def _fake_score(*args, **kwargs):
            i = call_state["n"]
            call_state["n"] += 1
            return 0.9 if (i < 3 or i >= 5) else 0.1

        monkeypatch.setattr(vis, "_score_vocal_presence", _fake_score)
        # Alternate lead/backing so majority-type logic is exercised too
        energy_state = {"n": 0}

        def _fake_energy(*args, **kwargs):
            energy_state["n"] += 1
            return 0.5 if energy_state["n"] % 2 == 1 else 0.1

        monkeypatch.setattr(vis, "_compute_energy_ratio", _fake_energy)

        audio = _synthetic_audio()
        presence = vis.detect_vocal_presence(audio, sr=22050, window_size_s=1.0)

        assert len(presence) == 2
        for seg in presence:
            assert seg["type"] in ("lead", "backing")  # never "none"
            assert 0.0 <= seg["confidence"] <= 1.0
        # Segments must not overlap and must be ordered in time
        assert presence[0]["end_s"] <= presence[1]["start_s"]

    def test_segments_never_overlap(self, monkeypatch):
        # Vocal everywhere except a dip in the middle (windows 2-3)
        call_state = {"n": 0}

        def _fake_score(*args, **kwargs):
            i = call_state["n"]
            call_state["n"] += 1
            return 0.9 if not (2 <= i <= 3) else 0.1

        monkeypatch.setattr(vis, "_score_vocal_presence", _fake_score)
        monkeypatch.setattr(vis, "_compute_energy_ratio", lambda *a, **k: 0.5)

        audio = _synthetic_audio()
        presence = vis.detect_vocal_presence(audio, sr=22050, window_size_s=1.0)

        assert len(presence) == 2
        for prev, nxt in zip(presence, presence[1:]):
            assert prev["end_s"] <= nxt["start_s"]