"""Tests for key & chord analysis logic (key_chord_analyzer.py) — pure functions only.

``estimate_key`` is exercised on a synthetic chroma matrix; the Krumhansl-Schmuckler
score landscape and tiebreaker are tested with fabricated score dicts so no audio
is required. Exact key/mode outcomes on real audio are intentionally NOT asserted
(they depend on librosa internals) — only structural invariants.
"""

from __future__ import annotations

import numpy as np

from youtube_music_analyzer.key_chord_analyzer import (
    NOTE_NAMES,
    _chord_template,
    _count_chord_roots,
    _find_dominant_chords,
    _ks_key_scores,
    _tiebreak_key,
    estimate_key,
)


class TestFindDominantChords:
    """Template matching must cover chord qualities beyond major triads."""

    @staticmethod
    def _chroma_for(pitch_classes):
        chroma = np.zeros((12, 64))
        for pc in pitch_classes:
            chroma[pc] = 1.0
        return chroma

    def test_major_triad_detected(self):
        # C major triad: C(0), E(4), G(7)
        chords = _find_dominant_chords(self._chroma_for((0, 4, 7)), 0, 64, 0.023)
        assert any(c["chord"] == "C" for c in chords)

    def test_minor_triad_detected_as_minor_not_major(self):
        # A minor triad: A(9), C(0), E(4) — must be reported as "Am", not "A"
        chords = _find_dominant_chords(self._chroma_for((9, 0, 4)), 0, 64, 0.023)
        names = [c["chord"] for c in chords]
        assert "Am" in names
        assert "A" not in names

    def test_diminished_triad_detected(self):
        # B diminished: B(11), D(2), F(5) — must be reported as "Bdim"
        chords = _find_dominant_chords(self._chroma_for((11, 2, 5)), 0, 64, 0.023)
        assert any(c["chord"] == "Bdim" for c in chords)

    def test_augmented_triad_detected(self):
        # C augmented: C(0), E(4), G#(8). Augmented triads are symmetric,
        # so any of the three enharmonic roots (C/E/G#) is a valid detection.
        chords = _find_dominant_chords(self._chroma_for((0, 4, 8)), 0, 64, 0.023)
        names = {c["chord"] for c in chords}
        assert names & {"Caug", "Eaug", "G#aug"}

    def test_repeated_chord_emitted_once(self):
        # A constant chroma landscape yields a single chord entry (no repeats).
        chords = _find_dominant_chords(self._chroma_for((0, 4, 7)), 0, 64, 0.023)
        assert len(chords) == 1


class TestChordTemplate:
    def test_major_mask_has_three_ones_at_root_intervals(self):
        # C major (root 0): tones at pitch classes 0, 4, 7
        mask = _chord_template(0, (0, 4, 7))
        assert sum(mask) == 3
        assert mask[0] == mask[4] == mask[7] == 1

    def test_mask_is_offset_by_root(self):
        # A minor (root 9): tones at pitch classes 9, 0, 4 (wraps around)
        mask = _chord_template(9, (0, 3, 7))
        assert sum(mask) == 3
        assert mask[9] == mask[0] == mask[4] == 1


class TestCountChordRoots:
    def test_counts_across_sections(self):
        chords = [
            {"progression": [{"chord": "C"}, {"chord": "G"}]},
            {"progression": [{"chord": "C"}, {"chord": "F"}, {"chord": "C"}]},
        ]
        counts = _count_chord_roots(chords)
        assert counts == {"C": 3, "G": 1, "F": 1}

    def test_empty_progression(self):
        assert _count_chord_roots([{"progression": []}]) == {}

    def test_missing_progression_key(self):
        assert _count_chord_roots([{}]) == {}


class TestKsKeyScores:
    def test_returns_24_keys(self):
        chroma = np.ones(12, dtype=float)
        scores = _ks_key_scores(chroma)
        assert len(scores) == 24
        assert all(mode in ("major", "minor") for _, mode in scores)


class TestTiebreakKey:
    def test_clear_winner_left_untouched(self):
        scores = {}
        for root in range(12):
            for mode in ("major", "minor"):
                scores[(root, mode)] = 1.0 if (root == 5 and mode == "major") else 0.01
        # second-best is far below base -> no tiebreak
        note, mode = _tiebreak_key(scores, 5, "major", 1.0, {"C": 10})
        assert (note, mode) == ("F", "major")

    def test_flat_landscape_prefers_dominant_root(self):
        # Flat landscape: top keys close together; chord roots dominated by C.
        scores = {}
        for root in range(12):
            scores[(root, "major")] = 1.0 if root == 5 else 0.95
            scores[(root, "minor")] = 0.9
        note, mode = _tiebreak_key(scores, 5, "major", 1.0, {"C": 8, "G": 2})
        # C major candidate (root index 0) should win over F major when it is the dominant root
        assert note == "C"
        assert mode in ("major", "minor")

    def test_no_root_counts_returns_base(self):
        scores = {(r, m): 1.0 for r in range(12) for m in ("major", "minor")}
        note, mode = _tiebreak_key(scores, 5, "major", 1.0, {})
        assert (note, mode) == ("F", "major")


class TestEstimateKey:
    def test_synthetic_chroma_returns_valid_key(self):
        # 12 x T matrix peaked on C major profile — should land near C/G.
        t = np.arange(50)
        chroma = np.zeros((12, 50))
        for i in range(12):
            chroma[i] = (1.0 if i == 0 else 0.2) * (1 + 0.01 * t)
        note, mode, confidence = estimate_key(chroma)
        assert note in NOTE_NAMES
        assert mode in ("major", "minor")
        assert 0.0 <= confidence <= 1.0

    def test_confidence_bounded_on_flat_chroma(self):
        chroma = np.ones((12, 20)) * 0.5
        note, mode, confidence = estimate_key(chroma)
        assert note in NOTE_NAMES
        assert 0.0 <= confidence <= 1.0