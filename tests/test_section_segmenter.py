"""Tests for section segmentation logic (section_segmenter.py) — pure functions only.

Boundary detection and labeling on real audio are exercised indirectly via the
pipeline integration test; here we focus on deterministic, side-effect-free
helpers: numbering and short-section merging.
"""

from __future__ import annotations

import pytest

from youtube_music_analyzer.section_segmenter import (
    MIN_SECTION_DURATION_S,
    _merge_short_sections,
    number_sections,
)


def _sec(label: str, start: float, end: float, confidence: float = 0.8) -> dict:
    return {
        "label": label,
        "start_s": start,
        "end_s": end,
        "duration_s": round(end - start, 3),
        "confidence": confidence,
    }


class TestNumberSections:
    """SDD §9.1: verse/chorus labels are numbered from 1 (verse_1, chorus_2,
    ...); all other taxonomy labels stay unnumbered."""

    def test_first_verse_is_numbered_from_one(self):
        # SDD examples always show "verse_1" for the first verse — never a bare "verse".
        sections = [_sec("verse", 0.0, 10.0), _sec("verse", 20.0, 30.0)]
        out = number_sections(sections)
        assert [s["label"] for s in out] == ["verse_1", "verse_2"]

    def test_single_chorus_is_numbered(self):
        sections = [_sec("intro", 0.0, 5.0), _sec("chorus", 5.0, 15.0)]
        out = number_sections(sections)
        assert [s["label"] for s in out] == ["intro", "chorus_1"]

    def test_intro_and_outro_never_numbered(self):
        sections = [
            _sec("intro", 0.0, 5.0),
            _sec("chorus", 5.0, 15.0),
            _sec("outro", 15.0, 20.0),
        ]
        out = number_sections(sections)
        assert [s["label"] for s in out] == ["intro", "chorus_1", "outro"]

    def test_bridge_stays_unnumbered(self):
        sections = [
            _sec("verse", 0.0, 10.0),
            _sec("bridge", 10.0, 20.0),
            _sec("chorus", 20.0, 30.0),
        ]
        out = number_sections(sections)
        assert [s["label"] for s in out] == ["verse_1", "bridge", "chorus_1"]

    def test_multiple_choruses_numbered_sequentially(self):
        sections = [
            _sec("chorus", 0.0, 10.0),
            _sec("verse", 10.0, 20.0),
            _sec("chorus", 20.0, 30.0),
            _sec("chorus", 30.0, 40.0),
        ]
        out = number_sections(sections)
        assert [s["label"] for s in out] == [
            "chorus_1", "verse_1", "chorus_2", "chorus_3",
        ]

    def test_numbering_is_idempotent(self):
        # Already-numbered labels pass through unchanged on a second run.
        sections = [_sec("verse", 0.0, 10.0), _sec("chorus", 10.0, 20.0)]
        number_sections(sections)
        out = number_sections(sections)
        assert [s["label"] for s in out] == ["verse_1", "chorus_1"]


class TestMergeShortSections:
    def test_short_section_merged_with_next(self):
        # Note: merging only happens for >2 sections (<=2 are returned as-is).
        sections = [
            _sec("intro", 0.0, 5.0),
            _sec("verse", 5.0, 7.0),   # too short (< MIN_SECTION_DURATION_S)
            _sec("chorus", 7.0, 17.0),
        ]
        out = _merge_short_sections(sections)
        assert len(out) == 2
        merged = out[1]
        assert merged["start_s"] == pytest.approx(5.0)
        assert merged["end_s"] == pytest.approx(17.0)
        # Label comes from the longer section (chorus, 10s vs verse 2s)
        assert merged["label"] == "chorus"
        assert merged["duration_s"] == pytest.approx(12.0)

    def test_long_sections_untouched(self):
        sections = [
            _sec("verse", 0.0, 10.0),
            _sec("chorus", 10.0, 20.0),
        ]
        out = _merge_short_sections(sections)
        assert len(out) == 2
        assert [s["label"] for s in out] == ["verse", "chorus"]

    def test_trailing_short_section_kept(self):
        # A short final section cannot be merged with a next one — kept as-is.
        sections = [
            _sec("verse", 0.0, 10.0),
            _sec("outro", 10.0, 11.5),
        ]
        out = _merge_short_sections(sections)
        assert len(out) == 2
        assert out[1]["label"] == "outro"

    def test_two_or_fewer_sections_returned_as_is(self):
        sections = [_sec("verse", 0.0, 2.0)]
        out = _merge_short_sections(sections)
        assert len(out) == 1
