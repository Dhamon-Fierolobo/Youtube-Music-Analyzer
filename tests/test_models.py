"""Tests for data models (models.py) — validation and serialization round-trips.

The previously-broken fallback constructors (``TempoInfo(global_bpm=...)``
without confidence, ``KeyInfo(...)`` without confidence, ``VocalContent()``,
``SoundSignature()``) now have neutral defaults and are covered by
``TestFallbackConstructors`` below. Tests elsewhere construct fully-valid
objects explicitly.
"""

from __future__ import annotations

import json

import pytest
from pydantic import ValidationError

from youtube_music_analyzer.models import (
    AnalysisResult,
    CompressionLevel,
    KeyAndChords,
    KeyInfo,
    Metadata,
    OverallTimbre,
    Section,
    SoundSignature,
    TempoInfo,
    VocalContent,
    VocalPresence,
    VocalProfile,
    VocalType,
    YouTubeMusicAnalysis,
)


def _valid_metadata() -> Metadata:
    return Metadata(
        source_url="local://test",
        title="Test Song",
        artist="Test Artist",
        duration_s=10.0,
        analyzed_at="2026-12-16T00:00:00+00:00",
    )


def _valid_tempo() -> TempoInfo:
    return TempoInfo(global_bpm=120.0, bpm_confidence=0.9)


def _valid_key_and_chords() -> KeyAndChords:
    return KeyAndChords(global_key=KeyInfo(note="C", mode="major", confidence=0.85))


def _valid_sound_signature() -> SoundSignature:
    return SoundSignature(
        overall_timbre=OverallTimbre(
            brightness=0.5, warmth=0.6, fullness=0.7, air=0.3, harshness=0.2, smoothness=0.8
        )
    )


def _valid_vocal_content() -> VocalContent:
    return VocalContent(profile=VocalProfile(vocal_density=0.5))


def _valid_analysis() -> YouTubeMusicAnalysis:
    return YouTubeMusicAnalysis(
        metadata=_valid_metadata(),
        tempo=_valid_tempo(),
        key_and_chords=_valid_key_and_chords(),
        sound_signature=_valid_sound_signature(),
        vocal_content=_valid_vocal_content(),
    )


class TestMetadata:
    def test_minimal_construction(self):
        meta = _valid_metadata()
        assert meta.title == "Test Song"
        assert meta.analyzer_version == "1.0.0"

    def test_missing_required_field_raises(self):
        with pytest.raises(ValidationError):
            Metadata(source_url="local://x", title="t", artist="a", duration_s=1.0)  # no analyzed_at


class TestTempoInfo:
    def test_confidence_bounds(self):
        with pytest.raises(ValidationError):
            TempoInfo(global_bpm=120.0, bpm_confidence=1.5)

    def test_defaults(self):
        tempo = _valid_tempo()
        assert tempo.tempo_changes == []
        assert tempo.beat_grid.onset_times_ms == []


class TestSection:
    def test_duration_property(self):
        section = Section(label="verse_1", start_s=10.0, end_s=25.5)
        assert section.duration_s == pytest.approx(15.5)


class TestAnalysisResultFinalize:
    def test_finalize_happy_path(self):
        """A fully-populated AnalysisResult finalizes into a valid analysis."""
        result = AnalysisResult(
            audio_path="test",
            sample_rate=22050,
            duration_s=10.0,
            metadata=_valid_metadata(),
            tempo=_valid_tempo(),
            key_and_chords=_valid_key_and_chords(),
            sound_signature=_valid_sound_signature(),
            vocal_content=_valid_vocal_content(),
        )
        analysis = result.finalize()
        assert isinstance(analysis, YouTubeMusicAnalysis)
        assert analysis.metadata.title == "Test Song"
        assert analysis.tempo.global_bpm == 120.0
        # Outputs are generated during finalize
        assert "BPM" in analysis.ai_replication.minimax_music_v3_prompt
        assert isinstance(analysis.ai_replication.ace_step_15_schema, dict)


class TestFallbackConstructors:
    """Regression tests for the fallback/default construction paths used by
    AnalysisResult.finalize() and pipeline error results (previously these
    raised ValidationError because required fields had no defaults)."""

    def test_tempo_info_without_confidence(self):
        tempo = TempoInfo(global_bpm=120.0)
        assert 0.0 <= tempo.bpm_confidence <= 1.0

    def test_key_info_without_confidence(self):
        key = KeyInfo(note="C", mode="major")
        assert 0.0 <= key.confidence <= 1.0

    def test_vocal_content_default_factory(self):
        content = VocalContent()
        assert content.presence == []
        assert 0.0 <= content.profile.vocal_density <= 1.0

    def test_sound_signature_default_factory(self):
        sig = SoundSignature()
        assert 0.0 <= sig.overall_timbre.brightness <= 1.0
        assert len(sig.descriptor_vector) == 0

    def test_finalize_with_empty_result(self):
        """An entirely empty AnalysisResult must finalize without raising."""
        analysis = AnalysisResult().finalize()
        assert isinstance(analysis, YouTubeMusicAnalysis)
        assert analysis.metadata.title == "Unknown"
        assert analysis.tempo.global_bpm == 120.0
        assert analysis.key_and_chords.global_key.note == "C"
        # AI replication outputs are generated during finalize
        assert "BPM" in analysis.ai_replication.minimax_music_v3_prompt
        assert isinstance(analysis.ai_replication.ace_step_15_schema, dict)


class TestCompressionLevel:
    """Regression test: the sound signature extractor emits "medium-high"
    (used in the SDD §6.6/§7.1 canonical examples); it must be a valid enum
    value so the pipeline cannot silently downgrade it to "medium"."""

    def test_medium_high_is_a_valid_level(self):
        assert CompressionLevel("medium-high") is CompressionLevel.MEDIUM_HIGH

    @pytest.mark.parametrize("value", ["light", "medium", "medium-high", "heavy", "brickwall"])
    def test_all_extractor_bands_are_valid(self, value):
        # Every band the extractor can emit must survive enum conversion.
        assert CompressionLevel(value).value == value


class TestCanonicalJsonAliases:
    """Regression test: canonical JSON must use schema field names (SDD §7.1).

    VocalPresence.type_ carries alias="type"; serialization previously emitted
    the Python field name "type_", which does not match the SDD schema.
    """

    def _analysis_with_presence(self) -> YouTubeMusicAnalysis:
        analysis = _valid_analysis()
        analysis.vocal_content.presence = [
            VocalPresence(start_s=0.0, end_s=5.0, type_=VocalType.LEAD)
        ]
        return analysis

    def test_to_json_uses_alias_not_python_field_name(self):
        data = json.loads(self._analysis_with_presence().to_json())
        vp = data["vocal_content"]["presence"][0]
        assert "type" in vp
        assert "type_" not in vp
        assert vp["type"] == "lead"

    def test_alias_json_round_trips(self):
        analysis = self._analysis_with_presence()
        restored = YouTubeMusicAnalysis.from_dict(json.loads(analysis.to_json()))
        assert restored.vocal_content.presence[0].type_ is VocalType.LEAD


class TestRoundTrip:
    def test_json_round_trip(self):
        analysis = _valid_analysis()
        json_str = analysis.to_json(indent=2)
        restored = YouTubeMusicAnalysis.from_dict(json.loads(json_str))
        assert restored.metadata.title == "Test Song"
        assert restored.tempo.global_bpm == 120.0
        assert restored.key_and_chords.global_key.note == "C"
