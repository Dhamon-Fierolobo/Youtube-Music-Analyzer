"""Integration test for the full analysis pipeline (pipeline.py) — offline.

Runs ``MusicAnalysisPipeline().analyze_audio`` on short synthetic audio and
asserts structural invariants only. Exact tempo/key values are intentionally
NOT asserted: they depend on librosa internals and are not stable across versions.
"""

from __future__ import annotations

import numpy as np
import pytest

from youtube_music_analyzer.models import (
    KeyAndChords,
    KeyInfo,
    Metadata,
    TempoInfo,
    YouTubeMusicAnalysis,
)
from youtube_music_analyzer import pipeline as pipeline_module
from youtube_music_analyzer.models import VocalType
from youtube_music_analyzer.pipeline import MusicAnalysisPipeline
from youtube_music_analyzer.key_chord_analyzer import NOTE_NAMES
from youtube_music_analyzer.sound_signature_extractor import DESCRIPTOR_VECTOR_SIZE


def _metadata(duration_s: float) -> Metadata:
    return Metadata(
        source_url="local://test",
        title="Test Song",
        artist="Test Artist",
        duration_s=duration_s,
        analyzed_at="2026-12-16T00:00:00+00:00",
    )


class TestPipelineAnalyzeAudio:
    def test_structure(self, click_track):
        audio, sr = click_track
        pipeline = MusicAnalysisPipeline()
        result = pipeline.analyze_audio(
            audio, sr, metadata=_metadata(len(audio) / sr), output_format="all"
        )

        assert isinstance(result, YouTubeMusicAnalysis)
        # Tempo: present and positive (exact BPM not asserted)
        assert result.tempo is not None
        assert result.tempo.global_bpm > 0.0
        assert 0.0 <= result.tempo.bpm_confidence <= 1.0
        # Key: valid note name (exact key/mode not asserted)
        assert result.key_and_chords is not None
        assert result.key_and_chords.global_key.note in NOTE_NAMES
        # Sound signature: present with a full descriptor vector
        assert result.sound_signature is not None
        assert len(result.sound_signature.descriptor_vector) == DESCRIPTOR_VECTOR_SIZE
        for value in result.sound_signature.descriptor_vector:
            assert 0.0 <= value <= 1.0
        # Outputs generated during finalize / assembly
        assert "BPM" in result.ai_replication.minimax_music_v3_prompt


class TestAnalyzeBatchErrorPath:
    """Regression test: a failing URL must yield a schema-valid error result,
    not raise ValidationError from inside the exception handler (tempo and
    key_and_chords are required fields, so None placeholders are invalid)."""

    def test_failed_url_returns_error_result_without_raising(self, monkeypatch):
        pipeline = MusicAnalysisPipeline()

        def _boom(*args, **kwargs):
            raise RuntimeError("download failed")

        monkeypatch.setattr(pipeline, "analyze", _boom)
        results = pipeline.analyze_batch(["https://www.youtube.com/watch?v=bad"])

        assert len(results) == 1
        result = results[0]
        assert isinstance(result, YouTubeMusicAnalysis)
        assert result.metadata.title == "Error"
        assert "download failed" in result.metadata.artist
        # Neutral placeholders mark the result as "not analyzed"
        assert result.tempo.bpm_confidence == 0.0
        assert result.key_and_chords.global_key.confidence == 0.0

    def test_mixed_batch_keeps_successful_results(self, monkeypatch):
        pipeline = MusicAnalysisPipeline()
        good = YouTubeMusicAnalysis(
            metadata=_metadata(10.0),
            tempo=TempoInfo(global_bpm=120.0),
            key_and_chords=KeyAndChords(global_key=KeyInfo(note="C", mode="major")),
        )

        def _selective(url, output_format="all"):
            if "bad" in url:
                raise RuntimeError("download failed")
            return good

        monkeypatch.setattr(pipeline, "analyze", _selective)
        results = pipeline.analyze_batch(["https://ok.example/x", "https://bad.example/y"])

        assert len(results) == 2
        assert results[0] is good
        assert results[1].metadata.title == "Error"


class TestExtractVocalsTypeMapping:
    """Regression test: presence entries with unknown/legacy type strings
    (e.g. \"none\" for instrumental windows) must be skipped, not silently
    mapped to VocalType.LEAD."""

    def test_unknown_presence_types_are_skipped(self, monkeypatch):
        fake_result = {
            "presence": [
                {"start_s": 0.0, "end_s": 5.0, "type": "lead", "confidence": 0.9},
                {"start_s": 5.0, "end_s": 10.0, "type": "none", "confidence": 0.2},
                {"start_s": 10.0, "end_s": 15.0, "type": "bogus", "confidence": 0.5},
            ],
            "profile": {},
        }
        monkeypatch.setattr(
            pipeline_module,
            "analyze_vocal_content",
            lambda audio, sr: fake_result,
        )

        pipeline = MusicAnalysisPipeline()
        result = pipeline._extract_vocals(np.zeros(1024), 22050)

        assert len(result.presence) == 1
        assert result.presence[0].type_ is VocalType.LEAD
        assert result.presence[0].start_s == 0.0