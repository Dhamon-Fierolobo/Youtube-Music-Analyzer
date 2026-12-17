"""Regression tests for audit issues #10-#18 and #20.

Locks in the fixes made for:
  #10 source-separation dispatcher (Demucs/Spleeter/spectral fallback)
  #11 pitch-tracking vocal range estimation
  #12 measured per-instrument presence timelines
  #13 measured section instrumentation map (energy/density/vocal_type)
  #14 chords aligned to real sections
  #15 SDD §9.2 detection fields + interlude label
  #16 per-section keys and key-change detection wired in
  #17 onset-snapped boundary refinement (NFR-4)
  #18 validation overlap/gap math surfaced via logs
  #20 decade era tags and canonical genre casing

All tests run fully offline on synthetic audio.
"""

from __future__ import annotations

import numpy as np
import pytest

from youtube_music_analyzer import vocal_inst_separator as vis
from youtube_music_analyzer.instrument_classifier import (
    _segments_from_activity,
    detect_instruments,
    get_presence_timeline,
)
from youtube_music_analyzer.key_chord_analyzer import analyze_key_and_chords
from youtube_music_analyzer.models import (
    KeyAndChords,
    KeyInfo,
    Metadata,
    Section,
    TempoInfo,
    YouTubeMusicAnalysis,
)
from youtube_music_analyzer.pipeline import MusicAnalysisPipeline
from youtube_music_analyzer.section_segmenter import (
    _label_section,
    _refine_boundaries,
    detect_boundaries,
    label_sections,
    map_instrumentation_to_sections,
)
from youtube_music_analyzer.sound_signature_extractor import (
    VALID_ERA_TAGS,
    _detect_era,
    _detect_genre_families,
)


# ─────────────────────── #10 Separation dispatcher ──────────────────


class TestSeparateVocalInstDispatcher:
    def test_spectral_fallback_when_no_backend_installed(self, sine_audio):
        audio, sr = sine_audio
        vocals, inst, method = vis.separate_vocal_inst(audio, sr)
        assert method == "spectral"
        assert len(vocals) == len(audio)
        assert len(inst) == len(audio)

    def test_demucs_preferred_when_available(self, monkeypatch, sine_audio):
        audio, sr = sine_audio
        fake_vocals = np.ones_like(audio) * 0.5
        fake_inst = np.zeros_like(audio)
        monkeypatch.setattr(
            vis, "separate_vocal_inst_demucs", lambda a, s: (fake_vocals, fake_inst)
        )
        vocals, inst, method = vis.separate_vocal_inst(audio, sr)
        assert method == "demucs"
        assert np.allclose(vocals, fake_vocals)

    def test_spleeter_used_when_demucs_missing(self, monkeypatch, sine_audio):
        audio, sr = sine_audio

        def _no_demucs(a, s):
            raise ImportError("demucs not installed")

        fake_inst = np.zeros_like(audio)
        monkeypatch.setattr(vis, "separate_vocal_inst_demucs", _no_demucs)
        monkeypatch.setattr(
            vis, "separate_vocal_inst_spleeter", lambda a, s: (audio * 0.3, fake_inst)
        )
        _, _, method = vis.separate_vocal_inst(audio, sr)
        assert method == "spleeter"

    def test_analyze_vocal_content_reports_method(self, monkeypatch, sine_audio):
        audio, sr = sine_audio
        monkeypatch.setattr(
            vis,
            "separate_vocal_inst",
            lambda a, s: (a, np.zeros_like(a), "spectral"),
        )
        result = vis.analyze_vocal_content(audio, sr)
        assert result["separation_method"] == "spectral"
        assert "presence" in result and "profile" in result


# ─────────────────────── #11 Vocal range estimation ──────────────────


def _note_to_midi(note: str) -> int:
    import librosa
    return int(round(float(librosa.hz_to_midi(librosa.note_to_hz(note)))))


class TestEstimateVocalRange:
    def test_known_pitches_tracked_with_octaves(self):
        # Alternating A3 (220 Hz) and A4 (440 Hz) — a real f0 tracker must
        # recover roughly these notes with correct octaves.
        sr = 22050
        t = np.arange(int(6 * sr)) / sr
        freq = np.where((t % 1.0) < 0.5, 220.0, 440.0)
        audio = 0.4 * np.sin(2 * np.pi * np.cumsum(freq) / sr)

        low, high = vis._estimate_vocal_range(audio, sr)
        # Note names must carry an octave digit (the old chroma hack did not).
        import re
        assert re.fullmatch(r"[A-G][#b]?\d+", low), low
        assert re.fullmatch(r"[A-G][#b]?\d+", high), high
        assert abs(_note_to_midi(low) - 57) <= 2   # A3 = midi 57
        assert abs(_note_to_midi(high) - 69) <= 2  # A4 = midi 69

    def test_silent_audio_falls_back_to_default(self):
        sr = 22050
        audio = np.zeros(sr)  # 1 second of silence
        low, high = vis._estimate_vocal_range(audio, sr)
        assert (low, high) == ("C3", "C5")


# ─────────────────────── #12 Instrument presence timelines ──────────────────


class TestInstrumentPresence:
    def test_family_timeline_is_measured(self, click_track):
        audio, sr = click_track
        segments = get_presence_timeline(audio, sr, family="percussion")
        assert isinstance(segments, list)
        for seg in segments:
            assert seg["start_s"] < seg["end_s"]

    def test_detected_instruments_have_bounded_presence(self, click_track):
        audio, sr = click_track
        duration = len(audio) / sr
        instruments = detect_instruments(audio, sr)
        assert instruments, "click track should detect at least percussion"
        for inst in instruments:
            p = inst["presence"]
            assert 0.0 <= p["start_s"] <= p["end_s"] <= duration + 0.1
            assert len(p["active_segments"]) >= 1
            assert 0.0 <= inst["confidence"] <= 1.0

    def test_segments_from_activity_splits_quiet_gap(self):
        times = np.arange(100) * 0.5  # 50 s of frames
        activity = np.full(100, 0.5)
        activity[30:60] = 0.001  # long quiet stretch below any floor
        segments, prominence = _segments_from_activity(times, activity, "strings")
        assert len(segments) == 2
        assert segments[0]["end_s"] < segments[1]["start_s"]

    def test_constant_activity_is_one_segment(self):
        times = np.arange(50) * 0.5
        activity = np.full(50, 0.4)
        segments, prominence = _segments_from_activity(times, activity, "strings")
        assert len(segments) == 1
        assert prominence == pytest.approx(1.0)


# ─────────────────────── #13 Section instrumentation map ──────────────────


def _two_level_audio(sr: int):
    """8 s audio: quiet first half, loud clicky second half."""
    n = int(8 * sr)
    audio = np.zeros(n)
    t = np.arange(n) / sr
    # Quiet low-amplitude tone in the first 4 s
    audio[: n // 2] = 0.05 * np.sin(2 * np.pi * 220.0 * t[: n // 2])
    # Loud noise bursts (onsets) in the second 4 s
    rng = np.random.default_rng(7)
    for start in np.arange(4.0, 8.0, 0.5):
        i0 = int(start * sr)
        burst = rng.standard_normal(int(0.05 * sr)) * 0.9
        audio[i0 : i0 + len(burst)] += burst
    return audio


class TestMapInstrumentationToSections:
    def test_energy_and_density_measured_from_audio(self):
        sr = 22050
        audio = _two_level_audio(sr)
        sections = [
            {"label": "verse_1", "start_s": 0.0, "end_s": 4.0},
            {"label": "chorus_1", "start_s": 4.0, "end_s": 8.0},
        ]
        out = map_instrumentation_to_sections(sections, [], audio=audio, sr=sr)
        assert len(out) == 2
        # Loudness must actually differ between the halves (not label-based constants).
        assert out[1]["energy_level"] > out[0]["energy_level"]
        assert 0.0 <= out[0]["energy_level"] <= 1.0
        assert 0.0 <= out[1]["energy_level"] <= 1.0
        # The clicky half has far more onsets than the median → denser.
        assert out[1]["density_level"] in ("dense", "very_dense")

    def test_vocal_type_from_overlapping_presence(self):
        sections = [
            {"label": "verse_1", "start_s": 0.0, "end_s": 4.0},
            {"label": "chorus_1", "start_s": 4.0, "end_s": 8.0},
        ]
        presence = [{"start_s": 3.0, "end_s": 9.0, "type": "lead"}]
        out = map_instrumentation_to_sections(sections, [], vocal_presence=presence)
        assert out[1]["vocal_type"] == "lead"

    def test_no_audio_gives_neutral_values(self):
        sections = [{"label": "chorus_1", "start_s": 0.0, "end_s": 30.0}]
        out = map_instrumentation_to_sections(sections, [])
        assert out[0]["energy_level"] == 0.5
        assert out[0]["density_level"] == "medium"
        assert out[0]["vocal_type"] is None


# ─────────────────────── #14/#16 Section-aligned chords & keys ──────────────────


class TestSectionAlignedChordsAndKeys:
    def test_section_keys_and_changes_computed(self, click_track):
        audio, sr = click_track
        sections = [
            {"label": "intro", "start_s": 0.0, "end_s": 3.0},
            {"label": "verse_1", "start_s": 3.0, "end_s": 6.0},
        ]
        result = analyze_key_and_chords(audio, sr, sections=sections)
        assert len(result["section_keys"]) == 2
        assert [k["section_label"] for k in result["section_keys"]] == ["intro", "verse_1"]
        for k in result["section_keys"]:
            assert k["mode"] in ("major", "minor")
            assert 0.0 <= k["confidence"] <= 1.0
        assert isinstance(result["key_changes"], list)

    def test_standalone_call_has_no_section_keys(self, sine_audio):
        audio, sr = sine_audio
        result = analyze_key_and_chords(audio, sr)
        assert "section_keys" not in result
        assert "key_changes" not in result


# ─────────────────────── #15 §9.2 fields + interlude label ──────────────────


class TestSectionDetectionFields:
    def test_label_section_returns_92_fields(self):
        features = {"energy": 0.3, "centroid": 2000.0, "chroma_entropy": 1.0,
                    "onset_density": 5.0, "flux_std": 0.5}
        context = {"e_mean": 0.3, "e_std": 0.1, "entropy_median": 1.0, "onset_median": 5.0}
        out = _label_section(1, 4, 10.0, features, 40.0, context)
        assert "detection_method" in out and isinstance(out["detection_method"], list)
        assert "alternative_labels" in out and isinstance(out["alternative_labels"], list)

    def test_quiet_sparse_middle_section_is_interlude(self):
        features = {"energy": 0.1, "centroid": 1500.0, "chroma_entropy": 0.8,
                    "onset_density": 0.5, "flux_std": 0.2}
        context = {"e_mean": 0.4, "e_std": 0.2, "entropy_median": 1.0, "onset_median": 6.0}
        out = _label_section(1, 4, 8.0, features, 40.0, context)
        assert out["label"] == "interlude"

    def test_section_model_carries_92_fields(self):
        s = Section(
            label="chorus_1", start_s=0.0, end_s=10.0, confidence=0.9,
            detection_method=["energy_zscore"],
            alternative_labels=[{"label": "verse", "confidence": 0.3}],
        )
        dumped = s.model_dump()
        assert dumped["detection_method"] == ["energy_zscore"]
        assert dumped["alternative_labels"][0]["label"] == "verse"


# ─────────────────────── #17 Boundary refinement (NFR-4) ──────────────────


class TestRefineBoundaries:
    def test_snaps_to_nearest_strong_onset(self):
        sr = 22050
        audio = np.zeros(int(16 * sr))
        rng = np.random.default_rng(3)
        for t in (5.3, 9.4):  # strong transients off the 4s grid
            i0 = int(t * sr)
            audio[i0 : i0 + int(0.05 * sr)] += rng.standard_normal(int(0.05 * sr))
        refined = _refine_boundaries(audio, sr, [4.0, 8.0])
        assert len(refined) == 2
        assert abs(refined[0] - 5.3) < 0.3
        assert abs(refined[1] - 9.4) < 0.3

    def test_short_audio_passthrough(self):
        sr = 22050
        audio = np.zeros(sr)  # 1 s < refine window
        boundaries = [0.5]
        assert _refine_boundaries(audio, sr, boundaries) == boundaries

    def test_dense_clicks_never_yield_empty_boundaries(self):
        # Regression: onset-snapping can push the only boundary candidate
        # below the minimum section gap; detect_boundaries must still return
        # a usable split instead of an empty list (which crashed labeling).
        sr = 22050
        rng = np.random.default_rng(1)
        dur = 30.0
        audio = np.zeros(int(dur * sr))
        t = np.arange(len(audio)) / sr
        for i in range(len(audio)):
            sec = int(t[i] // 6)
            amp = [0.15, 0.5, 0.8, 0.5, 0.7, 0.2][min(sec, 5)]
            audio[i] = amp * (
                0.6 * np.sin(2 * np.pi * 110 * t[i])
                + 0.3 * np.sin(2 * np.pi * 220 * t[i])
                + 0.1 * rng.standard_normal()
            )
        for start in np.arange(0, dur, 0.5):
            i0 = int(start * sr)
            audio[i0 : i0 + int(0.03 * sr)] += rng.standard_normal(int(0.03 * sr)) * 0.4

        boundaries = detect_boundaries(audio, sr)
        assert boundaries, "must not return empty boundaries for 30s of audio"
        # And labeling must not raise on whatever comes back.
        sections = label_sections(audio, sr, boundaries=boundaries)
        assert isinstance(sections, list)


# ─────────────────────── #18 Validation overlap/gap math ──────────────────


def _minimal_analysis(sections):
    return YouTubeMusicAnalysis(
        metadata=Metadata(
            source_url="local://t", title="T", artist="A",
            duration_s=sections[-1].end_s if sections else 0.0,
            analyzed_at="2026-12-16T00:00:00+00:00",
        ),
        tempo=TempoInfo(global_bpm=120.0),
        key_and_chords=KeyAndChords(global_key=KeyInfo(note="C", mode="major")),
        sections=sections,
    )


class TestValidateOutputTiming:
    def test_overlap_warning_is_positive(self):
        pipeline = MusicAnalysisPipeline()
        analysis = _minimal_analysis([
            Section(label="verse_1", start_s=0.0, end_s=10.0),
            Section(label="chorus_1", start_s=8.0, end_s=20.0),
        ])
        report = pipeline._validate_output(analysis, elapsed_s=5.0)
        overlap_warnings = [w for w in report["warnings"] if "overlaps" in w]
        assert overlap_warnings, report["warnings"]
        # The reported amount must be positive (prev.end - start), not negative.
        assert "2.0s" in overlap_warnings[0]

    def test_gap_detection(self):
        pipeline = MusicAnalysisPipeline()
        analysis = _minimal_analysis([
            Section(label="verse_1", start_s=0.0, end_s=10.0),
            Section(label="chorus_1", start_s=12.5, end_s=20.0),
        ])
        report = pipeline._validate_output(analysis, elapsed_s=5.0)
        assert any("Gap" in w for w in report["warnings"]), report["warnings"]

    def test_contiguous_sections_no_timing_warnings(self):
        pipeline = MusicAnalysisPipeline()
        analysis = _minimal_analysis([
            Section(label="verse_1", start_s=0.0, end_s=10.0),
            Section(label="chorus_1", start_s=10.0, end_s=20.0),
        ])
        report = pipeline._validate_output(analysis, elapsed_s=5.0)
        assert not any("overlaps" in w or "Gap" in w for w in report["warnings"])


# ─────────────────────── #20 Era tags & genre casing ──────────────────


class TestEraTags:
    @pytest.mark.parametrize("centroid", [1500.0, 2500.0, 3500.0, 5000.0])
    @pytest.mark.parametrize("ratio", [2.5, 4.0, 5.0, 7.0])
    def test_primary_tag_is_always_a_decade(self, centroid, ratio):
        for reverb in ("dry", "moderate", "wet"):
            tags = _detect_era(centroid, ratio, reverb)
            assert tags, "era detection must always return at least one tag"
            assert tags[0] in VALID_ERA_TAGS

    def test_no_legacy_descriptor_only_tags(self):
        # Old behavior could emit only ["vintage"] / ["analog"]; the primary
        # tag must now always be a decade string.
        for centroid, ratio, reverb in [(2000.0, 8.0, "wet"), (4000.0, 3.0, "dry")]:
            tags = _detect_era(centroid, ratio, reverb)
            assert tags[0] in VALID_ERA_TAGS

    def test_genre_casing_is_canonical(self):
        # Bass-heavy + dark mix → R&B indicators fire; casing must match §10.3.
        genres = _detect_genre_families(3000.0, 0.6, 0.4, 0.3, "heavy")
        assert "R&B" in genres
        assert "r&b" not in genres


# ─────────────────────── Pipeline integration ──────────────────


class TestPipelineIntegration:
    def test_chords_and_keys_aligned_to_real_sections(self, click_track):
        audio, sr = click_track
        pipeline = MusicAnalysisPipeline()
        result = pipeline.analyze_audio(audio, sr)

        section_labels = [s.label for s in result.sections]
        chord_labels = [c.section for c in result.key_and_chords.chords]
        assert chord_labels, "chord progressions must exist"
        # No synthetic "full_song" span when real sections were detected.
        if len(result.sections) >= 2:
            assert "full_song" not in chord_labels
            assert set(chord_labels) <= set(section_labels)

        # Per-section keys (§14.2) present and aligned.
        assert result.key_and_chords.section_keys, "section_keys must be populated"
        assert [k.section_label for k in result.key_and_chords.section_keys] == section_labels[: len(result.key_and_chords.section_keys)]

    def test_sections_carry_92_fields(self, click_track):
        audio, sr = click_track
        pipeline = MusicAnalysisPipeline()
        result = pipeline.analyze_audio(audio, sr)
        for s in result.sections:
            assert isinstance(s.detection_method, list) and s.detection_method
            assert 0.0 <= s.confidence <= 1.0

    def test_section_instrumentation_uses_measured_values(self, click_track):
        audio, sr = click_track
        pipeline = MusicAnalysisPipeline()
        result = pipeline.analyze_audio(audio, sr)
        for entry in result.section_instrumentation:
            assert 0.0 <= entry.energy_level <= 1.0
            assert entry.density_level in ("sparse", "medium", "dense", "very_dense")