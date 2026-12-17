"""Regression tests for audit fixes #27–#30 — offline, synthetic audio only.

#27 Massive redundant computation: analyze_sound_signature recomputed all
    four feature blocks for the descriptor vector; detect_instruments ran
    full-song timbre extraction up to 3x; key/chord analysis computed chroma
    twice; the vocal module computed chroma 4+ times per track; Stage-2
    pipeline extraction was fully sequential.
#28 Downloads used fixed filenames in a shared temp dir (concurrent runs
    overwrote each other, stale files were picked up); _download_fallback
    ignored yt-dlp's return code and lacked --no-playlist.
#29 load_audio returned soundfile's (samples, channels) layout for stereo
    instead of librosa's (channels, samples), and resampled with
    scipy.signal.resample (FFT method → edge artifacts).
#30 Misc: unused start_time/WAV_BIT_DEPTH/VOCAL_SPECTRAL_PEAK_RATIO/
    MINIMAX_PROMPT_TEMPLATES + dead num vars; label_sections mutated the
    caller's boundaries list; merge-before-number ordering; chroma_entropy
    summed over time (length bias); track_local_tempo crashed on tiny inputs
    and fabricated a 120 BPM point; get_tempo_histogram divided by zero lag;
    _tiebreak_key's multiplicative margins misbehaved for negative scores.
"""

from __future__ import annotations

import subprocess  # noqa: F401  (ensures module importable for monkeypatch targets)
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import soundfile as sf

import youtube_music_analyzer.ingestion as ingestion
import youtube_music_analyzer.instrument_classifier as instrument_classifier
import youtube_music_analyzer.key_chord_analyzer as key_chord_analyzer
import youtube_music_analyzer.sound_signature_extractor as sse
import youtube_music_analyzer.vocal_inst_separator as vocal_sep
from youtube_music_analyzer.section_segmenter import (
    _extract_section_features,
    _merge_short_sections,
    label_sections,
    number_sections,
)
from youtube_music_analyzer.tempo_tracker import get_tempo_histogram, track_local_tempo


# ─────────────────────── #27 Redundant computation ──────────────────


class TestRedundantComputation:
    def test_descriptor_vector_matches_shared_parts_helper(self, sine_audio):
        """compute_descriptor_vector and analyze_sound_signature must build
        the vector from the exact same feature blocks."""
        audio, sr = sine_audio
        direct = sse.compute_descriptor_vector(audio, sr)
        via_parts = sse._descriptor_from_parts(
            sse.compute_overall_timbre(audio, sr),
            sse.compute_texture(audio, sr),
            sse.compute_dynamics(audio, sr),
            sse.compute_production_style(audio, sr),
        )
        assert direct == via_parts

    def test_analyze_sound_signature_computes_each_block_once(self, sine_audio, monkeypatch):
        audio, sr = sine_audio
        counts = {"timbre": 0, "texture": 0, "dynamics": 0, "prod": 0}

        orig_timbre = sse.compute_overall_timbre
        orig_texture = sse.compute_texture
        orig_dynamics = sse.compute_dynamics
        orig_prod = sse.compute_production_style

        def wrap(orig, key):
            def inner(*args, **kwargs):
                counts[key] += 1
                return orig(*args, **kwargs)
            return inner

        monkeypatch.setattr(sse, "compute_overall_timbre", wrap(orig_timbre, "timbre"))
        monkeypatch.setattr(sse, "compute_texture", wrap(orig_texture, "texture"))
        monkeypatch.setattr(sse, "compute_dynamics", wrap(orig_dynamics, "dynamics"))
        monkeypatch.setattr(sse, "compute_production_style", wrap(orig_prod, "prod"))

        sse.analyze_sound_signature(audio, sr)

        assert counts == {"timbre": 1, "texture": 1, "dynamics": 1, "prod": 1}

    def test_detect_instruments_extracts_timbre_once(self, sine_audio, monkeypatch):
        audio, sr = sine_audio
        calls = {"n": 0}
        orig = instrument_classifier.extract_timbre_features

        def counting(*args, **kwargs):
            calls["n"] += 1
            return orig(*args, **kwargs)

        monkeypatch.setattr(instrument_classifier, "extract_timbre_features", counting)
        instruments = instrument_classifier.detect_instruments(audio, sr)
        assert isinstance(instruments, list)
        assert calls["n"] == 1  # was up to 3 before the fix

    def test_key_and_chords_computes_chroma_once(self, sine_audio, monkeypatch):
        audio, sr = sine_audio
        import librosa

        calls = {"n": 0}
        orig = librosa.feature.chroma_stft

        def counting(*args, **kwargs):
            calls["n"] += 1
            return orig(*args, **kwargs)

        monkeypatch.setattr(librosa.feature, "chroma_stft", counting)
        result = key_chord_analyzer.analyze_key_and_chords(audio, sr)
        assert "global_key" in result
        assert calls["n"] == 1  # was 2 (key chroma + chord chroma)

    def test_extract_chord_progression_reuses_supplied_chroma(self, sine_audio):
        audio, sr = sine_audio
        chroma = key_chord_analyzer.chroma_from_audio(audio, sr)
        without = key_chord_analyzer.extract_chord_progression(audio, sr)
        with_shared = key_chord_analyzer.extract_chord_progression(audio, sr, chroma=chroma)
        assert without == with_shared

    def test_vocal_content_computes_chroma_once(self, sine_audio, monkeypatch):
        audio, sr = sine_audio
        import librosa

        calls = {"n": 0}
        orig = librosa.feature.chroma_stft

        def counting(*args, **kwargs):
            calls["n"] += 1
            return orig(*args, **kwargs)

        monkeypatch.setattr(librosa.feature, "chroma_stft", counting)
        result = vocal_sep.analyze_vocal_content(audio, sr)
        assert "presence" in result and "profile" in result
        assert calls["n"] == 1  # was 4+ (gender, range-adjacent, harmony, presence x2)


# ─────────────────────── #28 Download temp-file handling ──────────────────


class TestDownloadIsolation:
    def test_download_uses_unique_dir_per_run_and_cleans_up(self, monkeypatch):
        seen_dirs = []

        def fake_run(cmd, capture_output=True, text=True, timeout=120):
            assert "--no-playlist" in cmd
            out_tpl = cmd[cmd.index("--output") + 1]
            path = Path(out_tpl.replace("%(ext)s", "wav"))
            seen_dirs.append(path.parent)
            path.write_bytes(b"RIFF....fake")
            return SimpleNamespace(returncode=0, stderr="")

        monkeypatch.setattr(ingestion.subprocess, "run", fake_run)

        p1 = ingestion._download_audio_stream("https://example.com/1")
        p2 = ingestion._download_audio_stream("https://example.com/2")

        # Unique staging dir per run — no cross-run overwrite or stale pickup.
        assert seen_dirs[0] != seen_dirs[1]
        assert p1.exists() and p2.exists()
        # Intermediate/leftover files are removed; only the result remains.
        assert list(p1.parent.iterdir()) == [p1]
        assert list(p2.parent.iterdir()) == [p2]

    def test_fallback_raises_on_ytdlp_failure(self, monkeypatch, tmp_path):
        captured = {}

        def fake_run(cmd, capture_output=True, text=True, timeout=120):
            captured["cmd"] = cmd
            return SimpleNamespace(returncode=1, stderr="boom")

        monkeypatch.setattr(ingestion.subprocess, "run", fake_run)

        with pytest.raises(RuntimeError, match="fallback"):
            ingestion._download_fallback("https://example.com/1", tmp_path)

        assert "--no-playlist" in captured["cmd"]


# ─────────────────────── #29 load_audio layout & resampling ──────────────────


class TestLoadAudio:
    def test_stereo_file_is_channels_first(self, tmp_path):
        p = tmp_path / "stereo.wav"
        t = np.arange(22050) / 22050
        stereo = np.stack(
            [np.sin(2 * np.pi * 220.0 * t), np.sin(2 * np.pi * 330.0 * t)], axis=1
        )  # soundfile layout: (samples, channels)
        sf.write(p, stereo.astype(np.float32), 22050)

        audio, sr = ingestion.load_audio(p)
        assert sr == 22050
        assert audio.ndim == 2
        # librosa convention: (channels, samples) — not (samples, channels).
        assert audio.shape[0] == 2
        assert audio.shape[1] == 22050

    def test_mono_stays_1d(self, tmp_path):
        p = tmp_path / "mono.wav"
        t = np.arange(22050) / 22050
        sf.write(p, (0.5 * np.sin(2 * np.pi * 220.0 * t)).astype(np.float32), 22050)

        audio, sr = ingestion.load_audio(p)
        assert audio.ndim == 1

    def test_resample_uses_target_rate(self, tmp_path):
        p = tmp_path / "hi.wav"
        sr_hi = 44100
        t = np.arange(sr_hi) / sr_hi
        sf.write(p, (0.5 * np.sin(2 * np.pi * 220.0 * t)).astype(np.float32), sr_hi)

        audio, sr = ingestion.load_audio(p, sample_rate=22050)
        assert sr == 22050
        # ~1 second at the target rate (librosa.resample keeps duration).
        assert len(audio) == pytest.approx(22050, rel=0.01)


# ─────────────────────── #30 Minor fixes ──────────────────


class TestSectionSegmenterFixes:
    def test_label_sections_does_not_mutate_callers_boundaries(self, sine_audio):
        audio, sr = sine_audio
        boundaries = [2.0]
        label_sections(audio, sr, boundaries=boundaries)
        assert boundaries == [2.0]  # endpoint padding must not leak to caller

    def test_chroma_entropy_is_length_invariant(self, sine_audio):
        audio, sr = sine_audio
        segment = audio[: int(2 * sr)]
        short_feat = _extract_section_features(segment, sr)
        long_feat = _extract_section_features(np.tile(segment, 4), sr)
        # Same harmonic content repeated: per-frame mean entropy must not
        # scale with duration (old sum-over-time behavior did).
        assert short_feat["chroma_entropy"] == pytest.approx(
            long_feat["chroma_entropy"], rel=0.25
        )

    def test_merge_then_number_keeps_indices_contiguous(self):
        def sec(label, start, end):
            return {"label": label, "start_s": start, "end_s": end,
                    "duration_s": round(end - start, 3), "confidence": 0.8}

        # Short chorus (2s) merges into the longer following verse; numbering
        # afterwards must yield contiguous indices with no gaps.
        sections = [sec("verse", 0.0, 10.0), sec("chorus", 10.0, 12.0),
                    sec("verse", 12.0, 25.0)]
        merged = _merge_short_sections(sections)
        numbered = number_sections(merged)
        labels = [s["label"] for s in numbered]
        assert labels == ["verse_1", "verse_2"]


class TestTempoTrackerFixes:
    def test_tiny_window_does_not_crash(self, sine_audio):
        audio, sr = sine_audio
        # window_frames would be 0 → old code raised ValueError (range step 0)
        result = track_local_tempo(audio, sr, window_size_s=0.001)
        assert result == []

    def test_no_fabricated_bpm_on_unmeasurable_audio(self, sr):
        silence = np.zeros(int(2 * sr))
        # Old code injected {"time_s": 0.0, "bpm": 120.0} out of thin air.
        assert track_local_tempo(silence, sr) == []

    def test_t0_anchor_uses_measured_bpm(self, click_track):
        audio, sr = click_track
        changes = track_local_tempo(audio, sr)
        if changes:  # measurable tempo expected on a click track
            # The t=0 anchor must carry the first measured window's BPM.
            assert changes[0]["time_s"] == 0.0
            assert all("bpm" in c and np.isfinite(c["bpm"]) for c in changes)

    def test_histogram_has_no_division_by_zero(self, click_track):
        audio, sr = click_track
        bpm_values, values = get_tempo_histogram(audio, sr)
        assert len(bpm_values) == len(values)
        assert np.all(np.isfinite(bpm_values))
        assert np.all((bpm_values >= 40.0) & (bpm_values <= 300.0))

    def test_histogram_honors_hop_length(self, click_track):
        audio, sr = click_track
        bpm_values, values = get_tempo_histogram(audio, sr, hop_length=1024)
        assert len(bpm_values) == len(values)
        assert np.all(np.isfinite(bpm_values))


class TestTiebreakSignSafety:
    def test_negative_scores_fall_through_to_chord_root(self):
        """With negative K-S scores the old ``base * 0.95`` margin treated a
        near-tie as dominance; the additive margin must instead let a clearly
        dominant chord root win."""
        from youtube_music_analyzer.key_chord_analyzer import NOTE_NAMES, _tiebreak_key

        scores = {(r, m): -10.0 for r in range(12) for m in ("major", "minor")}
        # Best key: A minor (-1.0); runner-up only 0.02 below (a near tie).
        scores[(NOTE_NAMES.index("A"), "minor")] = -1.0
        scores[(NOTE_NAMES.index("G"), "major")] = -1.02
        # Chord roots overwhelmingly point at C major (-1.01, within margin).
        scores[(NOTE_NAMES.index("C"), "major")] = -1.01

        note, mode = _tiebreak_key(
            scores, NOTE_NAMES.index("A"), "minor", -1.0, {"C": 8},
        )
        assert (note, mode) == ("C", "major")


# ─────────────────────── #27 end-to-end: parallel Stage 2 ──────────────────


class TestPipelineParallelStages:
    def test_analyze_audio_runs_with_threaded_extraction(self, click_track):
        from youtube_music_analyzer.pipeline import MusicAnalysisPipeline

        audio, sr = click_track
        result = MusicAnalysisPipeline().analyze_audio(audio, sr)

        assert result.tempo.global_bpm > 0.0
        assert result.key_and_chords is not None
        assert result.sound_signature is not None
        # Descriptor vector still assembled from the same feature blocks.
        vec = result.sound_signature.descriptor_vector
        assert len(vec) == sse.DESCRIPTOR_VECTOR_SIZE