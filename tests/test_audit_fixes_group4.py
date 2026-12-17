"""Regression tests for audit fixes #22–#26 — offline, synthetic audio only.

#22 Reverb estimation logic was inverted (high STFT fluctuation mapped to
    "wet", mid-range to "dry") and exploded on near-zero bins.
#23 Misleading metric names: dynamic_range_db was a crest factor, loudness_lufs
    an unweighted mean-square measured *after* peak normalization, spatial_width
    claimed stereo info from mono audio, and "very_wide"/"mid-back" were
    unreachable enum values.
#24 onset_times_ms contained forced-grid beat positions instead of real onsets.
#25 ACE schema used "type" instead of the Appendix-D/§7.1 "label" key; the
    Minimax prompt omitted the §7.2 [genre] slot; truncations were undocumented.
#26 Canonical output lacked the "$schema" marker; Metadata dropped the genre
    tags extracted during ingestion; artist came from the channel name without
    parsing the "Artist - Title" convention.
"""

from __future__ import annotations

import json
from types import SimpleNamespace

import numpy as np
import pytest

from youtube_music_analyzer.models import (
    CANONICAL_SCHEMA_URI,
    DepthLevel,
    KeyAndChords,
    KeyInfo,
    Metadata,
    ProductionStyle,
    SoundSignature,
    SpatialWidth,
    TempoInfo,
    YouTubeMusicAnalysis,
)
from youtube_music_analyzer.output_generator import OutputGenerator
from youtube_music_analyzer.sound_signature_extractor import (
    _depth_level,
    _mono_width_proxy_level,
    _reverb_amount_from_envelope,
    _stereo_width_level,
    compute_dynamics,
    compute_production_style,
    compute_texture,
)
from youtube_music_analyzer.tempo_tracker import compute_beat_grid


def _minimal_analysis(**overrides) -> YouTubeMusicAnalysis:
    kwargs = dict(
        metadata=Metadata(
            source_url="local://test",
            title="T",
            artist="A",
            duration_s=10.0,
            analyzed_at="2026-12-16T00:00:00+00:00",
        ),
        tempo=TempoInfo(global_bpm=120.0),
        key_and_chords=KeyAndChords(
            global_key=KeyInfo(note="C", mode="major", confidence=0.8)
        ),
    )
    kwargs.update(overrides)
    return YouTubeMusicAnalysis(**kwargs)


# ─────────────────────── #22 Reverb estimation ──────────────────


class TestReverbEstimation:
    def test_directionality_small_gap_is_wet_large_gap_is_dry(self):
        # Envelope relative to peak (dB). Small p95-p10 spread = reverb fills
        # the gaps = wet; deep dips toward silence = dry.
        flat = np.zeros(200)  # no dynamics at all
        assert _reverb_amount_from_envelope(flat) == "very_wet"

        moderate = np.linspace(-35.0, 0.0, 200)   # ~35 dB spread
        assert _reverb_amount_from_envelope(moderate) in ("wet", "moderate")

        dry = np.linspace(-80.0, 0.0, 200)        # huge spread
        assert _reverb_amount_from_envelope(dry) == "dry"

    def test_monotonic_wetter_as_gap_shrinks(self):
        results = [
            _reverb_amount_from_envelope(np.linspace(-gap, 0.0, 200))
            for gap in (5.0, 20.0, 40.0, 70.0)
        ]
        order = {"very_wet": 0, "wet": 1, "moderate": 2, "dry": 3}
        ranks = [order[r] for r in results]
        assert ranks == sorted(ranks), f"not monotonic: {results}"

    def test_near_zero_values_do_not_explode(self):
        # Old implementation used log(max/min) and exploded on near-zeros.
        env = np.array([0.0, -1.0, -300.0, -250.0, 0.0] * 40)
        assert _reverb_amount_from_envelope(env) in (
            "dry", "moderate", "wet", "very_wet",
        )

    def test_sparse_clicks_classified_dry_continuous_noise_not_dry(self):
        sr = 22050
        rng = np.random.default_rng(7)

        # Dry: isolated bursts separated by long silences.
        dry_audio = np.zeros(int(3 * sr))
        for start_s in (0.2, 1.2, 2.4):
            i = int(start_s * sr)
            n = int(0.05 * sr)
            dry_audio[i:i + n] += rng.standard_normal(n) * np.hanning(n)

        # Wet-like: continuous noise (reverb-style sustained energy).
        wet_audio = rng.standard_normal(int(3 * sr)) * 0.1

        dry_result = compute_production_style(dry_audio, sr)["mix_characteristics"]["reverb_amount"]
        wet_result = compute_production_style(wet_audio, sr)["mix_characteristics"]["reverb_amount"]
        assert dry_result == "dry"
        assert wet_result in ("wet", "very_wet")

    def test_reverb_value_always_in_sdd_taxonomy(self, sine_audio):
        audio, sr = sine_audio
        result = compute_production_style(audio, sr)
        assert result["mix_characteristics"]["reverb_amount"] in (
            "dry", "moderate", "wet", "very_wet",  # SDD §10.3 taxonomy
        )


# ─────────────────────── #23 Metric semantics ──────────────────


class TestDynamicsMetrics:
    def test_dynamic_range_is_loudness_spread_not_crest_factor(self):
        sr = 22050
        t = np.arange(int(4 * sr)) / sr
        audio = np.zeros_like(t)
        half = len(t) // 2
        # 24 dB step: loud first half, quiet second half.
        audio[:half] = 0.8 * np.sin(2 * np.pi * 220.0 * t[:half])
        audio[half:] = 0.05 * np.sin(2 * np.pi * 220.0 * t[half:])

        dyn = compute_dynamics(audio, sr)
        # Old crest-factor metric would report ~6 dB here; the loudness-range
        # style measure must reflect the ~24 dB step.
        assert dyn["dynamic_range_db"] > 12.0

    def test_loudness_lufs_of_full_scale_sine(self):
        sr = 22050
        t = np.arange(int(3 * sr)) / sr
        audio = np.sin(2 * np.pi * 1000.0 * t)  # full-scale 1 kHz
        dyn = compute_dynamics(audio, sr)
        # Mean-square of a sine is -3 dBFS; K-weighting adds ~0-1 dB near 1 kHz.
        assert -4.5 <= dyn["loudness_lufs"] <= -1.0

    def test_quiet_signal_reports_lower_loudness(self):
        sr = 22050
        t = np.arange(int(3 * sr)) / sr
        loud = 0.9 * np.sin(2 * np.pi * 1000.0 * t)
        quiet = loud * 0.1  # -20 dB

        lufs_loud = compute_dynamics(loud, sr)["loudness_lufs"]
        lufs_quiet = compute_dynamics(quiet, sr)["loudness_lufs"]
        assert lufs_loud - lufs_quiet == pytest.approx(20.0, abs=3.0)

    def test_loudness_audio_reference_overrides_measurement_signal(self):
        # The pipeline passes the pre-normalization signal so LUFS describes
        # the source level, not the normalizer output.
        sr = 22050
        t = np.arange(int(3 * sr)) / sr
        normalized = 0.988 * np.sin(2 * np.pi * 1000.0 * t)   # post-normalization
        original = normalized * 0.1                            # pre-normalization

        dyn = compute_dynamics(normalized, sr, loudness_audio=original)
        baseline = compute_dynamics(normalized, sr)["loudness_lufs"]
        # The reference signal is 20 dB quieter; the reported LUFS must follow
        # it instead of the (louder) measurement signal.
        assert dyn["loudness_lufs"] == pytest.approx(baseline - 20.0, abs=1.5)


class TestTextureMetrics:
    def test_depth_level_covers_all_enum_values(self):
        produced = {
            _depth_level(c) for c in (1000.0, 2800.0, 3500.0, 4200.0, 6000.0)
        }
        assert produced == {d.value for d in DepthLevel}
        assert "mid-back" in produced  # previously unreachable

    def test_stereo_width_level_covers_all_enum_values(self):
        produced = {
            _stereo_width_level(r) for r in (0.01, 0.1, 0.25, 0.4)
        }
        assert produced == {w.value for w in SpatialWidth}

    def test_mono_proxy_still_returns_valid_levels(self):
        for ratio in (0.3, 1.0, 3.0):
            assert _mono_width_proxy_level(ratio) in {w.value for w in SpatialWidth}

    def test_compute_texture_measures_real_stereo_width(self, sr):
        n = int(3 * sr)
        t = np.arange(n) / sr
        tone = 0.5 * np.sin(2 * np.pi * 440.0 * t)

        # Identical channels → mono-like → narrow.
        identical = np.vstack([tone, tone])
        assert compute_texture(identical, sr)["spatial_width"] == "narrow"

        # Decorrelated channels → wide stereo image.
        rng = np.random.default_rng(3)
        decorrelated = np.vstack([rng.standard_normal(n), rng.standard_normal(n)]) * 0.1
        width = compute_texture(decorrelated, sr)["spatial_width"]
        assert width in ("wide", "very_wide")


class TestPipelineLoudnessWiring:
    def test_loudness_survives_peak_normalization_and_genre_passes_through(
        self, monkeypatch
    ):
        """analyze() must measure LUFS on the pre-normalization signal and
        carry ingestion genre_tags into Metadata (fixes #23 + #26 wiring)."""
        from youtube_music_analyzer import pipeline as pl

        sr = 22050
        t = np.arange(int(4 * sr)) / sr
        base = 0.02 * np.sin(2 * np.pi * 440.0 * t)   # quiet original
        loud_original = base * 10.0                    # +20 dB, peak still < 1

        payloads = {"quiet": base, "loud": loud_original}
        current = {"audio": base}

        monkeypatch.setattr(
            pl, "fetch_audio",
            lambda url, cache_dir=None: (
                "fake.wav",
                {
                    "title": "Test", "artist": "Artist", "duration_s": 4.0,
                    "genre_tags": ["pop", "synthwave"],
                },
            ),
        )
        monkeypatch.setattr(
            pl, "load_audio", lambda path, sample_rate=None: (current["audio"].copy(), sr)
        )
        monkeypatch.setattr(pl, "validate_audio", lambda path: None)

        pipeline = pl.MusicAnalysisPipeline()

        current["audio"] = base
        quiet_result = pipeline.analyze("https://www.youtube.com/watch?v=quiet")
        current["audio"] = loud_original
        loud_result = pipeline.analyze("https://www.youtube.com/watch?v=loud")

        # Both signals peak-normalize to the same level, so a post-normalization
        # measurement would report identical LUFS. The 20 dB difference must survive.
        lufs_quiet = quiet_result.sound_signature.dynamics["loudness_lufs"]
        lufs_loud = loud_result.sound_signature.dynamics["loudness_lufs"]
        assert lufs_loud - lufs_quiet == pytest.approx(20.0, abs=3.0)

        # Genre tags extracted during ingestion must reach the output metadata.
        assert quiet_result.metadata.genre_tags == ["pop", "synthwave"]


# ─────────────────────── #24 Beat grid onsets ──────────────────


class TestBeatGridOnsets:
    def test_onset_times_are_real_onsets_near_click_grid(self, click_track):
        audio, sr = click_track  # ~120 BPM clicks every 500 ms from t=0
        grid = compute_beat_grid(audio, sr, bpm=120.0)

        onsets = grid["onset_times_ms"]
        assert isinstance(onsets, list) and len(onsets) >= 6
        assert all(isinstance(v, int) and v >= 0 for v in onsets)
        assert onsets == sorted(onsets), "onset times must be non-decreasing"

        # Onsets should cluster around the true click positions (k * 500 ms).
        near_grid = sum(
            1 for t_ms in onsets if min(abs(t_ms - k * 500) for k in range(13)) <= 150
        )
        assert near_grid >= int(0.8 * len(onsets))

    def test_phase_offset_is_first_beat_time(self, click_track):
        audio, sr = click_track
        grid = compute_beat_grid(audio, sr, bpm=120.0)
        assert isinstance(grid["phase_offset_ms"], int)
        assert grid["phase_offset_ms"] >= 0


# ─────────────────────── #25 ACE schema & Minimax prompt ──────────────────


class TestAceSchemaKeys:
    def test_sections_use_label_key_per_appendix_d(self):
        from youtube_music_analyzer.models import Section

        analysis = _minimal_analysis(sections=[Section(label="verse_1", start_s=0.0, end_s=10.0)])
        schema = OutputGenerator(analysis).generate_ace_schema()
        entry = schema["sections"][0]
        assert entry["label"] == "verse_1"
        assert "start_s" in entry and "end_s" in entry
        assert "type" not in entry


class TestMinimaxGenreSlot:
    def test_genre_slot_filled_from_genre_families(self):
        analysis = _minimal_analysis(
            sound_signature=SoundSignature(
                production_style=ProductionStyle(genre_families=["synth-pop", "pop"])
            )
        )
        prompt = OutputGenerator(analysis).generate_minimax_prompt()
        assert prompt.startswith("Create a synth-pop track in C major at 120.0 BPM.")

    def test_genre_slot_omitted_when_no_genres(self):
        prompt = OutputGenerator(_minimal_analysis()).generate_minimax_prompt()
        assert prompt.startswith("Create a track in C major at 120.0 BPM.")


# ─────────────────────── #26 $schema & genre metadata ──────────────────


class TestSchemaMarker:
    def test_canonical_json_has_schema_field(self):
        data = json.loads(_minimal_analysis().to_json())
        assert data["$schema"] == CANONICAL_SCHEMA_URI

    def test_model_dump_by_alias_includes_schema(self):
        dumped = _minimal_analysis().model_dump(by_alias=True)
        assert dumped["$schema"] == CANONICAL_SCHEMA_URI

    def test_from_dict_accepts_schema_key(self):
        analysis = YouTubeMusicAnalysis.from_dict({
            "$schema": "https://example.com/custom/v2",
            "metadata": {
                "source_url": "local://x", "title": "T", "artist": "A",
                "duration_s": 1.0, "analyzed_at": "2026-12-16T00:00:00+00:00",
            },
            "tempo": {"global_bpm": 90.0},
            "key_and_chords": {
                "global_key": {"note": "G", "mode": "major", "confidence": 0.5}
            },
        })
        assert analysis.schema_uri == "https://example.com/custom/v2"


class TestMetadataGenreTags:
    def test_default_empty_list(self):
        meta = Metadata(
            source_url="u", title="t", artist="a", duration_s=1.0, analyzed_at="now"
        )
        assert meta.genre_tags == []

    def test_genre_tags_round_trip(self):
        analysis = _minimal_analysis()
        dumped = analysis.model_dump(by_alias=True)
        assert dumped["metadata"]["genre_tags"] == []


class TestArtistTitleParsing:
    @pytest.mark.parametrize("title,expected_artist", [
        ("Daft Punk - Get Lucky", "Daft Punk"),
        ("Daft Punk – Get Lucky", "Daft Punk"),       # en dash
        ("Daft Punk — Get Lucky", "Daft Punk"),       # em dash
    ])
    def test_parses_convention(self, title, expected_artist):
        from youtube_music_analyzer.ingestion import _parse_artist_title

        artist, rest = _parse_artist_title(title)
        assert artist == expected_artist
        assert rest == "Get Lucky"

    @pytest.mark.parametrize("title", [
        "Some Song (Official Video)",   # no separator
        "Track 3 - Song Title",         # track-number false positive
        "12345 - Song Title",           # numeric artist rejected
    ])
    def test_rejects_false_positives(self, title):
        from youtube_music_analyzer.ingestion import _parse_artist_title

        assert _parse_artist_title(title) == (None, None)


class TestGenreTagCollection:
    def test_native_genre_first_dedup_and_cap(self):
        from youtube_music_analyzer.ingestion import _collect_genre_tags

        data = {
            "genre": "Pop",
            "genres": ["pop", "Electronic"],  # case-insensitive dedup vs "Pop"
            "tags": ["live", "official video"] + [f"tag{i}" for i in range(20)],
        }
        tags = _collect_genre_tags(data)
        assert tags[0] == "Pop"
        assert "Electronic" in tags and "live" in tags
        assert len(tags) <= 10
        assert len(set(t.lower() for t in tags)) == len(tags)


class TestExtractMetadataArtistResolution:
    def _fake_run(self, monkeypatch, payload):
        from youtube_music_analyzer import ingestion

        result = SimpleNamespace(returncode=0, stdout=json.dumps(payload))
        monkeypatch.setattr(ingestion.subprocess, "run", lambda *a, **k: result)

    def test_native_artist_tag_wins_over_channel(self, monkeypatch):
        from youtube_music_analyzer.ingestion import extract_youtube_metadata

        self._fake_run(monkeypatch, {
            "title": "Song Name", "channel": "SomeChannel",
            "artist": "Real Artist", "album": "Rec", "duration": 10,
        })
        meta = extract_youtube_metadata("https://www.youtube.com/watch?v=x")
        assert meta["artist"] == "Real Artist"
        assert meta["album"] == "Rec"

    def test_title_convention_used_before_channel(self, monkeypatch):
        from youtube_music_analyzer.ingestion import extract_youtube_metadata

        self._fake_run(monkeypatch, {
            "title": "Daft Punk - Get Lucky", "channel": "SomeChannel",
            "duration": 10,
        })
        meta = extract_youtube_metadata("https://www.youtube.com/watch?v=x")
        assert meta["artist"] == "Daft Punk"

    def test_channel_is_last_resort(self, monkeypatch):
        from youtube_music_analyzer.ingestion import extract_youtube_metadata

        self._fake_run(monkeypatch, {
            "title": "Plain Song Title", "channel": "SomeChannel", "duration": 10,
        })
        meta = extract_youtube_metadata("https://www.youtube.com/watch?v=x")
        assert meta["artist"] == "SomeChannel"