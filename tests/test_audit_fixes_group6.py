"""Regression tests for audit fixes #31–#34 (packaging / docs / tests) —
offline only; no network, no yt-dlp, no ffmpeg required.

#31 demucs was a hard dependency in pyproject/requirements (pulls in PyTorch)
    while the README called it optional and the code falls back without it →
    moved to the ``separation`` extra.
#32 Unused ``requests`` dependency; version "1.0.0" duplicated across four
    files; README said Python 3.10+ while pyproject/SDD disagreed → single
    source of truth in _version.py, requirements cleaned, floors aligned.
#33 SDD deviations (WAV format, algorithm stack, no REST API) were
    undocumented → Appendix E + Document History entry added.
#34 Test blind spots: no CLI (main.py), demo_song, or ingestion cache-path
    tests; instrument_classifier only lightly covered. Also fixes the #8
    leftover where --json-only still wrote artifact files.
"""

from __future__ import annotations

import tomllib
from pathlib import Path

import numpy as np
import pytest

import youtube_music_analyzer as pkg
import youtube_music_analyzer.main as cli
import youtube_music_analyzer.pipeline as pl
from youtube_music_analyzer._version import __version__
from youtube_music_analyzer.models import (
    KeyAndChords,
    KeyInfo,
    Metadata,
    TempoInfo,
    YouTubeMusicAnalysis,
)

REPO_ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def pyproject():
    with open(REPO_ROOT / "pyproject.toml", "rb") as f:
        return tomllib.load(f)


@pytest.fixture(scope="module")
def sdd():
    return (REPO_ROOT / "docs" / "SDD_Youtube_Music_Analyzer.md").read_text(
        encoding="utf-8"
    )


def _minimal_analysis() -> YouTubeMusicAnalysis:
    return YouTubeMusicAnalysis(
        metadata=Metadata(
            source_url="local://test",
            title="T",
            artist="A",
            duration_s=5.0,
            analyzed_at="2026-12-17T00:00:00+00:00",
        ),
        tempo=TempoInfo(global_bpm=120.0, bpm_confidence=0.5),
        key_and_chords=KeyAndChords(
            global_key=KeyInfo(note="C", mode="major", confidence=0.5)
        ),
    )


# ─────────────────────── #31/#32 Packaging metadata ──────────────────


class TestPackaging:
    def test_demucs_is_not_a_hard_dependency(self, pyproject):
        deps = pyproject["project"]["dependencies"]
        assert not any("demucs" in d for d in deps), (
            "demucs pulls in PyTorch; it must stay an optional extra (#31)"
        )

    def test_demucs_available_via_separation_extra(self, pyproject):
        extras = pyproject["project"].get("optional-dependencies", {})
        assert "separation" in extras
        assert any("demucs" in d for d in extras["separation"])

    def test_requirements_has_no_unused_or_heavy_deps(self):
        lines = [
            ln.strip()
            for ln in (REPO_ROOT / "requirements.txt").read_text(encoding="utf-8").splitlines()
            if ln.strip() and not ln.strip().startswith("#")
        ]
        assert not any(ln.startswith("requests") for ln in lines), "unused dep (#32)"
        assert not any(ln.startswith("demucs") for ln in lines), "heavy optional dep (#31)"

    def test_python_floor_aligned_with_sdd(self, pyproject):
        # SDD specifies Python 3.11+; packaging metadata must agree (#32).
        assert pyproject["project"]["requires-python"] == ">=3.11"
        readme = (REPO_ROOT / "README.md").read_text(encoding="utf-8")
        assert "Python 3.11+" in readme

    def test_version_is_single_sourced(self, pyproject):
        # Runtime sources all derive from _version.py (#32).
        assert pkg.__version__ == __version__
        assert pl.ANALYZER_VERSION == __version__
        meta = Metadata(
            source_url="local://x", title="t", artist="a",
            duration_s=1.0, analyzed_at="now",
        )
        assert meta.analyzer_version == __version__
        # pyproject reads the version dynamically from the same module.
        assert pyproject["project"].get("dynamic") == ["version"]
        attr = pyproject["tool"]["setuptools"]["dynamic"]["version"]["attr"]
        assert attr == "youtube_music_analyzer._version.__version__"


# ─────────────────────── #33 SDD deviation documentation ──────────────────


class TestSddDocumentation:
    def test_appendix_e_documents_deviations(self, sdd):
        assert "Appendix E: Implementation Deviations" in sdd
        for dev_id in ("D1", "D2", "D3", "D4", "D5", "D6"):
            assert f"| {dev_id} |" in sdd

    def test_wav_format_spec_matches_implementation(self, sdd):
        # §2.2/§6.1 must no longer promise 32-bit float WAV (#33/D1).
        assert "48 kHz, 32-bit float" not in sdd
        assert "24-bit PCM" in sdd

    def test_document_history_has_revision_entry(self, sdd):
        assert "| 1.1 | 2026-12-17 |" in sdd


# ─────────────────────── #34 CLI behavior (main.py) ──────────────────


class TestCliBehavior:
    def test_parse_args_defaults(self):
        args = cli.parse_args([])
        assert args.output_format == "all"
        assert args.sample_rate == 48000
        assert not args.demo and not args.json_only

    def test_no_input_returns_error_code(self, capsys):
        assert cli.main([]) == 1
        assert "No input URLs" in capsys.readouterr().err

    def test_demo_flag_routes_to_run_demo(self, monkeypatch):
        called = []
        monkeypatch.setattr(cli, "run_demo", lambda: called.append(True))
        assert cli.main(["--demo"]) == 0
        assert called == [True]

    def _fake_pipeline(self, monkeypatch, captured):
        class FakePipeline:
            def __init__(self, sample_rate=48000, cache_dir=None):
                pass

            def analyze_batch(self, urls, output_format="all"):
                captured["urls"] = list(urls)
                return [_minimal_analysis()]

        monkeypatch.setattr(pl, "MusicAnalysisPipeline", FakePipeline)

    def test_urls_file_parsing_and_save_called(
        self, monkeypatch, tmp_path, capsys
    ):
        urls_file = tmp_path / "urls.txt"
        urls_file.write_text(
            "# comment line\n\nhttps://example.com/watch?v=aaa\n", encoding="utf-8"
        )

        captured: dict = {}
        self._fake_pipeline(monkeypatch, captured)

        saved_calls = []

        def fake_save_outputs(result, output_dir=None, prefix="analysis", formats="all"):
            saved_calls.append({"prefix": prefix, "formats": formats,
                                "output_dir": output_dir})
            return {"json": str(tmp_path / "out.json")}

        import youtube_music_analyzer.output_generator as og
        monkeypatch.setattr(og, "save_outputs", fake_save_outputs)

        out_dir = tmp_path / "results"
        rc = cli.main(["--urls", str(urls_file), "--output-dir", str(out_dir)])
        assert rc == 0
        # Comments and blank lines are skipped; the URL is passed through.
        assert captured["urls"] == ["https://example.com/watch?v=aaa"]
        assert len(saved_calls) == 1
        assert saved_calls[0]["formats"] == "all"
        # Artifacts land in a per-video subfolder named after the title.
        assert Path(saved_calls[0]["output_dir"]).name == "T"
        assert Path(saved_calls[0]["output_dir"]).parent == out_dir

    def test_sanitize_folder_name(self):
        s = cli._sanitize_folder_name
        assert s('Loca Cocaína — Nyra Noir') == 'Loca Cocaína — Nyra Noir'
        assert s('AC/DC: "Highway" <to>* Hell?') == 'AC_DC_ _Highway_ _to__ Hell_'
        assert s("trailing dots...   ") == "trailing dots"
        assert s("") == "untitled"
        assert s("***") == "___"
        assert len(s("x" * 300)) <= 120

    def test_json_only_writes_no_files(self, monkeypatch, tmp_path, capsys):
        captured: dict = {}
        self._fake_pipeline(monkeypatch, captured)

        def fail_save(*args, **kwargs):  # pragma: no cover - must not run
            raise AssertionError("save_outputs must not be called under --json-only")

        import youtube_music_analyzer.output_generator as og
        monkeypatch.setattr(og, "save_outputs", fail_save)

        out_dir = tmp_path / "should_not_exist"
        rc = cli.main(["--url", "https://example.com/watch?v=aaa",
                       "--json-only", "--output-dir", str(out_dir)])
        assert rc == 0
        # The help text promises no file saving (#34/#8 leftover fix).
        assert not out_dir.exists()
        stdout = capsys.readouterr().out
        assert '"source_url"' in stdout  # canonical JSON printed


# ─────────────────────── #34 demo_song coverage ──────────────────


class TestDemoSong:
    def test_synthesize_returns_planned_structure(self):
        from youtube_music_analyzer.demo_song import (
            SAMPLE_RATE,
            TOTAL_S,
            synthesize_demo_song,
        )

        audio, sr, sections = synthesize_demo_song()

        assert sr == SAMPLE_RATE
        assert len(audio) == int(TOTAL_S * SAMPLE_RATE)
        assert np.all(np.isfinite(audio))
        assert float(np.max(np.abs(audio))) > 0.01  # not silent

        # Planned structure: labeled, monotonic, non-overlapping sections.
        assert len(sections) >= 4
        prev_end = None
        for s in sections:
            assert s["label"] and s["start_s"] < s["end_s"]
            if prev_end is not None:
                assert s["start_s"] >= prev_end - 1e-6
            prev_end = s["end_s"]


# ─────────────────────── #34 ingestion cache-hit path ──────────────────


class TestIngestionCacheHit:
    def test_cached_file_short_circuits_download(self, monkeypatch, tmp_path):
        import youtube_music_analyzer.ingestion as ing

        url = "https://example.com/watch?v=cached"
        cache_dir = tmp_path / "cache"
        cache_dir.mkdir()
        cached = cache_dir / f"{ing._compute_cache_key(url, 48000, 1)}.wav"
        cached.write_bytes(b"RIFF....fake")

        monkeypatch.setattr(
            ing, "extract_youtube_metadata",
            lambda u: {"title": "Cached", "artist": "A", "album": None,
                       "release_year": None, "duration_s": 1.0, "genre_tags": []},
        )

        def no_download(*args, **kwargs):  # pragma: no cover - must not run
            raise AssertionError("download must be skipped on a cache hit")

        monkeypatch.setattr(ing, "_download_audio_stream", no_download)

        path, metadata = ing.fetch_audio(url, cache_dir=cache_dir)
        assert path == cached
        assert metadata["title"] == "Cached"


# ─────────────────────── Stereo input regression (found in live run) ──────────────────


class TestStereoInput:
    def test_analyze_audio_accepts_stereo(self, sine_audio):
        """Real YouTube rips are stereo; load_audio returns (channels, samples).

        Passing 2-D audio straight through crashed tempo detection with
        'truth value of an array is ambiguous' — the pipeline must downmix.
        """
        audio, sr = sine_audio
        stereo = np.stack([audio, np.roll(audio, 100)])
        assert stereo.ndim == 2

        from youtube_music_analyzer.pipeline import MusicAnalysisPipeline

        result = MusicAnalysisPipeline(sample_rate=sr).analyze_audio(
            stereo, sr,
            metadata=Metadata(
                source_url="local://stereo", title="Stereo T",
                artist="A", duration_s=len(audio) / sr,
                analyzed_at="2026-12-17T00:00:00+00:00",
            ),
        )
        assert result.metadata.duration_s == pytest.approx(len(audio) / sr, abs=0.5)

    def test_to_mono_helper(self):
        from youtube_music_analyzer.pipeline import _to_mono

        mono = np.array([1.0, 2.0, 3.0])
        assert _to_mono(mono) is mono  # 1-D passes through untouched
        stereo = np.stack([[0.0, 2.0], [2.0, 4.0]])
        out = _to_mono(stereo)
        assert out.ndim == 1
        assert np.allclose(out, [1.0, 3.0])


# ─────────────────────── #34 instrument_classifier structure ──────────────────


class TestInstrumentStructure:
    def test_detected_instruments_have_required_fields(self, sine_audio):
        from youtube_music_analyzer.instrument_classifier import detect_instruments

        audio, sr = sine_audio
        instruments = detect_instruments(audio, sr)

        assert isinstance(instruments, list)
        ids = set()
        for inst in instruments:
            for key in ("id", "name", "family", "timbre", "presence", "role", "confidence"):
                assert key in inst, f"instrument missing {key!r}"
            assert inst["id"] not in ids, "duplicate instrument id"
            ids.add(inst["id"])
            assert 0.0 <= inst["confidence"] <= 1.0
            for tk in ("brightness", "warmth", "harshness", "sustain_level"):
                assert tk in inst["timbre"]
                assert 0.0 <= inst["timbre"][tk] <= 1.0
            # attack_speed is categorical by design (instrument_classifier).
            assert inst["timbre"]["attack_speed"] in {"slow", "medium", "fast"}