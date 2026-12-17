"""Tests for output generation (output_generator.py).

Builds a fully-valid analysis object and checks all four output formats.
No network access required.
"""

from __future__ import annotations

import json

import pytest

from youtube_music_analyzer.models import (
    Instrument,
    InstrumentFamily,
    InstrumentPresence,
    KeyAndChords,
    KeyInfo,
    Metadata,
    OverallTimbre,
    Section,
    SoundSignature,
    TempoInfo,
    TimbreProfile,
    VocalContent,
    VocalPresence,
    VocalProfile,
    YouTubeMusicAnalysis,
)
from youtube_music_analyzer.output_generator import (
    OutputGenerator,
    generate_all_outputs,
    save_outputs,
)


def _valid_analysis() -> YouTubeMusicAnalysis:
    return YouTubeMusicAnalysis(
        metadata=Metadata(
            source_url="local://test",
            title="Test Song",
            artist="Test Artist",
            album="Test Album",
            release_year=2024,
            duration_s=20.0,
            analyzed_at="2026-12-16T00:00:00+00:00",
        ),
        tempo=TempoInfo(global_bpm=120.0, bpm_confidence=0.9),
        key_and_chords=KeyAndChords(
            global_key=KeyInfo(note="C", mode="major", confidence=0.85)
        ),
        instruments=[
            Instrument(
                id="inst_001",
                name="Test Synth",
                family=InstrumentFamily.KEYS_SYNTH,
                timbre=TimbreProfile(brightness=0.6, warmth=0.5, harshness=0.3, sustain_level=0.7),
                presence=InstrumentPresence(start_s=0.0, end_s=20.0),
                role=["melody"],
                confidence=0.9,
            )
        ],
        vocal_content=VocalContent(
            presence=[VocalPresence(start_s=2.0, end_s=10.0)],
            profile=VocalProfile(vocal_density=0.6),
        ),
        sound_signature=SoundSignature(
            overall_timbre=OverallTimbre(
                brightness=0.5, warmth=0.6, fullness=0.7, air=0.3, harshness=0.2, smoothness=0.8
            )
        ),
        sections=[Section(label="intro", start_s=0.0, end_s=10.0)],
    )


class TestJsonOutput:
    def test_generate_json_parses(self):
        gen = OutputGenerator(_valid_analysis())
        data = json.loads(gen.generate_json())
        assert data["metadata"]["title"] == "Test Song"
        for key in ("tempo", "key_and_chords", "instruments", "vocal_content",
                    "sound_signature", "sections", "ai_replication"):
            assert key in data


class TestMinimaxPrompt:
    def test_contains_key_bpm_and_structure(self):
        gen = OutputGenerator(_valid_analysis())
        prompt = gen.generate_minimax_prompt()
        assert "C major" in prompt
        assert "120.0 BPM" in prompt
        assert "Structure:" in prompt
        assert "intro" in prompt


class TestAceSchema:
    def test_schema_structure(self):
        gen = OutputGenerator(_valid_analysis())
        schema = gen.generate_ace_schema()
        assert schema["tempo"]["bpm"] == 120.0
        assert schema["key"]["signature"]["note"] == "C"
        assert len(schema["sections"]) == 1
        # Section keys follow SDD Appendix D / §7.1: label/start_s/end_s (#25)
        assert schema["sections"][0]["label"] == "intro"
        assert "type" not in schema["sections"][0]
        assert schema["instruments"][0]["name"] == "Test Synth"


class TestMarkdownReport:
    def test_report_contains_sections(self):
        gen = OutputGenerator(_valid_analysis())
        report = gen.generate_markdown_report()
        assert "Test Song" in report
        assert "## Tempo" in report
        assert "## Key & Chords" in report
        assert "intro" in report


class TestSaveOutputs:
    def test_save_outputs_writes_four_files(self, tmp_path):
        analysis = _valid_analysis()
        saved = save_outputs(analysis, output_dir=str(tmp_path), prefix="test")
        assert set(saved.keys()) == {"json", "minimax_prompt", "ace_schema", "markdown_report"}
        for path in saved.values():
            with open(path, encoding="utf-8") as f:
                assert f.read()  # non-empty
        data = json.loads(open(saved["json"], encoding="utf-8").read())
        assert data["metadata"]["title"] == "Test Song"


class TestSaveOutputsFormats:
    """Regression tests: save_outputs must honor the `formats` selection
    (the CLI's --output-format flag is wired through to it)."""

    def test_formats_json_writes_only_json(self, tmp_path):
        saved = save_outputs(
            _valid_analysis(), output_dir=str(tmp_path), prefix="test", formats="json",
        )
        assert set(saved.keys()) == {"json"}
        assert [p.name for p in tmp_path.iterdir()] == ["test_output.json"]

    def test_formats_list_writes_selected_artifacts(self, tmp_path):
        saved = save_outputs(
            _valid_analysis(), output_dir=str(tmp_path), prefix="test",
            formats=["minimax", "ace"],
        )
        assert set(saved.keys()) == {"minimax_prompt", "ace_schema"}
        names = sorted(p.name for p in tmp_path.iterdir())
        assert names == ["test_ace_schema.json", "test_minimax_prompt.txt"]

    def test_formats_report_writes_only_markdown(self, tmp_path):
        saved = save_outputs(
            _valid_analysis(), output_dir=str(tmp_path), prefix="test", formats="report",
        )
        assert set(saved.keys()) == {"markdown_report"}

    def test_unknown_format_raises(self, tmp_path):
        with pytest.raises(ValueError):
            save_outputs(
                _valid_analysis(), output_dir=str(tmp_path), prefix="test", formats="bogus",
            )


class TestGenerateAllOutputs:
    def test_all_four_formats(self):
        outputs = generate_all_outputs(_valid_analysis())
        assert set(outputs.keys()) == {"json", "minimax_prompt", "ace_schema", "markdown_report"}
        json.loads(outputs["json"])  # must parse
