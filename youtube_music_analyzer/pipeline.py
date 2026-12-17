"""
Pipeline Module (SDD §12).

Orchestrates the full analysis pipeline: ingestion → parallel feature extraction →
synthesis → output generation. Implements the processing stages from SDD §12.1-12.3.
"""

from __future__ import annotations

import json
import logging
import os
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np

from .ingestion import fetch_audio, load_audio, normalize_audio, validate_audio
from .tempo_tracker import analyze_tempo
from .key_chord_analyzer import analyze_key_and_chords
from .instrument_classifier import analyze_instruments
from .vocal_inst_separator import analyze_vocal_content
from .sound_signature_extractor import analyze_sound_signature
from .section_segmenter import analyze_sections, map_instrumentation_to_sections
from .models import (
    AnalysisResult,
    KeyAndChords,
    KeyInfo,
    Metadata,
    SectionInstrumentation,
    TempoInfo,
    YouTubeMusicAnalysis,
)
from .output_generator import OutputGenerator


# ─────────────────────── Constants ──────────────────────────

DEFAULT_SAMPLE_RATE = 48000
# Aliased from the single-source version module (audit #32) so the reported
# analyzer_version can never drift from the installed package version.
from ._version import __version__ as ANALYZER_VERSION

logger = logging.getLogger(__name__)


def _to_mono(audio: np.ndarray) -> np.ndarray:
    """Downmix multi-channel audio to mono by averaging channels.

    ``ingestion.load_audio`` returns ``(channels, samples)`` for multichannel
    files (librosa convention), but every feature-extraction module expects a
    1-D signal. Passing stereo through used to crash tempo detection with
    "truth value of an array is ambiguous" on real YouTube rips.
    """
    if getattr(audio, "ndim", 1) == 2:
        return np.mean(audio, axis=0)
    return audio


def _clamp01(value: Any) -> float:
    """Coerce a value to a float in [0, 1], falling back to 0.5."""
    try:
        return float(min(1.0, max(0.0, float(value))))
    except (TypeError, ValueError):
        return 0.5


# ─────────────────────── Pipeline Orchestrator ──────────────────


class MusicAnalysisPipeline:
    """Orchestrates the full YouTube music analysis pipeline."""

    def __init__(
        self,
        sample_rate: int = DEFAULT_SAMPLE_RATE,
        cache_dir: Optional[Path] = None,
    ):
        self.sample_rate = sample_rate
        self.cache_dir = cache_dir

    # ─────────────────────── Main Analysis Entry Point ──────────────────

    def analyze(
        self,
        url: str,
        output_format: str = "all",
    ) -> YouTubeMusicAnalysis:
        """Run the full analysis pipeline for a single YouTube URL.

        Implements the processing stages from SDD §12.1-12.3:
        Stage 0: Input validation & URL resolution
        Stage 1: Audio download & decoding
        Stage 2: Parallel feature extraction (tempo, key/chords, instruments, vocals, sound sig, sections)
        Stage 3: Cross-module synthesis
        Stage 4: Output assembly
        Stage 5: Validation & error reporting

        Args:
            url: YouTube video or audio URL.
            output_format: "json", "minimax", "ace", or "all".

        Returns:
            Fully assembled YouTubeMusicAnalysis object.
        """
        # Stage 0: Input validation
        if not url.startswith(("http://", "https://")):
            url = f"https://www.youtube.com/watch?v={url}"

        # Stage 1: Audio download & decoding
        wav_path, yt_metadata = fetch_audio(url, cache_dir=self.cache_dir)
        audio, sr = load_audio(wav_path, sample_rate=self.sample_rate)
        # Real-world YouTube rips are stereo; every downstream analyzer expects
        # a 1-D mono signal (load_audio returns (channels, samples) per librosa
        # convention), so downmix here before anything else touches the audio.
        audio = _to_mono(audio)
        # Keep the pre-normalization signal: absolute loudness (LUFS) must
        # describe the source recording, not the -0.1 dBFS peak normalizer.
        loudness_reference = audio
        audio = normalize_audio(audio)
        validate_audio(wav_path)

        duration_s = len(audio) / sr if sr > 0 else yt_metadata.get("duration_s", 0.0)

        metadata = Metadata(
            source_url=url,
            title=yt_metadata.get("title", "Unknown"),
            artist=yt_metadata.get("artist", "Unknown Artist"),
            album=yt_metadata.get("album"),
            release_year=yt_metadata.get("release_year"),
            duration_s=round(duration_s, 3),
            analyzed_at=datetime.now(timezone.utc).isoformat(),
            analyzer_version=ANALYZER_VERSION,
            genre_tags=list(yt_metadata.get("genre_tags") or []),
        )

        # Stage 2-5: shared audio analysis
        return self.analyze_audio(
            audio,
            sr,
            metadata=metadata,
            audio_path=str(wav_path),
            output_format=output_format,
            loudness_reference=loudness_reference,
        )

    def analyze_audio(
        self,
        audio: np.ndarray,
        sr: int,
        metadata: Optional[Metadata] = None,
        audio_path: str = "audio",
        output_format: str = "all",
        loudness_reference: Optional[np.ndarray] = None,
    ) -> YouTubeMusicAnalysis:
        """Analyze an in-memory audio signal (Stages 2-5 of SDD §12).

        Core entry point that works on any local audio signal, independent of
        YouTube ingestion. :meth:`analyze` downloads/decodes a URL and then
        delegates here.

        Args:
            audio: Mono audio signal (float samples, roughly in [-1, 1]).
            sr: Sample rate of ``audio`` in Hz.
            metadata: Optional Metadata; sensible defaults are generated if omitted.
            audio_path: Path recorded in the result for traceability.
            output_format: "json", "minimax", "ace", or "all".
            loudness_reference: Optional pre-normalization copy of ``audio``
                used for the absolute LUFS measurement, so peak normalization
                does not flatten reported loudness. Defaults to ``audio``.

        Returns:
            Fully assembled YouTubeMusicAnalysis object.
        """
        start_time = time.time()

        # Defensive downmix: analyze_audio documents mono input, but callers
        # (and ingestion.load_audio for stereo files) may hand us a
        # (channels, samples) array — all analyzers require 1-D.
        audio = _to_mono(audio)
        if loudness_reference is not None:
            loudness_reference = _to_mono(loudness_reference)

        duration_s = len(audio) / sr if sr > 0 else 0.0

        if metadata is None:
            metadata = Metadata(
                source_url="local://unknown",
                title="Local Audio",
                artist="Unknown Artist",
                duration_s=round(duration_s, 3),
                analyzed_at=datetime.now(timezone.utc).isoformat(),
                analyzer_version=ANALYZER_VERSION,
            )

        # Stage 2: Parallel feature extraction
        results = AnalysisResult(
            audio_path=audio_path,
            sample_rate=sr,
            duration_s=round(duration_s, 3),
            metadata=metadata,
        )

        # Run the five independent feature-extraction modules concurrently on
        # a small thread pool (SDD §12 "parallel extraction", audit #27):
        # librosa/numpy release the GIL during heavy DSP, and each stage only
        # writes its own result field, so output stays deterministic. Key/chord
        # analysis waits for section segmentation so chord progressions and
        # per-section keys align to real sections (SDD Stage 3 requirement)
        # instead of a synthetic "full_song" span.
        max_workers = min(4, os.cpu_count() or 2)
        with ThreadPoolExecutor(max_workers=max_workers) as executor:
            tempo_future = executor.submit(self._extract_tempo, audio, sr)
            sections_future = executor.submit(self._extract_sections, audio, sr)
            instruments_future = executor.submit(self._extract_instruments, audio, sr)
            vocals_future = executor.submit(self._extract_vocals, audio, sr)
            signature_future = executor.submit(
                self._extract_sound_signature,
                audio,
                sr,
                loudness_reference=loudness_reference,
            )

            results.tempo = tempo_future.result()

            section_result = sections_future.result()
            results.sections = section_result.get("sections", [])

            results.key_and_chords = self._extract_key_and_chords(audio, sr, results.sections)
            inst_result = instruments_future.result()
            results.instruments = inst_result.get("instruments", [])
            results.vocal_content = vocals_future.result()
            results.sound_signature = signature_future.result()

        # Stage 3: Cross-module synthesis. Energy/density are measured from
        # the audio itself and vocal_type is populated from the detected
        # vocal presence segments.
        results.section_instrumentation = map_instrumentation_to_sections(
            results.sections,
            results.instruments,
            audio=audio,
            sr=sr,
            vocal_presence=(
                results.vocal_content.presence if results.vocal_content else None
            ),
        )

        # Stage 4: Output assembly.
        # Note: finalize() always populates ai_replication (Minimax prompt and
        # ACE schema); which artifacts get *written to disk* is selected by the
        # `formats` argument of output_generator.save_outputs (used by the CLI's
        # --output-format flag). The output_format parameter below is kept for
        # API compatibility.
        final_analysis = results.finalize()

        elapsed_s = time.time() - start_time

        # Stage 5: Validation & error reporting — the report is surfaced via
        # logs so problems are not silently discarded.
        report = self._validate_output(final_analysis, elapsed_s)
        if not report["is_valid"]:
            for err in report["errors"]:
                logger.error("Validation error: %s", err)
        for warn in report["warnings"]:
            logger.warning("Validation warning: %s", warn)

        return final_analysis

    def analyze_batch(
        self,
        urls: List[str],
        output_format: str = "all",
    ) -> List[YouTubeMusicAnalysis]:
        """Analyze multiple YouTube URLs.

        Args:
            urls: List of YouTube URLs.
            output_format: Output format for each analysis.

        Returns:
            List of fully assembled YouTubeMusicAnalysis objects.
        """
        results = []
        for url in urls:
            try:
                result = self.analyze(url, output_format=output_format)
                results.append(result)
            except Exception as e:
                # Return a minimal, schema-valid result on error. tempo and
                # key_and_chords are required fields, so use neutral
                # placeholders (confidence 0.0 = "not analyzed") instead of
                # None, which would raise ValidationError inside this handler.
                results.append(YouTubeMusicAnalysis(
                    metadata=Metadata(
                        source_url=url,
                        title="Error",
                        artist=str(e),
                        duration_s=0.0,
                        analyzed_at=datetime.now(timezone.utc).isoformat(),
                    ),
                    tempo=TempoInfo(global_bpm=0.0, bpm_confidence=0.0),
                    key_and_chords=KeyAndChords(
                        global_key=KeyInfo(note="C", mode="major", confidence=0.0)
                    ),
                ))
        return results

    # ─────────────────────── Feature Extraction Methods ──────────────────

    def _extract_tempo(self, audio: np.ndarray, sr: int) -> Any:
        """Extract tempo features (Stage 2a)."""
        result = analyze_tempo(audio, sr)
        from .models import TempoInfo
        return TempoInfo(**result)

    def _extract_key_and_chords(
        self, audio: np.ndarray, sr: int, sections: Optional[List[Any]] = None
    ) -> Any:
        """Extract key and chord features (Stage 2b).

        Args:
            audio: Audio signal.
            sr: Sample rate.
            sections: Detected Section models; chord progressions and
                per-section keys are aligned to these real boundaries. Falls
                back to a single full-song span when no sections exist.
        """
        if sections:
            section_dicts = [
                {
                    "label": s.label,
                    "start_s": s.start_s,
                    "end_s": s.end_s,
                }
                for s in sections
            ]
        else:
            duration_s = len(audio) / sr if sr > 0 else 0.0
            section_dicts = [
                {"label": "full_song", "start_s": 0.0, "end_s": duration_s},
            ]

        result = analyze_key_and_chords(audio, sr, sections=section_dicts)
        from .models import KeyAndChords
        return KeyAndChords(**result)

    def _extract_instruments(self, audio: np.ndarray, sr: int) -> Dict[str, Any]:
        """Extract instrument features (Stage 2c)."""
        result = analyze_instruments(audio, sr)
        from .models import Instrument
        instruments = [Instrument(**inst) for inst in result.get("instruments", [])]
        return {"instruments": instruments}

    def _extract_vocals(self, audio: np.ndarray, sr: int) -> Any:
        """Extract vocal content features (Stage 2d)."""
        result = analyze_vocal_content(audio, sr)
        from .models import (
            VocalContent, VocalPresence, VocalProfile, VocalType, GenderImpression,
        )

        presence_list = []
        for vp in result.get("presence", []):
            vtype = vp.get("type", "lead")
            if isinstance(vtype, str):
                try:
                    vtype_enum = VocalType(vtype)
                except ValueError:
                    # Unknown/legacy types (e.g. "none" for instrumental
                    # windows) are not vocal presence — skip them.
                    continue
            else:
                vtype_enum = vtype

            presence_list.append(VocalPresence(
                start_s=vp.get("start_s", 0.0),
                end_s=vp.get("end_s", 0.0),
                type_=vtype_enum,
            ))

        profile_data = result.get("profile", {})
        gender = profile_data.get("gender_impression", "neutral")
        if isinstance(gender, str):
            try:
                gender_enum = GenderImpression(gender)
            except ValueError:
                gender_enum = GenderImpression.NEUTRAL
        else:
            gender_enum = gender

        vocal_profile = VocalProfile(
            gender_impression=gender_enum,
            range_estimate=profile_data.get("range_estimate", {"low_note": "C3", "high_note": "C5"}),
            style_tags=profile_data.get("style_tags", []),
            harmony_layers=profile_data.get("harmony_layers", 0),
            vocal_density=profile_data.get("vocal_density", 0.5),
        )

        return VocalContent(presence=presence_list, profile=vocal_profile)

    def _extract_sound_signature(
        self,
        audio: np.ndarray,
        sr: int,
        loudness_reference: Optional[np.ndarray] = None,
    ) -> Any:
        """Extract sound signature features (Stage 2e)."""
        result = analyze_sound_signature(audio, sr, loudness_audio=loudness_reference)
        from .models import (
            SoundSignature, OverallTimbre, Texture, ProductionStyle, MixCharacteristics,
        )

        # Convert dicts to proper model instances
        overall_timbre = OverallTimbre(**result.get("overall_timbre", {}))
        texture_data = result.get("texture", {})
        try:
            density = texture_data.get("density", "medium")
            if isinstance(density, str):
                from .models import DensityLevel
                density_enum = DensityLevel(density)
            else:
                density_enum = density
        except ValueError:
            density_enum = "medium"

        try:
            spatial_width = texture_data.get("spatial_width", "wide")
            if isinstance(spatial_width, str):
                from .models import SpatialWidth
                spatial_width_enum = SpatialWidth(spatial_width)
            else:
                spatial_width_enum = spatial_width
        except ValueError:
            spatial_width_enum = "wide"

        try:
            depth = texture_data.get("depth", "mid-forward")
            if isinstance(depth, str):
                from .models import DepthLevel
                depth_enum = DepthLevel(depth)
            else:
                depth_enum = depth
        except ValueError:
            depth_enum = "mid-forward"

        texture_obj = Texture(
            density=density_enum,
            layering=texture_data.get("layering", "moderate"),
            spatial_width=spatial_width_enum,
            depth=depth_enum,
        )

        prod_style_data = result.get("production_style", {})
        mix_data = prod_style_data.get("mix_characteristics", {})
        try:
            reverb_amount = mix_data.get("reverb_amount", "moderate")
            if isinstance(reverb_amount, str):
                from .models import ReverbAmount
                reverb_enum = ReverbAmount(reverb_amount)
            else:
                reverb_enum = reverb_amount
        except ValueError:
            reverb_enum = "moderate"

        try:
            compression_level = mix_data.get("compression_level", "medium")
            if isinstance(compression_level, str):
                from .models import CompressionLevel
                comp_enum = CompressionLevel(compression_level)
            else:
                comp_enum = compression_level
        except ValueError:
            comp_enum = "medium"

        mix_characteristics = MixCharacteristics(
            bass_prominence=_clamp01(mix_data.get("bass_prominence")),
            mid_presence=_clamp01(mix_data.get("mid_presence")),
            high_shelf_boost=_clamp01(mix_data.get("high_shelf_boost")),
            reverb_amount=reverb_enum,
            compression_level=comp_enum,
        )

        production_style = ProductionStyle(
            era_tags=prod_style_data.get("era_tags", []),
            genre_families=prod_style_data.get("genre_families", []),
            mix_characteristics=mix_characteristics,
        )

        return SoundSignature(
            overall_timbre=overall_timbre,
            texture=texture_obj,
            dynamics=result.get("dynamics", {}),
            production_style=production_style,
            descriptor_vector=result.get("descriptor_vector", []),
        )

    def _extract_sections(self, audio: np.ndarray, sr: int) -> Dict[str, Any]:
        """Extract section features (Stage 2f)."""
        result = analyze_sections(audio, sr)
        from .models import Section

        sections = [Section(**s) for s in result.get("sections", [])]
        return {"sections": sections}

    # ─────────────────────── Validation ──────────────────

    def _validate_output(
        self, analysis: YouTubeMusicAnalysis, elapsed_s: float
    ) -> Dict[str, Any]:
        """Validate the output and log any issues.

        Args:
            analysis: The assembled analysis result.
            elapsed_s: Total processing time in seconds.

        Returns:
            Validation report dict.
        """
        errors = []
        warnings = []

        # Check required fields
        if not analysis.tempo or analysis.tempo.global_bpm <= 0:
            errors.append("Invalid global BPM")

        if not analysis.key_and_chords or not analysis.key_and_chords.global_key.note:
            errors.append("Missing key information")

        if len(analysis.sections) < 2:
            warnings.append(f"Only {len(analysis.sections)} sections detected (expected ≥ 2)")

        # Check section timing consistency (overlaps and gaps)
        for i, section in enumerate(analysis.sections):
            if section.start_s >= section.end_s:
                errors.append(f"Section '{section.label}': start ({section.start_s}s) >= end ({section.end_s}s)")
            if i > 0:
                prev = analysis.sections[i - 1]
                overlap_s = round(prev.end_s - section.start_s, 2)
                gap_s = round(section.start_s - prev.end_s, 2)
                if overlap_s > 1.0:
                    warnings.append(
                        f"Section '{section.label}' overlaps with previous by {overlap_s}s"
                    )
                elif gap_s > 0.5:
                    warnings.append(
                        f"Gap of {gap_s}s between section '{prev.label}' and '{section.label}'"
                    )

        # Check duration consistency
        if analysis.metadata.duration_s > 0 and len(analysis.sections) > 0:
            last_section = max(analysis.sections, key=lambda s: s.end_s)
            if abs(last_section.end_s - analysis.metadata.duration_s) > 5.0:
                warnings.append(
                    f"Section end ({last_section.end_s:.1f}s) differs from metadata duration "
                    f"({analysis.metadata.duration_s:.1f}s)"
                )

        # Check processing time (NFR-1 target: < 60s)
        if elapsed_s > 60:
            warnings.append(f"Processing took {elapsed_s:.1f}s (target: < 60s)")

        validation_report = {
            "errors": errors,
            "warnings": warnings,
            "processing_time_s": round(elapsed_s, 2),
            "is_valid": len(errors) == 0,
        }

        return validation_report


# ─────────────────────── Convenience Functions ──────────────────


def analyze_youtube_video(
    url: str,
    sample_rate: int = DEFAULT_SAMPLE_RATE,
    output_format: str = "all",
) -> YouTubeMusicAnalysis:
    """Convenience function to analyze a single YouTube video.

    Args:
        url: YouTube URL.
        sample_rate: Target sample rate.
        output_format: Output format ("json", "minimax", "ace", "all").

    Returns:
        Fully assembled analysis result.
    """
    pipeline = MusicAnalysisPipeline(sample_rate=sample_rate)
    return pipeline.analyze(url, output_format=output_format)


def analyze_youtube_batch(
    urls: List[str],
    sample_rate: int = DEFAULT_SAMPLE_RATE,
    output_format: str = "all",
) -> List[YouTubeMusicAnalysis]:
    """Convenience function to analyze multiple YouTube videos.

    Args:
        urls: List of YouTube URLs.
        sample_rate: Target sample rate.
        output_format: Output format for each analysis.

    Returns:
        List of fully assembled analysis results.
    """
    pipeline = MusicAnalysisPipeline(sample_rate=sample_rate)
    return pipeline.analyze_batch(urls, output_format=output_format)


def save_analysis(
    analysis: YouTubeMusicAnalysis,
    output_dir: str = ".",
    prefix: str = "analysis",
) -> Dict[str, str]:
    """Save all outputs from an analysis to files.

    Args:
        analysis: The analysis result.
        output_dir: Directory for output files.
        prefix: Filename prefix.

    Returns:
        Dict of filename → saved path.
    """
    from .output_generator import save_outputs
    return save_outputs(analysis, output_dir=output_dir, prefix=prefix)


def load_analysis(path: str) -> YouTubeMusicAnalysis:
    """Load an analysis from a JSON file.

    Args:
        path: Path to the JSON file.

    Returns:
        Parsed YouTubeMusicAnalysis object.
    """
    from .output_generator import load_analysis_from_file
    return load_analysis_from_file(path)


def print_analysis(analysis: YouTubeMusicAnalysis) -> None:
    """Print a human-readable summary of the analysis to stdout."""
    report = OutputGenerator(analysis).generate_markdown_report()
    print(report)
