"""
Data models for YouTube Music Analyzer.

Defines all pydantic models used throughout the pipeline, matching the
canonical JSON output schema from the SDD (Section 7).
"""

from __future__ import annotations

import json
from enum import Enum
from typing import Any, Dict, List, Optional, Union

from pydantic import BaseModel, ConfigDict, Field

# Single source of truth for the version default (audit #32).
from ._version import __version__ as _PACKAGE_VERSION


# ─────────────────────────── Enums ───────────────────────────


class SectionLabel(str, Enum):
    """Standard section labels per SDD §9.1."""
    INTRO = "intro"
    VERSE = "verse"
    CHORUS = "chorus"
    PRE_CHORUS = "pre_chorus"
    POST_CHORUS = "post_chorus"
    BRIDGE = "bridge"
    OUTRO = "outro"
    INTERLUDE = "interlude"
    SOLO = "solo"
    HOOK = "hook"
    DROP = "drop"
    BUILD_UP = "build_up"


class InstrumentFamily(str, Enum):
    """Instrument families per SDD §11.1."""
    STRINGS = "strings"
    PERCUSSION = "percussion"
    KEYS_SYNTH = "keys/synth"
    BRASS = "brass"
    WOODWINDS = "woodwinds"
    VOCALS = "vocals"
    ELECTRONIC = "electronic"
    SPECIALTY = "specialty"


class VocalType(str, Enum):
    """Vocal presence types."""
    LEAD = "lead"
    BACKING = "backing"
    CHOIR = "choir"
    CHANT = "chant"
    A_CAPPELLA = "a_cappella"


class GenderImpression(str, Enum):
    GENDER_MALE = "male"
    GENDER_FEMALE = "female"
    NEUTRAL = "neutral"


class DensityLevel(str, Enum):
    SPARSE = "sparse"
    MEDIUM = "medium"
    DENSE = "dense"
    VERY_DENSE = "very_dense"


class SpatialWidth(str, Enum):
    NARROW = "narrow"
    CENTERED = "centered"
    WIDE = "wide"
    VERY_WIDE = "very_wide"


class DepthLevel(str, Enum):
    FORWARD = "forward"
    MID_FORWARD = "mid-forward"
    MID = "mid"
    MID_BACK = "mid-back"
    BACK = "back"


class ReverbAmount(str, Enum):
    DRY = "dry"
    MODERATE = "moderate"
    WET = "wet"
    VERY_WET = "very_wet"


class CompressionLevel(str, Enum):
    LIGHT = "light"
    # The SDD §10 taxonomy lists four values, but the canonical output
    # examples (§6.6 and §7.1) use "medium-high", which the sound signature
    # extractor also emits. Including it here prevents valid data from being
    # silently downgraded during pipeline conversion.
    MEDIUM_HIGH = "medium-high"
    MEDIUM = "medium"
    HEAVY = "heavy"
    BRICKWALL = "brickwall"


class AttackSpeed(str, Enum):
    FAST = "fast"
    MEDIUM = "medium"
    SLOW = "slow"


# ─────────────────────── Metadata ──────────────────────────


class Metadata(BaseModel):
    """Song metadata from YouTube (SDD §7.1).

    ``genre_tags`` carries the genre tags extracted during ingestion
    (FR-4.1); they used to be extracted and then discarded.
    """
    source_url: str
    title: str
    artist: str
    album: Optional[str] = None
    release_year: Optional[int] = None
    duration_s: float
    analyzed_at: str
    analyzer_version: str = _PACKAGE_VERSION
    genre_tags: List[str] = Field(default_factory=list)


# ─────────────────────── Tempo & Beat ──────────────────────


class TempoChange(BaseModel):
    """A single tempo change point."""
    time_s: float
    bpm: float


class BeatGrid(BaseModel):
    """Beat grid information.

    ``onset_times_ms`` holds actual detected note-onset times in milliseconds
    (the field name follows the SDD §7.1 schema); ``phase_offset_ms`` is the
    time of the first tracked beat, also in milliseconds.
    """
    onset_times_ms: List[int] = Field(default_factory=list)
    phase_offset_ms: int = 0


class TempoInfo(BaseModel):
    """Global and local tempo data (SDD §6.2)."""
    global_bpm: float
    # Neutral default so placeholder/fallback construction (e.g. pipeline error
    # results, AnalysisResult.finalize) cannot raise a ValidationError.
    bpm_confidence: float = Field(default=0.5, ge=0.0, le=1.0)
    tempo_changes: List[TempoChange] = Field(default_factory=list)
    beat_grid: BeatGrid = Field(default_factory=BeatGrid)


# ─────────────────────── Key & Chords ──────────────────────


class KeyInfo(BaseModel):
    """Key signature information."""
    note: str  # e.g. "C", "D#", "F"
    mode: str  # "major" or "minor"
    # Neutral default so placeholder/fallback construction cannot raise.
    confidence: float = Field(default=0.5, ge=0.0, le=1.0)


class ChordPoint(BaseModel):
    """A single chord at a specific time."""
    time_s: float
    chord: str  # e.g. "C", "Am", "Bb"


class ChordProgression(BaseModel):
    """Chords within one section."""
    section: str
    start_s: float
    end_s: float
    progression: List[ChordPoint] = Field(default_factory=list)


class SectionKey(BaseModel):
    """Estimated key for a single song section (SDD §14.2 key modulations)."""
    section_label: str
    start_s: float
    end_s: float
    note: str
    mode: str  # "major" or "minor"
    confidence: float = Field(default=0.5, ge=0.0, le=1.0)


class KeyChange(BaseModel):
    """A detected key modulation point (SDD §14.2)."""
    time_s: float
    note: str
    mode: str


class KeyAndChords(BaseModel):
    """Global key + per-section chord progressions (SDD §6.3, §14.2)."""
    global_key: KeyInfo
    chords: List[ChordProgression] = Field(default_factory=list)
    # Per-section keys and modulation points (SDD §14.2: "Detect and output
    # per-section keys"). Empty when section information is unavailable.
    section_keys: List[SectionKey] = Field(default_factory=list)
    key_changes: List[KeyChange] = Field(default_factory=list)


# ─────────────────────── Instruments ──────────────────────


class InstrumentPresence(BaseModel):
    """When an instrument is present in the song."""
    start_s: float
    end_s: float
    active_segments: List[Dict[str, float]] = Field(default_factory=list)


class TimbreProfile(BaseModel):
    """Timbre descriptor vector for an instrument (SDD §6.4)."""
    brightness: float = Field(ge=0.0, le=1.0)
    warmth: float = Field(ge=0.0, le=1.0)
    harshness: float = Field(ge=0.0, le=1.0)
    attack_speed: AttackSpeed = AttackSpeed.MEDIUM
    sustain_level: float = Field(ge=0.0, le=1.0)
    mfcc_centroid: List[float] = Field(default_factory=list)


class Instrument(BaseModel):
    """A single identified instrument (SDD §6.4)."""
    id: str
    name: str
    family: InstrumentFamily
    timbre: TimbreProfile
    presence: InstrumentPresence
    role: List[str] = Field(default_factory=list)  # melody, harmony, rhythm, bass, texture, accent
    confidence: float = Field(ge=0.0, le=1.0)


# ─────────────────────── Vocal Content ──────────────────────


class VocalPresence(BaseModel):
    """Vocal presence in a time segment."""

    model_config = ConfigDict(populate_by_name=True)

    start_s: float
    end_s: float
    type_: VocalType = Field(default=VocalType.LEAD, alias="type")


class VocalProfile(BaseModel):
    """Composite vocal characteristics (SDD §6.5)."""
    gender_impression: GenderImpression = GenderImpression.NEUTRAL
    range_estimate: Dict[str, str] = Field(default_factory=lambda: {"low_note": "C3", "high_note": "C5"})
    style_tags: List[str] = Field(default_factory=list)
    harmony_layers: int = 0
    # Neutral default so VocalContent()/VocalProfile() fallbacks cannot raise.
    vocal_density: float = Field(default=0.5, ge=0.0, le=1.0)


class VocalContent(BaseModel):
    """Vocal presence + profile (SDD §6.5)."""
    presence: List[VocalPresence] = Field(default_factory=list)
    profile: VocalProfile = Field(default_factory=VocalProfile)


# ─────────────────────── Sound Signature ──────────────────────


class OverallTimbre(BaseModel):
    """Normalized timbre descriptors (SDD §10.1)."""
    # Neutral 0.5 defaults so SoundSignature()'s default factory (and other
    # fallback construction paths) cannot raise a ValidationError.
    brightness: float = Field(default=0.5, ge=0.0, le=1.0)
    warmth: float = Field(default=0.5, ge=0.0, le=1.0)
    fullness: float = Field(default=0.5, ge=0.0, le=1.0)
    air: float = Field(default=0.5, ge=0.0, le=1.0)
    harshness: float = Field(default=0.5, ge=0.0, le=1.0)
    smoothness: float = Field(default=0.5, ge=0.0, le=1.0)


class Texture(BaseModel):
    """Texture descriptors (SDD §10.2)."""
    density: DensityLevel = DensityLevel.MEDIUM
    layering: str = "moderate"  # minimal / moderate / rich / complex
    spatial_width: SpatialWidth = SpatialWidth.WIDE
    depth: DepthLevel = DepthLevel.MID_FORWARD


class DynamicsEnvelope(BaseModel):
    """ADSR envelope descriptors."""
    attack: str = "medium"
    decay: str = "moderate"
    sustain: str = "high"
    release: str = "medium"


class MixCharacteristics(BaseModel):
    """Mix-level characteristics (SDD §10.3)."""
    bass_prominence: float = Field(default=0.5, ge=0.0, le=1.0)
    mid_presence: float = Field(default=0.5, ge=0.0, le=1.0)
    high_shelf_boost: float = Field(default=0.5, ge=0.0, le=1.0)
    reverb_amount: ReverbAmount = ReverbAmount.MODERATE
    compression_level: CompressionLevel = CompressionLevel.MEDIUM


class ProductionStyle(BaseModel):
    """Production style metadata."""
    era_tags: List[str] = Field(default_factory=list)
    genre_families: List[str] = Field(default_factory=list)
    mix_characteristics: MixCharacteristics = Field(default_factory=MixCharacteristics)


class SoundSignature(BaseModel):
    """Full sound signature (SDD §6.6, §10)."""
    overall_timbre: OverallTimbre = Field(default_factory=OverallTimbre)
    texture: Texture = Field(default_factory=Texture)
    dynamics: Dict[str, Any] = Field(default_factory=lambda: {
        "dynamic_range_db": 10.0,
        "loudness_lufs": -9.0,
        "transient_sharpness": 0.5,
        "envelope": DynamicsEnvelope().model_dump(),
    })
    production_style: ProductionStyle = Field(default_factory=ProductionStyle)
    descriptor_vector: List[float] = Field(default_factory=list)


# ─────────────────────── Sections ──────────────────────


class Section(BaseModel):
    """A song section with timing (SDD §6.7, §9).

    Includes the detection-confidence fields from SDD §9.2:
    ``confidence``, ``detection_method`` and ``alternative_labels``.
    """
    label: str  # e.g. "intro", "verse_1", "chorus_2"
    start_s: float
    end_s: float
    confidence: float = Field(default=0.75, ge=0.0, le=1.0)
    detection_method: List[str] = Field(default_factory=list)
    alternative_labels: List[Dict[str, Any]] = Field(default_factory=list)

    @property
    def duration_s(self) -> float:
        return round(self.end_s - self.start_s, 3)


class SectionInstrumentation(BaseModel):
    """Per-section instrumentation map (SDD §7.1)."""
    section_label: str
    instruments_present: List[str] = Field(default_factory=list)
    vocal_type: Optional[VocalType] = None
    energy_level: float = Field(ge=0.0, le=1.0)
    density_level: str = "medium"


# ─────────────────────── AI Replication ──────────────────────


class AIReplication(BaseModel):
    """Output for AI music tools (SDD §7.2, §7.3)."""
    minimax_music_v3_prompt: str = ""
    ace_step_15_schema: Dict[str, Any] = Field(default_factory=dict)


# ─────────────────────── Full Output ──────────────────────


# Canonical schema marker per SDD §7.1.
CANONICAL_SCHEMA_URI = "https://example.com/youtube-music-analyzer/schema/v1"


class YouTubeMusicAnalysis(BaseModel):
    """Canonical full output — the root document (SDD §7.1)."""
    model_config = ConfigDict(populate_by_name=True)

    # Serialized as "$schema" (by_alias) per SDD §7.1; named schema_uri to
    # avoid clashing with pydantic's BaseModel.schema().
    schema_uri: str = Field(default=CANONICAL_SCHEMA_URI, alias="$schema")

    metadata: Metadata
    tempo: TempoInfo
    key_and_chords: KeyAndChords
    instruments: List[Instrument] = Field(default_factory=list)
    vocal_content: VocalContent = Field(default_factory=VocalContent)
    sound_signature: SoundSignature = Field(default_factory=SoundSignature)
    sections: List[Section] = Field(default_factory=list)
    section_instrumentation: List[SectionInstrumentation] = Field(default_factory=list)
    ai_replication: AIReplication = Field(default_factory=AIReplication)

    def to_json(self, indent: int = 2) -> str:
        # by_alias=True so aliased fields serialize under their schema name
        # (e.g. VocalPresence.type_ -> "type", per SDD §7.1).
        return self.model_dump_json(by_alias=True, indent=indent)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "YouTubeMusicAnalysis":
        return cls(**data)


# ─────────────────────── Analysis Result (pipeline output) ──────────────────────


class AnalysisResult(BaseModel):
    """Intermediate pipeline result before final assembly."""
    audio_path: str = ""
    sample_rate: int = 48000
    duration_s: float = 0.0
    metadata: Optional[Metadata] = None
    tempo: Optional[TempoInfo] = None
    key_and_chords: Optional[KeyAndChords] = None
    instruments: List[Instrument] = Field(default_factory=list)
    vocal_content: Optional[VocalContent] = None
    sound_signature: Optional[SoundSignature] = None
    sections: List[Section] = Field(default_factory=list)
    section_instrumentation: List[SectionInstrumentation] = Field(default_factory=list)

    def finalize(self) -> YouTubeMusicAnalysis:
        """Assemble the final output document."""
        if self.metadata is None:
            self.metadata = Metadata(
                source_url="",
                title="Unknown",
                artist="Unknown Artist",
                duration_s=self.duration_s,
                analyzed_at="",
                # analyzer_version omitted: the model default already comes
                # from _version.__version__ (audit #32, no hardcoded copy).
            )

        result = YouTubeMusicAnalysis(
            metadata=self.metadata,
            tempo=self.tempo or TempoInfo(global_bpm=120.0),
            key_and_chords=self.key_and_chords or KeyAndChords(global_key=KeyInfo(note="C", mode="major")),
            instruments=self.instruments,
            vocal_content=self.vocal_content or VocalContent(),
            sound_signature=self.sound_signature or SoundSignature(),
            sections=self.sections,
            section_instrumentation=self.section_instrumentation,
        )

        # Generate outputs if not already set
        from .output_generator import OutputGenerator
        gen = OutputGenerator(result)
        result.ai_replication.minimax_music_v3_prompt = gen.generate_minimax_prompt()
        result.ai_replication.ace_step_15_schema = gen.generate_ace_schema()

        return result
