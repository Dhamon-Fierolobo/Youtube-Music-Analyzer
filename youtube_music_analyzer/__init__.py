"""
YouTube Music Analyzer — Analyze YouTube music videos for AI replication.

Outputs structured data optimized for Minimax Music 3 and ACE Step 1.5,
including sound signatures, instruments, sections with precise timing,
and chord progressions.

Usage:
    # CLI
    python -m youtube_music_analyzer --url "https://www.youtube.com/watch?v=..."

    # Library
    from youtube_music_analyzer import analyze_youtube_video
    result = analyze_youtube_video("https://www.youtube.com/watch?v=...")
"""

from .models import (
    YouTubeMusicAnalysis,
    Metadata,
    TempoInfo,
    KeyAndChords,
    Instrument,
    VocalContent,
    SoundSignature,
    Section,
    AIReplication,
)
from .pipeline import (
    MusicAnalysisPipeline,
    analyze_youtube_video,
    analyze_youtube_batch,
    save_analysis,
    load_analysis,
    print_analysis,
)
from .output_generator import OutputGenerator, generate_all_outputs, save_outputs

# Single source of truth for the version (audit #32); see _version.py.
from ._version import __version__

__all__ = [
    # Models
    "YouTubeMusicAnalysis",
    "Metadata",
    "TempoInfo",
    "KeyAndChords",
    "Instrument",
    "VocalContent",
    "SoundSignature",
    "Section",
    "AIReplication",
    # Pipeline
    "MusicAnalysisPipeline",
    "analyze_youtube_video",
    "analyze_youtube_batch",
    "save_analysis",
    "load_analysis",
    "print_analysis",
    # Output
    "OutputGenerator",
    "generate_all_outputs",
    "save_outputs",
]
