"""
YouTube Music Analyzer — CLI Entry Point.

Usage:
    python -m youtube_music_analyzer --url "https://www.youtube.com/watch?v=dQw4w9WgXcQ"
    python -m youtube_music_analyzer --urls file.txt --output-dir ./results
    python -m youtube_music_analyzer --demo  # synthesize a song and run the full pipeline
"""

from __future__ import annotations

import argparse
import re
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import List, Optional


def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(
        prog="youtube_music_analyzer",
        description="Analyze YouTube music videos and output replication data for AI music tools.",
    )

    # Input options
    input_group = parser.add_argument_group("Input")
    input_group.add_argument(
        "--url", "-u",
        type=str,
        help="YouTube video URL to analyze.",
    )
    input_group.add_argument(
        "--urls",
        type=str,
        help="Path to a text file with one YouTube URL per line (batch mode).",
    )
    input_group.add_argument(
        "--demo", "-d",
        action="store_true",
        help="Run in demo mode: synthesize a short song and analyze it through the full pipeline.",
    )

    # Output options
    output_group = parser.add_argument_group("Output")
    output_group.add_argument(
        "--output-format", "-f",
        type=str,
        choices=["json", "minimax", "ace", "report", "all"],
        default="all",
        help="Which output artifacts to save (default: all).",
    )
    output_group.add_argument(
        "--output-dir", "-o",
        type=str,
        default="./analysis_output",
        help="Directory to save output files (default: ./analysis_output).",
    )
    output_group.add_argument(
        "--prefix", "-p",
        type=str,
        default="analysis",
        help="Filename prefix for output files.",
    )

    # Processing options
    process_group = parser.add_argument_group("Processing")
    process_group.add_argument(
        "--sample-rate", "-r",
        type=int,
        default=48000,
        help="Target sample rate in Hz (default: 48000).",
    )
    process_group.add_argument(
        "--cache-dir",
        type=str,
        help="Directory for cached downloads.",
    )

    # Display options
    display_group = parser.add_argument_group("Display")
    display_group.add_argument(
        "--print-report",
        action="store_true",
        help="Print the Markdown analysis report to stdout.",
    )
    display_group.add_argument(
        "--json-only",
        action="store_true",
        help="Output only the JSON result (no file saving).",
    )

    return parser.parse_args(argv)


def _sanitize_folder_name(name: str, fallback: str = "untitled") -> str:
    """Make a video title safe to use as a directory name.

    Replaces filesystem-illegal characters (Windows: \\ / : * ? " < > | and
    control chars), trims trailing spaces/dots (illegal on Windows), collapses
    whitespace, and caps the length so deep batch runs stay under path limits.
    """
    cleaned = re.sub(r'[<>:"/\\|?*\x00-\x1f]', "_", name or "")
    cleaned = re.sub(r"\s+", " ", cleaned).strip().rstrip(". ")
    if not cleaned:
        return fallback
    return cleaned[:120].rstrip(". ") or fallback


def run_demo() -> None:
    """Run the full end-to-end demo.

    Synthesizes a short structured song (intro / verse / chorus / verse /
    chorus / outro at 120 BPM with a Dm – Bb – F – C progression) and runs
    it through the real ``MusicAnalysisPipeline``, then saves all four
    output artifacts (JSON, Minimax prompt, ACE schema, Markdown report)
    to ``demo/output/``.
    """
    import time

    from .demo_song import synthesize_demo_song
    from .models import Metadata
    from .output_generator import save_outputs
    from .pipeline import MusicAnalysisPipeline

    print("Running demo mode: synthesize a song → run the full analysis pipeline.")

    # Step 1: synthesize
    print("\n[1/3] Synthesizing demo song (120 BPM, Dm–Bb–F–C, 6 sections)...")
    audio, sr, planned = synthesize_demo_song()
    duration_s = len(audio) / sr
    print(f"      {duration_s:.1f}s @ {sr} Hz, planned structure:")
    for s in planned:
        print(f"        {s['label']:9s} {s['start_s']:6.1f}s – {s['end_s']:6.1f}s")

    metadata = Metadata(
        source_url="local://demo/synthwave-dreams",
        title="Synthwave Dreams (synthesized demo)",
        artist="Neon Pulse",
        album="Retro Future",
        release_year=2024,
        duration_s=round(duration_s, 3),
        analyzed_at=datetime.now(timezone.utc).isoformat(),
    )

    # Step 2: run the real pipeline
    print("\n[2/3] Running the full analysis pipeline "
          "(tempo, key/chords, instruments, vocals, sound signature, sections)...")
    pipeline = MusicAnalysisPipeline(sample_rate=sr)
    t0 = time.time()
    analysis = pipeline.analyze_audio(
        audio, sr, metadata=metadata, audio_path="demo/synthesized_song", output_format="all",
    )
    elapsed = time.time() - t0

    # Print summary
    print("\n" + "=" * 60)
    print("DEMO ANALYSIS RESULTS")
    print("=" * 60)
    print(f"Song: {analysis.metadata.title}")
    print(f"Artist: {analysis.metadata.artist}")
    print(f"Duration: {analysis.metadata.duration_s:.1f}s")
    print(f"BPM: {analysis.tempo.global_bpm:.2f} (confidence {analysis.tempo.bpm_confidence:.2f})")
    if analysis.key_and_chords and analysis.key_and_chords.global_key:
        key = analysis.key_and_chords.global_key
        print(f"Key: {key.note} {key.mode} (confidence {key.confidence:.2f})")
    print(f"Instruments: {len(analysis.instruments)} detected")
    print(f"Sections: {len(analysis.sections)} labeled")
    print(f"Pipeline time: {elapsed:.1f}s")

    print("\n--- Detected sections (vs. planned) ---")
    for i, s in enumerate(analysis.sections):
        plan = planned[i] if i < len(planned) else None
        plan_s = f"  (planned: {plan['label']})" if plan else ""
        print(f"  {s.label:12s} {s.start_s:6.1f}s – {s.end_s:6.1f}s ({s.duration_s:.1f}s){plan_s}")

    print("\n--- Instruments ---")
    for inst in analysis.instruments:
        t = inst.timbre
        print(f"  {inst.name:24s} family={inst.family.value:12s} "
              f"brightness={t.brightness:.2f} warmth={t.warmth:.2f} "
              f"harshness={t.harshness:.2f}  role: {', '.join(inst.role)}")

    print("\n--- Sound signature ---")
    sig = analysis.sound_signature
    t = sig.overall_timbre
    tx = sig.texture
    print(f"  Timbre: B={t.brightness:.2f} W={t.warmth:.2f} F={t.fullness:.2f} "
          f"A={t.air:.2f} H={t.harshness:.2f} S={t.smoothness:.2f}")
    print(f"  Texture: {tx.density.value} density, {tx.layering} layering, "
          f"{tx.spatial_width.value} width, {tx.depth.value} depth")
    mix = sig.production_style.mix_characteristics
    print(f"  Mix: bass={mix.bass_prominence:.2f} mid={mix.mid_presence:.2f} "
          f"high={mix.high_shelf_boost:.2f} reverb={mix.reverb_amount.value} "
          f"comp={mix.compression_level.value}")
    if analysis.vocal_content and analysis.vocal_content.profile:
        g = analysis.vocal_content.profile.gender_impression
        print(f"  Vocals: {g.value if hasattr(g, 'value') else g}, "
              f"density={analysis.vocal_content.profile.vocal_density:.2f}, "
              f"segments={len(analysis.vocal_content.presence)}")

    # Step 3: save outputs to demo/output/
    print("\n[3/3] Saving outputs...")
    output_dir = Path(__file__).resolve().parent / "demo" / "output"
    output_dir.mkdir(parents=True, exist_ok=True)
    saved = save_outputs(analysis, output_dir=str(output_dir), prefix="demo")

    print(f"Saved to {output_dir}:")
    for name, path in saved.items():
        print(f"  {name:20s} → {path}")

    print("\n--- Minimax Music 3 Prompt (excerpt) ---")
    prompt = analysis.ai_replication.minimax_music_v3_prompt or "(empty)"
    print("\n".join(prompt.splitlines()[:25]))
    print("\nDemo complete.")


def main(argv: Optional[List[str]] = None) -> int:
    """Main entry point."""
    args = parse_args(argv)

    if args.demo:
        run_demo()
        return 0

    # Determine input URLs
    urls: List[str] = []

    if args.url:
        urls.append(args.url)

    if args.urls:
        urls_path = Path(args.urls)
        if urls_path.exists():
            with open(urls_path, "r") as f:
                for line in f:
                    line = line.strip()
                    if line and not line.startswith("#"):
                        urls.append(line)
        else:
            # Treat as a single URL
            urls.append(args.urls)

    if not urls:
        print("Error: No input URLs provided. Use --url, --urls, or --demo.", file=sys.stderr)
        return 1

    # Run analysis
    from .output_generator import save_outputs
    from .pipeline import MusicAnalysisPipeline

    cache_dir = Path(args.cache_dir) if args.cache_dir else None
    pipeline = MusicAnalysisPipeline(sample_rate=args.sample_rate, cache_dir=cache_dir)

    print(f"Analyzing {len(urls)} YouTube video(s)...")
    results = pipeline.analyze_batch(urls, output_format=args.output_format)

    # Save outputs for each result (skipped entirely under --json-only)
    output_dir = Path(args.output_dir)

    for i, result in enumerate(results):
        prefix = f"result_{i}" if len(results) > 1 else args.prefix
        # Each video's artifacts go into their own subfolder named after the
        # (sanitized) video title, so batch runs never overwrite each other.
        result_dir = output_dir / _sanitize_folder_name(result.metadata.title)
        # --json-only means exactly that: no artifact files are written
        # (the help text always promised this; the save call used to run
        # unconditionally — audit #8 leftover, surfaced while adding CLI
        # tests for #34).
        saved = {} if args.json_only else save_outputs(
            result,
            output_dir=str(result_dir),
            prefix=prefix,
            formats=args.output_format,
        )

        print(f"\n{'=' * 60}")
        print(f"Result {i + 1}: {result.metadata.title} by {result.metadata.artist}")
        if result.tempo:
            print(f"BPM: {result.tempo.global_bpm:.2f}", end="")
        if result.key_and_chords and result.key_and_chords.global_key:
            print(f" | Key: {result.key_and_chords.global_key.note} "
                  f"{result.key_and_chords.global_key.mode}")
        else:
            print()
        print(f"Sections: {len(result.sections)} | Instruments: {len(result.instruments)}")
        for name, path in saved.items():
            print(f"  {name:20s} → {path}")

        if args.print_report:
            from .output_generator import OutputGenerator
            report = OutputGenerator(result).generate_markdown_report()
            print(report)

    # Print JSON output if requested
    if args.json_only and results:
        for result in results:
            print("\n" + result.to_json(indent=2))

    return 0


if __name__ == "__main__":
    sys.exit(main())
