# YouTube Music Analyzer

Analyze YouTube music videos and output structured data optimized for AI music generation tools like **Minimax Music 3** and **ACE Step 1.5**.

## Features

- 🎵 **Deep musical analysis**: BPM, key, chords, instruments, vocals, sound signature
- 📐 **Precise section timing**: intro, verse, chorus, bridge, outro with exact start/end timestamps
- 🎨 **Sound signatures**: timbre, texture, dynamics, production style descriptors
- 🤖 **AI-ready output**: Minimax Music 3 prompts + ACE Step 1.5 schema
- ⚡ **Fast processing**: <60 seconds per song on standard hardware

## Installation

```bash
pip install -r requirements.txt
```

Or install as a package (from the repository root):

```bash
pip install .
```

Optional neural source separation (Demucs — pulls in PyTorch, so it is not
installed by default; the pipeline falls back to spectral separation without
it):

```bash
pip install ".[separation]"
```

## Usage

### CLI

```bash
# Analyze a single video
python -m youtube_music_analyzer --url "https://www.youtube.com/watch?v=dQw4w9WgXcQ"

# Batch mode from file
python -m youtube_music_analyzer --urls urls.txt --output-dir ./results

# Demo mode (no network needed): synthesizes a 96s structured song
# (intro / verse / chorus / verse / chorus / outro @ 120 BPM) and runs it
# through the real analysis pipeline, saving all four outputs
python -m youtube_music_analyzer --demo

# Print full report
python -m youtube_music_analyzer --url "..." --print-report
```

### Python Library

```python
from youtube_music_analyzer import analyze_youtube_video, save_analysis

# Analyze a YouTube video
result = analyze_youtube_video("https://www.youtube.com/watch?v=dQw4w9WgXcQ")

# Access analysis data
print(f"BPM: {result.tempo.global_bpm}")
print(f"Key: {result.key_and_chords.global_key.note} {result.key_and_chords.global_key.mode}")
print(f"Instruments: {[i.name for i in result.instruments]}")
print(f"Sections: {[(s.label, s.start_s, s.end_s) for s in result.sections]}")

# Get Minimax Music 3 prompt
print(result.ai_replication.minimax_music_v3_prompt)

# Save all outputs to files
save_analysis(result, output_dir="./output", prefix="my_song")
```

### Output Formats

The tool generates four output formats:

| Format | File | Description |
|--------|------|-------------|
| **Canonical JSON** | `analysis_output.json` | Full schema with all analysis data |
| **Minimax Prompt** | `analysis_minimax_prompt.txt` | Natural-language prompt for Minimax Music 3 |
| **ACE Schema** | `analysis_ace_schema.json` | ACE Step 1.5 compatible schema |
| **Markdown Report** | `analysis_report.md` | Human-readable analysis report |

## Architecture

```
Input (YouTube URL)
    │
    ▼
Ingestion → Audio download & decoding
    │
    ▼
Parallel Feature Extraction:
├── Tempo & Beat Tracking
├── Key & Chord Analysis
├── Instrument Classification
├── Vocal/Instrumental Separation
├── Sound Signature Extraction
└── Section Segmentation
    │
    ▼
Synthesis → Cross-module data merging
    │
    ▼
Output Generation → JSON, Minimax prompt, ACE schema, Markdown
```

## Output Schema Highlights

### Sound Signature

- **Timbre**: brightness, warmth, fullness, air, harshness, smoothness (0–1 scale)
- **Texture**: density, layering, spatial width, depth
- **Dynamics**: dynamic range (dB), loudness (LUFS), transient sharpness, ADSR envelope
- **Production style**: era tags, genre families, mix characteristics

### Song Structure

Each section includes: label, start time, end time, duration, confidence score, and instrumentation map.

### Instrument Classification

Each instrument includes: name, family, timbre profile (brightness, warmth, harshness, attack speed, sustain), presence timeline, role classification, and detection confidence.

## Requirements

- Python 3.11+
- yt-dlp (YouTube URL resolution)
- librosa (audio feature extraction)
- soundfile (WAV I/O)
- numpy + scipy (numerical computation)
- demucs or spleeter (optional — not required; the pipeline uses a
  built-in spectral separation fallback if neither is installed)
- pydantic (data validation)

## License

MIT
