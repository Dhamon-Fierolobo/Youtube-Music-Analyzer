# Software Design Document (SDD)
## YouTube Music Video Analyzer → AI Replication Output

**Version:** 1.1  
**Date:** 2026-12-17  
**Status:** Draft  

---

## Table of Contents

1. [Introduction](#1-introduction)
2. [System Overview](#2-system-overview)
3. [Functional Requirements](#3-functional-requirements)
4. [Non-Functional Requirements](#4-non-functional-requirements)
5. [Architecture](#5-architecture)
6. [Module Design](#6-module-design)
7. [Data Models & Output Schema](#7-data-models--output-schema)
8. [API Contracts](#8-api-contracts)
9. [Song Structure Taxonomy](#9-song-structure-taxonomy)
10. [Sound Signature Taxonomy](#10-sound-signature-taxonomy)
11. [Instrument Classification System](#11-instrument-classification-system)
12. [Processing Pipeline](#12-processing-pipeline)
13. [Technology Stack](#13-technology-stack)
14. [Error Handling & Edge Cases](#14-error-handling--edge-cases)
15. [Scalability & Performance](#15-scalability--performance)
16. [Appendices](#16-appendices)

---

## 1. Introduction

### 1.1 Purpose

This document defines the design of a **YouTube Music Video Analyzer** — a tool that ingests YouTube music video URLs (or audio streams), performs deep musical analysis, and produces structured output optimized for AI music generation tools such as **Minimax Music 3** and **ACE Step 1.5**. The goal is to capture every detail necessary to replicate the *exact same song* — including timbre, instrumentation, arrangement, dynamics, mood, and precise section timings.

### 1.2 Scope

The tool:
- Accepts YouTube video/audio URLs as input.
- Extracts audio via yt-dlp or direct stream download.
- Performs multi-stage analysis (chroma, onset detection, timbre clustering, vocal/instrumental separation, structure segmentation).
- Outputs a structured JSON document containing all replication parameters.

### 1.3 Target AI Music Tools

| Tool | Key Output Mapping |
|------|-------------------|
| **Minimax Music 3** | Prompt text + structural tags + timing map |
| **ACE Step 1.5** | Full schema with instrument stems, chord progressions, tempo curves, and sound signatures |

### 1.4 Definitions & Acronyms

| Term | Definition |
|------|-----------|
| SDD | Software Design Document |
| BPM | Beats per minute |
| Chroma | 12-dimensional pitch class profile representing harmonic content |
| MFCC | Mel-frequency cepstral coefficients — timbre fingerprint |
| STFT | Short-time Fourier transform |
| Onset Detection | Algorithm to identify the start of musical events |
| Segmentation | Dividing a continuous audio signal into meaningful sections |
| Stem | Isolated audio track for a specific instrument or voice group |
| Sound Signature | Composite timbral and textural identity of the recording |

---

## 2. System Overview

### 2.1 High-Level Architecture

```
┌──────────────┐     ┌─────────────────┐     ┌──────────────────┐
│  Input Layer │────▶│  Audio Engine   │────▶│  Analysis Engine │
│              │     │                 │     │                  │
│ • URL fetch  │     │ • Download      │     │ • Chroma/Key     │
│ • Stream     │     │ • Decode        │     │ • Tempo/BPM      │
│ • Cache      │     │ • Resample      │     │ • Structure      │
└──────────────┘     └────────┬────────┘     │ • Timbre/MSig   │
                              │              │ • Vocal/Inst     │
                     ┌────────▼────────┐     │ • Chords         │
                     │  Output Layer   │◀────│ • Dynamics       │
                     │                 │     │ • Instrument ID  │
                     │ • JSON Schema   │     └────────┬─────────┘
                     │ • Minimax Prompt│              │
                     │ • ACE Step      │     ┌────────▼─────────┐
                     │ • Human Report  │     │  Post-Process    │
                     └─────────────────┘     │  & Validation    │
                                             └──────────────────┘
```

### 2.2 Data Flow

1. **Input:** User provides a YouTube URL (or batch of URLs).
2. **Audio Extraction:** Audio is downloaded and decoded to a standard format (48 kHz, 24-bit PCM WAV — see Appendix E, deviation D1).
3. **Multi-Stage Analysis:** Each analysis module processes the audio independently or in parallel.
4. **Synthesis:** Results are merged into a unified output document.
5. **Output:** JSON schema + optional human-readable report + AI tool-specific prompt strings.

---

## 3. Functional Requirements

### FR-1: Audio Ingestion

| ID | Requirement | Priority |
|----|-------------|----------|
| FR-1.1 | Accept YouTube video URLs (any format) | Must |
| FR-1.2 | Accept YouTube audio-only URLs | Should |
| FR-1.3 | Extract highest-quality audio stream available | Must |
| FR-1.4 | Support batch processing of multiple URLs | Should |
| FR-1.5 | Cache downloaded audio to avoid re-download | Should |

### FR-2: Musical Feature Extraction

| ID | Requirement | Priority |
|----|-------------|----------|
| FR-2.1 | Detect global and local tempo (BPM) with confidence score | Must |
| FR-2.2 | Determine key signature (major/minor, note name) | Must |
| FR-2.3 | Extract chord progression per section with timing | Must |
| FR-2.4 | Identify all instruments present with timbre descriptors | Must |
| FR-2.5 | Separate vocal and instrumental content (vocal presence per time segment) | Must |
| FR-2.6 | Detect song structure sections (intro, verse, chorus, bridge, outro, etc.) | Must |
| FR-2.7 | Output precise start/end timestamps for each section | Must |
| FR-2.8 | Extract sound signature: timbre profile, texture, density, warmth, brightness | Should |
| FR-2.9 | Detect dynamic contour (loudness envelope per section) | Should |
| FR-2.10 | Identify vocal characteristics (gender impression, range estimate, style tags) | Should |

### FR-3: Output Generation

| ID | Requirement | Priority |
|----|-------------|----------|
| FR-3.1 | Produce structured JSON output conforming to defined schema | Must |
| FR-3.2 | Generate Minimax Music 3 compatible prompt string | Should |
| FR-3.3 | Generate ACE Step 1.5 compatible full schema | Should |
| FR-3.4 | Output human-readable analysis report (Markdown or HTML) | Optional |

### FR-4: Metadata & Context

| ID | Requirement | Priority |
|----|-------------|----------|
| FR-4.1 | Extract YouTube metadata (title, artist, album, genre tags) | Should |
| FR-4.2 | Detect original release year from metadata or audio fingerprinting | Optional |
| FR-4.3 | Identify production style era (e.g., "80s synth", "modern pop") | Should |

---

## 4. Non-Functional Requirements

| ID | Requirement | Target |
|----|-------------|--------|
| NFR-1 | Analysis latency for a 4-minute song | < 60 seconds on standard hardware |
| NFR-2 | Support audio up to 30 minutes duration | — |
| NFR-3 | Output JSON file size | < 5 MB for typical songs |
| NFR-4 | Accuracy of section boundary detection | ±1.5 seconds |
| NFR-5 | Key detection accuracy | ≥ 90% on studio recordings |
| NFR-6 | BPM detection accuracy | ±2 BPM |
| NFR-7 | Instrument identification recall | ≥ 85% for prominent instruments |

---

## 5. Architecture

### 5.1 Architectural Style

**Modular Pipeline Architecture** — each analysis stage is an independent module that can be swapped, upgraded, or run in parallel. Stages communicate via shared data structures (in-memory objects and intermediate files).

### 5.2 Component Diagram

```
┌─────────────────────────────────────────────────────────────┐
│                    YouTube Music Analyzer                     │
│                                                             │
│  ┌──────────┐   ┌──────────┐   ┌──────────┐   ┌────────┐ │
│  │ Ingestion│   │ Feature  │   │ Structure│   │ Output │ │
│  │ Module   │──▶│ Extract. │──▶│ Segment. │──▶│ Gen.   │ │
│  └──────────┘   └────┬─────┘   └────┬─────┘   └───┬────┘ │
│                       │              │              │      │
│          ┌────────────▼──────────────▼──────────────▼──┐  │
│          │           Intermediate Data Store            │  │
│          │         (shared analysis results)            │  │
│          └─────────────────────────────────────────────┘  │
│                                                             │
│  ┌──────────────── Sub-Modules ────────────────────┐      │
│  │ • Tempo & Beat Tracker                           │      │
│  │ • Key & Chord Analyzer                           │      │
│  │ • Instrument Classifier                          │      │
│  │ • Vocal/Instrumental Separator                   │      │
│  │ • Sound Signature Extractor                      │      │
│  │ • Dynamics Analyzer                              │      │
│  │ • Section Segmenter (onset + chroma-based)       │      │
│  └──────────────────────────────────────────────────┘      │
└─────────────────────────────────────────────────────────────┘
```

### 5.3 Deployment Model

- **Desktop CLI:** Single binary, runs analysis locally using CPU/GPU.
- **REST API Server:** HTTP endpoints for programmatic access and batch jobs.
- **Library (SDK):** Python package importable into other pipelines.

---

## 6. Module Design

### 6.1 Ingestion Module (`ingestion`)

**Responsibility:** Fetch audio from YouTube, decode, normalize.

| Aspect | Detail |
|--------|--------|
| Input | YouTube URL(s) |
| Output | Raw WAV file (48 kHz, 24-bit PCM — see Appendix E, deviation D1), metadata dict |
| Dependencies | `yt-dlp`, `ffmpeg` or `pydub` |
| Key Functions | `fetch_audio(url) → Path`, `extract_metadata(url) → Dict` |

**Processing Steps:**
1. Query YouTube for available audio streams (m4a, webm, mp3).
2. Select highest bitrate stream with video track if present.
3. Download to temporary cache directory.
4. Decode to 48 kHz mono/stereo WAV.
5. Normalize peak amplitude to -0.1 dBFS.

### 6.2 Tempo & Beat Module (`tempo_tracker`)

**Responsibility:** Detect BPM, beat grid, and tempo changes over time.

| Aspect | Detail |
|--------|--------|
| Input | Raw WAV audio |
| Output | Global BPM, local BPM curve, beat timestamps |
| Algorithm | Onset strength envelope → autocorrelation → tempo histogram |
| Key Functions | `detect_global_bpm(audio) → float`, `track_local_tempo(audio) → List[TempoPoint]` |

**Output Fields:**
```json
{
  "global_bpm": 120.5,
  "bpm_confidence": 0.94,
  "tempo_changes": [
    {"time_s": 0.0, "bpm": 120.5},
    {"time_s": 62.3, "bpm": 121.0}
  ],
  "beat_grid": {
    "onset_times_ms": [...],
    "phase_offset_ms": 45
  }
}
```

### 6.3 Key & Chord Module (`key_chord_analyzer`)

**Responsibility:** Determine key signature and extract chord progressions per section.

| Aspect | Detail |
|--------|--------|
| Input | Raw WAV audio, section boundaries |
| Output | Global key, per-section chords with timing |
| Algorithm | Chroma features → Krumhansl-Schmuckler key estimation; chromagram clustering for chord segmentation |
| Key Functions | `estimate_key(chroma) → KeyInfo`, `extract_chord_progression(audio, sections) → List[Chord]` |

**Output Fields:**
```json
{
  "global_key": {
    "note": "C",
    "mode": "major",
    "confidence": 0.87
  },
  "chords": [
    {"section": "verse_1", "start_s": 25.4, "end_s": 53.1,
     "progression": [{"time_s": 25.4, "chord": "C"},
                      {"time_s": 27.0, "chord": "G"},
                      {"time_s": 28.6, "chord": "Am"},
                      {"time_s": 30.2, "chord": "F"}]},
    ...
  ]
}
```

### 6.4 Instrument Classifier Module (`instrument_classifier`)

**Responsibility:** Identify all instruments present and classify their timbre characteristics.

| Aspect | Detail |
|--------|--------|
| Input | Raw WAV audio, vocal mask |
| Output | List of instruments with timbre descriptors and presence timeline |
| Algorithm | MFCC + spectral centroid + rolloff → clustering (HDBSCAN) → classification via pre-trained model |
| Key Functions | `classify_instruments(audio) → List[Instrument]`, `get_presence_timeline(instrument, audio) → Timeline` |

**Output Fields:**
```json
{
  "instruments": [
    {
      "id": "inst_001",
      "name": "Electric Guitar",
      "family": "string",
      "timbre": {
        "brightness": 0.72,
        "warmth": 0.58,
        "harshness": 0.31,
        "attack_speed": "medium",
        "sustain_level": 0.65,
        "mfcc_centroid": [4.2, -1.8, 3.1, ...]
      },
      "presence": {
        "start_s": 0.0,
        "end_s": 210.5,
        "active_segments": [{"start_s": 0.0, "end_s": 60.0}, {"start_s": 90.0, "end_s": 210.5}]
      },
      "role": ["rhythm", "harmony"],
      "confidence": 0.91
    }
  ]
}
```

### 6.5 Vocal/Instrumental Separator Module (`vocal_inst_separator`)

**Responsibility:** Separate vocal content from instrumental content and track their presence over time.

| Aspect | Detail |
|--------|--------|
| Input | Raw WAV audio, instrument mask |
| Output | Vocal/instrumental masks per time segment; vocal characteristics |
| Algorithm | Spleeter or Demucs model for source separation; vocal onset detection |
| Key Functions | `separate_vocal_inst(audio) → Masks`, `analyze_vocals(vocal_track) → VocalProfile` |

**Output Fields:**
```json
{
  "vocal_presence": [
    {"start_s": 25.4, "end_s": 53.1, "type": "lead", "confidence": 0.95},
    {"start_s": 65.0, "end_s": 78.2, "type": "backing", "confidence": 0.78}
  ],
  "vocal_profile": {
    "gender_impression": "female",
    "range_estimate": {"low_note": "A3", "high_note": "E5"},
    "style_tags": ["breathy", "clear", "warm"],
    "harmony_layers": 2,
    "vocal_density": 0.68
  }
}
```

### 6.6 Sound Signature Extractor Module (`sound_signature_extractor`)

**Responsibility:** Produce a composite sound signature describing the timbral and textural identity of the recording.

| Aspect | Detail |
|--------|--------|
| Input | Raw WAV audio, all analysis results |
| Output | Full sound signature object for AI replication |
| Algorithm | Multi-feature aggregation: spectral, temporal, chromatic, dynamic features → normalized descriptor vector |

**Output Fields:**
```json
{
  "sound_signature": {
    "overall_timbre": {
      "brightness": 0.65,
      "warmth": 0.71,
      "fullness": 0.58,
      "air": 0.42,
      "harshness": 0.28,
      "smoothness": 0.73
    },
    "texture": {
      "density": "medium",
      "layering": "moderate",
      "spatial_width": "wide",
      "depth": "mid-forward"
    },
    "dynamics": {
      "dynamic_range_db": 10.2,
      "loudness_lufs": -9.5,
      "transient_sharpness": 0.61,
      "envelope": {
        "attack": "medium",
        "decay": "moderate",
        "sustain": "high",
        "release": "medium"
      }
    },
    "production_style": {
      "era_tags": ["2010s", "modern"],
      "genre_families": ["pop", "dance-pop"],
      "mix_characteristics": {
        "bass_prominence": 0.75,
        "mid_presence": 0.68,
        "high_shelf_boost": 0.42,
        "reverb_amount": "moderate",
        "compression_level": "medium-high"
      }
    },
    "descriptor_vector": [0.65, 0.71, 0.58, ...]
  }
}
```

### 6.7 Section Segmenter Module (`section_segmenter`)

**Responsibility:** Detect and label song structure sections with precise start/end times.

| Aspect | Detail |
|--------|--------|
| Input | Raw WAV audio, chroma features, onset detection results |
| Output | Ordered list of labeled sections with timing |
| Algorithm | Hierarchical segmentation: (1) coarse boundary detection via spectral change + beat-synchronous energy; (2) fine-grained labeling via pattern matching and ML classifier |

**Output Fields:**
```json
{
  "sections": [
    {"label": "intro",     "start_s": 0.0,   "end_s": 15.3,  "duration_s": 15.3},
    {"label": "verse_1",  "start_s": 15.3,  "end_s": 42.7,  "duration_s": 27.4},
    {"label": "chorus_1", "start_s": 42.7,  "end_s": 68.1,  "duration_s": 25.4},
    {"label": "verse_2",  "start_s": 68.1,  "end_s": 95.5,  "duration_s": 27.4},
    {"label": "chorus_2", "start_s": 95.5,  "end_s": 120.9, "duration_s": 25.4},
    {"label": "bridge",    "start_s": 120.9,"end_s": 146.3,  "duration_s": 25.4},
    {"label": "chorus_3", "start_s": 146.3, "end_s": 171.7, "duration_s": 25.4},
    {"label": "outro",    "start_s": 171.7, "end_s": 190.0,  "duration_s": 18.3}
  ]
}
```

### 6.8 Output Generator Module (`output_generator`)

**Responsibility:** Assemble all analysis results into the final output document in multiple formats.

| Aspect | Detail |
|--------|--------|
| Input | All intermediate analysis results |
| Output | JSON (full schema), Minimax prompt, ACE Step 1.5 schema, Markdown report |
| Key Functions | `generate_json(all_results) → str`, `generate_minimax_prompt(results) → str`, `generate_ace_schema(results) → dict` |

---

## 7. Data Models & Output Schema

### 7.1 Full JSON Output Schema (Canonical Form)

```json
{
  "$schema": "https://example.com/youtube-music-analyzer/schema/v1",
  "metadata": {
    "source_url": "https://www.youtube.com/watch?v=...",
    "title": "Song Title",
    "artist": "Artist Name",
    "album": "Album Name (optional)",
    "release_year": 2024,
    "duration_s": 190.5,
    "analyzed_at": "2026-11-17T10:30:00Z",
    "analyzer_version": "1.0.0"
  },
  "tempo": {
    "global_bpm": 120.5,
    "bpm_confidence": 0.94,
    "tempo_changes": [
      {"time_s": 0.0, "bpm": 120.5},
      {"time_s": 62.3, "bpm": 121.0}
    ],
    "beat_grid": {
      "onset_times_ms": [...],
      "phase_offset_ms": 45
    }
  },
  "key_and_chords": {
    "global_key": {
      "note": "C",
      "mode": "major",
      "confidence": 0.87
    },
    "chords": [
      {
        "section": "verse_1",
        "start_s": 25.4,
        "end_s": 53.1,
        "progression": [
          {"time_s": 25.4, "chord": "C"},
          {"time_s": 27.0, "chord": "G"},
          {"time_s": 28.6, "chord": "Am"},
          {"time_s": 30.2, "chord": "F"}
        ]
      }
    ]
  },
  "instruments": [
    {
      "id": "inst_001",
      "name": "Electric Guitar",
      "family": "string",
      "timbre": {
        "brightness": 0.72,
        "warmth": 0.58,
        "harshness": 0.31,
        "attack_speed": "medium",
        "sustain_level": 0.65,
        "mfcc_centroid": [4.2, -1.8, 3.1]
      },
      "presence": {
        "start_s": 0.0,
        "end_s": 210.5,
        "active_segments": [...]
      },
      "role": ["rhythm", "harmony"],
      "confidence": 0.91
    }
  ],
  "vocal_content": {
    "presence": [
      {"start_s": 25.4, "end_s": 53.1, "type": "lead"},
      {"start_s": 65.0, "end_s": 78.2, "type": "backing"}
    ],
    "profile": {
      "gender_impression": "female",
      "range_estimate": {"low_note": "A3", "high_note": "E5"},
      "style_tags": ["breathy", "clear", "warm"],
      "harmony_layers": 2,
      "vocal_density": 0.68
    }
  },
  "sound_signature": {
    "overall_timbre": {
      "brightness": 0.65,
      "warmth": 0.71,
      "fullness": 0.58,
      "air": 0.42,
      "harshness": 0.28,
      "smoothness": 0.73
    },
    "texture": {
      "density": "medium",
      "layering": "moderate",
      "spatial_width": "wide",
      "depth": "mid-forward"
    },
    "dynamics": {
      "dynamic_range_db": 10.2,
      "loudness_lufs": -9.5,
      "transient_sharpness": 0.61,
      "envelope": {"attack": "medium", "decay": "moderate", "sustain": "high", "release": "medium"}
    },
    "production_style": {
      "era_tags": ["2010s", "modern"],
      "genre_families": ["pop", "dance-pop"],
      "mix_characteristics": {
        "bass_prominence": 0.75,
        "mid_presence": 0.68,
        "high_shelf_boost": 0.42,
        "reverb_amount": "moderate",
        "compression_level": "medium-high"
      }
    },
    "descriptor_vector": [0.65, 0.71, 0.58]
  },
  "sections": [
    {"label": "intro",     "start_s": 0.0,   "end_s": 15.3},
    {"label": "verse_1",  "start_s": 15.3,  "end_s": 42.7},
    {"label": "chorus_1", "start_s": 42.7,  "end_s": 68.1},
    {"label": "verse_2",  "start_s": 68.1,  "end_s": 95.5},
    {"label": "chorus_2", "start_s": 95.5,  "end_s": 120.9},
    {"label": "bridge",    "start_s": 120.9,"end_s": 146.3},
    {"label": "chorus_3", "start_s": 146.3, "end_s": 171.7},
    {"label": "outro",    "start_s": 171.7, "end_s": 190.0}
  ],
  "section_instrumentation": [
    {
      "section_label": "chorus_1",
      "instruments_present": ["inst_001", "inst_003", "inst_005"],
      "vocal_type": "lead",
      "energy_level": 0.82,
      "density_level": "high"
    }
  ],
  "ai_replication": {
    "minimax_music_v3_prompt": "...",
    "ace_step_15_schema": {...}
  }
}
```

### 7.2 Minimax Music 3 Prompt Format

The tool generates a natural-language prompt string optimized for Minimax Music 3:

```
"Create a [genre] track in [key] major at [BPM] BPM. 

Sound signature: [brightness/warmth/fullness descriptors], 
[texture description], [production style notes].

Instrumentation:
- [instrument_1]: [timbre details], present from [start_s] to [end_s], role: [role]
- [instrument_2]: [timbre details], present from [start_s] to [end_s], role: [role]
...

Vocals: [gender] voice, [style_tags], range [low_note] to [high_note], 
[harmony_layers] harmony layers.

Structure:
- Intro (0.0s – 15.3s): [description]
- Verse 1 (15.3s – 42.7s): [chord progression, instrumentation notes]
- Chorus 1 (42.7s – 68.1s): [energy level, vocal presence]
...

Chord progressions per section: [progression details].
Dynamics: [dynamic range], LUFS [-9.5 dB], [transient description]."
```

### 7.3 ACE Step 1.5 Schema Mapping

The tool maps analysis results to the ACE Step 1.5 schema with these key fields:

| ACE Field | Source |
|-----------|--------|
| `tempo.bpm` | Global BPM from tempo tracker |
| `tempo.curve[]` | Local BPM changes over time |
| `key.signature` | Key note + mode |
| `chords[].chord` | Chord name per beat/segment |
| `instruments[].name` | Instrument classification |
| `instruments[].timbre[]` | Timbre descriptor vector |
| `sections[].label` | Section label (intro, verse_1, chorus_2, etc.) |
| `sections[].start_s` / `.end_s` | Timestamps in seconds |
| `sound_signature.*` | Full sound signature object |
| `vocal.profile.*` | Vocal characteristics |

Notes:
- Section keys follow Appendix D and the canonical §7.1 schema (`label`, `start_s`, `end_s`).
- Truncation limits: `tempo.curve[]` is capped at the first 10 tempo change points; `vocal.presence[]` at the first 10 segments.
- In the Minimax prompt (§7.2), the `[genre]` slot is filled from the first detected genre family (omitted when none is detected); chord progressions are limited to the first 5 sections.

---

## 8. API Contracts

### 8.1 REST API — Analyze Single Video

```
POST /api/v1/analyze
Content-Type: application/json

Request Body:
{
  "url": "https://www.youtube.com/watch?v=VIDEO_ID",
  "options": {
    "output_format": "json|minimax|ace|all",
    "include_raw_audio": false,
    "detail_level": "full"
  }
}

Response (200 OK):
{
  "job_id": "abc123",
  "status": "completed",
  "result_url": "/api/v1/results/abc123",
  "output": { ... full JSON output ... }
}
```

### 8.2 REST API — Batch Analyze

```
POST /api/v1/batch-analyze
Content-Type: application/json

Request Body:
{
  "urls": ["https://www.youtube.com/watch?v=ID1", "https://www.youtube.com/watch?v=ID2"],
  "options": { ... }
}

Response (202 Accepted):
{
  "job_id": "batch_xyz789",
  "status": "processing",
  "total": 2,
  "completed": 0,
  "result_url": "/api/v1/results/batch_xyz789"
}
```

### 8.3 REST API — Get Result

```
GET /api/v1/results/{job_id}

Response (200 OK):
{
  "status": "completed",
  "output": { ... full JSON output ... },
  "processing_time_s": 45.2,
  "errors": []
}
```

---

## 9. Song Structure Taxonomy

### 9.1 Standard Section Labels

| Label | Description | Typical Duration Range |
|-------|-------------|----------------------|
| `intro` | Opening section before first verse/chorus; establishes key, tempo, mood | 4s – 30s |
| `verse_1`, `verse_2`, ... | Narrative sections; lower energy than chorus; lyrics advance story | 15s – 45s |
| `chorus_1`, `chorus_2`, ... | Repeated hook section; highest energy; main melody and lyrics | 15s – 35s |
| `pre_chorus` | Transitional section between verse and chorus; builds tension | 4s – 16s |
| `post_chorus` | Section immediately after chorus; often instrumental or vocal tag | 2s – 12s |
| `bridge` | Contrasting section; different chord progression, melody, or texture | 8s – 30s |
| `outro` | Closing section; resolves the song, fades out or ends decisively | 4s – 30s |
| `interlude` | Instrumental break between sections | 4s – 20s |
| `solo` | Featured instrumental solo (guitar, keyboard, etc.) | 8s – 45s |
| `hook` | Short repeated musical phrase; may appear within or between sections | 1s – 6s |
| `drop` | Electronic/dance music feature: sudden energy shift to bass-heavy section | 4s – 20s |
| `build_up` | Pre-drop tension building (rising pitch, increasing density) | 4s – 16s |

### 9.2 Section Detection Confidence

Each detected section includes a confidence score:

```json
{
  "label": "chorus_1",
  "start_s": 42.7,
  "end_s": 68.1,
  "confidence": 0.93,
  "detection_method": ["spectral_change", "pattern_match"],
  "alternative_labels": [
    {"label": "chorus", "confidence": 0.85}
  ]
}
```

### 9.3 Section Hierarchy & Relationships

```
Song (190s total)
├── intro (0–15s)          — establishes key, tempo, motif
│   └── motif: guitar riff
├── verse_1 (15–43s)       — first lyrical statement
│   ├── vocal enters at 25s
│   └── chords: C → G → Am → F
├── chorus_1 (43–68s)      — main hook, full instrumentation
│   ├── vocals: lead + backing
│   └── energy peak
├── verse_2 (68–96s)       — second lyrical statement
│   ├── similar to verse_1 with variation
│   └── added percussion layer
├── chorus_2 (96–121s)     — repeated hook, slightly fuller
├── bridge (121–146s)      — contrasting section
│   ├── key shift or modal change
│   └── reduced instrumentation
├── chorus_3 (146–172s)    — final chorus, maximum energy
│   ├── ad-libs on lead vocal
│   └── doubled instrumentation
└── outro (172–190s)       — resolution and fade
    └── motif returns
```

---

## 10. Sound Signature Taxonomy

### 10.1 Timbre Descriptors (Normalized 0–1 Scale)

| Descriptor | Range | Meaning |
|-----------|-------|---------|
| `brightness` | 0–1 | High-frequency energy content; 0 = dark/muffled, 1 = bright/shimmering |
| `warmth` | 0–1 | Mid-low frequency richness; 0 = thin/clinical, 1 = warm/rich |
| `fullness` | 0–1 | Overall spectral coverage; 0 = sparse, 1 = full/broadband |
| `air` | 0–1 | Ultra-high frequency presence (>12 kHz); 0 = closed, 1 = airy/open |
| `harshness` | 0–1 | Mid-frequency harshness (2–5 kHz); 0 = smooth, 1 = gritty/harsh |
| `smoothness` | 0–1 | Inverse of harshness; 0 = rough, 1 = polished/velvety |

### 10.2 Texture Descriptors

| Descriptor | Values | Meaning |
|-----------|--------|---------|
| `density` | sparse / medium / dense / very_dense | Number and overlap of simultaneous elements |
| `layering` | minimal / moderate / rich / complex | How many distinct layers are audible |
| `spatial_width` | narrow / centered / wide / very_wide | Stereo/panning spread |
| `depth` | forward / mid-forward / mid / mid-back / back | Perceived distance of the mix |

### 10.3 Production Style Tags

| Tag Category | Example Values |
|-------------|---------------|
| `era_tags` | "1960s", "1970s", "1980s", "1990s", "2000s", "2010s", "2020s" |
| `genre_families` | ["pop", "rock", "hip-hop", "electronic", "R&B", "country", "jazz", ...] |
| `mix_characteristics.bass_prominence` | 0–1 scale |
| `mix_characteristics.mid_presence` | 0–1 scale |
| `mix_characteristics.high_shelf_boost` | 0–1 scale |
| `reverb_amount` | "dry" / "moderate" / "wet" / "very_wet" |
| `compression_level` | "light" / "medium" / "heavy" / "brickwall" |

---

## 11. Instrument Classification System

### 11.1 Instrument Families & Members

| Family | Instruments (examples) |
|--------|----------------------|
| **Strings** | Acoustic Guitar, Electric Guitar, Bass Guitar, Violin, Viola, Cello, Double Bass, Harp |
| **Percussion** | Kick Drum, Snare Drum, Hi-Hat, Crash Cymbal, Ride Cymbal, Toms, Clap, Shaker, Tambourine, Cowbell |
| **Keys/Synth** | Piano, Electric Piano (Rhodes/Wurlitzer), Organ, Synth Lead, Synth Pad, Synth Bass, Harpsichord, Accordion |
| **Brass** | Trumpet, Trombone, Saxophone, French Horn, Tuba |
| **Woodwinds** | Flute, Clarinet, Oboe, Bassoon |
| **Vocals** | Lead Vocal, Backing Vocals, Choir, Chant, A cappella |
| **Electronic** | Drum Machine, Sequencer, Sampler, Turntable (scratches), Synthesizer (general) |
| **Specialty** | Whistle, Bell, Gong, Harmonica, Banjo, Mandolin, Ukulele, Sitar, etc. |

### 11.2 Instrument Role Classification

| Role | Description |
|------|-------------|
| `melody` | Carries the primary melodic line |
| `harmony` | Provides chordal support and harmonic context |
| `rhythm` | Drives rhythmic pulse (drums, bass, percussive elements) |
| `bass` | Low-frequency foundation |
| `texture` | Adds atmospheric or textural layers |
| `accent` | Occasional decorative elements |

### 11.3 Timbre Descriptor Details per Instrument Family

Each instrument family has characteristic timbre ranges that help guide replication:

```json
{
  "instrument_family": "electric_guitar",
  "typical_timbre_profile": {
    "brightness_range": [0.5, 0.85],
    "warmth_range": [0.4, 0.75],
    "attack_speed_distribution": ["fast", "medium"],
    "sustain_characteristics": ["long_sustain", "moderate_decay"],
    "common_effects": ["distortion", "reverb", "delay", "chorus"]
  }
}
```

---

## 12. Processing Pipeline

### 12.1 Pipeline Stages

```
Stage 0: Input Validation & URL Resolution
    │
    ▼
Stage 1: Audio Download & Decoding (yt-dlp → WAV)
    │
    ▼
Stage 2: Parallel Feature Extraction
    ├── Stage 2a: Tempo & Beat Detection
    ├── Stage 2b: Key & Chord Analysis
    ├── Stage 2c: Instrument Classification
    ├── Stage 2d: Vocal/Instrumental Separation
    ├── Stage 2e: Sound Signature Computation
    └── Stage 2f: Section Segmentation
    │
    ▼
Stage 3: Cross-Module Synthesis
    ├── Map instruments to sections
    ├── Align chord progressions with section boundaries
    ├── Compute per-section instrumentation maps
    └── Validate consistency (tempo, key, timing)
    │
    ▼
Stage 4: Output Assembly
    ├── Generate canonical JSON
    ├── Generate Minimax Music 3 prompt
    ├── Generate ACE Step 1.5 schema
    └── Generate human-readable report
    │
    ▼
Stage 5: Validation & Error Reporting
```

### 12.2 Pipeline Timing Budget (4-minute song)

| Stage | Target Time | Notes |
|-------|------------|-------|
| 0–1: Download & Decode | < 10s | Depends on network; cached audio is instant |
| 2a–2f: Parallel Extraction | < 30s | Runs concurrently where possible |
| 3: Synthesis | < 5s | Lightweight computation |
| 4: Output Assembly | < 3s | Template-based generation |
| 5: Validation | < 2s | Schema validation checks |
| **Total** | **< 50s** | On standard hardware (no GPU) |

### 12.3 Pipeline Diagram with Dependencies

```
                    ┌─────────────┐
                    │ Stage 0:    │
                    │ Input       │
                    └──────┬──────┘
                           │
                    ┌──────▼──────┐
                    │ Stage 1:    │
                    │ Download &  │
                    │ Decode      │
                    └──────┬──────┘
                           │
              ┌────────────┼────────────┐
              ▼            ▼            ▼
        ┌─────────┐  ┌─────────┐  ┌──────────┐
        │ Stage   │  │ Stage   │  │ Stage    │
        │ 2a:     │  │ 2b:     │  │ 2c:      │
        │ Tempo   │  │ Key/Ch. │  │ Inst.    │
        └────┬────┘  └────┬────┘  └────┬─────┘
             │            │             │
              ▼           ▼             ▼
        ┌─────────┐  ┌─────────┐  ┌──────────┐
        │ Stage   │  │ Stage   │  │ Stage    │
        │ 2d:     │  │ 2e:     │  │ 2f:      │
        │ Vocal/  │  │ Sound   │  │ Section  │
        │ Inst.   │  │ Sig.    │  │ Segment. │
        └────┬────┘  └────┬────┘  └────┬─────┘
             │            │             │
              └────────────┼────────────┘
                           ▼
                    ┌─────────────┐
                    │ Stage 3:    │
                    │ Synthesis   │
                    └──────┬──────┘
                           │
                    ┌──────▼──────┐
                    │ Stage 4:    │
                    │ Output      │
                    └──────┬──────┘
                           │
                    ┌──────▼──────┐
                    │ Stage 5:    │
                    │ Validation  │
                    └─────────────┘
```

---

## 13. Technology Stack

### 13.1 Core Libraries & Tools

| Component | Library / Tool | Purpose |
|-----------|---------------|---------|
| Audio download | `yt-dlp` | YouTube URL resolution and audio extraction |
| Audio processing | `librosa`, `soundfile` | Feature extraction, resampling, I/O |
| Source separation | `demucs` or `spleeter` | Vocal/instrumental separation |
| Chroma analysis | `librosa.feature.chroma` | Pitch class profiles for key/chord detection |
| MFCC computation | `librosa.feature.mfcc` | Timbre fingerprinting |
| Beat tracking | `librosa.beat.track` | Tempo and beat grid estimation |
| Segmentation | `madmom`, custom HMM | Section boundary detection |
| Chord recognition | `chromaprint`, custom ML model | Chord progression extraction |
| Instrument classification | Pre-trained CNN (onset/instrument) | Timbre-based instrument identification |
| JSON schema validation | `pydantic` or `jsonschema` | Output format enforcement |

### 13.2 Language & Runtime

- **Primary:** Python 3.11+
- **Secondary:** TypeScript/Node.js for REST API server
- **Build:** Poetry / pip for dependency management

### 13.3 Optional GPU Acceleration

| Component | GPU Benefit |
|-----------|------------|
| Demucs/Spleeter separation | 2–5x speedup on NVIDIA GPU |
| Instrument classification CNN | 3–8x speedup on NVIDIA GPU |
| Chroma computation | Minor improvement via CUDA kernels |

---

## 14. Error Handling & Edge Cases

### 14.1 Error Categories

| Category | Examples | Handling Strategy |
|----------|---------|------------------|
| **Network** | URL unreachable, YouTube rate limit | Retry with exponential backoff; return cached result if available |
| **Audio Quality** | Low-bitrate stream, corrupted audio | Detect via spectral analysis; warn in output; attempt best-effort extraction |
| **Ambiguous Sections** | Hard-to-classify boundaries (e.g., verse vs. pre-chorus) | Output alternative labels with confidence scores |
| **Silent/Short Songs** | < 10 seconds, or > 95% silence | Detect and flag; return minimal output with metadata only |
| **Live Recordings** | Variable tempo, audience noise, extended sections | Use adaptive segmentation; flag as "live" in metadata |
| **Music Videos vs. Audio** | Video track present but audio is primary | Extract audio from video stream; ignore visual content for analysis |

### 14.2 Edge Cases

| Case | Description | Handling |
|------|-------------|----------|
| Tempo changes mid-song | BPM shifts (e.g., ritardando, tempo modulation) | Output local BPM curve with change points |
| Key modulations | Song modulates to a new key in bridge or final chorus | Detect and output per-section keys |
| Multiple vocalists | Duet or group vocals | Identify number of distinct vocal timbres; label as "duet" or "group" |
| Instrumental tracks | No vocals at all | Set `vocal_content.presence` to empty; flag `has_vocals: false` |
| Extended/Remix versions | Longer than standard, additional sections | Detect and label extended sections (e.g., "verse_3", "extended_outro") |
| Lo-fi / lo-quality audio | Heavy compression, low fidelity | Adjust timbre descriptors; flag `audio_quality: "lofi"` |

---

## 15. Scalability & Performance

### 15.1 Throughput Targets

| Metric | Target |
|--------|--------|
| Single analysis (API) | < 60 seconds end-to-end |
| Batch throughput | ≥ 10 songs/minute on standard server |
| Concurrent requests | ≥ 50 simultaneous analyses |

### 15.2 Caching Strategy

```
┌─────────────────────────────────────┐
│           Cache Layers               │
│                                     │
│  L1: In-memory (recent results)     │
│  L2: Local disk (downloaded audio)  │
│  L3: URL-based hash cache           │
│                                     │
│  Key: SHA-256(url + options)        │
│  TTL: 7 days for audio, 30 days     │
│       for analysis results            │
└─────────────────────────────────────┘
```

### 15.3 Resource Usage

| Resource | Typical (4-min song) | Peak |
|----------|---------------------|------|
| CPU | 2–4 cores | 8 cores (parallel extraction) |
| RAM | 500 MB – 1 GB | 2–3 GB |
| Disk I/O | ~50 MB read, ~50 MB write | — |

---

## 16. Appendices

### Appendix A: Glossary of Output Fields

| Field | Type | Description |
|-------|------|-------------|
| `metadata.source_url` | string | Original YouTube URL |
| `metadata.title` | string | Song title from YouTube metadata |
| `metadata.artist` | string | Artist name |
| `tempo.global_bpm` | float | Overall average BPM |
| `tempo.bpm_confidence` | float (0–1) | Confidence in global BPM estimate |
| `key_and_chords.global_key.note` | string | Key note (C, D#, F, etc.) |
| `key_and_chords.global_key.mode` | enum | "major" or "minor" |
| `instruments[].name` | string | Instrument name |
| `instruments[].family` | string | Family classification |
| `instruments[].timbre.*` | float (0–1) | Timbre descriptor values |
| `vocal_content.profile.gender_impression` | enum | "male", "female", "neutral" |
| `sound_signature.descriptor_vector` | float[] | Normalized timbral fingerprint vector |
| `sections[].label` | string | Section label (intro, verse_1, etc.) |
| `sections[].start_s` | float | Start time in seconds from song beginning |
| `sections[].end_s` | float | End time in seconds from song beginning |

### Appendix B: Example Full Output for a Pop Song

```json
{
  "metadata": {
    "source_url": "https://www.youtube.com/watch?v=dQw4w9WgXcQ",
    "title": "Never Gonna Give You Up",
    "artist": "Rick Astley",
    "album": "Whenever You Need Somebody",
    "release_year": 1987,
    "duration_s": 213.0,
    "analyzed_at": "2026-11-17T10:30:00Z",
    "analyzer_version": "1.0.0"
  },
  "tempo": {
    "global_bpm": 113.8,
    "bpm_confidence": 0.96,
    "tempo_changes": [{"time_s": 0.0, "bpm": 113.8}],
    "beat_grid": {"onset_times_ms": [0, 529, 1058, ...], "phase_offset_ms": 12}
  },
  "key_and_chords": {
    "global_key": {"note": "F", "mode": "major", "confidence": 0.91},
    "chords": [
      {"section": "intro",     "start_s": 0.0,   "end_s": 24.5,
       "progression": [{"time_s": 0.0, "chord": "F"}, {"time_s": 3.1, "chord": "C"}]},
      {"section": "verse_1",  "start_s": 24.5,  "end_s": 56.8,
       "progression": [{"time_s": 24.5, "chord": "F"}, {"time_s": 27.6, "chord": "C"},
                        {"time_s": 30.7, "chord": "Am"}, {"time_s": 33.8, "chord": "Dm"}]},
      {"section": "chorus_1", "start_s": 56.8,  "end_s": 84.2,
       "progression": [{"time_s": 56.8, "chord": "Bb"}, {"time_s": 59.9, "chord": "F"},
                        {"time_s": 63.0, "chord": "C"}, {"time_s": 66.1, "chord": "Dm"}]}
    ]
  },
  "instruments": [
    {
      "id": "inst_001",
      "name": "Synthesizer Lead",
      "family": "keys/synth",
      "timbre": {"brightness": 0.78, "warmth": 0.52, "harshness": 0.35,
                 "attack_speed": "fast", "sustain_level": 0.71},
      "presence": {"start_s": 0.0, "end_s": 213.0, "active_segments": [...]},
      "role": ["melody", "harmony"],
      "confidence": 0.94
    },
    {
      "id": "inst_002",
      "name": "Acoustic Drum Kit",
      "family": "percussion",
      "timbre": {"brightness": 0.65, "warmth": 0.58, "harshness": 0.42,
                 "attack_speed": "fast", "sustain_level": 0.35},
      "presence": {"start_s": 0.0, "end_s": 213.0, "active_segments": [...]},
      "role": ["rhythm"],
      "confidence": 0.97
    },
    {
      "id": "inst_003",
      "name": "Bass Guitar",
      "family": "strings",
      "timbre": {"brightness": 0.45, "warmth": 0.72, "harshness": 0.28,
                 "attack_speed": "medium", "sustain_level": 0.68},
      "presence": {"start_s": 12.3, "end_s": 213.0, "active_segments": [...]},
      "role": ["bass", "rhythm"],
      "confidence": 0.92
    }
  ],
  "vocal_content": {
    "presence": [
      {"start_s": 24.5, "end_s": 56.8, "type": "lead"},
      {"start_s": 56.8, "end_s": 84.2, "type": "lead"},
      {"start_s": 90.0, "end_s": 110.0, "type": "backing"}
    ],
    "profile": {
      "gender_impression": "male",
      "range_estimate": {"low_note": "D3", "high_note": "G4"},
      "style_tags": ["warm", "clear", "baritone"],
      "harmony_layers": 2,
      "vocal_density": 0.65
    }
  },
  "sound_signature": {
    "overall_timbre": {"brightness": 0.70, "warmth": 0.62, "fullness": 0.68,
                        "air": 0.45, "harshness": 0.32, "smoothness": 0.68},
    "texture": {"density": "medium", "layering": "moderate",
                "spatial_width": "wide", "depth": "mid-forward"},
    "dynamics": {"dynamic_range_db": 9.8, "loudness_lufs": -8.2,
                 "transient_sharpness": 0.58,
                 "envelope": {"attack": "fast", "decay": "moderate",
                              "sustain": "high", "release": "medium"}},
    "production_style": {
      "era_tags": ["1980s", "synth-pop"],
      "genre_families": ["pop", "dance-pop", "new_wave"],
      "mix_characteristics": {"bass_prominence": 0.72, "mid_presence": 0.65,
                               "high_shelf_boost": 0.48, "reverb_amount": "moderate",
                               "compression_level": "medium"}
    },
    "descriptor_vector": [0.70, 0.62, 0.68, 0.45, 0.32, 0.68]
  },
  "sections": [
    {"label": "intro",     "start_s": 0.0,   "end_s": 24.5},
    {"label": "verse_1",  "start_s": 24.5,  "end_s": 56.8},
    {"label": "chorus_1", "start_s": 56.8,  "end_s": 84.2},
    {"label": "verse_2",  "start_s": 84.2,  "end_s": 116.5},
    {"label": "chorus_2", "start_s": 116.5, "end_s": 143.9},
    {"label": "bridge",    "start_s": 143.9, "end_s": 170.0},
    {"label": "chorus_3", "start_s": 170.0, "end_s": 198.5},
    {"label": "outro",    "start_s": 198.5, "end_s": 213.0}
  ],
  "section_instrumentation": [
    {"section_label": "chorus_1", "instruments_present": ["inst_001", "inst_002", "inst_003"],
     "vocal_type": "lead", "energy_level": 0.85, "density_level": "high"}
  ],
  "ai_replication": {
    "minimax_music_v3_prompt": "...",
    "ace_step_15_schema": {...}
  }
}
```

### Appendix C: Minimax Music 3 Prompt — Full Example

```
Create a synth-pop track in F major at 114 BPM.

Sound signature: Bright and warm with medium fullness, airy highs, 
moderate smoothness. Medium density with moderate layering, wide spatial width, 
mid-forward depth. Production style: 1980s synth-pop with moderate reverb 
and medium compression. Bass prominence is high; mid presence is balanced; 
high shelf has a slight boost.

Instrumentation:
- Synthesizer Lead (keys/synth): Bright and fast attack with long sustain, 
  present throughout the entire song, carries melody and harmony.
- Acoustic Drum Kit (percussion): Balanced brightness and warmth, fast attack, 
  present throughout, drives rhythm.
- Bass Guitar (strings): Warm and smooth, medium attack, enters at 12.3s and 
  continues to end, provides bass foundation and rhythmic support.

Vocals: Male voice with warm, clear baritone quality. Range from D3 to G4. 
Two harmony layers. Vocal density is moderate (65%). Lead vocals present in 
verses and choruses; backing vocals enter at 90s.

Structure:
- Intro (0.0s – 24.5s): Synthesizer establishes the motif with drum fill, 
  chords F → C.
- Verse 1 (24.5s – 56.8s): Lead vocal enters with chord progression 
  F → C → Am → Dm. Bass joins at 12.3s. Moderate energy.
- Chorus 1 (56.8s – 84.2s): Full energy, lead vocals prominent. 
  Chord progression Bb → F → C → Dm. Wide spatial width.
- Verse 2 (84.2s – 116.5s): Similar to verse_1 with added percussion layer.
- Chorus 2 (116.5s – 143.9s): Repeated hook, slightly fuller arrangement.
- Bridge (143.9s – 170.0s): Contrasting section with reduced instrumentation 
  and modal variation. Backing vocals add texture.
- Chorus 3 (170.0s – 198.5s): Final chorus at maximum energy, ad-libs on lead vocal.
- Outro (198.5s – 213.0s): Resolution with motif return and gradual fade.

Chord progressions per section: [detailed progression data].
Dynamics: Dynamic range 9.8 dB, LUFS -8.2 dB, fast attack transients, 
moderate decay, high sustain, medium release.
```

### Appendix D: ACE Step 1.5 Schema Mapping — Full Example

| ACE Field | Mapped Value | Source Module |
|-----------|-------------|---------------|
| `tempo.bpm` | 113.8 | Tempo Tracker |
| `tempo.curve[0].time_s` | 0.0 | Tempo Tracker |
| `tempo.curve[0].bpm` | 113.8 | Tempo Tracker |
| `key.signature.note` | "F" | Key Analyzer |
| `key.signature.mode` | "major" | Key Analyzer |
| `chords[].section` | "verse_1" | Chord Analyzer |
| `chords[].start_s` | 24.5 | Chord Analyzer |
| `chords[].end_s` | 56.8 | Chord Analyzer |
| `chords[].progression[0].time_s` | 24.5 | Chord Analyzer |
| `chords[].progression[0].chord` | "F" | Chord Analyzer |
| `instruments[].id` | "inst_001" | Instrument Classifier |
| `instruments[].name` | "Synthesizer Lead" | Instrument Classifier |
| `instruments[].family` | "keys/synth" | Instrument Classifier |
| `instruments[].timbre.brightness` | 0.78 | Instrument Classifier |
| `sections[].label` | "chorus_1" | Section Segmenter |
| `sections[].start_s` | 56.8 | Section Segmenter |
| `sections[].end_s` | 84.2 | Section Segmenter |
| `sound_signature.overall_timbre.*` | [values] | Sound Signature Extractor |
| `sound_signature.texture.density` | "medium" | Sound Signature Extractor |
| `sound_signature.production_style.era_tags` | ["1980s", "synth-pop"] | Sound Signature Extractor |

---

### Appendix E: Implementation Deviations from This Specification

The implementation deliberately deviates from parts of this SDD. Each
deviation below is intentional and documented so consumers do not treat the
spec text as a contract where the code differs (audit issue #33).

| ID | Spec reference | Spec says | Implementation does | Rationale |
|----|----------------|-----------|--------------------|-----------|
| D1 | §2.2, §6.1 | Audio decoded to 48 kHz **32-bit float** WAV | 48 kHz **24-bit PCM** WAV (`WAV_BIT_DEPTH` in `ingestion.py`) | Halves disk/cache footprint with no measurable quality loss for analysis; ffmpeg conversion path only supports integer PCM codecs conveniently |
| D2 | §13.1 | madmom, chromaprint, HDBSCAN clustering, pre-trained CNN instrument models | Classical DSP heuristics built on librosa (onset envelope + autocorrelation tempo detection, Krumhansl–Schmuckler key estimation, spectral-feature instrument classification) | Zero heavy/native dependencies; fully offline and deterministic; madmom/chromaprint/CNN stack would add large binary deps for marginal accuracy gains at this scale |
| D3 | §8, §5.3 | REST API server deployment model | Not implemented — CLI and Python library only | Product decision: no API is needed for the current deployment (desktop/CLI usage); the canonical JSON schema (§7.1) remains stable so an API can be added later without output changes |
| D4 | §12 | "Parallel extraction" of feature modules | Concurrent `ThreadPoolExecutor` over the five independent Stage-2 modules; key/chord analysis waits for section segmentation | librosa/numpy release the GIL during heavy DSP; per-stage result fields keep output deterministic |
| D5 | §15.2 | Cache TTLs (7-day/30-day eviction) | Content-addressed disk cache without TTL eviction | Cache entries are keyed by URL+options hash; stale-entry eviction is deferred until a real cache-growth problem is observed |
| D6 | §6.5 | Demucs/Spleeter source separation required | Optional: neural separators used when installed (`pip install ".[separation]"`), spectral band-split fallback otherwise | Keeps the default install free of PyTorch-sized dependencies (see pyproject `separation` extra) |

---

## Document History

| Version | Date | Author | Changes |
|---------|------|--------|---------|
| 1.0 | 2026-11-17 | — | Initial draft |
| 1.1 | 2026-12-17 | — | §7.3 ACE key names corrected to `label`/`start_s`/`end_s` with truncation notes; WAV format spec aligned with implementation (D1); added Appendix E documenting all intentional implementation deviations (D1–D6) |
