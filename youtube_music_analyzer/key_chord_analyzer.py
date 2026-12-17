"""
Key & Chord Module (SDD §6.3, FR-2.2, 2.3).

Determines global key signature and extracts per-section chord progressions.
Uses chroma features + Krumhansl-Schmuckler algorithm for key estimation,
and chromagram clustering for chord segmentation.
"""

from __future__ import annotations

import numpy as np
from typing import Dict, List, Optional, Tuple

import librosa


# ─────────────────────── Constants ──────────────────────────

NOTE_NAMES = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]
KEY_PROFILES_MAJOR = [6.35, 2.23, 3.48, 2.33, 4.38, 4.09, 2.52, 5.19, 2.39, 3.66, 2.29, 2.88]
KEY_PROFILES_MINOR = [6.33, 2.68, 3.52, 5.38, 2.60, 3.53, 2.54, 4.75, 2.98, 2.42, 4.19, 3.30]
# Chord qualities: name suffix -> semitone intervals above the root.
# (The old CHORD_TYPES list included a bare "#" suffix, which is not a
# chord quality — sharps belong to the root note name.)
CHORD_INTERVALS = {
    "": (0, 4, 7),      # major triad
    "m": (0, 3, 7),     # minor triad
    "dim": (0, 3, 6),   # diminished triad
    "aug": (0, 4, 8),   # augmented triad
}
CHORD_TYPES = list(CHORD_INTERVALS)


def _chord_template(root_index: int, intervals) -> List[int]:
    """Binary 12-pitch-class mask for a chord rooted at ``root_index``.

    Args:
        root_index: Pitch-class index (0-11) of the chord root.
        intervals: Semitone offsets above the root (e.g. major triad (0, 4, 7)).

    Returns:
        12-element list with 1 at each chord tone's pitch class.
    """
    mask = [0] * 12
    for semitone in intervals:
        mask[(root_index + semitone) % 12] = 1
    return mask


# ─────────────────────── Key Estimation ──────────────────


def _ks_key_scores(mean_chroma: np.ndarray) -> Dict[Tuple[int, str], float]:
    """Krumhansl-Schmuckler correlation score for every (root, mode) key.

    Args:
        mean_chroma: Mean chroma vector, shape (12,).

    Returns:
        Dict mapping (root_index, mode) to score for all 24 keys.
    """
    scores: Dict[Tuple[int, str], float] = {}
    for mode, profile in (("major", KEY_PROFILES_MAJOR), ("minor", KEY_PROFILES_MINOR)):
        for root in range(12):
            scores[(root, mode)] = float(np.dot(mean_chroma, np.roll(profile, -root)))
    return scores


def estimate_key(chroma: np.ndarray) -> Tuple[str, str, float]:
    """Estimate global key using Krumhansl-Schmuckler algorithm.

    Args:
        chroma: Chromagram matrix (12 x T). Mean over time if needed.

    Returns:
        Tuple of (note_name, mode ("major"/"minor"), confidence).
    """
    mean_chroma = np.mean(chroma, axis=1)  # shape: (12,)
    scores = _ks_key_scores(mean_chroma)
    (best_key_idx, best_mode), _ = max(scores.items(), key=lambda kv: kv[1])

    note_name = NOTE_NAMES[best_key_idx]
    best_score = scores[(best_key_idx, best_mode)]
    confidence = float(best_score / np.sum(mean_chroma)) if np.sum(mean_chroma) > 0 else 0.5

    return note_name, best_mode, min(confidence, 1.0)


def chroma_from_audio(
    audio: np.ndarray,
    sr: int = 48000,
    hop_length: int = 512,
) -> np.ndarray:
    """Compute mean chromagram from audio signal.

    Args:
        audio: Audio signal (1D).
        sr: Sample rate.
        hop_length: Hop length for STFT.

    Returns:
        Chroma matrix of shape (12, T).
    """
    # Compute chroma features
    chroma = librosa.feature.chroma_stft(
        y=audio,
        sr=sr,
        n_fft=2048,
        hop_length=hop_length,
    )

    # Normalize each chroma vector
    norms = np.linalg.norm(chroma, axis=0, keepdims=True)
    norms[norms == 0] = 1.0
    chroma = chroma / norms

    return chroma


# ─────────────────────── Chord Extraction ──────────────────


def extract_chord_progression(
    audio: np.ndarray,
    sr: int = 48000,
    hop_length: int = 512,
    sections: Optional[List[dict]] = None,
    chroma: Optional[np.ndarray] = None,
) -> List[dict]:
    """Extract chord progressions per section.

    Uses chromagram clustering to segment the song into chords and
    assigns chord labels based on local key context.

    Args:
        audio: Audio signal.
        sr: Sample rate.
        hop_length: Hop length for STFT.
        sections: Optional list of section dicts with start_s/end_s keys.
        chroma: Optional precomputed, per-frame-normalized chromagram
            (12 x T) to reuse instead of recomputing one from ``audio``
            (audit #27). Callers that already have a normalized chromagram
            — e.g. from :func:`chroma_from_audio` — should pass it here.

    Returns:
        List of ChordProgression-compatible dicts.
    """
    if chroma is None:
        # Compute chromagram
        chroma = librosa.feature.chroma_stft(
            y=audio, sr=sr, n_fft=2048, hop_length=hop_length,
        )

        # Normalize
        norms = np.linalg.norm(chroma, axis=0, keepdims=True)
        norms[norms == 0] = 1.0
        chroma_norm = chroma / norms
    else:
        # Caller-supplied chromagram is already normalized (audit #27).
        chroma_norm = np.asarray(chroma)

    # Get frame duration in seconds
    frame_duration_s = hop_length / sr
    total_frames = chroma_norm.shape[1]
    total_duration_s = total_frames * frame_duration_s

    # Determine section boundaries if not provided
    if sections is None:
        sections = [{"start_s": 0.0, "end_s": total_duration_s}]

    chord_progressions: List[dict] = []

    for section in sections:
        start_frame = int(section["start_s"] / frame_duration_s)
        end_frame = int(section["end_s"] / frame_duration_s)
        end_frame = min(end_frame, total_frames)

        if start_frame >= end_frame:
            continue

        # Extract chroma for this section
        section_chroma = chroma_norm[:, start_frame:end_frame]

        # Compute mean chroma for the section to get local key context
        mean_section_chroma = np.mean(section_chroma, axis=1)

        # Find dominant chords using template matching
        chords = _find_dominant_chords(
            section_chroma, start_frame, end_frame, frame_duration_s
        )

        chord_progressions.append({
            "section": section.get("label", f"section_{start_frame}_{end_frame}"),
            "start_s": round(section["start_s"], 3),
            "end_s": round(section["end_s"], 3),
            "progression": chords,
        })

    return chord_progressions


def _find_dominant_chords(
    chroma: np.ndarray,
    start_frame: int,
    end_frame: int,
    frame_duration_s: float,
) -> List[dict]:
    """Find dominant chords within a section using template matching.

    Uses predefined chord templates and matches against the local chromagram.

    Args:
        chroma: Chroma matrix (12 x T).
        start_frame: Start frame index.
        end_frame: End frame index.
        frame_duration_s: Duration of each frame in seconds.

    Returns:
        List of chord dicts with time_s and chord keys.
    """
    # Flatten chroma and find dominant pitch classes
    flat_chroma = np.mean(chroma, axis=1)  # shape: (12,)
    sorted_indices = np.argsort(flat_chroma)[::-1]

    # Get top 6 pitch classes as root candidates
    roots = [NOTE_NAMES[i] for i in sorted_indices[:6]]

    # Chord templates (binary masks over 12 pitch classes) for every
    # candidate root x chord quality, so minor/dim/aug chords can be
    # detected instead of only major triads.
    candidates = [
        (root + suffix, np.array(_chord_template(int(root_idx), intervals)))
        for root_idx, root in zip(sorted_indices[:6], roots)
        for suffix, intervals in CHORD_INTERVALS.items()
    ]

    # Match each time segment to the best chord template
    n_frames = chroma.shape[1]
    segment_size = max(1, n_frames // 8)  # ~8 segments per section

    chords: List[dict] = []
    prev_chord = None

    for seg_start in range(0, n_frames, segment_size):
        seg_end = min(seg_start + segment_size, n_frames)
        seg_chroma = chroma[:, seg_start:seg_end]
        mean_seg = np.mean(seg_chroma, axis=1)

        # Find best matching chord template
        best_score = -np.inf
        best_chord = roots[0] if roots else "C"

        for name, template in candidates:
            score = np.dot(mean_seg, template)
            if score > best_score:
                best_score = score
                best_chord = name

        # Only add chord change (not every segment)
        time_s = round((seg_start + seg_end) / 2 * frame_duration_s + start_frame * frame_duration_s, 3)

        if prev_chord is None or best_chord != prev_chord:
            chords.append({"time_s": time_s, "chord": best_chord})
            prev_chord = best_chord

    return chords


# ─────────────────────── Full Key & Chord Analysis ──────────────────


def _count_chord_roots(chords: List[dict]) -> Dict[str, int]:
    """Count how often each chord root appears across all sections.

    Args:
        chords: Per-section chord progressions (list of dicts with
            a ``progression`` list of ``{chord: <root>}`` entries).

    Returns:
        Dict of chord root (note name) to frequency.
    """
    counts: Dict[str, int] = {}
    for section in chords:
        for ch in section.get("progression", []):
            root = ch.get("chord", "")
            if root:
                counts[root] = counts.get(root, 0) + 1
    return counts


def _tiebreak_key(
    scores: Dict[Tuple[int, str], float],
    base_idx: int,
    base_mode: str,
    base_score: float,
    root_counts: Dict[str, int],
) -> Tuple[str, str]:
    """Prefer a key whose tonic is a dominant chord root when ambiguous.

    Krumhansl-Schmuckler on *aggregate* chroma can land on a key whose tonic
    is not the song's home pitch (e.g. A# minor for a Dm–Bb–F–C loop, since Bb
    is one of the chords). When the K-S landscape is flat (top keys are close)
    and a chord root clearly dominates the progression, prefer that root's
    key. A clearly-dominant K-S result is left untouched.

    Args:
        scores: (root_index, mode) to K-S score for all 24 keys.
        base_idx: Best K-S key root index.
        base_mode: Best K-S key mode.
        base_score: Best K-S key score.
        root_counts: Chord root to frequency.

    Returns:
        Tuple of (note_name, mode) for the final key.
    """
    base_note = NOTE_NAMES[base_idx]

    # Trust a clearly-dominant K-S result (nothing to disambiguate). The
    # margin is additive on |score| rather than multiplicative: for negative
    # scores ``second < base * 0.95`` moves the threshold *toward* the score
    # and fires on near-ties, inverting the intent (audit #30).
    ranked = sorted(scores.values(), reverse=True)
    second = ranked[1] if len(ranked) > 1 else float("-inf")
    if second < base_score - 0.05 * abs(base_score) or not root_counts:
        return base_note, base_mode

    # Candidate tonics = the most frequent chord roots.
    top_roots = [n for n, _ in sorted(root_counts.items(), key=lambda kv: -kv[1])[:2]]
    cands = []
    for note in top_roots:
        if note not in NOTE_NAMES:
            continue
        idx = NOTE_NAMES.index(note)
        for mode in ("major", "minor"):
            cands.append((NOTE_NAMES[idx], mode, scores[(idx, mode)]))
    if not cands:
        return base_note, base_mode

    cands.sort(key=lambda t: -t[2])
    cand_note, cand_mode, cand_score = cands[0]
    # Same sign-safe additive margin (10% of the score magnitude) for the
    # candidate-override check.
    if cand_score >= base_score - 0.10 * abs(base_score) and (cand_note != base_note or cand_mode != base_mode):
        return cand_note, cand_mode
    return base_note, base_mode


def _section_keys(
    audio: np.ndarray,
    sr: int,
    sections: List[dict],
) -> List[dict]:
    """Estimate the key of each section independently (SDD §14.2).

    Runs Krumhansl-Schmuckler on each section's own chromagram so modulations
    (e.g. a bridge or final chorus in a different key) are visible per
    section rather than averaged away by the global estimate.

    Args:
        audio: Full audio signal.
        sr: Sample rate.
        sections: Section dicts with label/start_s/end_s.

    Returns:
        List of SectionKey-compatible dicts.
    """
    frame_duration = 512 / sr
    total_frames = len(audio) // 512
    keys: List[dict] = []

    for section in sections:
        start_s = float(section.get("start_s", 0.0))
        end_s = float(section.get("end_s", 0.0))
        start_frame = int(start_s / frame_duration)
        end_frame = min(int(end_s / frame_duration), total_frames)
        if end_frame - start_frame < int(sr / 512):  # < 1s of audio
            continue

        segment = audio[start_frame * 512: end_frame * 512]
        chroma = librosa.feature.chroma_stft(y=segment, sr=sr, n_fft=2048, hop_length=512)
        note, mode, confidence = estimate_key(chroma)

        keys.append({
            "section_label": section.get("label", f"{start_s:.1f}-{end_s:.1f}"),
            "start_s": round(start_s, 3),
            "end_s": round(end_s, 3),
            "note": note,
            "mode": mode,
            "confidence": round(min(confidence, 1.0), 4),
        })

    return keys


def analyze_key_and_chords(
    audio: np.ndarray,
    sr: int = 48000,
    sections: Optional[List[dict]] = None,
) -> dict:
    """Run full key and chord analysis.

    Args:
        audio: Audio signal.
        sr: Sample rate.
        sections: Section boundaries for per-section chords. When provided,
            per-section keys (SDD §14.2) and modulation points are also
            computed.

    Returns:
        KeyAndChords-compatible dict with all fields.
    """
    # Compute chromagram and K-S scores for every key. The same normalized
    # chromagram is threaded into the chord extractor so it is computed once,
    # not twice (audit #27).
    chroma = chroma_from_audio(audio, sr)
    mean_chroma = np.mean(chroma, axis=1)
    scores = _ks_key_scores(mean_chroma)
    (base_idx, base_mode), base_score = max(scores.items(), key=lambda kv: kv[1])

    # Extract chord progressions per section.
    chords = extract_chord_progression(audio, sr, sections=sections, chroma=chroma)

    # Modal-root tiebreaker for the global key (see ``_tiebreak_key``).
    root_counts = _count_chord_roots(chords)
    note, mode = _tiebreak_key(scores, base_idx, base_mode, base_score, root_counts)

    chosen_score = scores[(NOTE_NAMES.index(note), mode)]
    confidence = float(chosen_score / np.sum(mean_chroma)) if np.sum(mean_chroma) > 0 else 0.5

    result: dict = {
        "global_key": {
            "note": note,
            "mode": mode,
            "confidence": round(min(confidence, 1.0), 4),
        },
        "chords": chords,
    }

    # Per-section keys and modulation points (SDD §14.2). Only computed when
    # real sections are available; standalone calls stay lightweight.
    if sections:
        result["section_keys"] = _section_keys(audio, sr, sections)
        try:
            result["key_changes"] = detect_key_changes(audio, sr)
        except Exception:  # pragma: no cover - defensive; modulation is best-effort
            result["key_changes"] = []

    return result


# ─────────────────────── Key Change Detection ──────────────────


def detect_key_changes(
    audio: np.ndarray,
    sr: int = 48000,
    window_size_s: float = 15.0,
) -> List[dict]:
    """Detect key modulations within the song.

    Args:
        audio: Audio signal.
        sr: Sample rate.
        window_size_s: Window size for local key estimation.

    Returns:
        List of key change points with time_s, note, mode.
    """
    frame_duration = 512 / sr  # default hop_length=512
    total_frames = len(audio) // 512
    window_frames = int(window_size_s / frame_duration)

    changes: List[dict] = []
    prev_key = None

    for start in range(0, total_frames - window_frames, window_frames // 2):
        end = min(start + window_frames, total_frames)
        segment = audio[start * 512 : end * 512]

        if len(segment) < sr:
            continue

        chroma = librosa.feature.chroma_stft(
            y=segment, sr=sr, n_fft=2048, hop_length=512,
        )

        note, mode, _ = estimate_key(chroma)
        time_s = start * frame_duration

        if prev_key is None or (note != prev_key["note"] or mode != prev_key["mode"]):
            changes.append({
                "time_s": round(time_s, 3),
                "note": note,
                "mode": mode,
            })
            prev_key = {"note": note, "mode": mode}

    return changes
