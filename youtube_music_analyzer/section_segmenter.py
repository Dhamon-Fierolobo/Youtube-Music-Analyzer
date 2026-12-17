"""
Section Segmenter Module (SDD §6.7, FR-2.6, 2.7).

Detects and labels song structure sections with precise start/end times.
Uses hierarchical segmentation: coarse boundary detection via spectral change +
beat-synchronous energy, then fine-grained labeling via pattern matching.
"""

from __future__ import annotations

import numpy as np
from typing import Any, Dict, List, Optional, Tuple

import librosa


# ─────────────────────── Constants ──────────────────────────

MIN_SECTION_DURATION_S = 3.0    # minimum section length in seconds
MAX_SECTION_DURATION_S = 60.0   # maximum section length in seconds
_BLOCK_S = 4.0                  # block size for texture-change detection
_MAX_INTERNAL_BOUNDARIES = 16   # safety cap on detected internal boundaries


# ─────────────────────── Coarse Segmentation ──────────────────


def detect_boundaries(
    audio: np.ndarray,
    sr: int = 48000,
) -> List[float]:
    """Detect coarse section boundaries via block-level texture changes.

    Coarse stage of the hierarchical segmentation (SDD §6.7). The audio is
    divided into fixed 4s blocks, each described by a compact texture
    vector (level, spectral centroid, spectral activity/flux, beat energy,
    high-frequency content). Every block edge is then scored by how strongly
    the adjacent block textures differ, and the highest-scoring edges become
    the section boundaries.

    This step-change formulation is what makes it robust where naive
    "peak-pick the spectral flux" approaches fail: on a sustained groove
    (steady hi-hat pattern, constant chord movement) the instantaneous flux
    is nearly flat, so every beat looks like a candidate. Section changes,
    by contrast, are *level changes* in the texture, which this method
    measures directly.

    Args:
        audio: Audio signal.
        sr: Sample rate.

    Returns:
        Sorted list of boundary timestamps in seconds (internal only; the
        caller appends 0.0 / total_duration as needed).
    """
    total_duration = len(audio) / sr
    if total_duration <= 0:
        return []

    n_blocks = int(total_duration // _BLOCK_S)
    if n_blocks < 2:
        # Too short for block analysis — fall back to a single midpoint.
        return [round(total_duration / 2.0, 3)]

    # Per-block texture descriptors
    feats = np.stack([
        _block_features(audio[int(i * _BLOCK_S * sr):int((i + 1) * _BLOCK_S * sr)], sr)
        for i in range(n_blocks)
    ])

    # Z-normalize each feature across blocks, then score every block edge
    # (boundary i sits between block i and block i+1, at time (i+1)*_BLOCK_S)
    z = (feats - feats.mean(axis=0)) / (feats.std(axis=0) + 1e-9)
    scores = sorted(
        ((float(np.sum((z[i + 1] - z[i]) ** 2)), (i + 1) * _BLOCK_S)
         for i in range(n_blocks - 1)),
        key=lambda kv: -kv[0],
    )

    # Prior on section count: ~16s average section length, with sane caps
    # so very long tracks are not over-split into dozens of sections.
    k = int(min(
        max(1, int(np.ceil(total_duration / 16.0)) - 1),
        _MAX_INTERNAL_BOUNDARIES,
        len(scores),
    ))
    selected = sorted(t for s, t in scores[:k] if 0.0 < t < total_duration)

    # NFR-4 refinement: snap each coarse (4s-grid) boundary to the nearest
    # strong onset within ±_REFINE_WINDOW_S so boundaries land on musical
    # transitions instead of block edges.
    selected = _refine_boundaries(audio, sr, selected)

    # Enforce the section-length invariants (min gap, split >60s spans);
    # strip the 0.0 / total_duration endpoints to keep the internal-only
    # return contract.
    constrained = _constrain_boundaries(selected, total_duration)
    internal = [t for t in constrained if 0.0 < t < total_duration]

    # Onset-snapping can move a candidate below the minimum section gap, and
    # the constraint pass then drops it; never return an empty boundary list
    # for audio long enough to split — fall back to a midpoint.
    if not internal and total_duration > MIN_SECTION_DURATION_S * 2:
        internal = [round(total_duration / 2.0, 3)]
    return internal


# Onset-snap search radius for boundary refinement (NFR-4: ±1.5s accuracy).
_REFINE_WINDOW_S = 2.0


def _refine_boundaries(
    audio: np.ndarray,
    sr: int,
    boundaries: List[float],
) -> List[float]:
    """Snap coarse block-grid boundaries to nearby strong onsets (NFR-4).

    The coarse detector quantizes boundaries to a 4s grid, which alone cannot
    meet the ±1.5s accuracy target. Each internal boundary is snapped to the
    strongest onset within ±_REFINE_WINDOW_S; if no usable onset envelope is
    available (or the audio is too short), the original position is kept.

    Args:
        audio: Full audio signal.
        sr: Sample rate.
        boundaries: Sorted internal boundary timestamps in seconds.

    Returns:
        Refined sorted boundary list (same length as input).
    """
    if not boundaries or len(audio) < int(sr * _REFINE_WINDOW_S):
        return boundaries

    try:
        onset_env = librosa.onset.onset_strength(y=audio, sr=sr)
        times = librosa.times_like(onset_env, sr=sr)
    except Exception:  # pragma: no cover - defensive; keep coarse positions
        return boundaries

    if len(times) == 0 or onset_env.max() <= 0:
        return boundaries

    refined: List[float] = []
    for t in boundaries:
        mask = (times >= t - _REFINE_WINDOW_S) & (times <= t + _REFINE_WINDOW_S)
        if not np.any(mask):
            refined.append(t)
            continue
        window_env = onset_env[mask]
        window_times = times[mask]
        # Snap to the strongest onset in the search window.
        refined.append(float(window_times[int(np.argmax(window_env))]))

    return sorted(round(t, 3) for t in refined)


def _block_features(block: np.ndarray, sr: int) -> np.ndarray:
    """Compact texture descriptor for one analysis block.

    Args:
        block: Audio block (1-D).
        sr: Sample rate.

    Returns:
        5-element float vector: [log-RMS, spectral centroid,
        mel-spectral flux, mean onset strength, high-frequency energy ratio].
    """
    rms = float(np.sqrt(np.mean(np.square(block))) + 1e-9)
    centroid = float(np.mean(librosa.feature.spectral_centroid(y=block, sr=sr)))
    mel = librosa.feature.melspectrogram(y=block, sr=sr, n_mels=64)
    flux = float(np.mean(np.abs(np.diff(mel, axis=1))))
    onset = float(np.mean(librosa.onset.onset_strength(y=block, sr=sr)))
    stft_mag = np.abs(librosa.stft(block, n_fft=2048, hop_length=512))
    freqs = librosa.fft_frequencies(sr=sr, n_fft=2048)
    hf_ratio = float(stft_mag[freqs > 2000].sum() / max(float(stft_mag.sum()), 1e-9))
    return np.array([np.log(rms), centroid, flux, onset, hf_ratio], dtype=float)


def _constrain_boundaries(
    candidates: List[float],
    total_duration: float,
) -> List[float]:
    """Constrain raw boundary candidates by *section length*, not absolute time.

    Guarantees:
    - boundaries span [0, total_duration],
    - every resulting section is at least MIN_SECTION_DURATION_S long,
    - no section exceeds MAX_SECTION_DURATION_S (longer spans are split).

    Args:
        candidates: Raw candidate boundary timestamps (unsorted ok).
        total_duration: Total audio duration in seconds.

    Returns:
        Constrained sorted boundary list including 0.0 and total_duration.
    """
    if total_duration <= 0:
        return [0.0]

    # Keep only candidates that leave a valid minimum gap from the previous boundary
    kept = [0.0]
    for t in sorted(candidates):
        if t <= 0.0 or t >= total_duration:
            continue
        if t - kept[-1] >= MIN_SECTION_DURATION_S:
            kept.append(round(t, 3))

    # Drop a trailing boundary that would leave a too-short final section
    if total_duration - kept[-1] < MIN_SECTION_DURATION_S and len(kept) > 1:
        kept.pop()

    # Split any section longer than MAX_SECTION_DURATION_S
    result: List[float] = []
    start = 0.0
    for end in kept[1:] + [total_duration]:
        while end - start > MAX_SECTION_DURATION_S:
            start = round(start + MAX_SECTION_DURATION_S, 3)
            result.append(start)
        result.append(round(end, 3))
        start = end

    return result


# ─────────────────────── Fine-Grained Labeling ──────────────────


def label_sections(
    audio: np.ndarray,
    sr: int = 48000,
    boundaries: Optional[List[float]] = None,
) -> List[dict]:
    """Label coarse boundaries with section types.

    Uses pattern matching and feature analysis to assign labels like
    intro, verse, chorus, bridge, outro, etc.

    Args:
        audio: Audio signal.
        sr: Sample rate.
        boundaries: Optional pre-computed boundaries.

    Returns:
        List of labeled section dicts with start_s, end_s, label, confidence.
    """
    if boundaries is None:
        boundaries = detect_boundaries(audio, sr)

    # Work on a copy: the endpoint-padding below inserts/appends to the list,
    # and mutating the caller's list is a side effect they cannot see or undo
    # (audit #30).
    boundaries = list(boundaries)

    if not boundaries:
        # Nothing segmentable (e.g. near-silent input): no sections.
        return []

    total_duration = len(audio) / sr

    # Ensure first boundary starts at 0 and last ends at duration
    if boundaries[0] > 0.1:
        boundaries.insert(0, 0.0)
    if abs(boundaries[-1] - total_duration) > 0.5:
        boundaries.append(total_duration)

    # First pass: extract features for every section.
    frame_duration = 512 / sr
    records: List[dict] = []
    for i in range(len(boundaries) - 1):
        start_s = boundaries[i]
        end_s = boundaries[i + 1]
        duration = end_s - start_s

        if duration < MIN_SECTION_DURATION_S * 0.5:
            continue

        start_frame = int(start_s / frame_duration)
        end_frame = min(int(end_s / frame_duration), len(audio) // 512)
        segment = audio[start_frame * 512 : end_frame * 512]

        if len(segment) < sr:
            continue

        records.append({
            "start_s": start_s,
            "end_s": end_s,
            "duration": duration,
            "features": _extract_section_features(segment, sr),
        })

    if not records:
        return []

    # Second pass: label each section relative to the whole song. Comparing a
    # section against itself (the old behavior) is a no-op, so we compute the
    # mean/spread of energy across all sections and label by z-score: the loud
    # parts read as choruses, the quiet parts as verses.
    energies = np.array([r["features"]["energy"] for r in records])
    entropies = np.array([r["features"]["chroma_entropy"] for r in records])
    onset_densities = np.array([r["features"]["onset_density"] for r in records])
    context = {
        "e_mean": float(energies.mean()),
        "e_std": float(energies.std()),
        "entropy_median": float(np.median(entropies)),
        "onset_median": float(np.median(onset_densities)),
    }

    total_sections = len(records)
    sections: List[dict] = []
    for pos, rec in enumerate(records):
        label = _label_section(
            pos, total_sections, rec["duration"], rec["features"],
            total_duration, context,
        )
        sections.append({
            "label": label["label"],
            "start_s": round(rec["start_s"], 3),
            "end_s": round(rec["end_s"], 3),
            "confidence": label.get("confidence", 0.75),
            # SDD §9.2 detection-confidence fields.
            "detection_method": label.get("detection_method", []),
            "alternative_labels": label.get("alternative_labels", []),
            "duration_s": round(rec["duration"], 3),
        })

    return sections


def _extract_section_features(
    segment: np.ndarray,
    sr: int = 48000,
) -> Dict[str, float]:
    """Extract features from a section for labeling.

    Args:
        segment: Audio segment.
        sr: Sample rate.

    Returns:
        Feature dict with energy, spectral_centroid, chroma_entropy, etc.
    """
    # Energy level (normalized)
    energy = float(np.sqrt(np.mean(segment ** 2)))

    # Spectral centroid
    centroid = librosa.feature.spectral_centroid(y=segment, sr=sr)[0]
    mean_centroid = float(np.mean(centroid))

    # Chroma entropy (harmonic complexity). Computed per frame and averaged
    # over time: summing over the whole (12 x T) matrix made longer sections
    # score arbitrarily higher, biasing bridge detection toward long spans
    # regardless of their actual harmonic content (audit #30).
    chroma = librosa.feature.chroma_stft(
        y=segment, sr=sr, n_fft=2048, hop_length=512,
    )
    chroma_norm = chroma / (np.max(chroma) + 1e-6)
    frame_entropy = -np.sum(chroma_norm * np.log2(chroma_norm + 1e-6), axis=0)
    chroma_entropy = float(np.mean(frame_entropy)) if frame_entropy.size else 0.0

    # Onset density (rhythmic activity)
    onset_env = librosa.onset.onset_strength(y=segment, sr=sr).ravel()
    onset_density = float(np.mean(onset_env))

    # Spectral flux (temporal complexity)
    spectral_flux = librosa.onset.onset_strength(y=segment, sr=sr).ravel()
    flux_std = float(np.std(spectral_flux))

    return {
        "energy": energy,
        "centroid": mean_centroid,
        "chroma_entropy": chroma_entropy,
        "onset_density": onset_density,
        "flux_std": flux_std,
    }


def _label_section(
    index: int,
    total_sections: int,
    duration: float,
    features: Dict[str, float],
    total_duration: float,
    context: Dict[str, float],
) -> dict:
    """Label a single section from its position and whole-song context.

    Sections are compared against the *whole song* (mean/spread of energy and
    chroma entropy), not against themselves. Loud parts read as choruses, quiet
    parts as verses, and a quiet opening/closing reads as intro/outro.

    Args:
        index: Section index (0-based among the kept sections).
        total_sections: Total number of kept sections.
        duration: Duration of this section in seconds.
        features: Extracted features for this section.
        total_duration: Total song duration.
        context: Whole-song stats (e_mean, e_std, entropy_median).

    Returns:
        Dict with label and confidence.
    """
    e = features["energy"]
    e_mean = context.get("e_mean", e)
    e_std = max(context.get("e_std", 0.0), 1e-6)
    z = (e - e_mean) / e_std

    # Bookends: a quiet opening is an intro, a quiet closing is an outro.
    if index == 0:
        if z <= 0:
            return {
                "label": "intro", "confidence": 0.8,
                "detection_method": ["position_bookend", "energy_zscore"],
                "alternative_labels": [{"label": "verse", "confidence": 0.45}],
            }
        return {
            "label": "verse", "confidence": 0.65,
            "detection_method": ["position_bookend", "energy_zscore"],
            "alternative_labels": [{"label": "intro", "confidence": 0.4}],
        }

    if index == total_sections - 1:
        if z <= 0:
            return {
                "label": "outro", "confidence": 0.8,
                "detection_method": ["position_bookend", "energy_zscore"],
                "alternative_labels": [{"label": "chorus", "confidence": 0.45}],
            }
        return {
            "label": "chorus", "confidence": 0.65,
            "detection_method": ["position_bookend", "energy_zscore"],
            "alternative_labels": [{"label": "outro", "confidence": 0.4}],
        }

    # Interlude: a middle section that is quiet AND rhythmically sparse reads
    # as an instrumental break (SDD §9.1 "interlude": 4s-20s).
    onset = features.get("onset_density", 0.0)
    onset_med = context.get("onset_median", 0.0)
    if (
        z <= 0.1
        and onset_med > 0.0 and onset < onset_med * 0.6
        and 4.0 <= duration <= 20.0
    ):
        return {
            "label": "interlude", "confidence": 0.55,
            "detection_method": ["energy_zscore", "onset_density"],
            "alternative_labels": [{"label": "verse", "confidence": 0.4}],
        }

    # Middle sections: the loud parts are the chorus, the quiet parts the verse.
    if z >= 0.35:
        return {
            "label": "chorus", "confidence": 0.8,
            "detection_method": ["energy_zscore"],
            "alternative_labels": [{"label": "verse", "confidence": 0.3}],
        }
    if z <= -0.35:
        return {
            "label": "verse", "confidence": 0.75,
            "detection_method": ["energy_zscore"],
            "alternative_labels": [{"label": "chorus", "confidence": 0.3}],
        }

    # Mid-energy middle section: default to verse. A true bridge is a
    # mid-energy section that is clearly the most harmonically complex part of
    # the song; we only emit that when it stands out strongly, so that ordinary
    # verses are not mislabeled.
    ent = features.get("chroma_entropy", 0.0)
    ent_med = context.get("entropy_median", 0.0)
    if ent_med > 0.0 and ent >= ent_med * 1.3 and z > 0.0:
        return {
            "label": "bridge", "confidence": 0.6,
            "detection_method": ["energy_zscore", "chroma_entropy"],
            "alternative_labels": [{"label": "verse", "confidence": 0.45}],
        }
    return {
        "label": "verse", "confidence": 0.6,
        "detection_method": ["energy_zscore"],
        "alternative_labels": [
            {"label": "chorus", "confidence": 0.35},
            {"label": "bridge", "confidence": 0.25},
        ],
    }


# ─────────────────────── Section Numbering ──────────────────


# Section labels that carry sequential numbering per SDD §9.1
# (``verse_1``, ``verse_2``, ``chorus_1``, ...). All other taxonomy labels
# (intro, pre_chorus, bridge, outro, ...) stay unnumbered.
_NUMBERED_LABELS = ("verse", "chorus")


def number_sections(sections: List[dict]) -> List[dict]:
    """Number repeating section labels per SDD §9.1.

    Verse and chorus sections are always numbered starting from 1
    (``verse_1``, ``verse_2``, ``chorus_1``, ...), matching the SDD taxonomy
    and its examples — a song with a single verse still gets ``verse_1``.
    All other labels (intro, bridge, outro, ...) remain unnumbered.
    Already-numbered labels pass through unchanged, so this function is
    idempotent.

    Args:
        sections: List of section dicts (modified in place).

    Returns:
        Same list with numbered labels.
    """
    label_counts: Dict[str, int] = {}

    for section in sections:
        base_label = section["label"]
        if base_label in _NUMBERED_LABELS:
            count = label_counts.get(base_label, 0) + 1
            label_counts[base_label] = count
            section["label"] = f"{base_label}_{count}"

    return sections


# ─────────────────────── Section Refinement ──────────────────


def refine_sections(
    audio: np.ndarray,
    sr: int = 48000,
) -> List[dict]:
    """Run full section detection with refinement.

    Combines coarse boundary detection with fine-grained labeling, short-
    section merging, and numbering. Merging runs *before* numbering so the
    verse/chorus indices stay contiguous — numbering first left gaps (e.g.
    ``verse_2`` with no ``verse_1``) whenever a numbered section was merged
    away (audit #30).

    Args:
        audio: Audio signal.
        sr: Sample rate.

    Returns:
        Refined list of labeled sections with timing.
    """
    # Step 1: Detect boundaries
    boundaries = detect_boundaries(audio, sr)

    # Step 2: Label sections
    sections = label_sections(audio, sr, boundaries=boundaries)

    # Step 3: Merge very short adjacent sections (labels still unnumbered)
    merged = _merge_short_sections(sections)

    # Step 4: Number sections last so counts are gap-free
    return number_sections(merged)


def _merge_short_sections(sections: List[dict]) -> List[dict]:
    """Merge sections shorter than MIN_SECTION_DURATION_S into a neighbor.

    A short section is merged with the *next* section regardless of type; the
    merged span takes the label of whichever of the two is longer. (The old
    docstring claimed same-type-only merging, which never matched the code —
    audit #30. Cross-type merging is kept deliberately: it guarantees no
    sub-minimum-length sections survive refinement.) Callers should run this
    *before* :func:`number_sections` so numbering stays contiguous.
    """
    if len(sections) <= 2:
        return sections

    result = []
    i = 0

    while i < len(sections):
        section = sections[i]

        if section["duration_s"] >= MIN_SECTION_DURATION_S or i == len(sections) - 1:
            result.append(section)
            i += 1
        else:
            # Merge with next section
            next_section = sections[i + 1]
            merged_start = section["start_s"]
            merged_end = next_section["end_s"]

            # Use the label of the longer section
            if section["duration_s"] >= next_section["duration_s"]:
                merged_label = section["label"]
            else:
                merged_label = next_section["label"]

            result.append({
                "label": merged_label,
                "start_s": round(merged_start, 3),
                "end_s": round(merged_end, 3),
                "duration_s": round(merged_end - merged_start, 3),
                "confidence": (section.get("confidence", 0.7) + next_section.get("confidence", 0.7)) / 2,
            })
            i += 2

    return result


# ─────────────────────── Section Instrumentation Mapping ──────────────────


def _field(obj: Any, key: str, default: Any = None) -> Any:
    """Read a field from either a dict or a pydantic model."""
    if isinstance(obj, dict):
        return obj.get(key, default)
    value = getattr(obj, key, None)
    return default if value is None else value


def map_instrumentation_to_sections(
    sections: List[dict],
    instruments: List[dict],
    audio: Optional[np.ndarray] = None,
    sr: int = 48000,
    vocal_presence: Optional[List[Any]] = None,
) -> List[dict]:
    """Map detected instruments to each section.

    When ``audio`` is provided, energy and density are *measured* from the
    audio itself (per-section RMS level and onset density), instead of being
    guessed from the section label. ``vocal_presence`` (list of dicts or
    VocalPresence models with start_s/end_s/type) populates ``vocal_type``
    from whichever vocal segments overlap the section.

    Args:
        sections: Labeled sections with timing.
        instruments: Detected instruments with presence data.
        audio: Optional full audio signal for measured energy/density.
        sr: Sample rate of ``audio``.
        vocal_presence: Optional vocal presence segments.

    Returns:
        List of SectionInstrumentation dicts.
    """
    # Pre-measure per-section RMS level and onset density when audio is given.
    measured: Dict[int, Tuple[float, float]] = {}
    if audio is not None and len(audio) > 0:
        for i, section in enumerate(sections):
            start_s = float(_field(section, "start_s", 0.0))
            end_s = float(_field(section, "end_s", 0.0))
            seg = audio[int(start_s * sr):int(end_s * sr)]
            if len(seg) < sr // 4:
                measured[i] = (0.0, 0.0)
                continue
            rms = float(np.sqrt(np.mean(seg ** 2)))
            try:
                onset_density = float(np.mean(librosa.onset.onset_strength(y=seg, sr=sr)))
            except Exception:  # pragma: no cover - defensive
                onset_density = 0.0
            measured[i] = (rms, onset_density)

    # Normalize energies across sections so the quietest section maps near
    # the bottom of the scale and the loudest near the top.
    rms_values = [m[0] for m in measured.values()] if measured else []
    e_min = min(rms_values) if rms_values else 0.0
    e_max = max(rms_values) if rms_values else 0.0
    e_span = max(e_max - e_min, 1e-9)

    onset_values = [m[1] for m in measured.values()] if measured else []
    onset_median = float(np.median(onset_values)) if onset_values else 0.0

    result = []

    for i, section in enumerate(sections):
        start_s = float(_field(section, "start_s", 0.0))
        end_s = float(_field(section, "end_s", 0.0))

        # Find instruments present during this section
        present_instruments = []
        for inst in instruments:
            presence = _field(inst, "presence", {})
            if presence is not None:
                p_start = float(_field(presence, "start_s", 0.0))
                p_end = float(_field(presence, "end_s", float("inf")))
                if p_start <= end_s and p_end >= start_s:
                    inst_id = _field(inst, "id")
                    if inst_id is not None:
                        present_instruments.append(inst_id)

        # Measured energy level (min-max normalized across sections), or a
        # neutral 0.5 when no audio was supplied.
        if i in measured and rms_values:
            norm = (measured[i][0] - e_min) / e_span
            energy_level = round(0.15 + 0.85 * norm, 4)
        else:
            energy_level = 0.5

        # Measured density level from onset activity relative to the song's
        # median section (rhythmic busyness), not from section duration.
        if i in measured and onset_median > 0:
            ratio = measured[i][1] / onset_median
            if ratio < 0.7:
                density_level = "sparse"
            elif ratio < 1.3:
                density_level = "medium"
            elif ratio < 2.0:
                density_level = "dense"
            else:
                density_level = "very_dense"
        else:
            density_level = "medium"

        # Vocal type from overlapping vocal presence segments (majority vote).
        vocal_type = _section_vocal_type(start_s, end_s, vocal_presence)

        result.append({
            "section_label": _field(section, "label", ""),
            "instruments_present": present_instruments,
            "vocal_type": vocal_type,
            "energy_level": energy_level,
            "density_level": density_level,
        })

    return result


def _section_vocal_type(
    start_s: float,
    end_s: float,
    vocal_presence: Optional[List[Any]],
) -> Optional[str]:
    """Majority vocal type among presence segments overlapping a section.

    Args:
        start_s: Section start in seconds.
        end_s: Section end in seconds.
        vocal_presence: Vocal presence segments (dicts or models).

    Returns:
        The most common vocal type string, or None when no segment overlaps.
    """
    if not vocal_presence:
        return None

    counts: Dict[str, float] = {}
    for vp in vocal_presence:
        v_start = float(_field(vp, "start_s", 0.0))
        v_end = float(_field(vp, "end_s", 0.0))
        overlap = min(end_s, v_end) - max(start_s, v_start)
        if overlap <= 0:
            continue
        vtype = _field(vp, "type_", None)
        if vtype is None:
            vtype = _field(vp, "type", None)
        if vtype is None:
            continue
        key = str(getattr(vtype, "value", vtype))
        counts[key] = counts.get(key, 0.0) + overlap

    if not counts:
        return None
    return max(counts.items(), key=lambda kv: kv[1])[0]


# ─────────────────────── Full Section Analysis ──────────────────


def analyze_sections(
    audio: np.ndarray,
    sr: int = 48000,
) -> dict:
    """Run full section analysis.

    Args:
        audio: Audio signal.
        sr: Sample rate.

    Returns:
        Dict with sections and section_instrumentation.
    """
    sections = refine_sections(audio, sr)
    # Placeholder instrumentation mapping (filled in by pipeline)
    return {
        "sections": sections,
        "section_instrumentation": [],  # populated later
    }
