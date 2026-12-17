"""
Instrument Classifier Module (SDD §6.4, FR-2.4).

Identifies all instruments present in a song and classifies their timbre characteristics.
Uses MFCC + spectral features → clustering → classification via pre-trained model.
"""

from __future__ import annotations

import numpy as np
from typing import Dict, List, Optional, Tuple

import librosa


# ─────────────────────── Constants ──────────────────────────

# Window size (seconds) for time-varying presence analysis.
_PRESENCE_WINDOW_S = 2.0

# Typical spectral centroid ranges (kHz) for instrument families
FAMILY_SPECTRAL_CENTROID = {
    "percussion": (2.0, 6.0),
    "strings": (0.5, 3.0),
    "keys_synth": (1.0, 4.0),
    "brass": (0.8, 3.5),
    "vocals": (0.3, 2.5),
    "electronic": (0.5, 5.0),
}

# Typical spectral rolloff ranges
FAMILY_SPECTRAL_ROLLOFF = {
    "percussion": (4000, 8000),
    "strings": (2000, 5000),
    "keys_synth": (3000, 7000),
    "brass": (2500, 6000),
    "vocals": (1500, 4000),
    "electronic": (3000, 8000),
}

# Map internal family keys to the canonical InstrumentFamily enum values (models.py)
FAMILY_VALUE_MAP = {
    "strings": "strings",
    "percussion": "percussion",
    "keys_synth": "keys/synth",
    "keys/synth": "keys/synth",
    "brass": "brass",
    "woodwinds": "woodwinds",
    "vocals": "vocals",
    "electronic": "electronic",
    "specialty": "specialty",
}


def _to_family_value(family: str) -> str:
    """Normalize an internal family key to a valid InstrumentFamily enum value."""
    return FAMILY_VALUE_MAP.get(family, "specialty")


# ─────────────────────── Time-Varying Presence Analysis ──────────────────


def _compute_window_features(
    audio: np.ndarray,
    sr: int = 48000,
) -> Tuple[np.ndarray, Dict[str, np.ndarray], np.ndarray]:
    """Compute per-frame band-energy ratios and onset activity.

    Args:
        audio: Audio signal (1D).
        sr: Sample rate.

    Returns:
        Tuple of (frame times in seconds, dict of band-ratio series keyed by
        "low"/"mid"/"high"/"air", normalized onset-strength series). All
        series share the same length.
    """
    hop = 512
    n_fft = 2048
    power = np.abs(librosa.stft(audio, n_fft=n_fft, hop_length=hop)) ** 2
    freqs = librosa.fft_frequencies(sr=sr, n_fft=n_fft)

    total = power.sum(axis=0) + 1e-9
    bands = {
        "low": power[freqs < 250].sum(axis=0),
        "mid": power[(freqs >= 250) & (freqs < 2000)].sum(axis=0),
        "high": power[(freqs >= 2000) & (freqs < 8000)].sum(axis=0),
        "air": power[freqs >= 8000].sum(axis=0),
    }

    onset = librosa.onset.onset_strength(y=audio, sr=sr, hop_length=hop)

    n = min([len(total), len(onset)] + [len(v) for v in bands.values()])
    times = (np.arange(n) + 0.5) * hop / sr
    ratios = {k: v[:n] / total[:n] for k, v in bands.items()}
    onset_norm = onset[:n] / max(float(np.mean(onset[:n])), 1e-9)
    return times, ratios, onset_norm


def _family_activity(
    ratios: Dict[str, np.ndarray],
    onset_norm: np.ndarray,
    family: str,
) -> np.ndarray:
    """Per-frame activity series for an instrument family.

    Each family is associated with the frequency band / transient signature
    it typically dominates. This is a coarse proxy — without source separation
    families overlap heavily — but it produces genuinely time-varying
    activity instead of a flat 0→end presence span.

    Args:
        ratios: Band-ratio series from :func:`_compute_window_features`.
        onset_norm: Normalized onset-strength series.
        family: Internal family key (e.g. "percussion").

    Returns:
        1-D activity series (same length as the input series).
    """
    if family == "strings":  # bass-dominated low band
        return ratios["low"]
    if family == "percussion":  # transients + high-band content
        return 0.6 * onset_norm + 0.4 * (ratios["high"] + ratios["air"])
    if family in ("keys_synth", "vocals"):
        return ratios["mid"]
    if family == "brass":  # harmonically rich mid-forward content
        return 0.7 * ratios["mid"] + 0.3 * ratios["high"]
    if family == "electronic":
        return ratios["air"] + ratios["high"]
    return np.ones_like(onset_norm)


# Absolute activity floors per family (band ratios sum to 1 across bands, so
# these are fractions of total spectral energy).
_ACTIVITY_FLOOR = {
    "strings": 0.03,
    "percussion": 0.15,
    "keys_synth": 0.08,
    "brass": 0.08,
    "vocals": 0.08,
    "electronic": 0.005,
}


def _segments_from_activity(
    times: np.ndarray,
    activity: np.ndarray,
    family: str,
) -> Tuple[List[dict], float]:
    """Convert an activity series into merged active segments.

    A frame is active when its activity exceeds both 75% of the song's median
    for that family and an absolute floor. Consecutive active frames merge
    into segments; single-frame dropouts (gaps of one frame) are bridged.

    Args:
        times: Frame center times in seconds.
        activity: Per-frame activity series.
        family: Internal family key (selects the absolute floor).

    Returns:
        Tuple of (list of {start_s, end_s} segments, prominence ratio).
        Prominence is mean(active activity) / median(activity); 1.0 when no
        frame qualifies as active.
    """
    if len(times) == 0 or len(activity) == 0:
        return [], 1.0

    median = float(np.median(activity))
    floor = max(_ACTIVITY_FLOOR.get(family, 0.02), 1e-9)
    active = (activity > 0.75 * median) & (activity > floor)

    if not np.any(active):
        return [], 1.0

    # Frame duration for segment edges.
    frame_dt = float(times[1] - times[0]) if len(times) > 1 else _PRESENCE_WINDOW_S

    segments: List[dict] = []
    seg_start_idx: Optional[int] = None
    last_active_idx: Optional[int] = None
    gap = 0

    for i in range(len(active)):
        if active[i]:
            if seg_start_idx is None:
                seg_start_idx = i
            last_active_idx = i
            gap = 0
        elif seg_start_idx is not None:
            gap += 1
            if gap > 1:  # close the segment (allow one-frame dropouts)
                segments.append({
                    "start_s": round(max(times[seg_start_idx] - frame_dt / 2, 0.0), 3),
                    "end_s": round(times[last_active_idx] + frame_dt / 2, 3),
                })
                seg_start_idx = None
                last_active_idx = None
    if seg_start_idx is not None and last_active_idx is not None:
        segments.append({
            "start_s": round(max(times[seg_start_idx] - frame_dt / 2, 0.0), 3),
            "end_s": round(times[last_active_idx] + frame_dt / 2, 3),
        })

    prominence = float(np.mean(activity[active]) / median) if median > 0 else 1.0
    return segments, prominence


def _presence_confidence(spectral_conf: float, prominence: float) -> float:
    """Blend spectral-typicality confidence with measured temporal prominence.

    Args:
        spectral_conf: Confidence from family spectral match (0-1).
        prominence: mean(active)/median activity ratio from the timeline.

    Returns:
        Blended confidence in [0.25, 0.98].
    """
    measured = float(np.clip((prominence - 1.0) / 2.0, 0.0, 1.0))
    return float(np.clip(0.6 * spectral_conf + 0.4 * (0.35 + 0.65 * measured), 0.25, 0.98))


# ─────────────────────── Timbre Feature Extraction ──────────────────


def extract_timbre_features(
    audio: np.ndarray,
    sr: int = 48000,
) -> Dict[str, float]:
    """Extract timbre descriptors from an audio segment.

    Computes brightness, warmth, harshness, smoothness, and MFCC centroid.

    Args:
        audio: Audio signal (1D).
        sr: Sample rate.

    Returns:
        Timbre profile dict with normalized values.
    """
    # Spectral centroid → brightness proxy
    spectral_centroid = librosa.feature.spectral_centroid(y=audio, sr=sr)[0]
    mean_centroid = np.mean(spectral_centroid)
    # Normalize to 0-1 (typical range: 200 Hz - 8000 Hz)
    brightness = float(np.clip((mean_centroid - 200) / 7800, 0.0, 1.0))

    # Spectral rolloff → warmth proxy (lower rolloff = warmer)
    spectral_rolloff = librosa.feature.spectral_rolloff(y=audio, sr=sr, roll_percent=0.85)[0]
    mean_rolloff = np.mean(spectral_rolloff)
    warmth = float(np.clip(1.0 - (mean_rolloff - 2000) / 6000, 0.0, 1.0))

    # Spectral contrast → harshness proxy
    spectral_contrast = librosa.feature.spectral_contrast(y=audio, sr=sr)[0]
    mean_contrast = np.mean(spectral_contrast)
    harshness = float(np.clip((mean_contrast + 20) / 60, 0.0, 1.0))

    # Smoothness (inverse of spectral flux)
    spectral_flux = librosa.onset.onset_strength(y=audio, sr=sr).ravel()
    smoothness = float(np.clip(1.0 - np.std(spectral_flux) / max(np.mean(spectral_flux), 1e-6), 0.0, 1.0))

    # MFCC centroid (first 3 coefficients averaged)
    mfccs = librosa.feature.mfcc(y=audio, sr=sr, n_mfcc=13)[0]
    mfcc_centroid = [round(float(mfccs[i].mean()), 4) for i in range(min(3, len(mfccs)))]

    # Attack speed estimation (onset density in first quarter of audio)
    first_quarter = int(len(audio) * 0.25)
    onset_density = np.sum(spectral_flux[:first_quarter] > spectral_flux.mean()) / max(first_quarter, 1)
    if onset_density < 0.3:
        attack_speed = "slow"
    elif onset_density < 0.6:
        attack_speed = "medium"
    else:
        attack_speed = "fast"

    # Sustain level (energy in middle half of audio relative to total)
    mid_start, mid_end = int(len(audio) * 0.25), int(len(audio) * 0.75)
    sustain_level = float(np.clip(
        np.mean(audio[mid_start:mid_end] ** 2) / max(np.mean(audio ** 2), 1e-6),
        0.0, 1.0
    ))

    return {
        "brightness": round(brightness, 4),
        "warmth": round(warmth, 4),
        "harshness": round(harshness, 4),
        "attack_speed": attack_speed,
        "sustain_level": round(sustain_level, 4),
        "mfcc_centroid": mfcc_centroid,
    }


# ─────────────────────── Instrument Detection ──────────────────


def detect_instruments(
    audio: np.ndarray,
    sr: int = 48000,
) -> List[dict]:
    """Detect instruments present in the full song.

    Uses spectral feature analysis to identify instrument families and members.

    Args:
        audio: Audio signal (1D).
        sr: Sample rate.

    Returns:
        List of Instrument-compatible dicts.
    """
    # Compute global features for classification
    timbre = extract_timbre_features(audio, sr)

    # Spectral centroid for family detection
    spectral_centroid = librosa.feature.spectral_centroid(y=audio, sr=sr)[0]
    mean_centroid = np.mean(spectral_centroid)

    # Spectral rolloff
    spectral_rolloff = librosa.feature.spectral_rolloff(
        y=audio, sr=sr, roll_percent=0.85
    )[0]
    mean_rolloff = np.mean(spectral_rolloff)

    # Chroma for harmonic content detection
    chroma = librosa.feature.chroma_stft(
        y=audio, sr=sr, n_fft=2048, hop_length=512,
    )
    harmonic_content = np.mean(chroma)

    # Onset density for rhythmic content
    onset_env = librosa.onset.onset_strength(y=audio, sr=sr).ravel()
    onset_density = float(np.mean(onset_env))

    # Energy distribution across frequency bands
    freqs = librosa.fft_frequencies(sr=sr, n_fft=2048)
    stft = np.abs(librosa.stft(audio, n_fft=2048, hop_length=512)) ** 2

    low_energy = np.sum(stft[freqs < 250]) / max(np.sum(stft), 1e-6)
    mid_energy = np.sum(stft[(freqs >= 250) & (freqs < 4000)]) / max(np.sum(stft), 1e-6)
    high_energy = np.sum(stft[freqs >= 4000]) / max(np.sum(stft), 1e-6)

    # Build instrument list based on feature analysis
    total_duration = round(len(audio) / sr, 3)
    instruments: List[dict] = []
    inst_id = 0

    # Time-varying features shared by all presence computations.
    times, ratios, onset_norm = _compute_window_features(audio, sr)

    # Always detect at least a few core instruments
    detected_families = _detect_primary_families(
        mean_centroid, mean_rolloff, harmonic_content, onset_density, low_energy, mid_energy, high_energy
    )

    for family in detected_families:
        inst_id += 1
        # Get representative timbre for this family
        family_timbre = _get_family_timbre(family, timbre)

        # Measured time-varying presence for this family.
        activity = _family_activity(ratios, onset_norm, family)
        segments, prominence = _segments_from_activity(times, activity, family)
        spectral_conf = _compute_confidence(family, mean_centroid, mean_rolloff, harmonic_content)

        if segments:
            presence = {
                "start_s": segments[0]["start_s"],
                "end_s": segments[-1]["end_s"],
                "active_segments": segments,
            }
            confidence = _presence_confidence(spectral_conf, prominence)
        else:
            # Detected globally but not localizable in time: span the whole
            # song with a reduced-confidence marker.
            presence = {
                "start_s": 0.0,
                "end_s": total_duration,
                "active_segments": [{"start_s": 0.0, "end_s": total_duration}],
            }
            confidence = _presence_confidence(spectral_conf * 0.7, 1.0)

        instruments.append({
            "id": f"inst_{inst_id:03d}",
            "name": _family_to_instrument_name(family),
            "family": _to_family_value(family),
            "timbre": family_timbre,
            "presence": presence,
            "role": _get_family_roles(family),
            "confidence": round(confidence, 4),
        })

    # Add secondary instruments if features suggest them (confidence from
    # measured band prominence, not hardcoded constants).
    if high_energy > 0.15:
        inst_id += 1
        cym_activity = ratios["high"] + ratios["air"]
        segments, prominence = _segments_from_activity(times, cym_activity, "percussion")
        instruments.append({
            "id": f"inst_{inst_id:03d}",
            "name": "Cymbals / High Percussion",
            "family": "percussion",
            # Reuse the song-level timbre computed once above instead of
            # re-extracting full-song features per instrument (audit #27).
            "timbre": {**timbre, "brightness": min(timbre["brightness"] + 0.15, 1.0)},
            "presence": _presence_dict(segments, total_duration),
            "role": ["rhythm", "accent"],
            "confidence": round(_presence_confidence(0.6, prominence if segments else 1.0), 4),
        })

    if harmonic_content > 0.4:
        inst_id += 1
        pad_activity = ratios["mid"]
        segments, prominence = _segments_from_activity(times, pad_activity, "keys_synth")
        instruments.append({
            "id": f"inst_{inst_id:03d}",
            "name": "Harmonic Pad / Strings",
            "family": "keys/synth",
            # Reuse the song-level timbre computed once above (audit #27).
            "timbre": {**timbre, "warmth": min(timbre["warmth"] + 0.1, 1.0)},
            "presence": _presence_dict(segments, total_duration),
            "role": ["harmony", "texture"],
            "confidence": round(_presence_confidence(0.6, prominence if segments else 1.0), 4),
        })

    return instruments


def _presence_dict(segments: List[dict], total_duration: float) -> dict:
    """Build a presence dict from measured segments (full-song fallback)."""
    if segments:
        return {
            "start_s": segments[0]["start_s"],
            "end_s": segments[-1]["end_s"],
            "active_segments": segments,
        }
    return {
        "start_s": 0.0,
        "end_s": total_duration,
        "active_segments": [{"start_s": 0.0, "end_s": total_duration}],
    }


def _detect_primary_families(
    mean_centroid: float,
    mean_rolloff: float,
    harmonic_content: float,
    onset_density: float,
    low_energy: float,
    mid_energy: float,
    high_energy: float,
) -> List[str]:
    """Detect primary instrument families from spectral features."""
    families = []

    # Bass detection (high low-frequency energy)
    if low_energy > 0.12:
        families.append("strings")

    # Percussion detection (high onset density + high centroid)
    if onset_density > 0.3 or mean_centroid > 2500:
        families.append("percussion")

    # Keys/Synth detection (moderate centroid, moderate harmonic content)
    if 1000 < mean_centroid < 5000 and harmonic_content > 0.3:
        families.append("keys_synth")

    # Brass detection: mid-forward rolloff *plus* sustained harmonic content.
    # Rolloff alone also matches many synth/pad mixes, so a harmonic-content
    # requirement reduces (but does not eliminate) false positives. Note:
    # true brass identification needs source separation / CNN classification,
    # which is out of scope for this spectral heuristic stack.
    if 2000 < mean_rolloff < 5000 and harmonic_content > 0.3:
        families.append("brass")

    # Vocals detection (low centroid, moderate harmonic content)
    if mean_centroid < 3000 and harmonic_content > 0.25:
        families.append("vocals")

    return families


def _get_family_timbre(family: str, base_timbre: dict) -> dict:
    """Get representative timbre for an instrument family."""
    centroid_range = FAMILY_SPECTRAL_CENTROID.get(family, (1000, 4000))
    rolloff_range = FAMILY_SPECTRAL_ROLLOFF.get(family, (2000, 5000))

    # Adjust base timbre toward family characteristics
    brightness = np.clip(base_timbre["brightness"] * (centroid_range[1] / 4000), 0.0, 1.0)
    warmth = np.clip(base_timbre["warmth"] * (rolloff_range[0] / 3000), 0.0, 1.0)

    return {
        "brightness": round(float(brightness), 4),
        "warmth": round(float(warmth), 4),
        "harshness": base_timbre["harshness"],
        "attack_speed": base_timbre["attack_speed"],
        "sustain_level": base_timbre["sustain_level"],
        "mfcc_centroid": base_timbre["mfcc_centroid"],
    }


def _family_to_instrument_name(family: str) -> str:
    """Map family to a representative instrument name."""
    names = {
        "strings": "Bass Guitar",
        "percussion": "Acoustic Drum Kit",
        "keys_synth": "Synthesizer Lead",
        "brass": "Brass Section",
        "vocals": "Lead Vocals",
        "electronic": "Electronic Elements",
    }
    return names.get(family, family.title())


def _get_family_roles(family: str) -> List[str]:
    """Get typical roles for an instrument family."""
    roles = {
        "strings": ["bass", "rhythm"],
        "percussion": ["rhythm"],
        "keys_synth": ["melody", "harmony"],
        "brass": ["melody", "harmony"],
        "vocals": ["melody"],
        "electronic": ["rhythm", "texture"],
    }
    return roles.get(family, ["texture"])


def _compute_confidence(
    family: str,
    mean_centroid: float,
    mean_rolloff: float,
    harmonic_content: float,
) -> float:
    """Compute detection confidence for an instrument family."""
    centroid_range = FAMILY_SPECTRAL_CENTROID.get(family, (1000, 4000))
    rolloff_range = FAMILY_SPECTRAL_ROLLOFF.get(family, (2000, 5000))

    # Centroid match score
    centroid_score = 1.0 - abs(mean_centroid - np.mean(centroid_range)) / max(np.mean(centroid_range), 1)
    centroid_score = max(centroid_score, 0.3)

    # Rolloff match score
    rolloff_score = 1.0 - abs(mean_rolloff - np.mean(rolloff_range)) / max(np.mean(rolloff_range), 1)
    rolloff_score = max(rolloff_score, 0.3)

    # Harmonic content bonus for families that need it
    harmonic_bonus = 0.1 if (family in ["strings", "keys_synth"] and harmonic_content > 0.3) else 0.0

    confidence = (centroid_score * 0.5 + rolloff_score * 0.4 + harmonic_bonus)
    return min(confidence, 0.98)


# ─────────────────────── Instrument Presence Timeline ──────────────────


def get_presence_timeline(
    audio: np.ndarray,
    sr: int = 48000,
    window_size_s: float = 5.0,  # kept for API compatibility; unused
    family: Optional[str] = None,
) -> List[dict]:
    """Get a measured presence timeline for the full song.

    When ``family`` is given, returns that instrument family's time-varying
    active segments (band-energy based). Without a family, returns overall
    energy-based active windows (any audible sound).

    Args:
        audio: Audio signal.
        sr: Sample rate.
        window_size_s: Unused; retained for backward compatibility.
        family: Optional internal family key (e.g. "percussion").

    Returns:
        List of active segments with start_s and end_s.
    """
    if family is not None:
        times, ratios, onset_norm = _compute_window_features(audio, sr)
        activity = _family_activity(ratios, onset_norm, family)
        segments, _prominence = _segments_from_activity(times, activity, family)
        return segments

    # Overall energy-based timeline (any audible content).
    frame_duration = 512 / sr
    total_frames = len(audio) // 512
    window_frames = max(1, int(window_size_s / frame_duration))

    active_segments: List[dict] = []
    for start in range(0, total_frames - window_frames, window_frames):
        end = min(start + window_frames, total_frames)
        segment = audio[start * 512 : end * 512]
        if len(segment) < sr:
            continue
        rms = np.sqrt(np.mean(segment ** 2))
        if rms > 0.01:  # threshold for "audible"
            active_segments.append({
                "start_s": round(start * frame_duration, 3),
                "end_s": round(end * frame_duration, 3),
            })

    return active_segments


# ─────────────────────── Full Instrument Analysis ──────────────────


def analyze_instruments(
    audio: np.ndarray,
    sr: int = 48000,
) -> dict:
    """Run full instrument analysis.

    Each instrument carries its own measured, time-varying presence timeline
    (computed inside :func:`detect_instruments`); no generic timeline is
    stamped onto every instrument anymore.

    Args:
        audio: Audio signal.
        sr: Sample rate.

    Returns:
        Instrument-compatible dict with all fields.
    """
    instruments = detect_instruments(audio, sr)

    return {
        "instruments": instruments,
    }
