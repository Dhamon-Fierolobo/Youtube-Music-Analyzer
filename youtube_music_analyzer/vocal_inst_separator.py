"""
Vocal/Instrumental Separator Module (SDD §6.5, FR-2.5).

Separates vocal content from instrumental content and tracks their presence over time.
Uses spectral features for vocal detection when Demucs/Spleeter is not available.
"""

from __future__ import annotations

import numpy as np
from typing import Dict, List, Optional, Tuple

import librosa


# ─────────────────────── Constants ──────────────────────────

VOCAL_FREQ_RANGE = (80, 1200)  # Hz: typical vocal range
BACKING_VOCAL_ENERGY_THRESHOLD = 0.3
VOCAL_SCORE_THRESHOLD = 0.35  # minimum score for a window to count as vocal


# ─────────────────────── Vocal Detection ──────────────────


def detect_vocal_presence(
    audio: np.ndarray,
    sr: int = 48000,
    window_size_s: float = 5.0,
    chroma: Optional[np.ndarray] = None,
) -> List[dict]:
    """Detect vocal presence in each time segment of the song.

    Uses spectral features to distinguish vocals from instruments:
    - Spectral centroid in vocal range (200-3000 Hz)
    - Harmonic content pattern
    - Temporal regularity (vocals tend to be more temporally consistent)

    Args:
        audio: Audio signal.
        sr: Sample rate.
        window_size_s: Window size in seconds.
        chroma: Optional precomputed chromagram (12 x T) to reuse instead of
            recomputing one from ``audio`` (audit #27).

    Returns:
        List of vocal presence dicts with start_s, end_s, type, confidence.
    """
    frame_duration = 512 / sr
    total_frames = len(audio) // 512
    window_frames = int(window_size_s / frame_duration)

    # Compute spectral features per frame
    spectral_centroid = librosa.feature.spectral_centroid(y=audio, sr=sr)[0]
    if chroma is None:
        chroma = librosa.feature.chroma_stft(
            y=audio, sr=sr, n_fft=2048, hop_length=512,
        )

    # Compute spectral rolloff for vocal band detection
    spectral_rolloff = librosa.feature.spectral_rolloff(
        y=audio, sr=sr, roll_percent=0.5
    )[0]

    presence: List[dict] = []

    run_start_frame: Optional[int] = None
    run_end_frame: Optional[int] = None
    run_scores: List[float] = []
    run_lead_count = 0
    run_backing_count = 0

    def flush_run() -> None:
        """Close the current run of consecutive vocal windows as one segment."""
        nonlocal run_start_frame, run_end_frame, run_scores
        nonlocal run_lead_count, run_backing_count
        if run_start_frame is None or run_end_frame is None:
            return
        presence.append({
            "start_s": round(run_start_frame * frame_duration, 3),
            "end_s": round(run_end_frame * frame_duration, 3),
            # Majority type across the run; ties resolve to "lead".
            "type": "lead" if run_lead_count >= run_backing_count else "backing",
            "confidence": round(float(np.mean(run_scores)), 4) if run_scores else 0.0,
        })
        run_start_frame = None
        run_end_frame = None
        run_scores = []
        run_lead_count = 0
        run_backing_count = 0

    for start in range(0, total_frames - window_frames, window_frames // 2):
        end = min(start + window_frames, total_frames)

        # Extract segment features
        centroid_segment = spectral_centroid[start:end]
        rolloff_segment = spectral_rolloff[start:end]
        chroma_segment = chroma[:, start:end]

        # Vocal detection score in [0, 1]
        score = _score_vocal_presence(
            float(np.mean(centroid_segment)),
            float(np.mean(rolloff_segment)),
            float(np.mean(chroma_segment)),
            float(np.std(centroid_segment)),
        )

        if score < VOCAL_SCORE_THRESHOLD:
            flush_run()
            continue

        # Extend the current run of consecutive vocal windows, or start a new one.
        if run_start_frame is None:
            run_start_frame = start
        run_end_frame = end
        run_scores.append(score)

        # Determine vocal type (lead vs backing) for this window
        energy_ratio = _compute_energy_ratio(audio, start * 512, end * 512, sr)
        if energy_ratio > BACKING_VOCAL_ENERGY_THRESHOLD:
            run_lead_count += 1
        else:
            run_backing_count += 1

    flush_run()

    return presence


def _score_vocal_presence(
    centroid: float,
    rolloff: float,
    chroma_mean: float,
    centroid_std: float,
) -> float:
    """Score whether a segment contains vocals.

    Args:
        centroid: Mean spectral centroid of the segment.
        rolloff: Mean spectral rolloff.
        chroma_mean: Mean chromagram value (harmonic content).
        centroid_std: Standard deviation of spectral centroid
            (unused; kept for API compatibility).

    Returns:
        Vocal presence score in [0, 1]. Compare against
        VOCAL_SCORE_THRESHOLD to decide whether vocals are present.
    """
    # Lower centroid and rolloff suggest vocals
    centroid_score = float(np.clip(1 - (centroid - 200) / 3000, 0.0, 1.0))
    rolloff_score = float(np.clip(1 - (rolloff - 500) / 4000, 0.0, 1.0))

    # Higher chroma suggests harmonic vocal content
    chroma_score = min(chroma_mean * 2, 1.0)

    # Combined score with weights
    return float(centroid_score * 0.3 + rolloff_score * 0.3 + chroma_score * 0.4)


def _compute_energy_ratio(
    audio: np.ndarray,
    start_frame: int,
    end_frame: int,
    sr: int = 48000,
) -> float:
    """Compute energy ratio in vocal frequency band vs total."""
    segment = audio[start_frame * 512 : end_frame * 512]
    if len(segment) == 0:
        return 0.0
    # Use a window no larger than the segment to avoid STFT warnings on short input
    n_fft = min(2048, 2 ** int(np.ceil(np.log2(max(len(segment), 2)))))

    # Compute spectral energy in different bands
    freqs = librosa.fft_frequencies(sr=sr, n_fft=n_fft)
    stft_energy = np.abs(librosa.stft(segment, n_fft=n_fft)) ** 2

    vocal_band = (freqs >= VOCAL_FREQ_RANGE[0]) & (freqs <= VOCAL_FREQ_RANGE[1])
    total_band = freqs < sr / 2

    vocal_energy = np.sum(stft_energy[vocal_band])
    total_energy = np.sum(stft_energy[total_band])

    return float(vocal_energy / max(total_energy, 1e-6))


# ─────────────────────── Vocal Profile ──────────────────


def analyze_vocals(
    audio: np.ndarray,
    sr: int = 48000,
    chroma: Optional[np.ndarray] = None,
) -> dict:
    """Analyze vocal characteristics from the full song.

    Args:
        audio: Audio signal.
        sr: Sample rate.
        chroma: Optional precomputed chromagram (12 x T) shared with other
            vocal analyses so it is computed once per track, not once per
            sub-analysis (audit #27).

    Returns:
        VocalProfile-compatible dict with all fields.
    """
    if chroma is None:
        chroma = librosa.feature.chroma_stft(
            y=audio, sr=sr, n_fft=2048, hop_length=512,
        )

    # Gender impression based on spectral centroid and formant patterns
    gender = _estimate_gender(audio, sr, chroma=chroma)

    # Range estimation from chroma analysis
    low_note, high_note = _estimate_vocal_range(audio, sr)

    # Style tags from timbre features
    style_tags = _extract_style_tags(audio, sr)

    # Harmony layers (number of distinct harmonic components)
    harmony_layers = _count_harmony_layers(audio, sr, chroma=chroma)

    # Vocal density (fraction of song with vocals)
    vocal_presence = detect_vocal_presence(audio, sr, chroma=chroma)
    total_time = len(audio) / sr
    # All presence segments are vocal; consecutive runs touch but never overlap.
    vocal_time = sum(s["end_s"] - s["start_s"] for s in vocal_presence)
    vocal_density = round(min(vocal_time / max(total_time, 1e-6), 1.0), 4)

    return {
        "gender_impression": gender,
        "range_estimate": {"low_note": low_note, "high_note": high_note},
        "style_tags": style_tags,
        "harmony_layers": harmony_layers,
        "vocal_density": vocal_density,
    }


def _estimate_gender(
    audio: np.ndarray,
    sr: int = 48000,
    chroma: Optional[np.ndarray] = None,
) -> str:
    """Estimate gender impression from spectral features."""
    # Compute formant-like features (reuse a shared chromagram when given)
    if chroma is None:
        chroma = librosa.feature.chroma_stft(
            y=audio, sr=sr, n_fft=2048, hop_length=512,
        )

    mean_chroma = np.mean(chroma, axis=1)

    # Female voices tend to have higher spectral centroid and different formant ratios
    spectral_centroid = librosa.feature.spectral_centroid(y=audio, sr=sr)[0]
    mean_centroid = np.mean(spectral_centroid)

    if mean_centroid > 3500:
        return "female"
    elif mean_centroid < 2500:
        return "male"
    else:
        # Use chroma pattern as tiebreaker
        upper_chroma = np.mean(mean_chroma[6:])   # upper half of pitch classes
        lower_chroma = np.mean(mean_chroma[:6])     # lower half
        return "female" if upper_chroma > lower_chroma else "male"


# Sample rate used for pYIN tracking: 22.05 kHz keeps the fmax=1200 Hz vocal
# range far below Nyquist, cuts tracking cost ~2x vs 48 kHz input, and tracks
# more reliably than lower rates (16 kHz measurably drops upper-octave frames
# on abrupt pitch changes).
_F0_TRACK_SR = 22050


def _estimate_vocal_range(
    audio: np.ndarray,
    sr: int = 48000,
) -> Tuple[str, str]:
    """Estimate the vocal range from monophonic f0 tracking (pYIN).

    Tracks fundamental frequencies with ``librosa.pyin`` over the typical
    vocal band (80-1200 Hz) and reports the 5th/95th percentiles of voiced
    frames as note names with correct octaves. Falls back to a conservative
    default when too few voiced frames are found (e.g. instrumental tracks).

    Args:
        audio: Audio signal (ideally an isolated vocal stem).
        sr: Sample rate.

    Returns:
        Tuple of (low_note, high_note) as note names like "E2" / "A5".
    """
    try:
        track_sr = sr
        if sr != _F0_TRACK_SR and len(audio) > _F0_TRACK_SR // 2:
            audio_rs = librosa.resample(
                audio.astype(np.float32), orig_sr=sr, target_sr=_F0_TRACK_SR
            )
            track_sr = _F0_TRACK_SR
        else:
            audio_rs = audio

        f0, voiced_flag, _voiced_prob = librosa.pyin(
            audio_rs,
            fmin=float(VOCAL_FREQ_RANGE[0]),
            fmax=float(VOCAL_FREQ_RANGE[1]),
            sr=track_sr,
        )
    except Exception:  # pragma: no cover - defensive fallback
        return "C3", "C5"

    voiced = f0[voiced_flag & np.isfinite(f0)] if f0 is not None else np.array([])
    if len(voiced) < 16:  # not enough voiced frames to estimate a range
        return "C3", "C5"

    low_hz = float(np.percentile(voiced, 5))
    high_hz = float(np.percentile(voiced, 95))
    if high_hz <= low_hz:
        return "C3", "C5"

    low_note = librosa.hz_to_midi(low_hz)
    high_note = librosa.hz_to_midi(high_hz)
    return (
        librosa.midi_to_note(int(round(low_note)), unicode=False),
        librosa.midi_to_note(int(round(high_note)), unicode=False),
    )


def _extract_style_tags(audio: np.ndarray, sr: int = 48000) -> List[str]:
    """Extract vocal style tags from timbre features."""
    tags = []

    # Compute spectral flux for breathiness detection
    spectral_flux = librosa.onset.onset_strength(y=audio, sr=sr).ravel()
    flux_std = np.std(spectral_flux)

    if flux_std < 0.3:
        tags.append("smooth")
    elif flux_std > 0.6:
        tags.append("breathy")
    else:
        tags.append("clear")

    # Warmth from spectral centroid
    centroid = librosa.feature.spectral_centroid(y=audio, sr=sr)[0]
    if np.mean(centroid) < 3000:
        tags.append("warm")
    else:
        tags.append("bright")

    # Add "powerful" if high dynamic range
    rms = np.sqrt(np.mean(audio ** 2))
    peak = np.max(np.abs(audio))
    if peak / max(rms, 1e-6) > 5:
        tags.append("dynamic")

    return tags


def _count_harmony_layers(
    audio: np.ndarray,
    sr: int = 48000,
    chroma: Optional[np.ndarray] = None,
) -> int:
    """Count approximate number of harmony layers."""
    if chroma is None:
        chroma = librosa.feature.chroma_stft(
            y=audio, sr=sr, n_fft=2048, hop_length=512,
        )

    # Count distinct active pitch classes above threshold
    mean_chroma = np.mean(chroma, axis=1)
    active_count = int(np.sum(mean_chroma > 0.3))

    return max(1, min(active_count // 4, 6))


# ─────────────────────── Source Separation (optional Demucs/Spleeter) ──────────────────


def separate_vocal_inst_demucs(
    audio: np.ndarray,
    sr: int = 48000,
) -> Tuple[np.ndarray, np.ndarray]:
    """Separate vocals from instruments using Demucs (htdemucs).

    Follows the Demucs API contract: the model expects a batched stereo
    float tensor ``(batch=1, channels=2, samples)`` at its native sample rate
    (44.1 kHz). Mono input is up-mixed to dual-mono; stems are returned at
    44.1 kHz and resampled back to ``sr`` for downstream consistency.

    Args:
        audio: Audio signal (1-D mono, or 2-D channels x samples).
        sr: Sample rate of the input.

    Returns:
        Tuple of (vocal_track, instrumental_track) at sample rate ``sr``.

    Raises:
        ImportError: If demucs is not installed.
    """
    import torch
    from demucs.pretrained import get_model

    model = get_model("htdemucs")
    target_sr = int(getattr(model, "samplerate", 44100))

    # Collapse to mono, then resample to the model's native rate.
    mono = audio.mean(axis=0) if getattr(audio, "ndim", 1) > 1 else np.asarray(audio)
    if sr != target_sr:
        mono = librosa.resample(mono.astype(np.float32), orig_sr=sr, target_sr=target_sr)

    # Batched stereo tensor: (1, 2, T).
    batch = torch.from_numpy(np.stack([mono, mono]).astype(np.float32)).unsqueeze(0)

    with torch.no_grad():
        stems = model.separate(batch)

    sources = list(model.sources)
    if "vocals" not in sources:
        raise RuntimeError(f"Model {getattr(model, 'name', '?')} has no vocals stem")
    voc_tensor = stems[sources.index("vocals")]

    # (1, 2, T) -> mono at the model's native rate.
    voc_np = np.asarray(voc_tensor.numpy())
    vocal_track = voc_np.mean(axis=1).flatten() if voc_np.ndim == 3 else voc_np.flatten()

    # Instrumental estimate at the target rate (residual of the mix).
    n = min(len(mono), len(vocal_track))
    instrumental_track = mono[:n] - vocal_track[:n]

    # Resample both stems back to the caller's sample rate.
    vocal_track = _resample_or_copy(vocal_track, target_sr, sr)
    instrumental_track = _resample_or_copy(instrumental_track, target_sr, sr)

    return np.asarray(vocal_track, dtype=np.float64), np.asarray(instrumental_track, dtype=np.float64)


def separate_vocal_inst_spleeter(
    audio: np.ndarray,
    sr: int = 48000,
) -> Tuple[np.ndarray, np.ndarray]:
    """Separate vocals from instruments using Spleeter (2stems).

    Spleeter's public API is file-based (``separate_to_file``); the raw-array
    ``Separator.separate()`` call does not accept numpy audio. This writes the
    input to a temporary WAV, separates into a temp directory, and reads the
    stems back.

    Args:
        audio: Audio signal (1-D mono).
        sr: Sample rate of the input.

    Returns:
        Tuple of (vocal_track, instrumental_track) at sample rate ``sr``.

    Raises:
        ImportError: If spleeter is not installed.
    """
    import glob
    import os
    import tempfile

    import soundfile as sf
    from spleeter.separator import Separator

    separator = Separator("spleeter:2stems")

    with tempfile.TemporaryDirectory(prefix="spleeter_") as tmpdir:
        in_path = os.path.join(tmpdir, "input.wav")
        out_dir = os.path.join(tmpdir, "out")
        sf.write(in_path, np.asarray(audio, dtype=np.float32), sr)

        separator.separate_to_file(in_path, out_dir)

        voc_matches = glob.glob(os.path.join(out_dir, "*", "vocals.wav"))
        acc_matches = glob.glob(os.path.join(out_dir, "*", "accompaniment.wav"))
        if not voc_matches or not acc_matches:
            raise RuntimeError("Spleeter produced no output stems")

        vocals, stem_sr = sf.read(voc_matches[0], always_2d=True)
        accompaniment, _ = sf.read(acc_matches[0], always_2d=True)

    vocal_track = vocals.mean(axis=1).astype(np.float64)
    instrumental_track = accompaniment.mean(axis=1).astype(np.float64)

    # Spleeter outputs 44.1 kHz; resample back to the caller's rate.
    if stem_sr != sr:
        vocal_track = librosa.resample(vocal_track.astype(np.float32), orig_sr=stem_sr, target_sr=sr).astype(np.float64)
        instrumental_track = librosa.resample(instrumental_track.astype(np.float32), orig_sr=stem_sr, target_sr=sr).astype(np.float64)

    return vocal_track, instrumental_track


def _resample_or_copy(track: np.ndarray, from_sr: int, to_sr: int) -> np.ndarray:
    """Resample a 1-D track if needed, otherwise return it unchanged."""
    if from_sr == to_sr:
        return track
    return librosa.resample(track.astype(np.float32), orig_sr=from_sr, target_sr=to_sr)


def separate_vocal_inst(
    audio: np.ndarray,
    sr: int = 48000,
) -> Tuple[np.ndarray, np.ndarray, str]:
    """Separate vocals from instruments, preferring neural separators.

    Tries Demucs, then Spleeter, then falls back to crude spectral band-split
    separation. Both neural backends are optional dependencies; failures fall
    through to the next backend so analysis never breaks on a missing or
    broken separator.

    Args:
        audio: Audio signal (1-D mono).
        sr: Sample rate.

    Returns:
        Tuple of (vocal_track, instrumental_track, method) where method is
        one of "demucs", "spleeter", or "spectral".
    """
    for name, fn in (("demucs", separate_vocal_inst_demucs), ("spleeter", separate_vocal_inst_spleeter)):
        try:
            vocals, inst = fn(audio, sr)
            if vocals is not None and len(vocals) > 0:
                return vocals, inst, name
        except ImportError:
            continue
        except Exception as exc:  # pragma: no cover - backend-specific failures
            import logging
            logging.getLogger(__name__).warning("%s separation failed: %s", name, exc)
            continue

    vocals, inst = _separate_vocal_inst_spectral(audio, sr)
    return vocals, inst, "spectral"


def _separate_vocal_inst_spectral(
    audio: np.ndarray,
    sr: int = 48000,
) -> Tuple[np.ndarray, np.ndarray]:
    """Spectral-based vocal/instrumental separation (fallback).

    Uses frequency-domain filtering to separate vocals.
    """
    # STFT decomposition
    stft = librosa.stft(audio, n_fft=2048, hop_length=512)

    # Frequency mask for vocal band
    freqs = librosa.fft_frequencies(sr=sr, n_fft=2048)
    vocal_mask = (freqs >= 80) & (freqs <= 1200)

    # Apply frequency-domain filtering
    stft_vocal = stft.copy()
    stft_inst = stft.copy()

    stft_vocal[~vocal_mask, :] = 0
    stft_inst[vocal_mask, :] = 0

    # Inverse STFT
    vocal_track = librosa.istft(stft_vocal, hop_length=512, length=len(audio))
    inst_track = librosa.istft(stft_inst, hop_length=512, length=len(audio))

    return vocal_track, inst_track


# ─────────────────────── Full Vocal Analysis ──────────────────


def analyze_vocal_content(
    audio: np.ndarray,
    sr: int = 48000,
) -> dict:
    """Run full vocal content analysis (SDD §6.5, FR-2.5).

    Attempts neural source separation first (Demucs → Spleeter). When a real
    separator is available, presence detection and profile estimation run on
    the isolated vocal stem rather than the raw mix. The spectral fallback is
    only a crude band-split filter, so in that case analysis runs on the full
    mix as before (the returned ``separation_method`` makes this explicit).

    Args:
        audio: Audio signal.
        sr: Sample rate.

    Returns:
        Dict with "presence", "profile", and "separation_method" keys.
    """
    vocals, _instrumental, method = separate_vocal_inst(audio, sr)

    # Only trust separated stems from a neural separator; the spectral
    # fallback is circular for vocal scoring (it *is* the vocal-band filter).
    analysis_audio = vocals if method in ("demucs", "spleeter") else audio

    # One shared chromagram for presence detection and profile estimation
    # instead of one per sub-analysis (audit #27).
    chroma = librosa.feature.chroma_stft(
        y=analysis_audio, sr=sr, n_fft=2048, hop_length=512,
    )

    presence = detect_vocal_presence(analysis_audio, sr, chroma=chroma)
    profile = analyze_vocals(analysis_audio, sr, chroma=chroma)

    return {
        "presence": presence,
        "profile": profile,
        "separation_method": method,
    }
