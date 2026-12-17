"""
Tempo & Beat Module (SDD §6.2, FR-2.1).

Detects global and local BPM, builds beat grid, and tracks tempo changes.
Uses onset strength envelope + autocorrelation approach.
"""

from __future__ import annotations

import numpy as np
from typing import List, Tuple

import librosa


# ─────────────────────── Constants ──────────────────────────

MIN_BPM = 40.0
MAX_BPM = 300.0
PREFERRED_MIN_BPM = 60.0  # musically plausible range for a down-beat tempo
PREFERRED_MAX_BPM = 180.0
DEFAULT_WINDOW_MS = 1024 * 1000 / 120  # ~8.5s at 120 BPM


def _autocorr(x: np.ndarray) -> np.ndarray:
    """Full autocorrelation of a 1-D signal via FFT.

    Replacement for ``librosa.util.autocorr``, which was removed in librosa 1.0.
    The signal is mean-centered to reduce the DC offset dominating the peaks.
    """
    x = np.asarray(x, dtype=np.float64)
    x = x - np.mean(x)
    n = len(x)
    f = np.fft.rfft(x, n=2 * n)
    return np.fft.irfft(f * np.conj(f), n=2 * n)[:n]


# ─────────────────────── Global BPM Detection ──────────────────


def _find_peaks(
    env: np.ndarray,
    min_frac: float = 0.25,
    min_sep: int = 2,
) -> Tuple[np.ndarray, np.ndarray]:
    """Detect onset peaks in a 1-D onset-strength envelope.

    Args:
        env: Onset strength envelope.
        min_frac: Minimum peak height as a fraction of the envelope max.
        min_sep: Minimum separation between kept peaks, in frames.

    Returns:
        Tuple of (peak frame indices, peak heights).
    """
    env = np.asarray(env, dtype=np.float64)
    if env.size < 3 or env.max() <= 0.0:
        return np.array([], dtype=int), np.array([], dtype=float)

    thresh = min_frac * env.max()
    left = np.concatenate([[False], env[1:-1] >= env[:-2], [False]])
    right = np.concatenate([[False], env[1:-1] > env[2:], [False]])
    cand = np.where(left & right & (env >= thresh))[0]
    if cand.size == 0:
        return cand, np.array([], dtype=float)

    # Enforce a minimum separation, keeping the taller of close peaks.
    keep = [int(cand[0])]
    for i in range(1, cand.size):
        idx = int(cand[i])
        if idx - keep[-1] >= min_sep:
            keep.append(idx)
        elif env[idx] > env[keep[-1]]:
            keep[-1] = idx
    peaks = np.asarray(keep, dtype=int)
    return peaks, env[peaks]


def _peak_capture(
    onset_env: np.ndarray,
    frames_per_s: float,
    bpm: float,
    peaks: np.ndarray,
    peak_energy: np.ndarray,
    tol_frac: float = 0.15,
) -> float:
    """Fraction of onset-peak energy that lands on a uniform beat grid.

    Tries several phase offsets and returns the best fraction of *onset-peak
    energy* that falls within a small tolerance of a grid position. A grid at
    the true tempo captures (nearly) all onsets; a grid at half the tempo only
    catches every other one. This is what makes it robust to the octave
    ambiguity that defeats plain mean-onset scoring.

    Args:
        onset_env: Onset strength envelope (1-D).
        frames_per_s: Frames per second.
        bpm: Candidate tempo.
        peaks: Onset-peak frame indices (from ``_find_peaks``).
        peak_energy: Heights of those peaks.
        tol_frac: Capture tolerance as a fraction of one beat.

    Returns:
        Best captured energy fraction in [0.0, 1.0].
    """
    total = float(peak_energy.sum())
    if total <= 0.0 or peaks.size == 0:
        return 0.0

    frames_per_beat = 60.0 / bpm * frames_per_s
    if frames_per_beat < 2.0 or len(onset_env) < frames_per_beat:
        return 0.0

    tol = max(1.0, tol_frac * frames_per_beat)
    n_beats = int(np.floor((len(onset_env) - tol) / frames_per_beat)) + 1
    if n_beats < 1:
        return 0.0

    best = 0.0
    for phase in np.linspace(0.0, frames_per_beat, 32, endpoint=False):
        grid = phase + np.arange(n_beats) * frames_per_beat
        idx = np.searchsorted(grid, peaks)
        dist = np.full(peaks.shape, np.inf)
        for off in (0, -1):
            j = np.clip(idx + off, 0, n_beats - 1)
            dd = np.abs(peaks - grid[j])
            dist = np.where(dd < dist, dd, dist)
        best = max(best, float(peak_energy[dist <= tol].sum() / total))
    return best


def _resolve_octave(
    onset_env: np.ndarray,
    frames_per_s: float,
    seed_bpm: float,
) -> Tuple[float, float, float]:
    """Choose the best octave of ``seed_bpm`` by onset-peak grid capture.

    Tempo detection is octave-ambiguous (a 120 BPM track correlates strongly
    at 60 and 240 too, and a sparse verse kick pattern can make 60 look like
    the strongest period). We generate the octave relatives of the
    autocorrelation seed and keep the one whose beat grid captures the most
    onset-peak energy, preferring the musically plausible 60–180 BPM window.

    Args:
        onset_env: Onset strength envelope (1-D).
        frames_per_s: Frames per second.
        seed_bpm: Seed tempo (e.g. the autocorrelation argmax).

    Returns:
        Tuple of (best_bpm, best_score, runner_up_score).
    """
    peaks, peak_energy = _find_peaks(onset_env)
    candidates = sorted({round(seed_bpm * (2.0 ** k), 2) for k in range(-3, 4)})
    candidates = [b for b in candidates if MIN_BPM <= b <= MAX_BPM]
    if not candidates:
        return seed_bpm, 0.0, 0.0

    scored = [
        (b, _peak_capture(onset_env, frames_per_s, b, peaks, peak_energy))
        for b in candidates
    ]
    in_range = [t for t in scored if PREFERRED_MIN_BPM <= t[0] <= PREFERRED_MAX_BPM]
    pool = in_range if in_range else scored
    pool.sort(key=lambda t: -t[1])

    best_bpm, best_score = pool[0]
    runner_up = pool[1][1] if len(pool) > 1 else 0.0
    return best_bpm, best_score, runner_up


def detect_global_bpm(
    audio: np.ndarray,
    sr: int = 48000,
    hop_length: int = 512,
) -> Tuple[float, float]:
    """Detect global average BPM using onset strength envelope + autocorrelation.

    Implements the algorithm from SDD §6.2 with a robust octave-error
    correction. The onset envelope's autocorrelation is periodic in tempo
    octaves (a 120 BPM track also correlates strongly at 60 and 240), so
    averaging nearby peaks blends 60/120/240 into a bogus ~90. Instead:

    1. Take the strongest autocorrelation peak as the seed tempo.
    2. Generate its octave relatives (÷4 … ×4) as candidates.
    3. Score each candidate by how well a uniform beat grid fits the onset
       envelope (the true down-beat tempo wins, since beats carry the
       most onset energy).
    4. Prefer candidates in the musically plausible 60–180 BPM window.

    Args:
        audio: Audio signal (1D numpy array).
        sr: Sample rate.
        hop_length: Hop length for STFT.

    Returns:
        Tuple of (global_bpm, confidence_score).
    """
    # Compute onset strength envelope
    onset_env = librosa.onset.onset_strength(
        y=audio,
        sr=sr,
        hop_length=hop_length,
        aggregate="median",
    )

    # Autocorrelation of onset envelope
    autocorr = _autocorr(onset_env)

    # Normalize
    if autocorr[0] != 0:
        autocorr = autocorr / autocorr[0]

    # Find tempo range in terms of lags
    min_lag = int(sr * 60.0 / MAX_BPM / hop_length)
    max_lag = int(sr * 60.0 / MIN_BPM / hop_length)

    # Search for the strongest peak in autocorrelation within valid lag range
    search_region = autocorr[min_lag:max_lag]

    if len(search_region) == 0:
        return 120.0, 0.5

    best_lag = min_lag + int(np.argmax(search_region))
    seed_bpm = sr * 60.0 / (best_lag * hop_length)

    # Resolve the octave ambiguity by scoring each octave relative of the
    # autocorrelation seed with energy-weighted onset-peak grid capture,
    # preferring the musically plausible 60–180 BPM window. Peak capture has
    # no half-rate bias: a grid at half the true tempo only catches every
    # other onset, so the true (down-beat) tempo wins the tie.
    frames_per_s = sr / hop_length
    global_bpm, best_score, runner_up = _resolve_octave(
        onset_env, frames_per_s, seed_bpm
    )

    # Confidence: how dominant the best capture is over the runner-up
    if best_score <= 0:
        confidence = 0.5
    else:
        ratio = runner_up / best_score
        confidence = 0.5 + 0.5 * max(0.0, min(1.0, 1.0 - ratio))

    return round(global_bpm, 2), round(confidence, 4)


# ─────────────────────── Local Tempo Tracking ──────────────────


def track_local_tempo(
    audio: np.ndarray,
    sr: int = 48000,
    hop_length: int = 512,
    window_size_s: float = DEFAULT_WINDOW_MS / 1000.0,
) -> List[dict]:
    """Track local BPM changes over time (SDD §6.2).

    Divides audio into overlapping windows and computes BPM for each.

    Args:
        audio: Audio signal.
        sr: Sample rate.
        hop_length: Hop length for STFT.
        window_size_s: Window size in seconds.

    Returns:
        List of tempo change points with time_s and bpm.
    """
    # Compute onset strength per frame
    onset_env = librosa.onset.onset_strength(
        y=audio, sr=sr, hop_length=hop_length, aggregate="median"
    )

    # Frame duration in seconds
    frame_duration = (hop_length / sr) * 1000.0  # ms per frame

    tempo_changes: List[dict] = []
    window_frames = int(window_size_s / (hop_length / sr))

    if window_frames <= 0:
        # Window smaller than one hop frame: nothing measurable. Report no
        # changes instead of fabricating a default BPM (audit #30).
        return []

    # Overlap step; guard against a zero step for tiny windows, which would
    # raise ValueError in range() (audit #30).
    step = max(1, window_frames // 2)

    # Compute BPM for each window position
    prev_bpm = None
    change_threshold = 3.0  # BPM change threshold to register a new point

    for start_frame in range(0, len(onset_env) - window_frames, step):
        window = onset_env[start_frame : start_frame + window_frames]

        if np.all(window == 0):
            continue

        autocorr = _autocorr(window)
        if autocorr[0] == 0:
            continue
        autocorr = autocorr / autocorr[0]

        min_lag = int(sr * 60.0 / MAX_BPM / hop_length)
        max_lag = int(sr * 60.0 / MIN_BPM / hop_length)
        search_region = autocorr[min_lag : max_lag + 1]

        if len(search_region) == 0:
            continue

        best_lag = np.argmax(search_region) + min_lag
        seed_local = sr * 60.0 / (best_lag * hop_length)

        # Octave-error correction: score the octave relatives of the seed by
        # onset-peak grid capture and prefer the plausible 60–180 window
        # (windows with strong 8th/16th-note activity otherwise report 2×/4×
        # or ½ the down-beat tempo).
        local_bpm, _, _ = _resolve_octave(window, sr / hop_length, seed_local)

        # Time of this window center in seconds
        time_s = start_frame * hop_length / sr + (window_frames * hop_length / sr) / 2

        if prev_bpm is None or abs(local_bpm - prev_bpm) >= change_threshold:
            tempo_changes.append({
                "time_s": round(time_s, 3),
                "bpm": round(local_bpm, 2),
            })
            prev_bpm = local_bpm

    # Anchor the curve at t=0 with the *first measured* window's BPM (the
    # song's opening tempo). Never invent a default value when nothing was
    # measurable — an empty list is honest, a fabricated 120.0 is not
    # (audit #30).
    if tempo_changes and tempo_changes[0]["time_s"] > 0.1:
        tempo_changes.insert(0, {"time_s": 0.0, "bpm": tempo_changes[0]["bpm"]})

    return tempo_changes


# ─────────────────────── Beat Grid ──────────────────


def compute_beat_grid(
    audio: np.ndarray,
    sr: int = 48000,
    bpm: float = 120.0,
    hop_length: int = 512,
) -> dict:
    """Compute the beat grid (onset times and phase offset).

    ``onset_times_ms`` holds *actual detected note-onset times* in milliseconds
    (from onset detection, backtracked to sample precision). The field name is
    kept from the SDD §7.1 schema, but the values used to be beat-grid
    positions mislabeled as onsets — they are now genuine onsets.

    ``phase_offset_ms`` is the time of the first tracked beat in milliseconds.
    The detected global BPM is passed only as a *prior* (``start_bpm``), not
    forced, so the beat tracker can follow real tempo drift instead of being
    locked to a uniform grid at one tempo.

    Args:
        audio: Audio signal.
        sr: Sample rate.
        bpm: Prior BPM for the beat tracker's phase estimation.
        hop_length: Hop length for STFT.

    Returns:
        Dict with onset_times_ms list and phase_offset_ms.
    """
    # Real onsets (backtracked to sample indices, default units="samples").
    onset_frames = librosa.onset.onset_detect(
        y=audio,
        sr=sr,
        hop_length=hop_length,
        backtrack=True,
    )
    onset_times_ms = [int(frame * 1000.0 / sr) for frame in onset_frames]

    # Beat tracker with the detected BPM as a prior only (no forced bpm=),
    # so tempo drift can be reflected in the phase estimate.
    _, beat_frames = librosa.beat.beat_track(
        y=audio,
        sr=sr,
        hop_length=hop_length,
        start_bpm=bpm,
    )

    # Phase offset: time of first beat relative to start
    phase_offset_ms = int(beat_frames[0] * 1000.0 / sr) if len(beat_frames) > 0 else 0

    return {
        "onset_times_ms": onset_times_ms,
        "phase_offset_ms": phase_offset_ms,
    }


# ─────────────────────── Full Tempo Analysis ──────────────────


def analyze_tempo(
    audio: np.ndarray,
    sr: int = 48000,
) -> dict:
    """Run full tempo analysis (global + local + beat grid).

    Args:
        audio: Audio signal.
        sr: Sample rate.

    Returns:
        TempoInfo-compatible dict with all fields.
    """
    global_bpm, confidence = detect_global_bpm(audio, sr)
    tempo_changes = track_local_tempo(audio, sr)
    beat_grid = compute_beat_grid(audio, sr, bpm=global_bpm)

    return {
        "global_bpm": global_bpm,
        "bpm_confidence": confidence,
        "tempo_changes": tempo_changes,
        "beat_grid": beat_grid,
    }


# ─────────────────────── Tempo Visualization Data ──────────────────


def get_tempo_histogram(
    audio: np.ndarray,
    sr: int = 48000,
    bpm_range: Tuple[float, float] = (MIN_BPM, MAX_BPM),
    hop_length: int = 512,
) -> Tuple[np.ndarray, np.ndarray]:
    """Compute BPM histogram for visualization/debugging.

    Args:
        audio: Audio signal.
        sr: Sample rate.
        bpm_range: (min_bpm, max_bpm) range.
        hop_length: Hop length used for the onset envelope; must match the
            envelope's frame spacing or every BPM value is wrong (audit #30).

    Returns:
        Tuple of (bpm_values, autocorrelation values).
    """
    onset_env = librosa.onset.onset_strength(
        y=audio, sr=sr, aggregate="median", hop_length=hop_length,
    )
    autocorr = _autocorr(onset_env)

    if autocorr[0] == 0:
        return np.array([120.0]), np.array([1.0])

    # Start at lag 1: lag 0 divides by zero (infinite BPM) and was only kept
    # alive by the range mask filtering out the resulting inf/nan (audit #30).
    lags = np.arange(1, len(autocorr))
    bpm_values = sr * 60.0 / (lags * hop_length)

    mask = (bpm_values >= bpm_range[0]) & (bpm_values <= bpm_range[1])
    return bpm_values[mask], autocorr[1:][mask]
