"""
Sound Signature Extractor Module (SDD §6.6, FR-2.8).

Produces a composite sound signature describing the timbral and textural identity
of the recording. Aggregates spectral, temporal, chromatic, and dynamic features
into a normalized descriptor vector.
"""

from __future__ import annotations

import numpy as np
from typing import Any, Dict, List, Optional, Tuple

import librosa


# ─────────────────────── Constants ──────────────────────────

DESCRIPTOR_VECTOR_SIZE = 24  # number of features in the final descriptor vector


# ─────────────────────── Timbre Extraction ──────────────────


def compute_overall_timbre(
    audio: np.ndarray,
    sr: int = 48000,
) -> Dict[str, float]:
    """Compute overall timbre descriptors (SDD §10.1).

    Args:
        audio: Audio signal.
        sr: Sample rate.

    Returns:
        Timbre dict with brightness, warmth, fullness, air, harshness, smoothness.
    """
    # Brightness: spectral centroid normalized to 0-1
    spectral_centroid = librosa.feature.spectral_centroid(y=audio, sr=sr)[0]
    mean_centroid = np.mean(spectral_centroid)
    brightness = float(np.clip((mean_centroid - 200) / 7800, 0.0, 1.0))

    # Warmth: inverse of spectral rolloff normalized to 0-1
    spectral_rolloff = librosa.feature.spectral_rolloff(
        y=audio, sr=sr, roll_percent=0.85
    )[0]
    mean_rolloff = np.mean(spectral_rolloff)
    warmth = float(np.clip(1.0 - (mean_rolloff - 2000) / 6000, 0.0, 1.0))

    # Fullness: spectral coverage ratio (energy in low + mid bands vs total)
    freqs = librosa.fft_frequencies(sr=sr, n_fft=2048)
    stft_energy = np.abs(librosa.stft(audio, n_fft=2048, hop_length=512)) ** 2

    low_mid_mask = (freqs >= 60) & (freqs <= 5000)
    fullness = float(np.clip(
        np.sum(stft_energy[low_mid_mask]) / max(np.sum(stft_energy), 1e-6),
        0.0, 1.0
    ))

    # Air: ultra-high frequency content (>12 kHz)
    high_mask = freqs > 12000
    air = float(np.clip(
        np.sum(stft_energy[high_mask]) / max(np.sum(stft_energy), 1e-6) * 5,
        0.0, 1.0
    ))

    # Harshness: mid-frequency harshness (2-5 kHz)
    harsh_mask = (freqs >= 2000) & (freqs <= 5000)
    total_energy = np.sum(stft_energy)
    harshness = float(np.clip(
        np.sum(stft_energy[harsh_mask]) / max(total_energy, 1e-6),
        0.0, 1.0
    ))

    # Smoothness: inverse of spectral flux standard deviation
    spectral_flux = librosa.onset.onset_strength(y=audio, sr=sr).ravel()
    smoothness = float(np.clip(
        1.0 - np.std(spectral_flux) / max(np.mean(spectral_flux), 1e-6),
        0.0, 1.0
    ))

    return {
        "brightness": round(brightness, 4),
        "warmth": round(warmth, 4),
        "fullness": round(fullness, 4),
        "air": round(air, 4),
        "harshness": round(harshness, 4),
        "smoothness": round(smoothness, 4),
    }


# ─────────────────────── Texture Extraction ──────────────────


def _stereo_width_level(side_ratio: float) -> str:
    """Map the mid/side energy ratio (side / (mid + side)) to a width level.

    A near-mono signal has almost no side energy; widely panned/decorrelated
    material pushes the ratio up. Thresholds are heuristic but calibrated so
    that all four ``SpatialWidth`` enum values are reachable.
    """
    if side_ratio < 0.05:
        return "narrow"
    elif side_ratio < 0.18:
        return "centered"
    elif side_ratio < 0.32:
        return "wide"
    else:
        return "very_wide"


def _mono_width_proxy_level(high_low_ratio: float) -> str:
    """Timbral proxy for spatial width on mono audio (low-confidence).

    Mono carries no stereo information; this only maps the high/low frequency
    energy ratio, which loosely correlates with perceived spaciousness.
    """
    if high_low_ratio > 1.5:
        return "wide"
    elif high_low_ratio < 0.7:
        return "narrow"
    else:
        return "centered"


def _depth_level(mean_centroid: float) -> str:
    """Map mean spectral centroid (Hz) to a depth level.

    Bands are chosen so that every ``DepthLevel`` enum value — including
    ``mid-back``, which the previous three-band mapping could never emit — is
    reachable.
    """
    if mean_centroid < 2500:
        return "forward"
    elif mean_centroid < 3200:
        return "mid-forward"
    elif mean_centroid < 3900:
        return "mid"
    elif mean_centroid < 4600:
        return "mid-back"
    else:
        return "back"


def compute_texture(
    audio: np.ndarray,
    sr: int = 48000,
) -> Dict[str, str]:
    """Compute texture descriptors (SDD §10.2).

    Args:
        audio: Audio signal.
        sr: Sample rate.

    Returns:
        Texture dict with density, layering, spatial_width, depth.
    """
    # Density: number of active spectral bands at any time
    stft = np.abs(librosa.stft(audio, n_fft=2048, hop_length=512)) ** 2
    threshold = np.percentile(stft.flatten(), 70)
    active_bands = np.mean(np.sum(stft > threshold, axis=1) > len(stft) * 0.3)

    if active_bands < 0.3:
        density = "sparse"
    elif active_bands < 0.6:
        density = "medium"
    elif active_bands < 0.85:
        density = "dense"
    else:
        density = "very_dense"

    # Layering: number of distinct spectral peaks over time.
    # Average over time *and* any channels so the spectrum is always 1-D
    # (multi-channel STFTs are 3-D: freq x time x channel).
    freqs = librosa.fft_frequencies(sr=sr, n_fft=2048)
    mean_spectrum = np.mean(stft, axis=tuple(range(1, stft.ndim)))

    # Count significant peaks in the spectrum
    from scipy.signal import find_peaks
    peaks, _ = find_peaks(mean_spectrum, height=np.max(mean_spectrum) * 0.3, distance=50)
    layering_count = len(peaks)

    if layering_count < 4:
        layering = "minimal"
    elif layering_count < 8:
        layering = "moderate"
    elif layering_count < 12:
        layering = "rich"
    else:
        layering = "complex"

    # Spatial width: measured from the stereo (mid/side) decomposition when
    # multi-channel audio is available. For mono input there is no stereo
    # information at all, so we fall back to a *timbral* proxy (high/low
    # frequency energy ratio) which only loosely correlates with perceived
    # width and must be treated as low-confidence metadata.
    if audio.ndim == 2 and audio.shape[0] >= 2:
        # librosa convention: 2-D audio is (channels, samples)
        left, right = audio[0], audio[1]
        mid_energy = float(np.mean((left + right) ** 2))
        side_energy = float(np.mean((left - right) ** 2))
        spatial_width = _stereo_width_level(side_energy / max(mid_energy + side_energy, 1e-12))
    else:
        mono = audio[0] if audio.ndim == 2 else audio
        stft_full = librosa.stft(mono, n_fft=4096, hop_length=512)
        freqs_full = librosa.fft_frequencies(sr=sr, n_fft=4096)
        low_freq = np.mean(np.abs(stft_full[freqs_full < 300]))
        high_freq = np.mean(np.abs(stft_full[freqs_full >= 3000]))
        spatial_width = _mono_width_proxy_level(high_freq / max(low_freq, 1e-6))

    # Depth: perceived distance based on high-frequency roll-off and reverb-like content
    spectral_centroid = librosa.feature.spectral_centroid(y=audio, sr=sr)[0]
    depth = _depth_level(float(np.mean(spectral_centroid)))

    return {
        "density": density,
        "layering": layering,
        "spatial_width": spatial_width,
        "depth": depth,
    }


# ─────────────────────── Dynamics Extraction ──────────────────


def _short_term_db(audio: np.ndarray, sr: int, window_s: float = 0.4) -> np.ndarray:
    """Short-term loudness envelope in dB (ref = full scale), one value per window."""
    frame = max(256, int(window_s * sr))
    rms = librosa.feature.rms(y=audio, frame_length=frame, hop_length=max(1, frame // 4))[0].ravel()
    return 20.0 * np.log10(rms + 1e-12)


def _k_weighted_lufs(audio: np.ndarray, sr: int) -> float:
    """Integrated loudness per ITU-R BS.1770 (K-weighted, gated), in LUFS.

    Approximates the standard with:
    * a RLB-style high-pass (2nd-order Butterworth at 38 Hz),
    * a +4 dB / ~1681 Hz high shelf implemented as a first-order bilinear-
      transform section (correct DC and high-frequency asymptotes; slightly
      gentler transition than the spec's second-order shelf),
    * BS.1770 gating: 400 ms blocks at 100 ms hop, absolute gate -70 LUFS,
      relative gate -10 LU below the absolutely-gated loudness.

    Args:
        audio: Mono audio signal (float samples).
        sr: Sample rate.

    Returns:
        Gated K-weighted integrated loudness in LUFS (-60.0 for silence).
    """
    from scipy.signal import butter, lfilter

    x = np.asarray(audio, dtype=np.float64).ravel()
    if x.size == 0 or float(np.max(np.abs(x))) <= 0.0:
        return -60.0

    # Stage 1: RLB-style high-pass at 38 Hz (2nd-order Butterworth).
    b_hp, a_hp = butter(2, min(38.0 / (sr / 2.0), 0.99), btype="high")
    x = lfilter(b_hp, a_hp, x)

    # Stage 2: +4 dB high shelf at ~1681 Hz via bilinear-transformed
    # first-order section H(s) = A (s + z) / (s + p), z = w0/sqrt(A),
    # p = w0*sqrt(A) so |H(0)| = 1 and |H(inf)| = A.
    shelf_gain_db = 4.0
    a_lin = 10.0 ** (shelf_gain_db / 20.0)
    w0 = 2.0 * np.pi * 1681.0
    two_over_t = 2.0 * sr  # bilinear prewarp constant (T = 1/sr)
    z = w0 / np.sqrt(a_lin)
    p = w0 * np.sqrt(a_lin)
    b_shelf = a_lin * np.array([two_over_t + z, -(two_over_t - z)])
    a_shelf = np.array([two_over_t + p, -(two_over_t - p)])
    x = lfilter(b_shelf / a_shelf[0], a_shelf / a_shelf[0], x)

    # Gated mean square over 400 ms blocks with 100 ms hop (75% overlap).
    block = int(0.4 * sr)
    hop = int(0.1 * sr)
    if x.size < block:
        return -60.0
    n_blocks = (x.size - block) // hop + 1
    ms = np.array([np.mean(x[i * hop: i * hop + block] ** 2) for i in range(n_blocks)])

    def _lufs(mean_sq: np.ndarray) -> float:
        return -0.691 + 10.0 * np.log10(np.maximum(mean_sq, 1e-20))

    # Absolute gate: -70 LUFS.
    keep = ms >= 10.0 ** ((-70.0 + 0.691) / 10.0)
    if not np.any(keep):
        return -60.0
    gated_lufs = _lufs(float(np.mean(ms[keep])))

    # Relative gate: -10 LU below the absolutely-gated loudness.
    keep_rel = keep & (ms >= 10.0 ** ((gated_lufs - 10.0 + 0.691) / 10.0))
    if not np.any(keep_rel):
        return float(np.clip(gated_lufs, -60.0, 0.0))

    loudness = _lufs(float(np.mean(ms[keep_rel])))
    return float(np.clip(loudness, -60.0, 10.0))


def compute_dynamics(
    audio: np.ndarray,
    sr: int = 48000,
    loudness_audio: Optional[np.ndarray] = None,
) -> Dict[str, Any]:
    """Compute dynamic characteristics (SDD §10.3).

    ``dynamic_range_db`` is the spread between the 95th and 5th percentile of
    the short-term loudness envelope (a loudness-range style measure), *not*
    the peak/RMS crest factor it used to report. ``loudness_lufs`` is a gated,
    K-weighted approximation of ITU-R BS.1770 integrated loudness.

    Args:
        audio: Audio signal (used for range/transient/envelope features).
        sr: Sample rate.
        loudness_audio: Optional pre-normalization copy of the signal used for
            the absolute LUFS measurement, so peak normalization done by the
            pipeline does not flatten the reported loudness. Defaults to
            ``audio``.

    Returns:
        Dynamics dict with dynamic_range_db, loudness_lufs, transient_sharpness, envelope.
    """
    # Dynamic range in dB: p95 - p5 of the short-term loudness envelope,
    # ignoring near-silent frames so trailing silence does not inflate it.
    env_db = _short_term_db(audio, sr)
    if env_db.size and float(np.max(env_db)) > -60.0:
        active = env_db[env_db > float(np.max(env_db)) - 60.0]
        dynamic_range_db = float(np.percentile(active, 95) - np.percentile(active, 5))
    else:
        dynamic_range_db = 10.0

    # Loudness in LUFS (gated K-weighted approximation of ITU-R BS.1770)
    loudness_lufs = _k_weighted_lufs(
        audio if loudness_audio is None else loudness_audio, sr
    )

    # Transient sharpness: ratio of onset energy to total energy
    spectral_flux = librosa.onset.onset_strength(y=audio, sr=sr).ravel()
    transient_sharpness = float(np.clip(
        np.std(spectral_flux) / max(np.mean(spectral_flux), 1e-6) * 0.5,
        0.0, 1.0
    ))

    # ADSR envelope estimation (time-domain RMS envelope in dB, ref=peak)
    frame = max(256, int(0.05 * sr))
    env = librosa.feature.rms(y=audio, frame_length=frame, hop_length=frame // 4)[0].ravel()
    peak = float(np.max(env)) if env.size else 0.0
    envelope = 20.0 * np.log10(env / peak + 1e-9) if peak > 0 else np.zeros(env.size)
    attack = "fast" if env.size and float(np.mean(envelope[:max(1, int(len(envelope) * 0.1))])) > -6 else "medium"
    decay = "moderate"
    sustain = "high" if np.mean(envelope[int(len(envelope) * 0.2):int(len(envelope) * 0.8)]) > -9 else "low"
    release = "medium"

    return {
        "dynamic_range_db": round(dynamic_range_db, 1),
        "loudness_lufs": round(loudness_lufs, 1),
        "transient_sharpness": round(transient_sharpness, 4),
        "envelope": {
            "attack": attack,
            "decay": decay,
            "sustain": sustain,
            "release": release,
        },
    }


# ─────────────────────── Production Style ──────────────────


def _reverb_amount_from_envelope(env_rel_db: np.ndarray) -> str:
    """Classify reverb amount from a peak-relative loudness envelope (dB).

    Reverb tails fill the gaps between notes, so the *smaller* the spread
    between loud and quiet frames, the wetter the mix. The p95-p10 gap is used
    instead of max/min so that near-zero samples cannot explode the metric.

    Args:
        env_rel_db: Loudness envelope in dB relative to its 95th percentile
            (values <= 0; more negative = quieter frames).

    Returns:
        One of "dry" / "moderate" / "wet" / "very_wet" (SDD §10.3 taxonomy).
    """
    gap_db = float(np.percentile(env_rel_db, 95) - np.percentile(env_rel_db, 10))
    if gap_db <= 12.0:
        return "very_wet"
    elif gap_db <= 27.0:
        return "wet"
    elif gap_db <= 45.0:
        return "moderate"
    else:
        return "dry"


def compute_production_style(
    audio: np.ndarray,
    sr: int = 48000,
) -> Dict[str, Any]:
    """Compute production style metadata (SDD §10.3).

    Args:
        audio: Audio signal.
        sr: Sample rate.

    Returns:
        ProductionStyle-compatible dict with era_tags, genre_families, mix_characteristics.
    """
    # Era detection based on spectral characteristics
    spectral_centroid = librosa.feature.spectral_centroid(y=audio, sr=sr)[0]
    mean_centroid = np.mean(spectral_centroid)

    # Compression estimation (ratio of RMS to peak)
    rms = np.sqrt(np.mean(audio ** 2))
    peak = np.max(np.abs(audio))
    compression_ratio = peak / max(rms, 1e-6)

    if compression_ratio > 8:
        compression_level = "heavy"
    elif compression_ratio > 5:
        compression_level = "medium-high"
    elif compression_ratio > 3.5:
        compression_level = "medium"
    else:
        compression_level = "light"

    # Reverb estimation from the loudness-envelope floor.
    # Rationale: reverb tails fill the gaps between notes, so a wetter mix has
    # a *higher* quiet-frame energy relative to its peaks (small p95-p10 gap),
    # while a dry recording shows deep dips toward silence. The previous
    # implementation used log(max/min) STFT ratios inside short windows, which
    # both exploded on near-zero bins and mapped high fluctuation to "wet" —
    # the opposite of what reverb does.
    env_db = _short_term_db(audio, sr, window_s=0.05)
    if env_db.size == 0 or float(np.max(env_db)) <= -60.0:
        reverb_amount = "moderate"  # neutral default for (near-)silent input
    else:
        peak_ref = float(np.percentile(env_db, 95))
        env_rel = env_db - peak_ref
        reverb_amount = _reverb_amount_from_envelope(env_rel)

    # Mix characteristics
    freqs = librosa.fft_frequencies(sr=sr, n_fft=2048)
    stft_mag = np.abs(librosa.stft(audio, n_fft=2048, hop_length=512))
    stft_energy = stft_mag ** 2

    bass_prominence = float(np.clip(
        np.sum(stft_energy[freqs < 150]) / max(np.sum(stft_energy), 1e-6) * 3,
        0.0, 1.0
    ))

    mid_presence = float(np.clip(
        np.sum(stft_energy[(freqs >= 200) & (freqs <= 4000)]) / max(np.sum(stft_energy), 1e-6) * 2,
        0.0, 1.0
    ))

    high_shelf_boost = float(np.clip(
        np.sum(stft_energy[freqs >= 8000]) / max(np.sum(stft_energy[(freqs >= 4000) & (freqs <= 12000)]), 1e-6),
        0.0, 1.0
    ))

    # Era tags based on spectral characteristics
    era_tags = _detect_era(mean_centroid, compression_ratio, reverb_amount)

    # Genre families (simplified heuristic-based detection)
    genre_families = _detect_genre_families(
        mean_centroid, bass_prominence, mid_presence, high_shelf_boost, compression_level
    )

    return {
        "era_tags": era_tags,
        "genre_families": genre_families,
        "mix_characteristics": {
            "bass_prominence": round(bass_prominence, 4),
            "mid_presence": round(mid_presence, 4),
            "high_shelf_boost": round(high_shelf_boost, 4),
            "reverb_amount": reverb_amount,
            "compression_level": compression_level,
        },
    }


# Allowed era tag values per SDD §10.3 (decade strings only). The primary
# tag is always one of these; an optional secondary descriptor tag (e.g.
# "modern") may follow, matching the canonical examples in §7.1.
VALID_ERA_TAGS = ("1960s", "1970s", "1980s", "1990s", "2000s", "2010s", "2020s")


def _detect_era(
    mean_centroid: float,
    compression_ratio: float,
    reverb_amount: str,
) -> List[str]:
    """Detect era tags from spectral characteristics (SDD §10.3).

    The primary tag is always a decade string from the SDD taxonomy
    ("1960s" .. "2020s"). Heuristic: modern productions are louder/denser
    (low peak-to-RMS ratio) and spectrally brighter, so the compression
    ratio maps monotonically onto a decade estimate; brightness nudges the
    estimate one decade newer. A secondary descriptor tag ("modern") is
    appended for bright, heavily compressed productions, mirroring the
    canonical §7.1 example ``["2010s", "modern"]``.

    Limitation: era cannot be determined reliably from audio alone; this is
    a coarse spectral proxy and should be treated as low-confidence metadata.

    Args:
        mean_centroid: Mean spectral centroid in Hz.
        compression_ratio: Peak-to-RMS ratio (higher = less compressed).
        reverb_amount: One of "dry" / "moderate" / "wet".

    Returns:
        Non-empty list of era tags, primary tag first.
    """
    # Map peak/RMS ratio onto an estimated decade. Loudness-war-era masters
    # have ratios near 3-4; heavily limited modern pop sits around 4-5;
    # older/warmer recordings exceed 6.
    if compression_ratio <= 3.5:
        decade = "2020s"
    elif compression_ratio <= 4.5:
        decade = "2010s"
    elif compression_ratio <= 5.5:
        decade = "2000s"
    elif compression_ratio <= 6.5:
        decade = "1990s"
    else:
        decade = "1980s"

    # Bright mixes skew newer; very warm/dark mixes with heavy reverb skew older.
    if mean_centroid > 3200 and decade != "2020s":
        idx = VALID_ERA_TAGS.index(decade)
        decade = VALID_ERA_TAGS[min(idx + 1, len(VALID_ERA_TAGS) - 1)]
    elif mean_centroid < 2200 and reverb_amount in ("wet", "very_wet") and decade != "1960s":
        idx = VALID_ERA_TAGS.index(decade)
        decade = VALID_ERA_TAGS[max(idx - 1, 0)]

    eras = [decade]

    # Secondary descriptor tag (allowed by the §7.1 canonical examples).
    if compression_ratio <= 4.5 and mean_centroid > 3000:
        eras.append("modern")

    return eras


def _detect_genre_families(
    mean_centroid: float,
    bass_prominence: float,
    mid_presence: float,
    high_shelf_boost: float,
    compression_level: str,
) -> List[str]:
    """Detect genre families from spectral characteristics."""
    genres = []

    # Pop indicators
    if 2500 < mean_centroid < 4000 and bass_prominence > 0.3:
        genres.append("pop")

    # Electronic indicators
    if high_shelf_boost > 0.6 and compression_level in ("heavy", "medium-high"):
        genres.append("electronic")

    # Rock indicators
    if mid_presence > 0.5 and bass_prominence > 0.4:
        genres.append("rock")

    # R&B indicators (canonical casing per SDD §10.3)
    if bass_prominence > 0.5 and mean_centroid < 3500:
        genres.append("R&B")

    return genres


# ─────────────────────── Descriptor Vector ──────────────────


def _descriptor_from_parts(
    timbre: Dict[str, float],
    texture: Dict[str, str],
    dynamics: Dict[str, Any],
    prod: Dict[str, Any],
) -> List[float]:
    """Assemble the descriptor vector from already-computed feature blocks.

    Shared by :func:`compute_descriptor_vector` and
    :func:`analyze_sound_signature` so the full analysis computes each
    feature block exactly once instead of recomputing timbre/texture/
    dynamics/production a second time for the vector (audit issue #27).

    Args:
        timbre: Output of :func:`compute_overall_timbre`.
        texture: Output of :func:`compute_texture`.
        dynamics: Output of :func:`compute_dynamics`.
        prod: Output of :func:`compute_production_style`.

    Returns:
        Normalized descriptor vector of length DESCRIPTOR_VECTOR_SIZE.
    """
    # 6 timbre features
    vector = [
        timbre["brightness"],
        timbre["warmth"],
        timbre["fullness"],
        timbre["air"],
        timbre["harshness"],
        timbre["smoothness"],
    ]

    # 4 texture features (normalized)
    density_map = {"sparse": 0.25, "medium": 0.5, "dense": 0.75, "very_dense": 1.0}
    vector.extend([
        density_map.get(texture["density"], 0.5),
        texture["layering"] in ("rich", "complex") and 1.0 or 0.5,
        texture["spatial_width"] in ("wide", "very_wide") and 1.0 or 0.5,
        texture["depth"] == "forward" and 1.0 or (texture["depth"] == "mid-forward" and 0.75 or 0.5),
    ])

    # 4 dynamics features
    vector.extend([
        min(dynamics["dynamic_range_db"] / 20, 1.0),
        min(abs(dynamics["loudness_lufs"]) / 15, 1.0),
        dynamics["transient_sharpness"],
        dynamics["envelope"]["attack"] == "fast" and 1.0 or 0.5,
    ])

    # 4 production features
    mix = prod["mix_characteristics"]
    vector.extend([
        mix["bass_prominence"],
        mix["mid_presence"],
        mix["high_shelf_boost"],
        1.0 if mix["reverb_amount"] in ("wet", "very_wet") else (0.5 if mix["reverb_amount"] == "dry" else 0.75),
    ])

    # Pad or trim to fixed size
    while len(vector) < DESCRIPTOR_VECTOR_SIZE:
        vector.append(0.5)
    vector = vector[:DESCRIPTOR_VECTOR_SIZE]

    return [round(v, 4) for v in vector]


def compute_descriptor_vector(
    audio: np.ndarray,
    sr: int = 48000,
    loudness_audio: Optional[np.ndarray] = None,
) -> List[float]:
    """Compute the full descriptor vector for sound signature (SDD §10).

    Aggregates all features into a single normalized vector.

    Args:
        audio: Audio signal.
        sr: Sample rate.

    Returns:
        Normalized descriptor vector of length DESCRIPTOR_VECTOR_SIZE.
    """
    return _descriptor_from_parts(
        compute_overall_timbre(audio, sr),
        compute_texture(audio, sr),
        compute_dynamics(audio, sr, loudness_audio=loudness_audio),
        compute_production_style(audio, sr),
    )


# ─────────────────────── Full Sound Signature Analysis ──────────────────


def analyze_sound_signature(
    audio: np.ndarray,
    sr: int = 48000,
    loudness_audio: Optional[np.ndarray] = None,
) -> dict:
    """Run full sound signature analysis.

    Args:
        audio: Audio signal.
        sr: Sample rate.
        loudness_audio: Optional pre-normalization copy of the signal used for
            the absolute LUFS measurement (see :func:`compute_dynamics`).

    Returns:
        SoundSignature-compatible dict with all fields.
    """
    # Each feature block is computed exactly once; the descriptor vector is
    # assembled from these same results (no second full extraction pass).
    overall_timbre = compute_overall_timbre(audio, sr)
    texture = compute_texture(audio, sr)
    dynamics = compute_dynamics(audio, sr, loudness_audio=loudness_audio)
    production_style = compute_production_style(audio, sr)
    descriptor_vector = _descriptor_from_parts(
        overall_timbre, texture, dynamics, production_style
    )

    return {
        "overall_timbre": overall_timbre,
        "texture": texture,
        "dynamics": dynamics,
        "production_style": production_style,
        "descriptor_vector": descriptor_vector,
    }
