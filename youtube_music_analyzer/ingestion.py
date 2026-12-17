"""
Ingestion Module (SDD §6.1).

Fetches audio from YouTube URLs, decodes to standard WAV format,
and extracts metadata. Implements FR-1 requirements.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import subprocess
import tempfile
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import soundfile as sf


# ─────────────────────── Constants ──────────────────────────

DEFAULT_SAMPLE_RATE = 48000
DEFAULT_CHANNELS = 1  # mono for analysis
WAV_BIT_DEPTH = "PCM_24"
# ffmpeg codec matching WAV_BIT_DEPTH (soundfile subtype -> libavcodec name).
_WAV_CODEC_BY_BIT_DEPTH = {"PCM_16": "pcm_s16le", "PCM_24": "pcm_s24le", "PCM_32": "pcm_s32le"}
CACHE_DIR = Path(tempfile.gettempdir()) / "youtube_music_analyzer" / "cache"


# ─────────────────────── YouTube Metadata ──────────────────


def extract_youtube_metadata(url: str) -> Dict[str, Any]:
    """Extract metadata from a YouTube URL using yt-dlp.

    Returns dict with keys: title, artist, album, release_year, duration_s, genre_tags.
    """
    cmd = [
        "yt-dlp",
        "--dump-json",
        "--no-download",
        "--skip-download",
        url,
    ]
    try:
        result = subprocess.run(cmd, capture_output=True, text=True, timeout=30)
        if result.returncode != 0:
            # Fallback: return minimal metadata
            return _minimal_metadata(url)

        data = json.loads(result.stdout)

        raw_title = data.get("title") or "Unknown"
        # Artist resolution order: native/embedded artist tag, then the
        # "Artist - Title" convention parsed from the video title, then the
        # channel name as a last resort (channels are usually not artists).
        parsed_artist, _ = _parse_artist_title(raw_title)
        artist = (
            data.get("artist")
            or parsed_artist
            or data.get("channel")
            or "Unknown Artist"
        )
        # Album: prefer the embedded album tag over playlist/uploader guesses.
        album = data.get("album") or data.get("playlist_title") or data.get("uploader") or None

        meta: Dict[str, Any] = {
            "title": raw_title,
            "artist": artist,
            "album": album,
            "release_year": _extract_year(data),
            "duration_s": float(data.get("duration", 0)),
            "genre_tags": _collect_genre_tags(data),
        }
        return meta

    except (subprocess.TimeoutExpired, json.JSONDecodeError, KeyError):
        return _minimal_metadata(url)


# Matches the common "Artist - Title" / "Artist – Title" video-title convention.
_ARTIST_TITLE_RE = re.compile(r"^\s*(.{2,60}?)\s+[-\u2013\u2014]\s+(\S.{1,})\s*$")


def _parse_artist_title(title: str) -> Tuple[Optional[str], Optional[str]]:
    """Parse an "Artist - Title" style video title (heuristic).

    Returns ``(artist, title)`` or ``(None, None)`` when the title does not
    follow the convention. Rejects obvious false positives such as track
    numbers and side markers.
    """
    m = _ARTIST_TITLE_RE.match(title or "")
    if not m:
        return None, None
    artist, rest = m.group(1).strip(), m.group(2).strip()
    if re.match(r"^(track|side|vol\.?|pt\.?)\b", artist.lower()) or artist.isdigit():
        return None, None
    return (artist or None), (rest or None)


def _collect_genre_tags(data: Dict[str, Any]) -> List[str]:
    """Collect genre tags from yt-dlp metadata (native genre fields + tags)."""
    tags: List[str] = []
    for value in (data.get("genre"), *(data.get("genres") or [])):
        if isinstance(value, str) and value.strip():
            tags.append(value.strip())
    for t in (data.get("tags") or []):
        if isinstance(t, str) and t.strip():
            tags.append(t.strip())
    # Deduplicate preserving order, cap at 10.
    seen = set()
    result: List[str] = []
    for tag in tags:
        key = tag.lower()
        if key not in seen:
            seen.add(key)
            result.append(tag)
        if len(result) >= 10:
            break
    return result


def _extract_year(data: Dict[str, Any]) -> Optional[int]:
    """Try to extract release year from YouTube metadata."""
    # Try upload_date field (format: YYYYMMDD)
    upload_date = data.get("upload_date")
    if upload_date and len(upload_date) >= 4:
        try:
            return int(upload_date[:4])
        except ValueError:
            pass

    # Try release_year directly
    year = data.get("release_year") or data.get("year")
    if year:
        try:
            return int(year)
        except (ValueError, TypeError):
            pass

    # Try from description text
    description = str(data.get("description", ""))
    for word in description.split():
        if word.isdigit() and 1950 <= int(word) <= 2030:
            return int(word)

    return None


def _minimal_metadata(url: str) -> Dict[str, Any]:
    """Return minimal metadata when yt-dlp fails."""
    return {
        "title": "Unknown",
        "artist": "Unknown Artist",
        "album": None,
        "release_year": None,
        "duration_s": 0.0,
        "genre_tags": [],
    }


# ─────────────────────── Audio Download ──────────────────


def fetch_audio(
    url: str,
    cache_dir: Optional[Path] = None,
    sample_rate: int = DEFAULT_SAMPLE_RATE,
    channels: int = DEFAULT_CHANNELS,
) -> Tuple[Path, Dict[str, Any]]:
    """Fetch highest-quality audio from a YouTube URL.

    Implements FR-1.1 through FR-1.5.

    Args:
        url: YouTube video or audio-only URL.
        cache_dir: Directory for cached downloads. Defaults to CACHE_DIR.
        sample_rate: Target sample rate for output WAV.
        channels: Number of output channels (1=mono, 2=stereo).

    Returns:
        Tuple of (WAV file path, metadata dict).
    """
    cache_dir = cache_dir or CACHE_DIR
    cache_dir.mkdir(parents=True, exist_ok=True)

    # Compute cache key from URL + options
    cache_key = _compute_cache_key(url, sample_rate, channels)
    cached_path = cache_dir / f"{cache_key}.wav"

    # Check L1/L2 cache
    if cached_path.exists():
        metadata = extract_youtube_metadata(url)
        return cached_path, metadata

    # Download audio stream using yt-dlp
    temp_wav = _download_audio_stream(url, sample_rate, channels)

    # Save to cache
    temp_wav.rename(cached_path)

    # Extract and attach metadata
    metadata = extract_youtube_metadata(url)
    return cached_path, metadata


def _compute_cache_key(url: str, sample_rate: int, channels: int) -> str:
    """Compute SHA-256 hash of URL + options for cache key."""
    key_str = f"{url}|{sample_rate}|{channels}"
    return hashlib.sha256(key_str.encode()).hexdigest()[:16]


def _download_audio_stream(
    url: str,
    sample_rate: int = DEFAULT_SAMPLE_RATE,
    channels: int = DEFAULT_CHANNELS,
) -> Path:
    """Download audio from YouTube and convert to WAV.

    Uses yt-dlp to select best audio stream, then ffmpeg for conversion.

    Downloads land in a *unique* per-run temp directory (audit #28): fixed
    filenames like ``audio.%(ext)s`` in a shared directory let concurrent runs
    overwrite each other and let stale files from previous crashed runs be
    picked up by the candidate scan. Intermediate files are removed once the
    final WAV is produced; on failure the whole staging dir is cleaned up.
    """
    temp_dir = Path(tempfile.mkdtemp(prefix="yma_download_"))
    result_path: Optional[Path] = None
    try:
        # Step 1: Download best audio stream with yt-dlp
        output_template = str(temp_dir / "audio.%(ext)s")
        cmd = [
            "yt-dlp",
            "-x",                    # extract audio only
            "--audio-format", "wav",  # convert to WAV
            "--audio-quality", "0",   # best quality
            "--output", output_template,
            "--no-playlist",          # single video
            url,
        ]

        result = subprocess.run(cmd, capture_output=True, text=True, timeout=120)
        if result.returncode != 0:
            # Try fallback: download as m4a then convert
            result_path = _download_fallback(url, temp_dir, sample_rate, channels)
        else:
            # Find the downloaded file (only files from *this* run exist here)
            for ext in ["wav", "m4a", "webm"]:
                candidate = temp_dir / f"audio.{ext}"
                if candidate.exists():
                    if ext != "wav":
                        result_path = _convert_to_wav(candidate, sample_rate, channels)
                    else:
                        result_path = candidate
                    break

        if result_path is None:
            raise RuntimeError("Failed to download audio from YouTube")
        return result_path
    finally:
        # Remove every staging file except the one being returned (audit #28).
        for leftover in temp_dir.iterdir():
            if leftover != result_path:
                try:
                    leftover.unlink()
                except OSError:  # pragma: no cover - best-effort cleanup
                    pass


def _download_fallback(
    url: str,
    temp_dir: Path,
    sample_rate: int = DEFAULT_SAMPLE_RATE,
    channels: int = DEFAULT_CHANNELS,
) -> Path:
    """Fallback download method using yt-dlp + ffmpeg.

    Checks yt-dlp's exit code before scanning for output (audit #28): the old
    version ignored failures and could then convert a stale or missing file.
    """
    # Download as m4a first
    cmd = [
        "yt-dlp",
        "-f", "bestaudio/best",
        "--output", str(temp_dir / "fallback.%(ext)s"),
        "--no-playlist",          # single video (audit #28)
        url,
    ]
    result = subprocess.run(cmd, capture_output=True, text=True, timeout=120)
    if result.returncode != 0:
        raise RuntimeError(
            f"yt-dlp fallback download failed: {result.stderr[:200]}"
        )

    # Find and convert
    for ext in ["m4a", "webm", "mp3"]:
        candidate = temp_dir / f"fallback.{ext}"
        if candidate.exists():
            return _convert_to_wav(candidate, sample_rate, channels)

    raise RuntimeError("Fallback download failed")


def _convert_to_wav(
    input_path: Path,
    sample_rate: int = DEFAULT_SAMPLE_RATE,
    channels: int = DEFAULT_CHANNELS,
) -> Path:
    """Convert any audio file to WAV using ffmpeg."""
    output_path = input_path.with_suffix(".wav")

    cmd = [
        "ffmpeg",
        "-y",                    # overwrite output
        "-i", str(input_path),
        "-ar", str(sample_rate),  # sample rate
        "-ac", str(channels),     # channels
        # Bit depth driven by the WAV_BIT_DEPTH constant (audit #30: it was
        # previously declared but unused while the codec was hardcoded).
        "-c:a", _WAV_CODEC_BY_BIT_DEPTH.get(WAV_BIT_DEPTH, "pcm_s24le"),
        str(output_path),
    ]

    result = subprocess.run(cmd, capture_output=True, text=True, timeout=60)
    if result.returncode != 0:
        raise RuntimeError(f"ffmpeg conversion failed: {result.stderr[:200]}")

    return output_path


# ─────────────────────── Audio Loading ──────────────────


def load_audio(
    wav_path: Path,
    sample_rate: Optional[int] = None,
) -> Tuple[np.ndarray, int]:
    """Load a WAV file into a numpy array.

    Args:
        wav_path: Path to the WAV file.
        sample_rate: Target sample rate (None for original).

    Returns:
        Tuple of (audio_array, actual_sample_rate).
    """
    audio, sr = sf.read(
        str(wav_path),
        dtype="float32",
        always_2d=False,  # return 1D for mono
    )

    # soundfile returns (samples, channels) for multichannel files; librosa's
    # convention is (channels, samples). Transpose so downstream STFT/feature
    # code sees the layout it expects instead of silently mis-reading a stereo
    # file as twice-as-long mono (audit #29).
    if getattr(audio, "ndim", 1) == 2:
        audio = np.ascontiguousarray(audio.T)

    if sample_rate and sr != sample_rate:
        # librosa.resample uses proper anti-alias filtering; scipy.signal.
        # resample assumes whole-signal periodicity (FFT method) and produces
        # edge artifacts on real music (audit #29).
        import librosa

        if audio.ndim == 1:
            audio = librosa.resample(audio, orig_sr=sr, target_sr=sample_rate)
        else:
            audio = np.stack([
                librosa.resample(ch, orig_sr=sr, target_sr=sample_rate)
                for ch in audio
            ])
        sr = sample_rate

    return audio, sr


def normalize_audio(audio: np.ndarray) -> np.ndarray:
    """Normalize peak amplitude to -0.1 dBFS (SDD §6.1)."""
    peak = np.max(np.abs(audio))
    if peak > 0:
        audio = audio / peak * 0.988  # -0.1 dBFS ≈ 0.988 linear
    return audio


# ─────────────────────── Audio Validation ──────────────────


def _subtype_bit_depth(subtype: str) -> int:
    """Best-effort bit depth from a soundfile subtype string.

    ``SoundFileInfo.bits_per_sample`` was removed in soundfile >= 0.13;
    the subtype (e.g. ``PCM_24``, ``FLOAT``, ``DOUBLE``) is the supported
    replacement. Returns 0 when the depth cannot be determined.
    """
    match = re.search(r"(\d+)", subtype or "")
    if match:
        return int(match.group(1))
    upper = (subtype or "").upper()
    if upper.startswith("FLOAT") or upper == "PCM_F":
        return 32
    if upper == "DOUBLE" or upper == "PCM_D":
        return 64
    return 0


def validate_audio(wav_path: Path) -> Dict[str, Any]:
    """Validate a WAV file and return quality metrics."""
    info = sf.info(str(wav_path))

    # Check for silence
    audio, sr = load_audio(wav_path)
    rms = np.sqrt(np.mean(audio ** 2))
    # Cast to a plain Python bool: comparisons on numpy scalars yield
    # np.bool_, which fails `is True`/`is False` checks and JSON serialization.
    is_silent = bool(rms < 1e-6)

    # Estimate duration
    duration_s = len(audio) / sr if sr > 0 else info.duration

    return {
        "file_size_bytes": wav_path.stat().st_size,
        "sample_rate": info.samplerate,
        "channels": info.channels,
        "duration_s": round(duration_s, 3),
        "bit_depth": _subtype_bit_depth(getattr(info, "subtype", "")),
        "rms_level": round(rms, 6),
        "is_silent": is_silent,
        "format": info.format,
    }


# ─────────────────────── Batch Processing ──────────────────


def fetch_batch(
    urls: List[str],
    cache_dir: Optional[Path] = None,
) -> List[Tuple[Path, Dict[str, Any]]]:
    """Fetch audio for multiple URLs (FR-1.4).

    Args:
        urls: List of YouTube URLs.
        cache_dir: Cache directory.

    Returns:
        List of (WAV path, metadata) tuples.
    """
    results = []
    for url in urls:
        try:
            wav_path, meta = fetch_audio(url, cache_dir=cache_dir)
            results.append((wav_path, meta))
        except Exception as e:
            # Return minimal result on error
            results.append((Path(""), {"title": "Error", "artist": str(e)}))
    return results
