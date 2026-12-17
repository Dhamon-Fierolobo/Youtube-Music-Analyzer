"""
Demo Song Synthesizer.

Generates a short, structured synth-pop song (intro / verse / chorus /
verse / chorus / outro) with a steady 120 BPM grid, a repeating
Dm – Bb – F – C chord progression, drums, bass, pads, a lead melody and a
"vocal-like" lead tone. The output is meant to be fed through the real
``MusicAnalysisPipeline`` for end-to-end demo runs (``--demo``).

The synthesis is deliberately simple (pure numpy) so it runs fast and
deterministically on any machine, while still producing section-level
contrasts (energy, density, instrumentation) that the segmenter, tempo
tracker, chord analyzer and instrument classifier can react to.
"""

from __future__ import annotations

from typing import Dict, List, Sequence, Tuple

import numpy as np

SAMPLE_RATE = 22050
BAR_S = 2.0          # 120 BPM, 4/4 → 4 beats × 0.5 s
CHORD_S = 4.0        # one chord per two bars
SECTION_S = 16.0     # each section: 8 bars

# ─────────────────────── Music Data ──────────────────────────

# Chord progression (MIDI note numbers), one chord per CHORD_S seconds:
# Dm → Bb → F → C (classic pop loop, sounds like D minor / F major).
PROGRESSION_MIDI: List[List[int]] = [
    [38, 41, 45],   # Dm: D3 F3 A3
    [34, 37, 41],   # Bb: Bb2 D3 F3
    [29, 33, 36],   # F:  F2 A2 C3
    [33, 36, 40],   # C:  C3 E3 G3
]

# D-minor pentatonic lead material (MIDI note numbers).
VERSE_LEAD = [62, 65, 69, 72, 69, 65, 62, 60, 62, 65, 69, 74, 72, 69, 65, 62]
CHORUS_LEAD = [69, 72, 76, 77, 76, 74, 72, 71, 72, 74, 76, 79, 77, 76, 74, 72]

SECTIONS: List[Tuple[str, float, float]] = [
    ("intro",    0.0,  SECTION_S),
    ("verse",    SECTION_S, 2 * SECTION_S),
    ("chorus",   2 * SECTION_S, 3 * SECTION_S),
    ("verse_2",  3 * SECTION_S, 4 * SECTION_S),
    ("chorus_2", 4 * SECTION_S, 5 * SECTION_S),
    ("outro",    5 * SECTION_S, 6 * SECTION_S),
]

TOTAL_S = SECTION_S * len(SECTIONS)


def _hz(midi: int) -> float:
    """MIDI note number → frequency in Hz (A4 = 440)."""
    return 440.0 * 2.0 ** ((midi - 69) / 12.0)


def _tone(freq: float, n: int, kind: str, detune_st: float = 0.0) -> np.ndarray:
    """Synthesize ``n`` samples of a periodic tone.

    Args:
        freq: Fundamental frequency in Hz.
        n: Number of samples.
        kind: "sine", "triangle", or "saw".
        detune_st: Optional detune in cents (for chorus/thickening).

    Returns:
        Float64 waveform array of length ``n`` (zero-centered).
    """
    if n <= 0:
        return np.zeros(0)
    t = np.arange(n) / SAMPLE_RATE
    f = freq * (2.0 ** (detune_st / 1200.0))
    phase = 2.0 * np.pi * f * t
    if kind == "sine":
        return np.sin(phase)
    if kind == "triangle":
        return 4.0 / np.pi * np.arcsin(np.sin(phase))
    if kind == "saw":
        return 2.0 * (t * f - np.floor(t * f + 0.5))
    raise ValueError(f"Unknown tone kind: {kind!r}")


def _env(n: int, attack: float, release: float) -> np.ndarray:
    """Linear attack/release envelope of length ``n`` samples."""
    a = max(1, int(attack * SAMPLE_RATE))
    r = max(1, int(release * SAMPLE_RATE))
    e = np.ones(n)
    if a > 1 and n > a:
        e[:a] = np.linspace(0.0, 1.0, a)
    if r > 1 and n > r:
        e[-r:] *= np.linspace(1.0, 0.0, r)
    return e


def _add(target: np.ndarray, sig: np.ndarray, start_s: float, gain: float) -> None:
    """Add ``sig`` into ``target`` starting at ``start_s`` (clipped to bounds)."""
    start = int(start_s * SAMPLE_RATE)
    end = min(start + len(sig), len(target))
    if start < 0 or start >= end or gain == 0.0:
        return
    target[start:end] += gain * sig[: end - start]


def _chord_midi_at(t: float) -> List[int]:
    """Chord sounding at time ``t`` (progression loops)."""
    idx = int(t // CHORD_S) % len(PROGRESSION_MIDI)
    return PROGRESSION_MIDI[idx]


# ─────────────────────── Layer Synths ──────────────────────────


def _pad_layer(
    total: np.ndarray,
    start_s: float,
    dur_s: float,
    gain: float,
    chord_s: float = CHORD_S,
) -> None:
    """Sustained detuned-saw pad following the chord progression.

    Args:
        chord_s: Seconds each chord is held (harmonic rhythm). Use a
            longer value (e.g. 8s) for calm intro/outro material.
    """
    n = int(dur_s * SAMPLE_RATE)
    buf = np.zeros(n)
    t = start_s
    while t < start_s + dur_s:
        midi = _chord_midi_at(t)
        seg_len = max(1, min(int(chord_s * SAMPLE_RATE), n - int((t - start_s) * SAMPLE_RATE)))
        seg = np.zeros(seg_len)
        for m in midi:
            f = _hz(m + 12)  # an octave up for body
            seg += _tone(f, seg_len, "saw", detune_st=-6.0)
            seg += _tone(f, seg_len, "saw", detune_st=+6.0)
        seg *= _env(seg_len, attack=0.8, release=0.6)
        _add(buf, seg, t - start_s, 1.0)
        t += chord_s
    _add(total, buf, start_s, gain)


def _bass_layer(total: np.ndarray, start_s: float, dur_s: float, gain: float) -> None:
    """Eighth-note root bass line (octave bounce on the 8th-note grid)."""
    step_s = 0.25  # eighth notes at 120 BPM
    t = start_s
    while t < start_s + dur_s:
        midi = _chord_midi_at(t)[0] + 12  # root an octave up from the pad voicing
        octave = 0.0 if int(round((t - start_s) / step_s)) % 2 == 0 else 12.0
        sig = _tone(_hz(midi + octave), int(step_s * 0.9 * SAMPLE_RATE), "saw")
        sig *= _env(len(sig), attack=0.01, release=0.05)
        _add(total, sig, t, gain)
        t += step_s


def _melody_layer(
    total: np.ndarray,
    start_s: float,
    dur_s: float,
    pattern: Sequence[int],
    gain: float,
    kind: str = "triangle",
    vibrato: bool = False,
) -> None:
    """Eighth-note lead melody from a MIDI pattern (loops)."""
    step_s = 0.25
    t = start_s
    i = 0
    while t < start_s + dur_s:
        midi = pattern[i % len(pattern)]
        n = int(step_s * 0.8 * SAMPLE_RATE)
        if vibrato:
            sig = _tone(_hz(midi), n, "sine")
            vib = _tone(_hz(midi + 30 / 100.0), n, "sine")  # ~0.3 semitone above
            mod = 0.5 + 0.5 * np.sin(2.0 * np.pi * 5.0 * np.arange(n) / SAMPLE_RATE)
            sig = (1.0 - mod) * sig + mod * vib
        else:
            sig = _tone(_hz(midi), n, kind)
        sig *= _env(n, attack=0.015, release=0.06)
        _add(total, sig, t, gain)
        t += step_s
        i += 1


def _arp_layer(total: np.ndarray, start_s: float, dur_s: float, gain: float) -> None:
    """Sixteenth-note arpeggio cycling through the current chord tones."""
    step_s = 0.125
    t = start_s
    i = 0
    while t < start_s + dur_s:
        chord = _chord_midi_at(t)
        midi = chord[i % len(chord)] + 24  # two octaves up
        sig = _tone(_hz(midi), int(step_s * 0.7 * SAMPLE_RATE), "triangle")
        sig *= _env(len(sig), attack=0.008, release=0.04)
        _add(total, sig, t, gain)
        t += step_s
        i += 1


def _kick(total: np.ndarray, when_s: float, gain: float) -> None:
    """Short pitch-sweep kick drum."""
    n = int(0.22 * SAMPLE_RATE)
    t = np.arange(n) / SAMPLE_RATE
    freq = 110.0 * np.exp(-t / 0.035) + 45.0
    sig = np.sin(2.0 * np.pi * np.cumsum(freq) / SAMPLE_RATE)
    sig *= np.exp(-t / 0.06)
    _add(total, sig, when_s, gain)


def _snare(total: np.ndarray, when_s: float, gain: float) -> None:
    """Noise-burst snare."""
    n = int(0.16 * SAMPLE_RATE)
    sig = np.random.default_rng(1000 + int(when_s * 1000)).standard_normal(n)
    sig *= np.exp(-np.arange(n) / (0.035 * SAMPLE_RATE))
    _add(total, sig, when_s, gain)


def _hat(total: np.ndarray, when_s: float, gain: float, open_hat: bool = False) -> None:
    """Short high noise burst (hi-hat)."""
    n = int((0.09 if open_hat else 0.04) * SAMPLE_RATE)
    sig = np.random.default_rng(2000 + int(when_s * 1000)).standard_normal(n)
    sig *= np.exp(-np.arange(n) / (0.012 * SAMPLE_RATE))
    _add(total, sig, when_s, gain * (1.4 if open_hat else 1.0))


def _drums(total: np.ndarray, start_s: float, dur_s: float, style: str) -> None:
    """Lay down a drum groove for the given section style.

    Args:
        total: Output buffer.
        start_s: Section start (seconds).
        dur_s: Section length (seconds).
        style: "soft" (intro/outro), "verse", or "chorus".
    """
    if style == "none":
        return
    beat_s = 0.5  # quarter note at 120 BPM
    if style == "soft":
        kicks = (0, 2)
        snares: Tuple[int, ...] = ()
        hats = (0, 0.5, 1, 1.5, 2, 2.5, 3, 3.5)
        k_gain, s_gain, h_gain = 0.35, 0.0, 0.10
    elif style == "verse":
        kicks = (0, 2)
        snares = (1, 3)
        hats = (0, 0.5, 1, 1.5, 2, 2.5, 3, 3.5)
        k_gain, s_gain, h_gain = 0.7, 0.45, 0.18
    else:  # chorus: four-on-the-floor + backbeat
        kicks = (0, 1, 2, 3)
        snares = (1, 3)
        hats = (0, 0.25, 0.5, 0.75, 1, 1.25, 1.5, 1.75,
                2, 2.25, 2.5, 2.75, 3, 3.25, 3.5, 3.75)
        k_gain, s_gain, h_gain = 0.8, 0.55, 0.22

    for bar in range(int(np.ceil(dur_s / BAR_S))):
        bar_start = start_s + bar * BAR_S
        for b in kicks:
            _kick(total, bar_start + b * beat_s, k_gain)
        for b in snares:
            _snare(total, bar_start + b * beat_s, s_gain)
        for h in hats:
            _hat(total, bar_start + h * beat_s, h_gain)


# ─────────────────────── Public API ──────────────────────────


def synthesize_demo_song() -> Tuple[np.ndarray, int, List[Dict[str, float]]]:
    """Synthesize the full demo song.

    Returns:
        Tuple of:
        - ``audio``: float64 mono signal, roughly normalized to [-0.9, 0.9].
        - ``sr``: sample rate (22050 Hz).
        - ``sections``: planned section list (label, start_s, end_s), for
          printing/comparison against the analyzer's detected sections.
    """
    n_total = int(TOTAL_S * SAMPLE_RATE)
    audio = np.zeros(n_total)

    for label, start_s, end_s in SECTIONS:
        dur_s = end_s - start_s
        if label in ("intro", "outro"):
            # Instrumental, drum-free bookends on a single sustained chord:
            # the clearest possible structural contrast against the drummed,
            # chord-moving verse/chorus body.
            _pad_layer(audio, start_s, dur_s, 0.34, chord_s=dur_s)
        elif label.startswith("verse"):
            # Quieter, sparser arrangement.
            _pad_layer(audio, start_s, dur_s, 0.20)
            _bass_layer(audio, start_s, dur_s, 0.36)
            _melody_layer(audio, start_s, dur_s, VERSE_LEAD, gain=0.24, kind="triangle")
            _melody_layer(audio, start_s, dur_s, VERSE_LEAD, gain=0.26,
                          kind="sine", vibrato=True)  # vocal-like lead
            _drums(audio, start_s, dur_s, "verse")
        else:  # chorus: fuller, louder, brighter
            _pad_layer(audio, start_s, dur_s, 0.36)
            _bass_layer(audio, start_s, dur_s, 0.56)
            _melody_layer(audio, start_s, dur_s, CHORUS_LEAD, gain=0.42, kind="saw")
            _melody_layer(audio, start_s, dur_s, CHORUS_LEAD, gain=0.44,
                          kind="sine", vibrato=True)  # vocal-like lead
            _melody_layer(audio, start_s, dur_s, [m + 12 for m in CHORUS_LEAD],
                          gain=0.22, kind="triangle")  # double-octave sparkle
            _drums(audio, start_s, dur_s, "chorus")

    # Gentle fade-in/out to avoid edge clicks
    fade = int(0.25 * SAMPLE_RATE)
    audio[:fade] *= np.linspace(0.0, 1.0, fade)
    audio[-fade:] *= np.linspace(1.0, 0.0, fade)

    peak = np.max(np.abs(audio))
    if peak > 0:
        audio *= 0.9 / peak

    sections = [
        {"label": label, "start_s": start_s, "end_s": end_s}
        for label, start_s, end_s in SECTIONS
    ]
    return audio, SAMPLE_RATE, sections


if __name__ == "__main__":
    # Quick self-test: synthesize and write a WAV for listening.
    import soundfile as sf

    a, sr, secs = synthesize_demo_song()
    out = "demo_song.wav"
    sf.write(out, a, sr)
    print(f"Wrote {out}: {len(a) / sr:.1f}s @ {sr} Hz")
    for s in secs:
        print(f"  {s['label']:9s} {s['start_s']:6.1f}s – {s['end_s']:6.1f}s")
