"""
Output Generator Module (SDD §6.8, FR-3).

Assembles all analysis results into the final output document in multiple formats:
1. Canonical JSON (full schema)
2. Minimax Music 3 prompt string
3. ACE Step 1.5 compatible schema
4. Human-readable Markdown report
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

from .models import (
    AttackSpeed,
    CompressionLevel,
    DensityLevel,
    DepthLevel,
    GenderImpression,
    InstrumentFamily,
    OverallTimbre,
    ProductionStyle,
    ReverbAmount,
    Section,
    SoundSignature,
    SpatialWidth,
    Texture,
    TempoChange,
    TempoInfo,
    VocalContent,
    VocalPresence,
    VocalType,
    YouTubeMusicAnalysis,
)


def _as_dict(obj: Any) -> Dict[str, Any]:
    """Coerce a pydantic model, dict, or mapping into a plain dict.

    This lets the output generators work whether a field holds a pydantic
    model instance (the normal case after the pipeline) or a plain dict
    (when loaded from a partially-constructed object).
    """
    if isinstance(obj, dict):
        return obj
    if hasattr(obj, "model_dump"):
        try:
            return obj.model_dump()
        except Exception:  # pragma: no cover - defensive
            pass
    try:
        return dict(obj)
    except (TypeError, ValueError):
        return {}


def _chord_name(point: Any) -> str:
    """Extract the chord name from a ChordPoint model or dict."""
    d = _as_dict(point)
    return str(d.get("chord", ""))


# ─────────────────────── Output Generator ──────────────────


class OutputGenerator:
    """Generates all output formats from analysis results."""

    def __init__(self, analysis: YouTubeMusicAnalysis):
        self.analysis = analysis

    # ─────────────────────── Canonical JSON ──────────────────

    def generate_json(self) -> str:
        """Generate the full canonical JSON output (SDD §7.1)."""
        return self.analysis.to_json(indent=2)

    def generate_json_dict(self) -> Dict[str, Any]:
        """Generate the full canonical JSON as a dict."""
        # by_alias=True keeps dict output consistent with to_json()
        # (aliased fields use their schema names, e.g. "type" not "type_").
        return self.analysis.model_dump(by_alias=True)

    # ─────────────────────── Minimax Music 3 Prompt ──────────────────

    def generate_minimax_prompt(self) -> str:
        """Generate a natural-language prompt for Minimax Music 3 (SDD §7.2).

        The header follows the §7.2 template ``Create a [genre] track in
        [key] major at [BPM] BPM`` — the genre slot is filled from the first
        detected genre family when available.

        Truncation limits (undocumented before): chord progressions are
        limited to the first 5 sections and the tempo curve to the first 10
        change points, to keep the prompt within reasonable length.
        """
        parts = []

        # Sound signature (needed for the genre slot in the header)
        sig = self.analysis.sound_signature
        timbre = sig.overall_timbre
        texture = sig.texture
        prod = sig.production_style

        # Header line with [genre] slot per SDD §7.2 / Appendix C
        key_str = f"{self.analysis.key_and_chords.global_key.note} {self.analysis.key_and_chords.global_key.mode}"
        bpm = self.analysis.tempo.global_bpm
        genre_clause = f"{prod.genre_families[0]} " if prod.genre_families else ""
        parts.append(f"Create a {genre_clause}track in {key_str} at {bpm:.1f} BPM.")

        parts.append(
            f"\nSound signature: Brightness {timbre.brightness:.2f}, warmth {timbre.warmth:.2f}, "
            f"fullness {timbre.fullness:.2f}, air {timbre.air:.2f}. "
            f"{texture.density.value} density with {texture.layering} layering, "
            f"{texture.spatial_width.value} spatial width, {texture.depth.value} depth. "
        )

        if prod.era_tags:
            parts.append(f"Production style: {'/'.join(prod.era_tags)}. ")
        if prod.genre_families:
            parts.append(f"Genre families: {'/'.join(prod.genre_families)}. ")

        mix = prod.mix_characteristics
        parts.append(
            f"Bass prominence {mix.bass_prominence:.2f}, mid presence {mix.mid_presence:.2f}, "
            f"{mix.reverb_amount.value} reverb, {mix.compression_level.value} compression."
        )

        # Instrumentation
        if self.analysis.instruments:
            parts.append("\n\nInstrumentation:")
            for inst in self.analysis.instruments:
                t = inst.timbre
                presence = inst.presence
                role_str = ", ".join(inst.role) if inst.role else "texture"

                parts.append(
                    f"- {inst.name} ({inst.family.value}): brightness {t.brightness:.2f}, "
                    f"warmth {t.warmth:.2f}, attack {t.attack_speed.value}, "
                    f"sustain {t.sustain_level:.2f}, present from {presence.start_s}s to {presence.end_s}s, "
                    f"role: {role_str}."
                )

        # Vocals
        if self.analysis.vocal_content.profile.gender_impression:
            profile = self.analysis.vocal_content.profile
            gender = profile.gender_impression.value if isinstance(profile.gender_impression, GenderImpression) else str(profile.gender_impression)
            range_est = profile.range_estimate
            style_str = ", ".join(profile.style_tags[:3]) if profile.style_tags else "clear"

            parts.append(
                f"\n\nVocals: {gender} voice with {style_str} quality. "
                f"Range from {range_est.get('low_note', 'C3')} to {range_est.get('high_note', 'C5')}. "
                f"{profile.harmony_layers} harmony layers, vocal density {profile.vocal_density:.2f}."
            )

        # Structure
        if self.analysis.sections:
            parts.append("\n\nStructure:")
            for section in self.analysis.sections:
                label = section.label.lower()
                start_s = section.start_s
                end_s = section.end_s
                duration = section.duration_s

                if "intro" in label:
                    desc = f"{duration:.1f}s opening, establishes key and tempo."
                elif "verse" in label:
                    desc = f"Narrative section with advancing lyrics. Energy level {self._get_section_energy(label):.2f}."
                elif "chorus" in label:
                    desc = f"Main hook, highest energy. Vocal presence prominent."
                elif "bridge" in label:
                    desc = f"Contrasting section with different chord progression and texture."
                elif "outro" in label:
                    desc = f"Closing resolution, fades out or ends decisively."
                else:
                    desc = f"{duration:.1f}s section."

                parts.append(f"- {label} ({start_s:.1f}s – {end_s:.1f}s): {desc}")

        # Chord progressions
        if self.analysis.key_and_chords.chords:
            parts.append("\n\nChord progressions per section:")
            for chord_data in self.analysis.key_and_chords.chords[:5]:  # top 5 sections
                cd = _as_dict(chord_data)
                prog = cd.get("progression", [])
                if prog:
                    chord_names = " → ".join(_chord_name(c) for c in prog)
                    parts.append(
                        f"- {cd['section']} ({cd['start_s']:.1f}s – {cd['end_s']:.1f}s): {chord_names}"
                    )

        # Dynamics
        dyn = self.analysis.sound_signature.dynamics
        if isinstance(dyn, dict):
            dr_db = dyn.get("dynamic_range_db", 10.0)
            lufs = dyn.get("loudness_lufs", -9.0)
            parts.append(
                f"\n\nDynamics: Dynamic range {dr_db:.1f} dB, LUFS {lufs:.1f} dB."
            )

        return "\n".join(parts)

    def _get_section_energy(self, label: str) -> float:
        """Get energy level for a section by label."""
        for si in self.analysis.section_instrumentation:
            if si.section_label == label:
                return si.energy_level
        return 0.55

    # ─────────────────────── ACE Step 1.5 Schema ──────────────────

    def generate_ace_schema(self) -> Dict[str, Any]:
        """Generate ACE Step 1.5 compatible schema (SDD §7.3).

        Section entries use ``label``/``start_s``/``end_s`` keys, matching the
        SDD Appendix D mapping and the canonical §7.1 section schema.

        Truncation limits: ``tempo.curve`` is capped at the first 10 tempo
        change points and ``vocal.presence`` at the first 10 segments, to keep
        the schema compact.
        """
        schema: Dict[str, Any] = {}

        # Tempo
        schema["tempo"] = {
            "bpm": self.analysis.tempo.global_bpm,
            "curve": [
                {"time_s": tc.time_s, "bpm": tc.bpm}
                for tc in self.analysis.tempo.tempo_changes[:10]  # top 10 changes
            ],
        }

        # Key
        key = self.analysis.key_and_chords.global_key
        schema["key"] = {
            "signature": {
                "note": key.note,
                "mode": key.mode,
                "confidence": key.confidence,
            }
        }

        # Chords
        schema["chords"] = []
        for chord_data in self.analysis.key_and_chords.chords:
            cd = _as_dict(chord_data)
            for cp in cd.get("progression", []):
                cpd = _as_dict(cp)
                schema["chords"].append({
                    "section": cd.get("section", ""),
                    "time_s": cpd.get("time_s", 0.0),
                    "chord": cpd.get("chord", ""),
                })

        # Instruments
        schema["instruments"] = []
        for inst in self.analysis.instruments:
            schema["instruments"].append({
                "id": inst.id,
                "name": inst.name,
                "family": inst.family.value if isinstance(inst.family, InstrumentFamily) else str(inst.family),
                "timbre": {
                    "brightness": inst.timbre.brightness,
                    "warmth": inst.timbre.warmth,
                    "harshness": inst.timbre.harshness,
                    "attack_speed": inst.timbre.attack_speed.value if isinstance(inst.timbre.attack_speed, AttackSpeed) else str(inst.timbre.attack_speed),
                    "sustain_level": inst.timbre.sustain_level if hasattr(inst.timbre, 'sustain_level') else 0.5,
                },
                "role": inst.role,
            })

        # Sections (keys per SDD Appendix D: label/start_s/end_s)
        schema["sections"] = []
        for section in self.analysis.sections:
            schema["sections"].append({
                "label": section.label,
                "start_s": section.start_s,
                "end_s": section.end_s,
                "duration_s": section.duration_s,
            })

        # Sound signature
        sig = self.analysis.sound_signature
        if isinstance(sig, SoundSignature):
            schema["sound_signature"] = {
                "overall_timbre": {
                    "brightness": sig.overall_timbre.brightness,
                    "warmth": sig.overall_timbre.warmth,
                    "fullness": sig.overall_timbre.fullness,
                    "air": sig.overall_timbre.air,
                    "harshness": sig.overall_timbre.harshness,
                    "smoothness": sig.overall_timbre.smoothness,
                },
                "texture": {
                    "density": sig.texture.density.value if isinstance(sig.texture.density, DensityLevel) else str(sig.texture.density),
                    "layering": sig.texture.layering,
                    "spatial_width": sig.texture.spatial_width.value if isinstance(sig.texture.spatial_width, SpatialWidth) else str(sig.texture.spatial_width),
                    "depth": sig.texture.depth.value if isinstance(sig.texture.depth, DepthLevel) else str(sig.texture.depth),
                },
                "dynamics": sig.dynamics,
                "production_style": {
                    "era_tags": sig.production_style.era_tags,
                    "genre_families": sig.production_style.genre_families,
                    "mix_characteristics": sig.production_style.mix_characteristics.model_dump() if hasattr(sig.production_style.mix_characteristics, 'model_dump') else dict(sig.production_style.mix_characteristics),
                },
                "descriptor_vector": sig.descriptor_vector,
            }

        # Vocal content
        vc = self.analysis.vocal_content
        if isinstance(vc, VocalContent):
            schema["vocal"] = {
                "presence": [
                    {"start_s": vp.start_s, "end_s": vp.end_s, "type": vp.type_.value if hasattr(vp.type_, 'value') else str(vp.type_)}
                    for vp in vc.presence[:10]
                ],
                "profile": {
                    "gender_impression": vc.profile.gender_impression.value if isinstance(vc.profile.gender_impression, GenderImpression) else str(vc.profile.gender_impression),
                    "range_estimate": vc.profile.range_estimate,
                    "style_tags": vc.profile.style_tags,
                    "harmony_layers": vc.profile.harmony_layers,
                    "vocal_density": vc.profile.vocal_density,
                },
            }

        return schema

    # ─────────────────────── Markdown Report ──────────────────

    def generate_markdown_report(self) -> str:
        """Generate a human-readable Markdown analysis report."""
        lines = []

        # Title
        meta = self.analysis.metadata
        lines.append(f"# Music Analysis Report")
        lines.append(f"## {meta.title} by {meta.artist}")
        if meta.album:
            lines.append(f"**Album:** {meta.album}")
        if meta.release_year:
            lines.append(f"**Release Year:** {meta.release_year}")
        lines.append(f"**Duration:** {meta.duration_s:.1f}s")
        lines.append(f"**Analyzed at:** {meta.analyzed_at}")
        lines.append("")

        # Tempo
        tempo = self.analysis.tempo
        lines.append("## Tempo")
        lines.append(f"- **Global BPM:** {tempo.global_bpm:.2f} (confidence: {tempo.bpm_confidence:.2f})")
        if tempo.tempo_changes:
            lines.append("- **Tempo changes:**")
            for tc in tempo.tempo_changes[:5]:
                lines.append(f"  - {tc.time_s:.1f}s → {tc.bpm:.2f} BPM")
        lines.append("")

        # Key & Chords
        kc = self.analysis.key_and_chords
        key = kc.global_key
        lines.append("## Key & Chords")
        lines.append(f"- **Global Key:** {key.note} {key.mode} (confidence: {key.confidence:.2f})")
        if kc.chords:
            lines.append("- **Chord progressions:**")
            for chord_data in kc.chords[:5]:
                cd = _as_dict(chord_data)
                prog = cd.get("progression", [])
                chord_str = " → ".join(_chord_name(c) for c in prog) if prog else "N/A"
                lines.append(f"  - {cd['section']} ({cd['start_s']:.1f}s – {cd['end_s']:.1f}s): {chord_str}")
        lines.append("")

        # Instruments
        lines.append("## Instruments")
        if self.analysis.instruments:
            for inst in self.analysis.instruments:
                t = inst.timbre
                lines.append(f"### {inst.name} ({inst.family.value})")
                lines.append(f"- **Timbre:** brightness={t.brightness:.2f}, warmth={t.warmth:.2f}, harshness={t.harshness:.2f}")
                lines.append(f"- **Attack:** {t.attack_speed.value if isinstance(t.attack_speed, AttackSpeed) else t.attack_speed}, Sustain: {t.sustain_level:.2f}")
                lines.append(f"- **Presence:** {inst.presence.start_s}s – {inst.presence.end_s}s")
                lines.append(f"- **Role:** {', '.join(inst.role)}")
                lines.append("")
        else:
            lines.append("*No instruments detected.*")
            lines.append("")

        # Vocals
        vc = self.analysis.vocal_content
        if isinstance(vc, VocalContent):
            profile = vc.profile
            gender = profile.gender_impression.value if isinstance(profile.gender_impression, GenderImpression) else str(profile.gender_impression)
            range_est = profile.range_estimate
            lines.append("## Vocals")
            lines.append(f"- **Gender:** {gender}")
            lines.append(f"- **Range:** {range_est.get('low_note', 'C3')} – {range_est.get('high_note', 'C5')}")
            lines.append(f"- **Style tags:** {', '.join(profile.style_tags)}")
            lines.append(f"- **Harmony layers:** {profile.harmony_layers}")
            lines.append(f"- **Vocal density:** {profile.vocal_density:.2f}")
            if vc.presence:
                lines.append("- **Presence timeline:**")
                for vp in vc.presence[:5]:
                    vtype = vp.type_.value if hasattr(vp.type_, 'value') else str(vp.type_)
                    lines.append(f"  - {vp.start_s:.1f}s – {vp.end_s:.1f}s ({vtype})")
            lines.append("")

        # Sound Signature
        sig = self.analysis.sound_signature
        if isinstance(sig, SoundSignature):
            t = sig.overall_timbre
            tx = sig.texture
            dyn = sig.dynamics
            ps = sig.production_style

            lines.append("## Sound Signature")
            lines.append("### Timbre")
            lines.append(f"- Brightness: {t.brightness:.2f} | Warmth: {t.warmth:.2f} | Fullness: {t.fullness:.2f}")
            lines.append(f"- Air: {t.air:.2f} | Harshness: {t.harshness:.2f} | Smoothness: {t.smoothness:.2f}")

            lines.append("### Texture")
            lines.append(f"- Density: {tx.density.value if isinstance(tx.density, DensityLevel) else tx.density}")
            lines.append(f"- Layering: {tx.layering} | Spatial width: {tx.spatial_width.value if isinstance(tx.spatial_width, SpatialWidth) else tx.spatial_width}")
            lines.append(f"- Depth: {tx.depth.value if isinstance(tx.depth, DepthLevel) else tx.depth}")

            lines.append("### Dynamics")
            if isinstance(dyn, dict):
                lines.append(f"- Dynamic range: {dyn.get('dynamic_range_db', 'N/A')} dB")
                lines.append(f"- Loudness: {dyn.get('loudness_lufs', 'N/A')} LUFS")

            lines.append("### Production Style")
            if isinstance(ps, ProductionStyle):
                lines.append(f"- Era: {'/'.join(ps.era_tags)}")
                lines.append(f"- Genre families: {'/'.join(ps.genre_families)}")
                mix = ps.mix_characteristics
                if hasattr(mix, 'model_dump'):
                    md = mix.model_dump()
                else:
                    md = dict(mix)
                lines.append(f"- Bass prominence: {md.get('bass_prominence', 'N/A')} | Mid presence: {md.get('mid_presence', 'N/A')}")
            lines.append("")

        # Sections
        if self.analysis.sections:
            lines.append("## Song Structure")
            lines.append("| Section | Start (s) | End (s) | Duration (s) |")
            lines.append("|---------|-----------|---------|--------------|")
            for section in self.analysis.sections:
                lines.append(
                    f"| {section.label} | {section.start_s:.1f} | {section.end_s:.1f} | {section.duration_s:.1f} |"
                )
            lines.append("")

        return "\n".join(lines)


# ─────────────────────── Convenience Functions ──────────────────


def generate_all_outputs(analysis: YouTubeMusicAnalysis) -> Dict[str, Any]:
    """Generate all output formats at once.

    Args:
        analysis: The analyzed song data.

    Returns:
        Dict with keys: json (str), minimax_prompt (str), ace_schema (dict), markdown_report (str).
    """
    gen = OutputGenerator(analysis)

    return {
        "json": gen.generate_json(),
        "minimax_prompt": gen.generate_minimax_prompt(),
        "ace_schema": gen.generate_ace_schema(),
        "markdown_report": gen.generate_markdown_report(),
    }


# Maps CLI/output-format names to the artifacts they select.
FORMAT_ARTIFACTS = {
    "json": ("json",),
    "minimax": ("minimax_prompt",),
    "ace": ("ace_schema",),
    "report": ("markdown_report",),
}


def save_outputs(
    analysis: YouTubeMusicAnalysis,
    output_dir: str = ".",
    prefix: str = "analysis",
    formats: "str | List[str]" = "all",
) -> Dict[str, str]:
    """Save selected outputs to files.

    Args:
        analysis: The analyzed song data.
        output_dir: Directory to save files in.
        prefix: Filename prefix.
        formats: "all", or a format name / list of names selecting which
            artifacts to write. Valid names: "json", "minimax", "ace",
            "report" (see FORMAT_ARTIFACTS).

    Returns:
        Dict of artifact key → saved path, for the selected formats only.

    Raises:
        ValueError: If an unknown format name is given.
    """
    import os

    # Create the target directory (including any per-video subfolder) so
    # callers don't have to pre-create it.
    os.makedirs(output_dir, exist_ok=True)

    if isinstance(formats, str):
        selected = {formats}
    else:
        selected = set(formats)

    if "all" in selected:
        # Union of all artifact keys across every format.
        wanted = {
            artifact
            for artifacts in FORMAT_ARTIFACTS.values()
            for artifact in artifacts
        }
    else:
        unknown = selected - set(FORMAT_ARTIFACTS)
        if unknown:
            raise ValueError(
                f"Unknown output format(s): {sorted(unknown)}. "
                f"Valid: 'all' or any of {sorted(FORMAT_ARTIFACTS)}."
            )
        wanted = {
            artifact
            for fmt in selected
            for artifact in FORMAT_ARTIFACTS[fmt]
        }

    outputs = generate_all_outputs(analysis)
    saved = {}

    if "json" in wanted:
        json_path = os.path.join(output_dir, f"{prefix}_output.json")
        with open(json_path, "w", encoding="utf-8") as f:
            f.write(outputs["json"])
        saved["json"] = json_path

    if "minimax_prompt" in wanted:
        prompt_path = os.path.join(output_dir, f"{prefix}_minimax_prompt.txt")
        with open(prompt_path, "w", encoding="utf-8") as f:
            f.write(outputs["minimax_prompt"])
        saved["minimax_prompt"] = prompt_path

    if "ace_schema" in wanted:
        ace_path = os.path.join(output_dir, f"{prefix}_ace_schema.json")
        with open(ace_path, "w", encoding="utf-8") as f:
            json.dump(outputs["ace_schema"], f, indent=2)
        saved["ace_schema"] = ace_path

    if "markdown_report" in wanted:
        md_path = os.path.join(output_dir, f"{prefix}_report.md")
        with open(md_path, "w", encoding="utf-8") as f:
            f.write(outputs["markdown_report"])
        saved["markdown_report"] = md_path

    return saved


def load_analysis_from_json(json_str: str) -> YouTubeMusicAnalysis:
    """Load analysis from a JSON string.

    Args:
        json_str: JSON string of the analysis output.

    Returns:
        Parsed YouTubeMusicAnalysis object.
    """
    data = json.loads(json_str)
    return YouTubeMusicAnalysis.from_dict(data)


def load_analysis_from_file(path: str) -> YouTubeMusicAnalysis:
    """Load analysis from a JSON file.

    Args:
        path: Path to the JSON file.

    Returns:
        Parsed YouTubeMusicAnalysis object.
    """
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    return YouTubeMusicAnalysis.from_dict(data)
