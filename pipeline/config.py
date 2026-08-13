"""Language matrix, runtime configuration, and the startup assertions.

Three code systems are in play and they disagree; every code is stored
explicitly and nothing is inferred at runtime. See CONTEXT.md for what each
kind of code means.

The matrix lives in code rather than config.toml because I9 asserts against it
at startup, and because ``register`` participates in the translation prompt and
therefore in every cache key -- changing it must be a deliberate edit with a
``prompt_version`` bump, not a config tweak.
"""

from __future__ import annotations

import os
import tomllib
from dataclasses import dataclass
from pathlib import Path

from pipeline.cue_layout import PROFILES, profile_for

__all__ = [
    "Language",
    "SOURCE",
    "TARGETS",
    "ALL_LANGS",
    "PROMPT_VERSION",
    "Settings",
    "assert_profiles_resolve",
    "load_env",
    "load_settings",
    "lang_by_internal",
]

# Bump on any change to a register note, the prompt template, or the context
# window. Participates in cache_key, so a bump invalidates cleanly and globally.
PROMPT_VERSION = "p1"


# --------------------------------------------------------------------------- #
# Language matrix
# --------------------------------------------------------------------------- #


@dataclass(frozen=True)
class Language:
    """One row of the language matrix.

    internal:    the pipeline's own identifier; primary key everywhere inside.
    prompt_name: how the language and variant are *named* to the model. Never a
                 code -- the model needs the script and region spelled out.
    yt_tag:      the tag YouTube expects; used for output filenames only.
    layout_code: key into cue_layout.PROFILES. Must resolve exactly (I9).
    endonym:     the language's own name, for reports.
    register:    how this language addresses an assembly of comrades. The
                 highest-leverage editorial line in the whole prompt -- most of
                 these languages force a formality decision English does not.
    """

    internal: str
    prompt_name: str
    yt_tag: str
    layout_code: str
    endonym: str
    register: str


# EDITORIAL: the `register` notes below are a starting point and should be
# confirmed against the organisation's own conventions in each language. The
# German one in particular is the classic error -- a political address to
# comrades takes `ihr`, never `Sie`, and getting it wrong makes an entire talk
# read as though it were addressed to strangers.

SOURCE = Language(
    internal="en",
    prompt_name="English",
    yt_tag="en",
    layout_code="en",
    endonym="English",
    # The English track is mostly passthrough -- the talk is in English. But the
    # Spanish contributions are translated INTO English here, so this is a live
    # instruction to the model, not a note.
    register="Address the audience as 'comrades'. Plain spoken English, "
             "matching the register of a political address to a meeting.",
)

TARGETS: tuple[Language, ...] = (
    Language(
        "es", "Spanish (neutral, not region-specific)", "es", "es", "Español",
        "Address the audience as 'camaradas'. Use second-person plural 'ustedes', "
        "which reads as neutral in both Spain and Latin America; avoid 'vosotros'.",
    ),
    Language(
        "it", "Italian", "it", "it", "Italiano",
        "Address the audience as 'compagni'. Informal second-person plural 'voi'.",
    ),
    Language(
        "fr", "French", "fr", "fr", "Français",
        "Address the audience as 'camarades'. Second-person plural 'vous' "
        "(plural, not deferential).",
    ),
    Language(
        "pt", "Portuguese (Brazilian)", "pt-BR", "pt", "Português",
        "Address the audience as 'camaradas'. Second-person plural 'vocês'.",
    ),
    Language(
        "de", "German", "de", "de", "Deutsch",
        "Address the audience as 'Genossinnen und Genossen'. Use the informal "
        "plural 'ihr' throughout -- NEVER the formal 'Sie'. Expect ~30% expansion "
        "over the English.",
    ),
    Language(
        "cmn", "Simplified Chinese", "zh-Hans", "cmn", "中文（简体）",
        "Address the audience as 同志们. Plain spoken register, not literary.",
    ),
    Language(
        "hi", "Hindi", "hi", "hi", "हिन्दी",
        "Address the audience as 'साथियों'. Use respectful plural 'आप', standard "
        "for public address.",
    ),
    Language(
        "id", "Indonesian", "id", "id", "Bahasa Indonesia",
        "Address the audience as 'kawan-kawan'. Use 'kalian' for the assembly.",
    ),
    Language(
        "ru", "Russian", "ru", "ru", "Русский",
        "Address the audience as 'товарищи'. Second-person plural 'вы'.",
    ),
    Language(
        "tr", "Turkish", "tr", "tr", "Türkçe",
        "Address the audience as 'yoldaşlar'. Second-person plural 'siz'. "
        "Agglutinative -- watch for very long single tokens in cue layout.",
    ),
    Language(
        "ar", "Modern Standard Arabic", "ar", "ar", "العربية",
        "Address the audience as 'الرفاق'. Plural address. Right-to-left.",
    ),
    Language(
        "bn", "Bengali", "bn", "bn", "বাংলা",
        "Address the audience as 'কমরেডরা'. Respectful plural 'আপনারা'.",
    ),
    Language(
        "ur", "Urdu", "ur", "ur", "اردو",
        "Address the audience as 'ساتھیو'. Respectful plural 'آپ'. "
        "Right-to-left, Nastaliq.",
    ),
)

ALL_LANGS: tuple[Language, ...] = (SOURCE,) + TARGETS


def lang_by_internal(code: str) -> Language:
    for lang in ALL_LANGS:
        if lang.internal == code:
            return lang
    raise KeyError(f"no language with internal code {code!r}")


# --------------------------------------------------------------------------- #
# Startup assertions
# --------------------------------------------------------------------------- #


def assert_profiles_resolve() -> None:
    """I9: every configured target resolves to a profile matching it exactly.

    ``profile_for`` falls back to Latin defaults for anything it does not know,
    which would silently ship 42-character lines for a language that needs 16 --
    unreadable output with no error anywhere. A fallback is a bug, not a default,
    so this refuses to let the pipeline start on one.
    """
    problems: list[str] = []
    for lang in ALL_LANGS:
        if lang.layout_code not in PROFILES:
            problems.append(
                f"{lang.internal}: layout_code {lang.layout_code!r} is not in "
                f"cue_layout.PROFILES -- it would silently use the Latin fallback"
            )
            continue
        profile = profile_for(lang.layout_code)
        if profile.code != lang.layout_code:
            problems.append(
                f"{lang.internal}: requested profile {lang.layout_code!r} but "
                f"resolved to {profile.code!r}"
            )
    if problems:
        raise AssertionError("I9 violated:\n  " + "\n  ".join(problems))


def assert_codes_unique() -> None:
    """Nothing in the matrix may collide -- a duplicate silently overwrites."""
    for field in ("internal", "yt_tag"):
        seen: dict[str, str] = {}
        for lang in ALL_LANGS:
            value = getattr(lang, field)
            if value in seen:
                raise AssertionError(
                    f"duplicate {field} {value!r}: {seen[value]} and {lang.internal}"
                )
            seen[value] = lang.internal


# --------------------------------------------------------------------------- #
# Runtime settings
# --------------------------------------------------------------------------- #


@dataclass(frozen=True)
class Settings:
    db_path: Path
    finished_dir: Path
    recordings_dir: Path
    work_dir: Path
    raw_dir: Path
    out_dir: Path
    asr_language: str
    asr_domain: str | None
    asr_operating_point: str
    asr_model: str | None
    translate_model: str
    translate_thinking: str
    translate_batch_size: int
    translate_context_sentences: int
    max_in_flight: int
    max_span_s: float
    min_span_s: float
    low_conf_threshold: float


def load_env(path: Path | str = ".env") -> None:
    """Load KEY=VALUE pairs into os.environ. Existing values win."""
    p = Path(path)
    if not p.exists():
        return
    for raw in p.read_text(encoding="utf-8-sig").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, value = line.partition("=")
        os.environ.setdefault(key.strip(), value.strip().strip("'\""))


def load_settings(path: Path | str = "config.toml") -> Settings:
    with open(path, "rb") as fh:
        raw = tomllib.load(fh)
    paths, asr, tr = raw["paths"], raw["asr"], raw["translate"]
    return Settings(
        db_path=Path(paths["db"]),
        finished_dir=Path(paths["finished"]),
        recordings_dir=Path(paths["recordings"]),
        work_dir=Path(paths["work"]),
        raw_dir=Path(paths["raw"]),
        out_dir=Path(paths["out"]),
        asr_language=asr["language"],
        asr_domain=asr.get("domain") or None,
        asr_operating_point=asr["operating_point"],
        asr_model=asr.get("model") or None,
        translate_model=tr["model"],
        translate_thinking=tr.get("thinking", "disabled"),
        translate_batch_size=tr["batch_size"],
        translate_context_sentences=tr["context_sentences"],
        max_in_flight=tr["max_in_flight"],
        max_span_s=raw["segment"]["max_span_s"],
        min_span_s=raw["segment"]["min_span_s"],
        low_conf_threshold=raw["segment"]["low_conf_threshold"],
    )
