"""Deterministic subtitle cue layout.

Turns translated *sentences* (each carrying a time span inherited from ASR word
timestamps) into SRT *cues* that respect per-language readability rules.

Design contract
---------------
- Pure and offline: no I/O, no network, no clock. Same input -> same output.
- Sentences are the unit of translation; cues are the unit of display. This
  module is the only place that knows about cue rules, so the rules can be
  changed and every track re-rendered without re-translating anything.
- Rules that cannot be satisfied are *reported*, never silently violated.
  `layout_track` returns (cues, violations); the caller decides whether to
  ship, widen the budget, or send the sentence back for a tighter translation.

Usage
-----
    sentences = [Sentence(id=1, text="...", start=12.40, end=17.95), ...]
    cues, violations = layout_track(sentences, profile_for("de"))
    srt = format_srt(cues)
"""

from __future__ import annotations

import math
import unicodedata
from dataclasses import dataclass, field, replace
from typing import Iterable, Sequence

__all__ = [
    "LangProfile",
    "Sentence",
    "Cue",
    "Violation",
    "PROFILES",
    "profile_for",
    "layout_sentence",
    "layout_track",
    "format_srt",
    "format_timestamp",
]


# --------------------------------------------------------------------------- #
# Language profiles
# --------------------------------------------------------------------------- #


@dataclass(frozen=True)
class LangProfile:
    """Readability budget for one target language.

    max_chars_per_line: hard cap on rendered line width.
    max_lines:          hard cap on lines per cue (2 is the broadcast norm).
    max_cps:            reading speed ceiling, characters-per-second, spaces
                        excluded. Exceeding it is a *sentence-level* property:
                        splitting into more cues does not fix it, because the
                        time span is fixed. It is reported, not "solved".
    min_duration:       a cue shorter than this reads as a flash.
    max_duration:       a cue longer than this invites re-reading; forces a split.
    min_gap:            blank time between consecutive cues, prevents flicker.
    unspaced:           script without word spaces (zh/ja/th/my/lo) -> break
                        between characters, subject to kinsoku rules.
    rtl:                right-to-left; SRT stores logical order, the player
                        applies bidi. Flagged for downstream QA only.
    """

    code: str
    max_chars_per_line: int = 42
    max_lines: int = 2
    max_cps: float = 21.0
    min_duration: float = 1.0
    max_duration: float = 7.0
    min_gap: float = 0.08
    unspaced: bool = False
    rtl: bool = False


_LATIN = LangProfile(code="_latin")

# Budgets below are deliberately conservative; they are the knobs you will
# actually tune after the first review pass. Codes are matched on the primary
# subtag, so "pt-BR", "zh-Hans" and "es-419" all resolve correctly.
PROFILES: dict[str, LangProfile] = {
    "en": replace(_LATIN, code="en"),
    "es": replace(_LATIN, code="es"),
    "fr": replace(_LATIN, code="fr"),
    "pt": replace(_LATIN, code="pt"),
    "it": replace(_LATIN, code="it"),
    "nl": replace(_LATIN, code="nl"),
    "id": replace(_LATIN, code="id"),
    # Compounding / long-word languages: same line width, slower reading.
    "de": replace(_LATIN, code="de", max_cps=20.0),
    "pl": replace(_LATIN, code="pl", max_cps=20.0),
    "tr": replace(_LATIN, code="tr", max_cps=20.0),
    "ru": replace(_LATIN, code="ru", max_chars_per_line=40, max_cps=20.0),
    "uk": replace(_LATIN, code="uk", max_chars_per_line=40, max_cps=20.0),
    "el": replace(_LATIN, code="el", max_chars_per_line=40, max_cps=20.0),
    # RTL.
    "ar": replace(_LATIN, code="ar", max_chars_per_line=40, max_cps=20.0, rtl=True),
    "fa": replace(_LATIN, code="fa", max_chars_per_line=40, max_cps=20.0, rtl=True),
    "ur": replace(_LATIN, code="ur", max_chars_per_line=40, max_cps=20.0, rtl=True),
    "he": replace(_LATIN, code="he", max_chars_per_line=40, max_cps=20.0, rtl=True),
    # Indic: taller glyph stacks, keep lines shorter.
    "hi": replace(_LATIN, code="hi", max_chars_per_line=38, max_cps=19.0),
    "bn": replace(_LATIN, code="bn", max_chars_per_line=38, max_cps=19.0),
    "ta": replace(_LATIN, code="ta", max_chars_per_line=38, max_cps=19.0),
    # Dense scripts: a 42-character Chinese cue is unreadable.
    # "cmn" is what Speechmatics and this pipeline use internally; "zh" is kept
    # as an alias. Both must be present -- resolving "cmn" by primary subtag
    # would silently fall back to the 42-char Latin profile (see I9).
    "cmn": LangProfile("cmn", max_chars_per_line=16, max_cps=9.0, unspaced=True),
    "zh": LangProfile("zh", max_chars_per_line=16, max_cps=9.0, unspaced=True),
    "ja": LangProfile("ja", max_chars_per_line=16, max_cps=9.0, unspaced=True),
    "ko": LangProfile("ko", max_chars_per_line=20, max_cps=12.0),
    "th": LangProfile("th", max_chars_per_line=35, max_cps=17.0, unspaced=True),
    "vi": replace(_LATIN, code="vi", max_cps=20.0),
}


def profile_for(code: str) -> LangProfile:
    """Resolve a BCP-47 tag to a profile, falling back to Latin defaults."""
    key = code.strip().lower().replace("_", "-")
    if key in PROFILES:
        return PROFILES[key]
    primary = key.split("-")[0]
    if primary in PROFILES:
        return replace(PROFILES[primary], code=code)
    return replace(_LATIN, code=code)


# --------------------------------------------------------------------------- #
# Data model
# --------------------------------------------------------------------------- #


@dataclass(frozen=True)
class Sentence:
    """A translated sentence with the time span of its source utterance."""

    id: int
    text: str
    start: float
    end: float

    @property
    def duration(self) -> float:
        return self.end - self.start


@dataclass(frozen=True)
class Cue:
    index: int
    start: float
    end: float
    lines: tuple[str, ...]
    sentence_id: int

    @property
    def duration(self) -> float:
        return self.end - self.start

    @property
    def text(self) -> str:
        return "\n".join(self.lines)

    @property
    def cps(self) -> float:
        n = _readable_len(self.text)
        return n / self.duration if self.duration > 0 else float("inf")


@dataclass(frozen=True)
class Violation:
    kind: str  # "cps" | "min_duration" | "line_overflow" | "overlap" | "empty"
    sentence_id: int
    detail: str
    severity: str = "warn"  # "warn" tolerable at review, "error" must be fixed


# --------------------------------------------------------------------------- #
# Text atomisation and break candidates
# --------------------------------------------------------------------------- #


@dataclass(frozen=True)
class _Atom:
    text: str
    space_after: bool
    phrase_start: bool = True


# --------------------------------------------------------------------------- #
# Phrase segmentation for unspaced scripts
# --------------------------------------------------------------------------- #

# Every character is a legal break point in Chinese, Japanese and Thai, but most
# are terrible ones. The penalties below approximate a segmenter; budoux is one.
# Without it, "以便我们在争取社会主义的斗争中武装自己" breaks as
# "...争取社会主 / 义的斗争..." -- splitting 社会主义 (socialism) mid-word.
#
# Optional: if budoux is not installed the heuristics below still apply, so
# layout degrades rather than fails.
_BUDOUX_PARSERS: dict[str, str] = {
    "cmn": "load_default_simplified_chinese_parser",
    "zh": "load_default_simplified_chinese_parser",
    "ja": "load_default_japanese_parser",
    "th": "load_default_thai_parser",
}
_parser_cache: dict[str, object | None] = {}


def _phrase_parser(code: str):
    """Return a cached budoux parser for `code`, or None."""
    key = code.split("-")[0].lower()
    if key not in _parser_cache:
        loader = _BUDOUX_PARSERS.get(key)
        parser = None
        if loader:
            try:
                import budoux

                parser = getattr(budoux, loader)()
            except Exception:  # noqa: BLE001 - optional dependency, any failure
                parser = None
        _parser_cache[key] = parser
    return _parser_cache[key]


_SENTENCE_FINAL = ".!?…。！？"
_CLAUSE = ",;:—–、，；：)]}」』〉》"
_NO_BREAK_BEFORE = "。、，．・？！」』）］｝〕〉》”’,.!?:;)]}%"
_NO_BREAK_AFTER = "（「『［｛〔〈《“‘([{$£€#@"

# Soft penalties for unspaced scripts, where every character is a legal break
# point but most are terrible ones. These catch the common cases (splitting a
# particle from its head, or breaking straight after a conjunction). For
# production-grade zh/ja you want a real word segmenter; this module stays
# stdlib-only, so it approximates. Tune per language after the first review.
_CLINGS_TO_LEFT = "的了着过吗呢吧們们地得之"  # must not start a line
_CLINGS_TO_RIGHT = "不而但并且或若如虽因所则被把将从对于在和与"  # must not end one
_WEAK_PENALTY = 45.0

# Cost of breaking inside a segmented phrase. Sized against _DISTANCE_PENALTY
# (300) so a phrase boundary up to ~40% off the ideal split point still beats a
# mid-phrase break dead on it.
_PHRASE_PENALTY = 120.0


def _readable_len(text: str) -> int:
    """Characters counted against the reading-speed budget (spaces excluded)."""
    return sum(1 for ch in text if not ch.isspace())


def _atomize(text: str, profile: LangProfile) -> list[_Atom]:
    """Split text into the smallest units a break may fall between."""
    text = " ".join(text.split())
    if not text:
        return []
    if not profile.unspaced:
        parts = text.split(" ")
        return [_Atom(p, i < len(parts) - 1) for i, p in enumerate(parts)]

    atoms: list[_Atom] = []
    buf = ""
    for ch in text:
        if ch == " ":
            if buf:
                atoms.append(_Atom(buf, True))
                buf = ""
            elif atoms:
                atoms[-1] = _Atom(atoms[-1].text, True)
            continue
        # Combining marks never start an atom: glue to whatever precedes.
        if unicodedata.combining(ch) or unicodedata.category(ch) in ("Mn", "Mc"):
            if buf:
                buf += ch
            elif atoms:
                atoms[-1] = _Atom(atoms[-1].text + ch, atoms[-1].space_after)
            else:
                buf = ch
            continue
        if ch.isascii() and (ch.isalnum() or ch in "-'"):
            buf += ch  # keep Latin words/numbers whole inside CJK text
            continue
        if buf:
            atoms.append(_Atom(buf, False))
            buf = ""
        atoms.append(_Atom(ch, False))
    if buf:
        atoms.append(_Atom(buf, False))
    return _mark_phrases(atoms, profile)


def _mark_phrases(atoms: list[_Atom], profile: LangProfile) -> list[_Atom]:
    """Flag each atom with whether it begins a segmented phrase.

    Atomisation is left exactly as it was -- this only records where breaks are
    natural, so Latin runs and combining marks keep their existing handling.
    """
    parser = _phrase_parser(profile.code)
    if parser is None or not atoms:
        return atoms
    try:
        phrases = parser.parse("".join(a.text for a in atoms))
    except Exception:  # noqa: BLE001 - never let layout fail on a helper
        return atoms

    # Character offsets at which a phrase begins.
    starts, at = set(), 0
    for phrase in phrases:
        starts.add(at)
        at += len(phrase)

    out, pos = [], 0
    for a in atoms:
        out.append(replace(a, phrase_start=pos in starts))
        pos += len(a.text)
    return out


def _join(atoms: Sequence[_Atom]) -> str:
    out = []
    for i, a in enumerate(atoms):
        out.append(a.text)
        if a.space_after and i < len(atoms) - 1:
            out.append(" ")
    return "".join(out)


def _break_score(left: _Atom, right: _Atom) -> float:
    """How natural a break between two atoms is. -inf means forbidden."""
    if not left.text or not right.text:
        return float("-inf")
    if right.text[0] in _NO_BREAK_BEFORE:
        return float("-inf")
    if left.text[-1] in _NO_BREAK_AFTER:
        return float("-inf")
    last = left.text[-1]
    if last in _SENTENCE_FINAL:
        return 100.0
    if last in _CLAUSE:
        return 60.0
    if left.space_after:
        return 20.0  # ordinary word boundary
    score = 5.0  # mid-script break in an unspaced language
    if not right.phrase_start:
        # Breaking inside a segmented phrase splits a word. Heavily penalised
        # rather than forbidden: a phrase longer than the line width still has
        # to break somewhere, and an ugly break beats no cue at all.
        score -= _PHRASE_PENALTY
    if right.text[0] in _CLINGS_TO_LEFT:
        score -= _WEAK_PENALTY
    if last in _CLINGS_TO_RIGHT:
        score -= _WEAK_PENALTY
    return score


# Weight on distance from the ideal split point, in score units per unit of
# "fraction of total length". At 300, a full stop 10% off-centre (100 - 30 = 70)
# still beats a word boundary exactly on target (20).
_DISTANCE_PENALTY = 300.0


def _split_atoms(atoms: list[_Atom], n: int) -> list[list[_Atom]]:
    """Split into n runs at the most natural points near even spacing."""
    if n <= 1 or len(atoms) <= 1:
        return [atoms]
    n = min(n, len(atoms))

    # Cumulative rendered length after each atom, for locating ideal points.
    cum: list[int] = []
    total = 0
    for i, a in enumerate(atoms):
        total += len(a.text) + (1 if a.space_after and i < len(atoms) - 1 else 0)
        cum.append(total)

    chosen: list[int] = []
    lo = 1  # break index k means: split between atoms[k-1] and atoms[k]
    for part in range(1, n):
        ideal = total * part / n
        remaining_parts = n - part
        hi = len(atoms) - remaining_parts  # leave at least one atom per part
        best_k, best_score = None, float("-inf")
        for k in range(lo, hi + 1):
            score = _break_score(atoms[k - 1], atoms[k])
            if score == float("-inf"):
                continue
            dist = abs(cum[k - 1] - ideal) / total if total else 0.0
            score -= _DISTANCE_PENALTY * dist
            if score > best_score:
                best_k, best_score = k, score
        if best_k is None:
            best_k = min(max(lo, int(round(len(atoms) * part / n))), hi)
        chosen.append(best_k)
        lo = best_k + 1

    runs: list[list[_Atom]] = []
    prev = 0
    for k in chosen:
        runs.append(atoms[prev:k])
        prev = k
    runs.append(atoms[prev:])
    return [r for r in runs if r]


def _wrap(atoms: list[_Atom], profile: LangProfile) -> tuple[str, ...] | None:
    """Lay one cue's atoms out as <= max_lines lines. None if it will not fit."""
    for n_lines in range(1, profile.max_lines + 1):
        runs = _split_atoms(atoms, n_lines)
        if len(runs) != n_lines and n_lines > 1:
            continue
        lines = [_join(r) for r in runs]
        if all(len(l) <= profile.max_chars_per_line for l in lines):
            return tuple(lines)
    return None


# --------------------------------------------------------------------------- #
# Timing
# --------------------------------------------------------------------------- #


def _distribute(
    weights: Sequence[int], span: float, profile: LangProfile
) -> list[float]:
    """Split `span` across cues in proportion to weight, honouring min_duration.

    Gaps are carved out first, then durations are allocated proportionally, then
    short cues are lifted to min_duration by borrowing from cues that have
    surplus. If the span is simply too short for the cue count, the proportional
    result is returned unchanged and the caller reports a min_duration
    violation -- we never manufacture time that the audio does not have.
    """
    n = len(weights)
    usable = span - profile.min_gap * (n - 1)
    if usable <= 0:
        return [max(span / n, 0.0)] * n

    total_w = sum(weights) or n
    durations = [usable * w / total_w for w in weights]

    if usable < profile.min_duration * n:
        return durations  # infeasible; reported upstream

    for _ in range(12):
        deficit = sum(
            profile.min_duration - d for d in durations if d < profile.min_duration
        )
        if deficit <= 1e-9:
            break
        surplus_total = sum(
            d - profile.min_duration for d in durations if d > profile.min_duration
        )
        if surplus_total <= 1e-9:
            break
        take = min(deficit, surplus_total)
        new = []
        for d in durations:
            if d < profile.min_duration:
                new.append(profile.min_duration)
            elif d > profile.min_duration:
                share = (d - profile.min_duration) / surplus_total
                new.append(d - take * share)
            else:
                new.append(d)
        durations = new
    return durations


# --------------------------------------------------------------------------- #
# Layout
# --------------------------------------------------------------------------- #


def layout_sentence(
    sentence: Sentence, profile: LangProfile
) -> tuple[list[Cue], list[Violation]]:
    """Lay a single translated sentence out as one or more cues.

    Cue count is the smallest n that satisfies both the width budget (every cue
    wraps into <= max_lines lines) and the duration ceiling.
    """
    violations: list[Violation] = []
    atoms = _atomize(sentence.text, profile)
    if not atoms:
        return [], [
            Violation("empty", sentence.id, "sentence has no renderable text", "error")
        ]

    span = max(sentence.duration, 0.0)
    per_cue_capacity = profile.max_chars_per_line * profile.max_lines
    rendered = len(_join(atoms))

    n_min = max(
        1,
        math.ceil(rendered / per_cue_capacity),
        math.ceil(span / profile.max_duration) if profile.max_duration > 0 else 1,
    )

    # Grow the cue count until every cue both *fits* (width) and *clears*
    # (duration). Character-proportional timing means an uneven split can still
    # leave one cue over max_duration even when the count looks sufficient, so
    # both constraints have to be checked against the same candidate.
    runs: list[list[_Atom]] | None = None
    wrapped: list[tuple[str, ...]] | None = None
    fallback: tuple[list[list[_Atom]], list[tuple[str, ...]]] | None = None
    for n in range(n_min, len(atoms) + 1):
        candidate = _split_atoms(atoms, n)
        laid = [_wrap(r, profile) for r in candidate]
        if not all(w is not None for w in laid):
            continue
        laid_ok = [w for w in laid if w is not None]
        if fallback is None:
            fallback = (candidate, laid_ok)
        weights = [max(1, _readable_len(_join(r))) for r in candidate]
        if max(_distribute(weights, span, profile)) <= profile.max_duration + 1e-6:
            runs, wrapped = candidate, laid_ok
            break
    if runs is None and fallback is not None:
        # No split satisfies max_duration (e.g. a long pause inside one
        # sentence). Take the widest-fitting split; the clamp below trims the
        # overhang to blank screen rather than parking a line for 20 seconds.
        runs, wrapped = fallback

    if runs is None or wrapped is None:
        # A single atom wider than a line (long URL, compound, no break points).
        runs = _split_atoms(atoms, max(n_min, 1))
        wrapped = []
        for r in runs:
            w = _wrap(r, profile)
            if w is None:
                w = (_join(r),)
                violations.append(
                    Violation(
                        "line_overflow",
                        sentence.id,
                        f"cannot break within budget: {_join(r)[:60]!r}",
                        "error",
                    )
                )
            wrapped.append(w)

    weights = [max(1, _readable_len(_join(r))) for r in runs]
    durations = _distribute(weights, span, profile)

    cues: list[Cue] = []
    t = sentence.start
    for lines, dur in zip(wrapped, durations):
        start = t
        t = start + dur + profile.min_gap  # advance on the *unclamped* duration
        end = start + min(dur, profile.max_duration)  # released time -> blank screen
        cues.append(
            Cue(index=0, start=start, end=end, lines=lines, sentence_id=sentence.id)
        )

    for cue in cues:
        if cue.duration < profile.min_duration - 1e-6:
            violations.append(
                Violation(
                    "min_duration",
                    sentence.id,
                    f"{cue.duration:.2f}s < {profile.min_duration:.2f}s "
                    f"at {format_timestamp(cue.start)}",
                )
            )
        if cue.cps > profile.max_cps + 1e-6:
            violations.append(
                Violation(
                    "cps",
                    sentence.id,
                    f"{cue.cps:.1f} cps > {profile.max_cps:.1f} at "
                    f"{format_timestamp(cue.start)} -- the sentence is too long "
                    f"for its {span:.2f}s span; shorten the translation",
                )
            )
    return cues, violations


def layout_track(
    sentences: Iterable[Sentence], profile: LangProfile
) -> tuple[list[Cue], list[Violation]]:
    """Lay out a whole talk: per-sentence layout, then the inter-sentence pass.

    The second pass is where cues meet reality. It (a) reclaims silence between
    sentences to lift short cues towards min_duration, and (b) trims any overlap
    caused by ASR spans that touch or cross.
    """
    ordered = sorted(sentences, key=lambda s: (s.start, s.id))
    cues: list[Cue] = []
    violations: list[Violation] = []
    for s in ordered:
        c, v = layout_sentence(s, profile)
        cues.extend(c)
        violations.extend(v)

    # (a) borrow trailing silence for cues that came out short
    for i, cue in enumerate(cues):
        if cue.duration >= profile.min_duration - 1e-6:
            continue
        ceiling = (
            cues[i + 1].start - profile.min_gap
            if i + 1 < len(cues)
            else cue.end + profile.min_duration
        )
        wanted = cue.start + profile.min_duration
        new_end = min(wanted, ceiling, cue.start + profile.max_duration)
        if new_end > cue.end:
            cues[i] = replace(cue, end=new_end)

    # (b) hard non-overlap guarantee
    for i in range(len(cues) - 1):
        limit = cues[i + 1].start - profile.min_gap
        if cues[i].end <= limit + 1e-9:
            continue
        destructive = limit <= cues[i].start
        violations.append(
            Violation(
                "overlap",
                cues[i].sentence_id,
                f"cue truncated by {cues[i].end - limit:.2f}s at "
                f"{format_timestamp(cues[i].start)}; sentence spans overlap -- "
                f"check ASR segmentation",
                "error" if destructive else "warn",
            )
        )
        if destructive:
            limit = cues[i].start + 0.001
        cues[i] = replace(cues[i], end=limit)

    cues = [replace(c, index=i + 1) for i, c in enumerate(cues)]
    return cues, violations


# --------------------------------------------------------------------------- #
# SRT serialisation
# --------------------------------------------------------------------------- #


def format_timestamp(seconds: float) -> str:
    if seconds < 0:
        seconds = 0.0
    ms = int(round(seconds * 1000))
    h, ms = divmod(ms, 3_600_000)
    m, ms = divmod(ms, 60_000)
    s, ms = divmod(ms, 1000)
    return f"{h:02d}:{m:02d}:{s:02d},{ms:03d}"


def format_srt(cues: Sequence[Cue]) -> str:
    """Render cues as SRT. UTF-8, no BOM, CRLF line endings, trailing blank line."""
    blocks = []
    for cue in cues:
        blocks.append(
            f"{cue.index}\r\n"
            f"{format_timestamp(cue.start)} --> {format_timestamp(cue.end)}\r\n"
            + "\r\n".join(cue.lines)
            + "\r\n"
        )
    return "\r\n".join(blocks) + "\r\n"


# --------------------------------------------------------------------------- #
# Demo
# --------------------------------------------------------------------------- #

if __name__ == "__main__":
    demo = {
        "en": Sentence(
            1,
            "The tendency of the rate of profit to fall is not a prophecy of "
            "collapse, but a description of the contradiction at the heart of "
            "accumulation itself.",
            10.0,
            18.4,
        ),
        "de": Sentence(
            1,
            "Der tendenzielle Fall der Profitrate ist keine Zusammenbruchsprophezeiung, "
            "sondern eine Beschreibung des Widerspruchs im Herzen der Akkumulation selbst.",
            10.0,
            18.4,
        ),
        "zh": Sentence(
            1,
            "利润率下降的趋势并不是关于崩溃的预言，而是对积累本身核心矛盾的描述。",
            10.0,
            18.4,
        ),
    }
    for code, sentence in demo.items():
        prof = profile_for(code)
        cues, viols = layout_track([sentence], prof)
        print(f"=== {code}  ({len(cues)} cues) ===")
        print(format_srt(cues).replace("\r\n", "\n"))
        for v in viols:
            print(f"  [{v.severity}] {v.kind}: {v.detail}")
        print()
