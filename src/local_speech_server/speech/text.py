"""Text helpers: language detection, sentence splitting and markdown stripping."""

from __future__ import annotations

import re

from local_speech_server.languages import SUPPORTED_LANGUAGES, normalize_language

#: Upper bound for TTS input text (characters). Prevents quadratic Markdown and
#: sentence-splitting work from blocking the single asyncio event loop.
MAX_TTS_TEXT_CHARS = 20_000

# Function-word vocabularies for telling written English from German.
# Deliberately disjoint (words spelled the same in both mean the scorer
# stays silent on them) and limited to words that actually occur in
# ordinary sentences, since a reply sentence is often short.
_EN_WORDS = frozenset(
    "the and is are you it this that have has will can could not for with "
    "what when where why how there here your yours a i we they he she me "
    "my our "
    "of in on at from by about now then just also very more please yes "
    "hello hi thanks welcome".split()
)
_DE_WORDS = frozenset(
    "der die das und ist sind ein eine einen einem einer eines nicht ich "
    "du dir dich mein meine dein deine es er sie wir ihr von zu den dem "
    "des mit sich auf für im am vom zum zur auch nur noch schon sehr "
    "aber oder wenn dann hier dort wie wo warum kann muss wird werden "
    "haben hat sein hallo danke dank vielen willkommen guten bitte ja "
    "nein kein keine keinen dies diese dieser diesem heute jetzt morgen "
    "geht gibt".split()
)


def detect_text_language(text: str) -> str | None:
    """Best-effort en/de/ru guess for a piece of *written* text.

    Returns ``None`` when the evidence is too weak or tied (a lone
    ``"Ok."``, a single name, numbers/code only) -- callers should then
    fall back to the language established for the surrounding turn.

    Russian is decided by script: of the supported languages only
    Russian uses Cyrillic, and a sentence that is at least half
    Cyrillic letters (English identifiers included) is Russian. Short
    English quotations of a Russian word stay below that bar. Latin
    script is split en/de by common function words, with German
    umlauts/ß counting double: "This is the test" scores English,
    "Dies ist der Test" German.

    This exists because the TTS voice must match the language of the
    text being spoken, not of the user's input: an English Piper voice
    fed Cyrillic makes espeak spell out letter names ("pee-are-eye-")
    -- pure gibberish -- while a matching voice reads it normally.
    """
    if not text:
        return None
    cyrillic = sum(1 for ch in text if "\u0400" <= ch <= "\u04ff")
    latin = sum(1 for ch in text if ch.isalpha() and not ("\u0400" <= ch <= "\u04ff"))
    if cyrillic >= 2 and 2 * cyrillic >= latin:
        return "ru"
    lower = text.lower()
    tokens = re.findall(r"[a-zà-ÿ]+", lower)
    en_score = sum(token in _EN_WORDS for token in tokens)
    de_score = sum(token in _DE_WORDS for token in tokens)
    de_score += 2 * sum(lower.count(ch) for ch in "äöüß")
    if en_score == de_score:
        return None
    return "en" if en_score > de_score else "de"


_FENCE_LINE_RE = re.compile(r"^[ \t]{0,3}(`{3,}|~{3,})(.*)$")
#: A newline starting a Markdown block (heading, list item, blockquote)
#: is a speech boundary: chat renders these as separate lines/blocks and
#: the model commonly omits sentence punctuation at their ends.
_BLOCK_LINE_RE = re.compile(r"\n(?=[ \t]{0,3}(?:#{1,6}[ \t]|[-*+][ \t]|\d+[.)][ \t]|>))")
_BLANK_LINE_RE = re.compile(r"\n[ \t]*\n")


def _mask_fenced_blocks(text: str) -> tuple[str, list[tuple[int, int, bool]]]:
    """Mask fenced code-block ranges with spaces, preserving indices.

    Returns ``(masked_text, ranges)`` where each range is
    ``(start, end, closed)``. ``closed`` is False only for a fence that is
    still open at the end of *text* (i.e. more code is still streaming).
    """
    if "```" not in text and "~~~" not in text:
        return text, []
    chars = list(text)
    ranges: list[tuple[int, int, bool]] = []
    pos = 0
    fence_char: str | None = None
    fence_len = 0
    fence_start = 0
    for line in text.splitlines(keepends=True):
        content = line.rstrip("\r\n")
        match = _FENCE_LINE_RE.match(content)
        if fence_char is None:
            if match and not (match.group(1)[0] == "`" and "`" in match.group(2)):
                fence_char = match.group(1)[0]
                fence_len = len(match.group(1))
                fence_start = pos
        elif (
            match
            and match.group(1)[0] == fence_char
            and len(match.group(1)) >= fence_len
            and not match.group(2).strip()
        ):
            end = pos + len(line)
            chars[fence_start:end] = " " * (end - fence_start)
            ranges.append((fence_start, end, True))
            fence_char = None
        pos += len(line)
    if fence_char is not None:
        chars[fence_start:] = " " * (len(text) - fence_start)
        ranges.append((fence_start, len(text), False))
    return "".join(chars), ranges


_ABBREVIATIONS = {
    "e.g",
    "i.e",
    "z.b",
    "bzw",
    "ca",
    "dr",
    "mr",
    "mrs",
    "ms",
    "st",
    "u.s",
    "u.s.a",
    "us",
    "usa",
    "vs",
    "etc",
    "inkl",
    "z",
}


class SentenceSplitter:
    """Split a streamed reply into speakable sentences (en/de/ru).

    Feed text deltas as they arrive; complete sentences come back as soon
    as their end is known. A boundary is sentence-ending punctuation
    followed by whitespace (the common next-character test is deliberately
    avoided: it held back a sentence until the following one started and
    missed Markdown/lowercase continuations), a blank line, a Markdown
    block line (heading/list/quote), or a fenced code block boundary.
    Common abbreviations (``e.g.``, ``z. B.``, ``Dr.``) and German ordinals
    (``1. Mai``) do not split. Call :meth:`flush` at the end of a reply (or
    when the assistant message finishes) to get the trailing fragment.
    """

    def __init__(self) -> None:
        self._buffer = ""

    def feed(self, delta: str) -> list[str]:
        self._buffer += delta
        out: list[str] = []
        while (idx := self._find_boundary(self._buffer)) is not None:
            sentence = self._buffer[:idx].strip()
            self._buffer = self._buffer[idx:].lstrip()
            if sentence:
                out.append(sentence)
        return out

    def flush(self) -> str:
        rest = self._buffer.strip()
        self._buffer = ""
        return rest

    @classmethod
    def _find_boundary(cls, text: str) -> int | None:
        candidates: list[int] = []
        if "```" in text or "~~~" in text:
            masked, fences = _mask_fenced_blocks(text)
        else:
            masked, fences = text, []
        limit = len(text)
        punct_idx: int | None = None
        # Punctuation boundaries are usually very close to the buffer start;
        # finding one first bounds the Markdown regex scans below.
        for i, ch in enumerate(masked):
            if ch not in ".!?…":
                continue
            j = i
            while j + 1 < len(masked) and masked[j + 1] in ".!?…":
                j += 1
            # Closing quotes/brackets belong to the sentence: `"Really?" Yes!`
            # splits after the quote, not before it.
            k = j + 1
            while k < len(text) and text[k] in "\"'”’»)]}":
                k += 1
            # Punctuation only ends a sentence once whitespace follows (or
            # trailing whitespace is already buffered). Waiting for the
            # *next* word here stalled single-sentence replies and Markdown
            # or lowercase continuations; the whitespace is enough to
            # identify finished sentences while abbreviations are filtered
            # below.
            if k >= len(text) or not text[k].isspace():
                continue
            if cls._is_abbreviation(text[:i]):
                continue
            punct_idx = k
            limit = k
            break  # earliest punctuation boundary wins

        # Fenced blocks are speech of their own ("(code omitted)"): emit
        # prose preceding an opening fence immediately instead of holding
        # it until the block closes, then emit the closed block as soon as
        # its closing fence arrives (rather than waiting for later prose).
        for start, end, closed in fences:
            if text[:start].strip():
                candidates.append(start)
            if closed and text[:end].strip():
                candidates.append(end)
        for pattern in (_BLOCK_LINE_RE, _BLANK_LINE_RE):
            if limit > 0:
                para = pattern.search(masked, 0, limit)
                if para and text[: para.start()].strip():
                    candidates.append(para.start())
        if punct_idx is not None:
            candidates.append(punct_idx)

        if not candidates:
            return None
        idx = min(candidates)
        return idx if text[:idx].strip() else None

    @staticmethod
    def _is_abbreviation(prefix: str) -> bool:
        tokens = prefix.split()
        if not tokens:
            return False
        token = tokens[-1].strip("\"'«„“([")
        lower = token.lower()
        if lower in _ABBREVIATIONS:
            return True
        if len(token) == 1 and token.isalpha():
            return True  # initial / enumeration letter / "z. B." style
        if token.isdigit():
            return True  # German ordinal: "1. Mai", list numbers, etc.
        return False


_HR_LINE_RE = re.compile(r"[ \t]{0,3}(?:(?:-[ \t]*){3,}|(?:\*[ \t]*){3,}|(?:_[ \t]*){3,})")


def strip_markdown_for_speech(text: str) -> str:
    """Reduce Markdown to plain speakable text.

    Fenced code blocks become a single spoken note (hearing raw code is
    useless), tables are dropped, links keep their text, URLs and markup
    characters disappear.
    """
    text = re.sub(r"```.*?(?:```|\Z)", " (code omitted) ", text, flags=re.S)
    text = re.sub(r"~~~.*?(?:~~~|\Z)", " (code omitted) ", text, flags=re.S)
    text = "\n".join(
        line
        for line in text.splitlines()
        if not line.lstrip().startswith("|") and not _HR_LINE_RE.fullmatch(line)
    )
    text = re.sub(r"!\[([^\[\]]*)\]\([^()]*\)", r"\1", text)  # images -> alt text
    text = re.sub(r"\[([^\[\]]+)\]\([^()]*\)", r"\1", text)  # links -> text
    text = re.sub(r"<https?://[^<>\s]+>", " ", text)  # autolinks
    text = re.sub(r"https?://\S+", " ", text)  # bare URLs
    text = re.sub(r"<[^<>]+>", " ", text)  # any remaining HTML tags
    text = re.sub(r"`([^`]*)`", r"\1", text)  # inline code -> its text
    text = re.sub(r"^\s{0,3}#{1,6}\s+", "", text, flags=re.M)  # headings
    text = re.sub(r"^\s*>\s?", "", text, flags=re.M)  # blockquotes
    text = re.sub(r"^\s*[-*+]\s+", "", text, flags=re.M)  # bullet lists
    text = re.sub(r"^\s*\d+[.)]\s+", "", text, flags=re.M)  # numbered lists
    text = re.sub(r"\*\*([^*]+)\*\*", r"\1", text)
    text = re.sub(r"__([^_]+)__", r"\1", text)
    text = re.sub(r"\*([^*]+)\*", r"\1", text)
    text = re.sub(r"(?<![A-Za-z0-9])_([^_]+)_(?![A-Za-z0-9])", r"\1", text)
    text = re.sub(r"~~([^~]+)~~", r"\1", text)
    return re.sub(r"\s+", " ", text).strip()


_LONG_SEGMENT_MAX_CHARS = 220
_CLAUSE_BREAK_RE = re.compile(r"(?:[;:]\s+|,\s+|\s+[—–-]\s+)")


def _split_long_segment(text: str, max_chars: int = _LONG_SEGMENT_MAX_CHARS) -> list[str]:
    """Softly split an overly long sentence on clause/word boundaries for low TTFB."""
    remaining = text.strip()
    if len(remaining) <= max_chars:
        return [remaining] if remaining else []
    pieces: list[str] = []
    while len(remaining) > max_chars:
        window = remaining[:max_chars]
        split_at = -1
        for match in _CLAUSE_BREAK_RE.finditer(window):
            if match.end() >= max_chars // 3:
                split_at = match.end()
        if split_at == -1:
            space_idx = window.rfind(" ")
            split_at = space_idx + 1 if space_idx >= max_chars // 3 else max_chars
        head = remaining[:split_at].strip()
        if head:
            pieces.append(head)
        remaining = remaining[split_at:].strip()
    if remaining:
        pieces.append(remaining)
    return pieces


def split_text_for_streaming_tts(raw_text: str, *, strip_markdown: bool = True) -> list[str]:
    """Split a full message into speakable segments for low-latency TTS streaming.

    Splits on Markdown blocks, blank lines, single newlines, fenced code blocks,
    and sentence boundaries *before* stripping Markdown so headings/bullets/paragraphs
    start playing immediately without waiting for the rest of the message. Overly
    long single sentences are softly split at clause boundaries to minimize TTFB.
    """
    text = str(raw_text or "").strip()
    if not text:
        return []
    splitter = SentenceSplitter()
    raw_segments = splitter.feed(text)
    tail = splitter.flush()
    if tail:
        raw_segments.append(tail)
    out: list[str] = []
    for segment in raw_segments:
        is_fenced = segment.lstrip().startswith(("```", "~~~"))
        if is_fenced:
            cleaned = strip_markdown_for_speech(segment) if strip_markdown else segment.strip()
            if cleaned:
                out.append(cleaned)
            continue
        for line in segment.splitlines():
            cleaned = strip_markdown_for_speech(line) if strip_markdown else line.strip()
            if not cleaned:
                continue
            out.extend(_split_long_segment(cleaned))
    return out


__all__ = [
    "MAX_TTS_TEXT_CHARS",
    "SUPPORTED_LANGUAGES",
    "SentenceSplitter",
    "detect_text_language",
    "normalize_language",
    "split_text_for_streaming_tts",
    "strip_markdown_for_speech",
]
