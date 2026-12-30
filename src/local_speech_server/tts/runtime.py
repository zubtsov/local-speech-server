"""Shared runtime helpers for the optional TTS loaders."""

from __future__ import annotations


class TtsDependencyMissingError(RuntimeError):
    """The optional TTS dependencies are absent or cannot be loaded."""


KARTOFFEL_TTS_INSTALL_HINT = (
    "install them with `uv sync --extra kartoffel-tts` (Windows host: "
    "`.\\start.ps1 --tts-engine kartoffel-nano`) and restart "
    "the UI the same way (a plain `uv sync` / `.\\start.ps1` "
    "uninstalls the extra again)"
)


def root_cause_text(exc: BaseException) -> str:
    """``TypeName: message`` of the deepest chained cause of ``exc``.

    Library lazy loaders wrap the real failure (e.g. a missing frontend
    import inside the snapshot) in a generic ModuleNotFoundError; the
    console preload line and the UI status show only str(exc), so surface
    the root cause instead of the wrapper.
    """
    seen: set[int] = set()
    current: BaseException = exc
    while id(current) not in seen:
        seen.add(id(current))
        nxt = current.__cause__ if current.__cause__ is not None else current.__context__
        if nxt is None or nxt is current:
            break
        current = nxt
    return f"{type(current).__name__}: {current}"
