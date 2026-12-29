"""Hugging Face gated model terms & access token helpers (e.g. NeuTTS Mini 1)."""

from __future__ import annotations

import html
import logging
import os
from collections.abc import Callable
from dataclasses import dataclass

from local_speech_server.tts.engines import TTS_ENGINES

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class GatedModelSpec:
    """Descriptor for one Hugging Face model requiring license acceptance."""

    repo_id: str
    label: str
    engine_id: str

    @property
    def terms_url(self) -> str:
        return f"https://huggingface.co/{self.repo_id}"


@dataclass(frozen=True)
class HfAccessStatus:
    """Access status for a single gated Hugging Face repository."""

    repo_id: str
    label: str
    engine_id: str
    status: str  # "ready" | "needs_token" | "needs_terms" | "error"
    message: str
    terms_url: str
    token_present: bool = False


def discover_gated_models() -> list[GatedModelSpec]:
    """Collect unique gated Hugging Face repos declared in ``TTS_ENGINES``."""
    seen: set[str] = set()
    specs: list[GatedModelSpec] = []
    for info in TTS_ENGINES:
        if not info.gated:
            continue
        for repo_id in info.hf_model_ids.values():
            if repo_id and repo_id not in seen:
                seen.add(repo_id)
                specs.append(
                    GatedModelSpec(
                        repo_id=repo_id,
                        label=info.short_name,
                        engine_id=info.id,
                    )
                )
    return specs


class HfModelAccessManager:
    """Checks and configures Hugging Face gated model terms & tokens."""

    def __init__(
        self,
        *,
        models: list[GatedModelSpec] | None = None,
        token_getter: Callable[[], str | None] | None = None,
        token_saver: Callable[[str], None] | None = None,
        repo_probe: Callable[[str, str | None], None] | None = None,
    ) -> None:
        self._models = models if models is not None else discover_gated_models()
        self._token_getter = token_getter
        self._token_saver = token_saver
        self._repo_probe = repo_probe

    def get_token(self) -> str | None:
        if self._token_getter is not None:
            return self._token_getter()
        env_token = (
            os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN") or ""
        ).strip()
        if env_token:
            return env_token
        try:
            from huggingface_hub import get_token

            tok = get_token()
            return tok.strip() if isinstance(tok, str) and tok.strip() else None
        except Exception:
            logger.debug("huggingface_hub.get_token() unavailable", exc_info=True)
            return None

    def _default_save_token(self, token: str) -> None:
        os.environ["HF_TOKEN"] = token
        from huggingface_hub import login

        login(token=token, add_to_git_credential=False)

    def _default_probe(self, repo_id: str, token: str | None) -> None:
        from huggingface_hub import HfApi

        api = HfApi(token=token)
        info = api.model_info(repo_id=repo_id, token=token)
        if getattr(info, "gated", False):
            api.auth_check(repo_id=repo_id, token=token)

    def check_model(self, spec: GatedModelSpec) -> HfAccessStatus:
        """Check whether the user has a valid token and accepted terms for ``spec``."""

        def _status(status: str, message: str, *, token_present: bool) -> HfAccessStatus:
            return HfAccessStatus(
                repo_id=spec.repo_id,
                label=spec.label,
                engine_id=spec.engine_id,
                status=status,
                message=message,
                terms_url=spec.terms_url,
                token_present=token_present,
            )

        token = self.get_token()
        if not token:
            return _status(
                "needs_token",
                (
                    f"{spec.label} ({spec.repo_id}) requires a Hugging Face account, "
                    "accepting the model terms, and saving an access token."
                ),
                token_present=False,
            )
        probe = self._repo_probe or self._default_probe
        try:
            probe(spec.repo_id, token)
        except Exception as exc:
            cls_name = type(exc).__name__.lower()
            text = str(exc).lower()
            status_code = getattr(getattr(exc, "response", None), "status_code", None)
            if (
                "gated" in cls_name
                or "gated" in text
                or status_code == 403
                or "403" in text
                or "accept" in text
                or "access to model" in text
            ):
                return _status(
                    "needs_terms",
                    (
                        f"Your Hugging Face token is saved, but you still need to accept the "
                        f"terms for {spec.repo_id} on Hugging Face."
                    ),
                    token_present=True,
                )
            if status_code == 401 or "401" in text or "invalid" in text or "unauthorized" in text:
                return _status(
                    "needs_token",
                    (
                        "Your saved Hugging Face token was rejected (401 Unauthorized). "
                        "Create a Read token at huggingface.co/settings/tokens and save it below."
                    ),
                    token_present=False,
                )
            return _status(
                "error",
                f"Could not verify Hugging Face access ({type(exc).__name__}: {exc}).",
                token_present=True,
            )
        return _status(
            "ready",
            f"Access confirmed for {spec.label} ({spec.repo_id}).",
            token_present=True,
        )

    def check_all(self) -> list[HfAccessStatus]:
        return [self.check_model(spec) for spec in self._models]

    def save_token_and_verify(
        self,
        token: str | None,
        *,
        repo_id: str | None = None,
    ) -> list[HfAccessStatus]:
        """Persist a Hugging Face token (if supplied) and verify gated model access."""
        cleaned = (token or "").strip()
        if cleaned:
            saver = self._token_saver or self._default_save_token
            saver(cleaned)
        targets = (
            [s for s in self._models if s.repo_id == repo_id] if repo_id else list(self._models)
        )
        return [self.check_model(spec) for spec in targets]

    def format_status_html(self, statuses: list[HfAccessStatus] | None = None) -> str:
        """Render a clean HTML panel showing gated model terms links & status."""
        items = statuses if statuses is not None else self.check_all()
        if not items:
            return '<div class="wk-auth-card">No gated Hugging Face models configured.</div>'
        badges = {
            "ready": ("wk-badge-ok", "Access granted"),
            "needs_terms": ("wk-badge-warn", "Accept terms required"),
            "needs_token": ("wk-badge-warn", "Token required"),
            "error": ("wk-badge-err", "Check failed"),
        }
        rows: list[str] = []
        for item in items:
            badge_cls, badge_text = badges.get(item.status, ("wk-badge-warn", item.status))
            terms_link = html.escape(item.terms_url, quote=True)
            rows.append(
                '<div class="wk-auth-row">'
                f'<div class="wk-auth-row-head"><strong>{html.escape(item.label)}</strong> '
                f"<code>{html.escape(item.repo_id)}</code> "
                f'<span class="wk-badge {badge_cls}">{html.escape(badge_text)}</span></div>'
                f'<div class="wk-auth-msg">{html.escape(item.message)}</div>'
                '<div class="wk-auth-links">'
                f'<a href="{terms_link}" target="_blank" rel="noopener noreferrer">'
                "1. Open model terms on Hugging Face</a> · "
                '<a href="https://huggingface.co/settings/tokens" target="_blank" '
                'rel="noopener noreferrer">2. Create / copy Read token</a>'
                "</div>"
                "</div>"
            )
        return '<div class="wk-auth-card">' + "".join(rows) + "</div>"
