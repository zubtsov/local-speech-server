"""Build, version, git commit, and CI pipeline metadata helpers."""

from __future__ import annotations

import importlib.metadata
import json
import os
import platform
import re
import subprocess
from datetime import UTC, datetime
from functools import lru_cache
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

_DEFAULT_BUILD_INFO_PATH = Path("/app/build-info.json")
_HEX_SHA_RE = re.compile(r"^[0-9a-fA-F]{7,40}$")
_SAFE_URL_SCHEMES = frozenset({"http", "https"})

LOCAL_SPEECH_REPO_URL = "https://github.com/zubtsov/local-speech-server"
LOCAL_SPEECH_PIPELINE_URL = f"{LOCAL_SPEECH_REPO_URL}/actions/workflows/publish.yml"
TINYASR_REPO_URL = "https://github.com/zubtsov/tinyasr"
TINYASR_PIPELINE_URL = f"{TINYASR_REPO_URL}/actions/workflows/release-windows.yml"


def sanitize_http_url(raw: str | None) -> str | None:
    """Return *raw* only when it is a valid http(s) URL without credentials."""
    if not raw or not isinstance(raw, str):
        return None
    cleaned = raw.strip()
    if not cleaned:
        return None
    try:
        parsed = urlsplit(cleaned)
    except ValueError:
        return None
    if parsed.scheme not in _SAFE_URL_SCHEMES or not parsed.netloc:
        return None
    if parsed.username or parsed.password:
        return None
    return cleaned


def normalize_repo_url(raw: str | None) -> str | None:
    """Strip trailing ``.git`` / slash from an http(s) git repository URL."""
    url = sanitize_http_url(raw)
    if not url:
        return None
    url = url.rstrip("/")
    if url.endswith(".git"):
        url = url[:-4]
    return url or None


def make_commit_url(repo_url: str | None, commit: str | None) -> str | None:
    """Build a GitHub-style commit URL when *repo_url* and *commit* are valid."""
    repo = normalize_repo_url(repo_url)
    sha = (commit or "").strip()
    if not repo or not _HEX_SHA_RE.match(sha):
        return None
    return f"{repo}/commit/{sha}"


def get_package_version(package_name: str) -> str | None:
    """Return installed distribution version, or ``None`` if unavailable."""
    try:
        return importlib.metadata.version(package_name)
    except importlib.metadata.PackageNotFoundError:
        return None


def get_dist_git_commit(dist_name: str) -> tuple[str | None, str | None]:
    """Return ``(commit_sha, repo_url)`` from PEP 610 ``direct_url.json`` if present."""
    try:
        dist = importlib.metadata.distribution(dist_name)
    except importlib.metadata.PackageNotFoundError:
        return None, None
    raw = dist.read_text("direct_url.json")
    if not raw:
        return None, None
    try:
        parsed = json.loads(raw)
    except ValueError:
        return None, None
    if not isinstance(parsed, dict):
        return None, None
    vcs_info = parsed.get("vcs_info")
    commit = vcs_info.get("commit_id") if isinstance(vcs_info, dict) else None
    repo = normalize_repo_url(parsed.get("url"))
    clean_commit = (
        str(commit).strip() if commit and _HEX_SHA_RE.match(str(commit).strip()) else None
    )
    return clean_commit, repo


@lru_cache(maxsize=8)
def _git_info_for_dir(directory: str) -> tuple[str | None, str | None]:
    path = Path(directory)
    if not path.is_dir():
        return None, None
    try:
        rev = subprocess.run(
            ["git", "-C", str(path), "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            timeout=2.0,
            check=False,
        )
        if rev.returncode != 0:
            return None, None
        commit = rev.stdout.strip()
        if not _HEX_SHA_RE.match(commit):
            return None, None
        ref_proc = subprocess.run(
            ["git", "-C", str(path), "rev-parse", "--abbrev-ref", "HEAD"],
            capture_output=True,
            text=True,
            timeout=2.0,
            check=False,
        )
        ref = ref_proc.stdout.strip() if ref_proc.returncode == 0 else None
        if ref == "HEAD":
            tag_proc = subprocess.run(
                ["git", "-C", str(path), "describe", "--tags", "--exact-match"],
                capture_output=True,
                text=True,
                timeout=2.0,
                check=False,
            )
            ref = tag_proc.stdout.strip() if tag_proc.returncode == 0 else None
        return commit, (ref or None)
    except FileNotFoundError, OSError, subprocess.TimeoutExpired:
        return None, None


def _read_build_info_file(path: Path) -> dict[str, Any]:
    if not path.is_file():
        return {}
    try:
        parsed = json.loads(path.read_text(encoding="utf-8"))
    except OSError, ValueError:
        return {}
    return parsed if isinstance(parsed, dict) else {}


def _nonempty(value: Any) -> str | None:
    if value is None:
        return None
    text = str(value).strip()
    return text or None


def collect_package_build_info(
    *,
    name: str,
    env_prefix: str,
    repo_url: str,
    pipeline_url: str,
    module_file: str | None = None,
    build_info_file: Path | None = None,
) -> dict[str, Any]:
    """Assemble standardized build/version metadata for a Python service package."""
    file_env = _nonempty(os.environ.get(f"{env_prefix}_BUILD_INFO_FILE"))
    resolved_file = (
        Path(build_info_file)
        if build_info_file is not None
        else (Path(file_env) if file_env else _DEFAULT_BUILD_INFO_PATH)
    )
    raw = _read_build_info_file(resolved_file)
    # Guard against accidentally reading another package's /app/build-info.json.
    if raw.get("name") and str(raw.get("name")).strip() != name:
        raw = {}

    def _pick(key: str, env_suffix: str, default: str | None = None) -> str | None:
        return (
            _nonempty(os.environ.get(f"{env_prefix}_{env_suffix}"))
            or _nonempty(raw.get(key))
            or default
        )

    git_commit = _pick("git_commit", "GIT_COMMIT")
    git_ref = _pick("git_ref", "GIT_REF")
    build_source = _pick("build_source", "BUILD_SOURCE")

    if not git_commit and module_file:
        source_root = Path(module_file).resolve().parent
        for candidate in (source_root, *source_root.parents[:3]):
            if (candidate / ".git").exists():
                detected_commit, detected_ref = _git_info_for_dir(str(candidate))
                if detected_commit:
                    git_commit = detected_commit
                    git_ref = git_ref or detected_ref
                    build_source = build_source or "source"
                break

    if not build_source:
        build_source = (
            "ci" if _pick("build_run_id", "BUILD_RUN_ID") else ("docker" if raw else "unknown")
        )

    resolved_repo = normalize_repo_url(_pick("repo_url", "REPO_URL", repo_url)) or repo_url
    resolved_pipeline = (
        sanitize_http_url(_pick("pipeline_url", "PIPELINE_URL", pipeline_url)) or pipeline_url
    )
    build_run_id = _pick("build_run_id", "BUILD_RUN_ID")
    build_run_url = sanitize_http_url(_pick("build_run_url", "BUILD_URL"))
    if not build_run_url and build_run_id and resolved_repo:
        build_run_url = f"{resolved_repo}/actions/runs/{build_run_id}"

    docker_image = _pick("docker_image", "DOCKER_IMAGE")
    docker_tag = _pick("docker_tag", "DOCKER_TAG")
    docker_target = _pick("docker_target", "DOCKER_TARGET")
    built_at = _pick("built_at", "BUILT_AT")

    subcomponents: dict[str, dict[str, Any]] = {}
    raw_subs = raw.get("subcomponents")
    if isinstance(raw_subs, dict):
        for key, item in raw_subs.items():
            if not isinstance(item, dict):
                continue
            sub_repo = normalize_repo_url(item.get("repo_url"))
            sub_commit = _nonempty(item.get("git_commit"))
            entry: dict[str, Any] = {
                "name": _nonempty(item.get("name")) or str(key),
                "version": _nonempty(item.get("version")),
            }
            if sub_commit:
                entry["git_commit"] = sub_commit
            if sub_repo:
                entry["repo_url"] = sub_repo
            sub_commit_url = sanitize_http_url(item.get("commit_url")) or make_commit_url(
                sub_repo, sub_commit
            )
            if sub_commit_url:
                entry["commit_url"] = sub_commit_url
            sub_pipeline = sanitize_http_url(item.get("pipeline_url"))
            if sub_pipeline:
                entry["pipeline_url"] = sub_pipeline
            subcomponents[str(key)] = entry

    return {
        "name": name,
        "version": get_package_version(name) or _nonempty(raw.get("version")),
        "git_commit": git_commit,
        "git_ref": git_ref,
        "docker_image": docker_image,
        "docker_tag": docker_tag,
        "docker_target": docker_target,
        "built_at": built_at,
        "build_source": build_source,
        "repo_url": resolved_repo,
        "commit_url": make_commit_url(resolved_repo, git_commit),
        "pipeline_url": resolved_pipeline,
        "build_run_id": build_run_id,
        "build_run_url": build_run_url,
        "python_version": platform.python_version(),
        "subcomponents": subcomponents,
    }


def get_local_speech_build_info(*, build_info_file: Path | None = None) -> dict[str, Any]:
    """Return build metadata for ``local-speech-server`` and its bundled components."""
    return collect_package_build_info(
        name="local-speech-server",
        env_prefix="LOCAL_SPEECH",
        repo_url=LOCAL_SPEECH_REPO_URL,
        pipeline_url=LOCAL_SPEECH_PIPELINE_URL,
        module_file=__file__,
        build_info_file=build_info_file,
    )


def utc_now_iso() -> str:
    return datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")
