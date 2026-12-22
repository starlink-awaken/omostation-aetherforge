"""只读 Magpie 网关适配器。

Magpie 是外部 Provider、订阅账户和配额的统一边界。这个模块只读取
Magpie 的本机 HTTP 端点，不读取配置文件中的密钥，也不把任何密钥带回
调用方。
"""

from __future__ import annotations

import json
import os
import urllib.error
import urllib.request
from typing import Any
from urllib.parse import urlparse

DEFAULT_MAGPIE_URL = "http://127.0.0.1:3425"
_PROVIDER_ALIASES = {
    "anthropic": "claude",
    "openai": "codex",
}


def magpie_base_url() -> str:
    """Return the configured local Magpie URL without a trailing slash."""
    raw = os.environ.get("MAGPIE_URL", DEFAULT_MAGPIE_URL).rstrip("/")
    parsed = urlparse(raw)
    if parsed.scheme not in {"http", "https"} or parsed.username or parsed.password:
        raise ValueError("MAGPIE_URL must be an HTTP(S) URL without credentials")
    if parsed.hostname not in {"127.0.0.1", "localhost", "::1"}:
        raise ValueError("MAGPIE_URL must target loopback")
    return raw


def _get_json(path: str, *, timeout: float) -> dict[str, Any] | None:
    try:
        url = f"{magpie_base_url()}{path}"
    except ValueError:
        return None
    request = urllib.request.Request(url, headers={"Accept": "application/json"})  # noqa: S310
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:  # noqa: S310
            payload = json.loads(response.read().decode("utf-8"))
    except (OSError, urllib.error.URLError, TimeoutError, json.JSONDecodeError):
        return None
    return payload if isinstance(payload, dict) else None


def gateway_models(*, timeout: float = 3.0) -> list[dict[str, Any]] | None:
    """Read the model catalog. ``None`` means the gateway was not readable."""
    payload = _get_json("/v1/models", timeout=timeout)
    if payload is None:
        return None
    data = payload.get("data")
    if not isinstance(data, list):
        return []
    return [item for item in data if isinstance(item, dict)]


def quota_entries(*, timeout: float = 5.0) -> list[dict[str, Any]] | None:
    """Read Magpie quota entries without exposing credentials or raw payloads."""
    payload = _get_json("/v1/magpie/quotas?kept=1", timeout=timeout)
    if payload is None:
        return None
    data = payload.get("data")
    if not isinstance(data, list):
        return []
    return [item for item in data if isinstance(item, dict) and isinstance(item.get("provider"), str)]


def _select_entry(entries: list[dict[str, Any]], provider: str) -> dict[str, Any] | None:
    target = _PROVIDER_ALIASES.get(provider, provider)
    matching = [entry for entry in entries if entry.get("provider") == target]
    if not matching and target != provider:
        matching = [entry for entry in entries if entry.get("provider") == provider]
    if not matching:
        return None
    latest = [entry for entry in matching if entry.get("last") is True]
    return latest[-1] if latest else matching[-1]


def _numeric(value: Any) -> float | None:
    return float(value) if isinstance(value, (int, float)) and not isinstance(value, bool) else None


def normalize_magpie_entry(entry: dict[str, Any], provider: str) -> dict[str, Any]:
    """Normalize one already-read Magpie entry without another network call."""
    windows = entry.get("windows")
    windows = windows if isinstance(windows, list) else []
    usable = [window for window in windows if isinstance(window, dict) and not window.get("aside")]
    if not usable:
        usable = [window for window in windows if isinstance(window, dict)]
    window = usable[0] if usable else {}
    used = _numeric(window.get("used"))
    remaining = _numeric(window.get("remaining"))
    limit = _numeric(window.get("limit"))
    if used is not None and remaining is not None and (limit is None or limit <= 0):
        limit = 100.0
    if used is not None and remaining is not None:
        used_pct = used if limit == 100.0 else (used / limit * 100 if limit else None)
        remaining_pct = remaining if limit == 100.0 else (remaining / limit * 100 if limit else None)
    else:
        used_pct = remaining_pct = None

    return {
        "status": "available",
        "source": "magpie",
        "provider": provider,
        "magpie_provider": entry.get("provider"),
        "quota_known": used_pct is not None and remaining_pct is not None,
        "limit": limit,
        "used": used,
        "remaining": remaining,
        "used_pct": used_pct,
        "remaining_pct": remaining_pct,
        "reset_at": window.get("resetsAt"),
        "balance": entry.get("balance"),
    }


def fetch_magpie_quota(provider: str, *, timeout: float = 5.0) -> dict[str, Any]:
    """Return one normalized quota record for a provider.

    ``status=unavailable`` means Magpie could not be read or has no matching
    provider. A matching entry without numeric windows remains available but
    has ``quota_known=False`` so callers do not turn missing data into zero.
    """
    entries = quota_entries(timeout=timeout)
    if entries is None:
        return {"status": "unavailable", "source": "magpie", "reason": "gateway quota endpoint unreadable"}
    entry = _select_entry(entries, provider)
    if entry is None:
        return {"status": "unavailable", "source": "magpie", "reason": "provider not present in Magpie"}
    return normalize_magpie_entry(entry, provider)


def magpie_health(*, timeout: float = 3.0) -> dict[str, Any]:
    """Return a bounded, secret-free gateway health summary."""
    try:
        url = magpie_base_url()
    except ValueError:
        return {"status": "unavailable", "source": "magpie", "reason": "invalid local gateway URL"}
    models = gateway_models(timeout=timeout)
    if models is None:
        return {"status": "unavailable", "source": "magpie", "url": url}
    return {"status": "OK", "source": "magpie", "url": url, "model_count": len(models)}
