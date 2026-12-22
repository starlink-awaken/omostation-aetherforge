"""Hermetic tests for the read-only Magpie adapter."""

from __future__ import annotations

import json
import os
from unittest.mock import patch

from llm_gateway import magpie_client


class _Response:
    def __init__(self, payload: dict):
        self._payload = json.dumps(payload).encode()

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False

    def read(self):
        return self._payload


def test_fetch_magpie_quota_normalizes_primary_window():
    payload = {
        "data": [
            {
                "provider": "codex",
                "windows": [
                    {"name": "credits", "used": 50, "remaining": 50, "aside": False},
                    {"name": "extra", "used": 100, "remaining": 0, "aside": True},
                ],
            }
        ]
    }
    with patch.object(magpie_client.urllib.request, "urlopen", return_value=_Response(payload)):
        result = magpie_client.fetch_magpie_quota("openai")
    assert result["status"] == "available"
    assert result["source"] == "magpie"
    assert result["used_pct"] == 50
    assert result["remaining_pct"] == 50
    assert result["quota_known"] is True


def test_fetch_magpie_quota_keeps_no_window_unknown():
    payload = {"data": [{"provider": "grok", "windows": []}]}
    with patch.object(magpie_client.urllib.request, "urlopen", return_value=_Response(payload)):
        result = magpie_client.fetch_magpie_quota("grok")
    assert result["status"] == "available"
    assert result["quota_known"] is False
    assert result["used_pct"] is None


def test_fetch_magpie_quota_does_not_turn_unreadable_into_zero():
    with patch.object(magpie_client.urllib.request, "urlopen", side_effect=TimeoutError("slow")):
        result = magpie_client.fetch_magpie_quota("codex")
    assert result["status"] == "unavailable"
    assert result["source"] == "magpie"


def test_gateway_models_returns_countable_catalog():
    payload = {"data": [{"id": "pool-code"}, {"id": "pool-reason"}]}
    with patch.object(magpie_client.urllib.request, "urlopen", return_value=_Response(payload)):
        models = magpie_client.gateway_models()
    assert models == payload["data"]


def test_magpie_adapter_rejects_non_loopback_url():
    with patch.dict(os.environ, {"MAGPIE_URL": "https://example.invalid"}):
        assert magpie_client.gateway_models() is None
        assert magpie_client.magpie_health()["status"] == "unavailable"
