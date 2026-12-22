"""Regression tests for the Magpie-backed M1 synchronizer."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path


def _load_m1_sync():
    script = Path(__file__).parents[3] / "scripts" / "m1-sync.py"
    spec = importlib.util.spec_from_file_location("m1_sync_for_test", script)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_magpie_pricing_converts_string_token_prices(monkeypatch) -> None:
    module = _load_m1_sync()
    monkeypatch.setattr(
        module,
        "gateway_models",
        lambda *, timeout: [
            {
                "id": "provider/model-a",
                "pricing": {"prompt": "0.000001", "completion": "0.000002"},
            }
        ],
    )

    pricing = module.fetch_magpie_pricing()

    assert pricing == {
        "provider/model-a": {
            "cost_per_1k_input": 0.001,
            "cost_per_1k_output": 0.002,
        }
    }


def test_magpie_pricing_unique_suffix_match_is_supported() -> None:
    module = _load_m1_sync()
    pricing = {"provider/model-a": {"cost_per_1k_input": 0.001}}

    assert module.find_magpie_pricing(pricing, "model-a") == {"cost_per_1k_input": 0.001}


def test_magpie_fallback_filters_generic_router_models(monkeypatch) -> None:
    module = _load_m1_sync()
    monkeypatch.setattr(
        module,
        "gateway_models",
        lambda *, timeout: [
            {"id": "router/model", "owned_by": "aetherforge"},
            {
                "id": "claude-sonnet",
                "owned_by": "claude",
                "display_name": "Claude Sonnet",
                "context_window": 200000,
                "modalities": {"input": ["text", "image"], "output": ["text"]},
                "tool_call": True,
                "reasoning": True,
            },
        ],
    )

    models = module.fetch_magpie_models("anthropic")

    assert [model["id"] for model in models] == ["claude-sonnet"]
    assert models[0]["context"] == 200000
    assert module.normalize_capabilities(models[0]) == ["chat", "vision", "tools", "reasoning"]


def test_legacy_model_function_name_uses_magpie_without_cli(monkeypatch) -> None:
    module = _load_m1_sync()
    monkeypatch.setattr(
        module,
        "fetch_magpie_models",
        lambda provider: [{"id": f"{provider}/fallback"}],
    )

    assert module.fetch_brew_models("openai") == [{"id": "openai/fallback"}]


def test_legacy_model_function_name_returns_empty_when_magpie_unavailable(monkeypatch) -> None:
    module = _load_m1_sync()
    monkeypatch.setattr(module, "fetch_magpie_models", lambda provider: [])

    assert module.fetch_brew_models("openai") == []


def test_dry_run_reports_preview_without_writing(monkeypatch, tmp_path: Path, capsys) -> None:
    module = _load_m1_sync()
    target = tmp_path / "m1-models"
    monkeypatch.setattr(module, "M1_MODEL_DIR", target)
    monkeypatch.setattr(module, "fetch_magpie_pricing", lambda: {})
    monkeypatch.setattr(module, "fetch_magpie_models", lambda provider: [{"id": f"{provider}/model"}])
    monkeypatch.setattr(sys, "argv", ["m1-sync.py", "--dry-run", "--providers", "openai"])

    module.main()

    output = capsys.readouterr().out
    assert "would write to M1 YAML" in output
    assert not target.exists()
