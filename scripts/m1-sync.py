#!/usr/bin/env python3
"""m1-sync — M1 SSOT model definition synchronizer.

Reads from:
- Magpie local model catalog (model metadata and pricing)

Writes to:
- M1 model/*.yaml (merged model definitions)

Usage:
    m1-sync [--dry-run] [--providers anthropic,openai,deepseek]
"""

import sys
from datetime import UTC, datetime
from pathlib import Path

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

# ── Paths ──────────────────────────────────────────────────────────────────
from llm_gateway.magpie_client import gateway_models

from aetherforge._paths import M1_MODEL_DIR

# ── Provider map ───────────────────────────────────────────────────────────
# Magpie provider id → M1 compute_engine ref
#
# The historical ENG-CC-SWITCH engine reference is retained for SSOT
# Historical engine identifiers remain for SSOT compatibility. Runtime catalog
# and pricing data now come from Magpie.
PROVIDERS = {
    "anthropic": {"engine": "ENG-ANTHROPIC-CLOUD"},
    "openai":    {"engine": "ENG-OPENROUTER-CLOUD"},
    "deepseek":  {"engine": "ENG-DEEPSEEK-CLOUD"},
    "google":    {"engine": "ENG-CC-SWITCH"},
    "zhipuai":   {"engine": "ENG-CC-SWITCH"},
    "kimi-for-coding": {"engine": "ENG-CC-SWITCH"},
    "minimax":   {"engine": "ENG-CC-SWITCH"},
}

MAGPIE_PROVIDER_ALIASES = {
    "anthropic": {"anthropic", "claude"},
    "openai": {"openai", "codex"},
    "deepseek": {"deepseek"},
    "google": {"google", "gemini"},
    "zhipuai": {"zhipu", "zhipuai", "glm"},
    "kimi-for-coding": {"kimi", "moonshot", "kimi-for-coding"},
    "minimax": {"minimax"},
}


def fetch_magpie_models(provider: str) -> list[dict]:
    """Return provider-owned Magpie models in the synchronizer shape.

    Generic router models owned by ``aetherforge`` are deliberately excluded.
    Magpie is the only catalog source for this lookup.
    """
    owners = MAGPIE_PROVIDER_ALIASES.get(provider, {provider})
    try:
        rows = gateway_models(timeout=5.0)
    except Exception as exc:
        print(f"  ⚠️  Magpie model catalog {provider} error: {exc}")
        return []
    if rows is None:
        print(f"  ⚠️  Magpie model catalog {provider} unavailable")
        return []
    models = []
    for row in rows:
        owner = str(row.get("owned_by") or "").lower()
        if owner not in owners:
            continue
        model_id = row.get("id")
        if not isinstance(model_id, str) or not model_id:
            continue
        models.append(
            {
                "id": model_id,
                "name": row.get("display_name") or model_id,
                "context": row.get("context_window") or row.get("context_length"),
                "modalities": row.get("modalities"),
                "tool_call": bool(row.get("tool_call")),
                "reasoning": bool(row.get("reasoning")),
            }
        )
    return models


def fetch_brew_models(provider: str) -> list[dict]:
    """Compatibility name for the Magpie-only model catalog lookup.

    The old ``models`` CLI was a second catalog source and could silently
    produce a different M1 snapshot. It is intentionally no longer invoked.
    Keep this function name for callers of the historical synchronizer API.
    """
    return fetch_magpie_models(provider)


def fetch_magpie_pricing() -> dict[str, dict[str, float]]:
    """Fetch per-token pricing from the local Magpie model catalog.

    Magpie exposes prompt/completion prices per token.  M1 YAML stores prices
    per 1K tokens, so this function performs the unit conversion and returns
    only the small normalized pricing map.
    """
    pricing = {}
    try:
        models = gateway_models(timeout=5.0)
    except Exception as e:
        print(f"  ⚠️  Magpie model catalog error: {e}")
        return pricing
    if models is None:
        print("  ⚠️  Magpie model catalog unavailable; continuing without catalog pricing")
        return pricing

    for model in models:
        model_id = model.get("id")
        raw = model.get("pricing")
        if not isinstance(model_id, str) or not isinstance(raw, dict):
            continue
        normalized: dict[str, float] = {}
        for source_key, target_key in (
            ("prompt", "cost_per_1k_input"),
            ("completion", "cost_per_1k_output"),
        ):
            value = raw.get(source_key)
            if isinstance(value, bool) or value is None:
                continue
            try:
                normalized[target_key] = round(float(value) * 1000, 6)
            except (TypeError, ValueError):
                continue
        if normalized:
            pricing[model_id] = normalized
    return pricing


def find_magpie_pricing(pricing: dict[str, dict[str, float]], model_id: str) -> dict[str, float]:
    """Match an M1 model id to Magpie's exact id or a safe suffix match."""
    exact = pricing.get(model_id)
    if exact is not None:
        return exact
    lowered = model_id.lower()
    matches = [value for key, value in pricing.items() if key.lower().endswith(lowered)]
    return matches[0] if len(matches) == 1 else {}


def normalize_capabilities(model: dict) -> list[str]:
    """Derive capabilities from Magpie catalog model data."""
    caps = ["chat"]
    raw_modalities = model.get("modalities") or ""
    if isinstance(raw_modalities, dict):
        values = []
        for value in raw_modalities.values():
            if isinstance(value, list):
                values.extend(str(item) for item in value)
            elif value:
                values.append(str(value))
        modalities = " ".join(values).lower()
    else:
        modalities = str(raw_modalities).lower()
    if "image" in modalities or "vision" in modalities:
        caps.append("vision")
    if model.get("tool_call"):
        caps.append("tools")
    if model.get("reasoning"):
        caps.append("reasoning")
    return caps


def parse_context(ctx_str: str | None) -> int:
    """Parse context string like '200k', '1M', '128K' to integer."""
    if not ctx_str:
        return 128000
    ctx_str = str(ctx_str).upper().replace(",", "").strip()
    if ctx_str.endswith("M"):
        return int(float(ctx_str[:-1]) * 1_000_000)
    elif ctx_str.endswith("K"):
        return int(float(ctx_str[:-1]) * 1_000)
    return int(ctx_str) if ctx_str.isdigit() else 128000


def sync_provider(
    provider: str,
    dry_run: bool = False,
    magpie_pricing: dict[str, dict[str, float]] | None = None,
) -> tuple[int, int]:
    """Sync a single provider's model definitions.

    Returns (source_model_count, written_count).
    """
    catalog_models = fetch_brew_models(provider)
    if not catalog_models:
        return 0, 0

    magpie_pricing = magpie_pricing or {}
    engine = PROVIDERS[provider]["engine"]

    models_out = []
    for bm in catalog_models:
        mid = bm.get("id")
        if not mid:
            continue

        # Merge pricing from the Magpie catalog.
        cost = find_magpie_pricing(magpie_pricing, mid)
        inp_cost = cost.get("cost_per_1k_input", None)
        out_cost = cost.get("cost_per_1k_output", None)

        # Keep any provider-supplied catalog pricing as a compatibility fallback.
        if inp_cost is None and bm.get("input_cost") is not None:
            inp_cost = round(float(bm["input_cost"]) / 1000, 6)
        if out_cost is None and bm.get("output_cost") is not None:
            out_cost = round(float(bm["output_cost"]) / 1000, 6)

        model_entry = {
            "model_id": mid,
            "display_name": bm.get("name", mid),
            "cost_per_1k_input": inp_cost if inp_cost else 0,
            "cost_per_1k_output": out_cost if out_cost else 0,
            "context_window": parse_context(bm.get("context")),
            "capabilities": normalize_capabilities(bm),
        }
        models_out.append(model_entry)

    # Write YAML with governance metadata
    data = {
        "type": "ModelDefinition",
        "status": "active",
        "engine_ref": engine,
        "model_driven_refs": {
            "source": "magpie",
            "synced_at": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        },
        "governance": {
            "owner": "aetherforge-gateway",
            "steward": "m1-sync",
            "freshness_policy": "weekly",
        },
        "models": models_out,
    }

    fname = f"MODEL-BREW-{provider.upper()}.yaml"
    path = M1_MODEL_DIR / fname

    if dry_run:
        print(f"  📄 Would write {fname} ({len(models_out)} models)")
    else:
        with open(path, "w") as f:
            yaml.dump(data, f, default_flow_style=False, allow_unicode=True, sort_keys=False)
        print(f"  ✅ {fname} ({len(models_out)} models)")

    return len(catalog_models), len(models_out)


def main():
    import argparse
    parser = argparse.ArgumentParser(description="M1 SSOT model definition synchronizer")
    parser.add_argument("--dry-run", action="store_true", help="Don't write files")
    parser.add_argument(
        "--providers",
        default=",".join(PROVIDERS.keys()),
        help="Comma-separated providers (default: all)",
    )
    args = parser.parse_args()

    if not args.dry_run:
        M1_MODEL_DIR.mkdir(parents=True, exist_ok=True)
    providers = [p.strip() for p in args.providers.split(",") if p.strip()]
    total_source = 0
    total_written = 0

    print("🔁 Syncing M1 model definitions from Magpie")
    print(f"   Providers: {', '.join(providers)}")
    print(f"   Output:    {M1_MODEL_DIR}")
    print(f"   {'[DRY RUN]' if args.dry_run else ''}")
    print()

    magpie_pricing = fetch_magpie_pricing()
    for provider in providers:
        print(f"  {provider}...")
        source_count, written_cnt = sync_provider(
            provider, dry_run=args.dry_run, magpie_pricing=magpie_pricing
        )
        total_source += source_count
        total_written += written_cnt

    print()
    action = "would write" if args.dry_run else "written"
    print(f"✨ Done: {total_source} source models, {total_written} {action} to M1 YAML")


if __name__ == "__main__":
    main()
