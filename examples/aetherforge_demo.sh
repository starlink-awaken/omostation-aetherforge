#!/usr/bin/env bash
# AetherForge 入口演示。
# 运行：cd omostation-aetherforge && uv run bash examples/aetherforge_demo.sh
set -euo pipefail
uv run aetherforge --help | head -30
echo
uv run aetherforge-mcp --help | head -20 || true
