---
type: ssot
owner: governance-team
last_updated: 2026-09-03
last-reviewed: 2026-12-23

lifecycle: entry
status: active
---

# AGENTS.md — AetherForge

> Scope: project-local developer guide for `aetherforge`.
> Workspace rules live in [`https://github.com/starlink-awaken/omostation/blob/main/AGENTS.md`](https://github.com/starlink-awaken/omostation/blob/main/AGENTS.md); project metadata lives in [`https://github.com/starlink-awaken/omostation/blob/main/docs/project-registry.yaml`](https://github.com/starlink-awaken/omostation/blob/main/docs/project-registry.yaml).

## Role

- Layer: X
- Stack: Python / uv / pytest
- Responsibility: 能力与算力框架，承载 gateway/mesh/swarm 能力

Do not copy volatile facts such as test counts, tool counts, service counts, ports, or current health into this file.

## Before Editing

1. Read this file and [`CLAUDE.md`](CLAUDE.md) when it exists.
2. Check `git status --short` inside this project and at the workspace root.
3. Read the specific source or tests you are about to change.
4. Prefer project-local commands and targeted tests.

## Commands

    ```bash
    uv sync
uv run pytest
uv run ruff check "packages/" "src/"
    ```

## Key Files

- `packages/gateway/`
- `packages/mesh/`
- `packages/swarm/`
- `src/aetherforge/`

## Gotchas

- Dependabot 语言依赖分组仅含 minor/patch（`update-types`），跨大版本单独开 PR；`groups` 配 `patterns: ["*"]` 会绕过 `ignore` 的 semver-major 限制。

- `归档能力合并关系以 docs/project-registry.yaml 的 archived 段为准。`
- `跨层能力暴露应走 BOS/Agora，不直接绕入口。`

## Verification

- Documentation-only changes: run `uv run --with "pyyaml" python "https://github.com/starlink-awaken/omostation/blob/main/bin/ssot/doc-ssot-lint.py" --json` from this project or from the workspace root.
- Code changes: run the narrowest relevant project test first, then broaden if shared contracts changed.
- Cross-layer behavior: verify the caller and the callee, not just the touched module.

## SSOT Pointers

- Workspace architecture: [`https://github.com/starlink-awaken/omostation/blob/main/ARCHITECTURE.md`](https://github.com/starlink-awaken/omostation/blob/main/ARCHITECTURE.md)
- Layer index: [`https://github.com/starlink-awaken/omostation/blob/main/LAYER-INDEX.md`](https://github.com/starlink-awaken/omostation/blob/main/LAYER-INDEX.md)
- Project metadata: [`https://github.com/starlink-awaken/omostation/blob/main/docs/project-registry.yaml`](https://github.com/starlink-awaken/omostation/blob/main/docs/project-registry.yaml)
- Runtime state: [`https://github.com/starlink-awaken/omostation/blob/main/.omo/state/system.yaml`](https://github.com/starlink-awaken/omostation/blob/main/.omo/state/system.yaml)（运行态文件，未入库；按需用 `bin/gac/materialize-system-state.py` 物化）
