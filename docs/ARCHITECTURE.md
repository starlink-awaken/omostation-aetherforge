---
type: ssot
owner: governance-team
last_updated: 2026-09-03
last-reviewed: 2026-09-18
lifecycle: entry
status: active
---

# AetherForge Architecture

> Architecture overview for **AetherForge**. For the full workspace architecture, see [`https://github.com/starlink-awaken/omostation/blob/main/ARCHITECTURE.md`](https://github.com/starlink-awaken/omostation/blob/main/../ARCHITECTURE.md).

## Responsibilities

AetherForge is part of the eCOS v6 workspace. See the [repository README](https://github.com/starlink-awaken/omostation-aetherforge/blob/main/README.md) for a one-line description and the [capability map](https://github.com/starlink-awaken/omostation-aetherforge/blob/main/CAPABILITY-MAP.md) for capability mapping.

## Key Surfaces

- `packages/gateway/` — LLM Gateway (ModelGateway, ModelScheduler, CredentialsManager, Magpie gateway sync, SSOT loader)
- `packages/mesh/` — Compute Mesh (topology discovery, node scheduler, worker pool)
- `packages/swarm/` — Swarm Engine (GraphWorkflow, Hatcher, IntelligentAgent, risk/trust/pi, digital brain workers)
- `src/aetherforge/` — Core (CLI, MCP server, triage router, route scheduler)

## Architecture

### Model Routing (3-tier)

| Tier | Source | Models | Routing |
|------|--------|--------|---------|
| Local | omlxcd Unix-socket API | Runtime inventory | AetherForge alias → omlxc physical placement |
| Cloud Paid | DeepSeek, OpenRouter, Anthropic | 74 | Registry → SSOTProviderAdapter → direct API |
| Cloud Free/Forward | GLM, Kimi, MiniMax, Nvidia, etc. | 47 | Magpie → CredentialsManager → SSOTProviderAdapter |

### Key Components

- **ModelGateway** — Unified LLM entry point with K1 detection, logical aliases, migration modes, and AetherForge-owned cloud policy
- **OmlxcClient** — Typed bounded UDS client for route planning, chat/SSE, and embeddings; it never reads omlxc files or invokes its CLI
- **IntelligentAgent** — 5-layer decision chain: Risk Gate → MOS Memory → LLM → Decision Record → Trust Feedback
- **GraphWorkflow** — DAG-based workflow engine with checkpoint/resume, admission grants, retry policy
- **Hatcher** — Agent factory spawning CLI subprocesses, internal threads, or external agent CLIs
- **RiskEngine** — 5-level dynamic safety gate (L0 auto → L4 forbidden) with trust accumulation
- **Magpie Adapter** — Reads provider catalog and quota projections from the local Magpie gateway. Legacy cc-switch/CodexBar import paths do not execute.

## Design Notes

- Runtime facts (counts, ports, health) are intentionally not maintained here. Use the workspace registries and project source as the truth.
- The authenticated `9290` OpenAI facade remains the public local entry. The optional `4000` transition listener uses the same aiohttp application and `ModelGateway` singleton, so it cannot create a second inference path. Inventory cliffs from omlxcd (`inventory_drop`) are observed on `GET /v1/compute`; `GET /health` stays an identity-only liveness probe.
- `legacy` is rollback-only. `shadow` adds only a read-only plan. `active` routes local work exclusively through omlxc; hybrid may enter the existing cloud chain only after typed unavailable/capacity/timeout failures, while K1 fails closed.
- For boundaries and call chains, read the [boundary guide](https://github.com/starlink-awaken/omostation-aetherforge/blob/main/BOUNDARY.md) and [call chain guide](https://github.com/starlink-awaken/omostation-aetherforge/blob/main/CALLCHAIN.md).
- For developer rules, read [AGENTS.md](https://github.com/starlink-awaken/omostation-aetherforge/blob/main/AGENTS.md).

## Component Overview

```mermaid
graph TD
    User([User / Agent])
    N0[Gateway]
    N1[Mesh]
    N2[Swarm]
    Core[Core]
    N0 --> N1
    N1 --> N2
    N2 --> Core
    User --> Core
```

- Arrows show typical interaction flow, not strict call direction.
- See the [call chain guide](https://github.com/starlink-awaken/omostation-aetherforge/blob/main/CALLCHAIN.md) for detailed call chains.
