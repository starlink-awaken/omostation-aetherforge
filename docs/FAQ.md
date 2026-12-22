---
type: ssot
owner: governance-team
last_updated: 2026-09-03
last-reviewed: 2026-09-18
---

# AetherForge FAQ

## What is AetherForge?

AetherForge is the eCOS v6 gateway/mesh/swarm framework. See the [repository README](https://github.com/starlink-awaken/omostation-aetherforge/blob/main/README.md) for a quick overview and the [capability map](https://github.com/starlink-awaken/omostation-aetherforge/blob/main/CAPABILITY-MAP.md) for capabilities.

## How do I run tests?

See the **Quick Start** section in the [repository README](https://github.com/starlink-awaken/omostation-aetherforge/blob/main/README.md).

## How do I contribute?

Read [CONTRIBUTING.md](https://github.com/starlink-awaken/omostation-aetherforge/blob/main/CONTRIBUTING.md) and [CODE_OF_CONDUCT.md](https://github.com/starlink-awaken/omostation-aetherforge/blob/main/CODE_OF_CONDUCT.md).

## Where are runtime facts (counts, ports, health)?

They are intentionally not maintained in project Markdown. Use the workspace registries:

- [`https://github.com/starlink-awaken/omostation/blob/main/docs/project-registry.yaml`](https://github.com/starlink-awaken/omostation/blob/main/docs/project-registry.yaml)
- [`https://github.com/starlink-awaken/omostation/blob/main/protocols/port-registry.yaml`](https://github.com/starlink-awaken/omostation/blob/main/protocols/port-registry.yaml)
- [`.omo/state/system.yaml`](https://github.com/starlink-awaken/omostation/blob/main/.omo/state/system.yaml) (via `omo state sync`)

## How do I report a bug or security issue?

- Bugs: open a GitHub issue.
- Security: see [SECURITY.md](https://github.com/starlink-awaken/omostation-aetherforge/blob/main/SECURITY.md) for responsible disclosure.

## License

MIT — see [LICENSE](https://github.com/starlink-awaken/omostation-aetherforge/blob/main/LICENSE).
