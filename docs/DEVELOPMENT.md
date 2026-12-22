---
type: ssot
owner: governance-team
last_updated: 2026-09-03
last-reviewed: 2026-09-18
---

# Development Guide

Thank you for contributing to this project. This guide covers how to set up a local development environment, run tests, and submit changes.

## Development Environment

1. Install Python 3.13+ and [uv](https://docs.astral.sh/uv/).
2. Clone the workspace recursively:
   ```bash
   git clone --recursive https://github.com/starlink-awaken/omostation.git
   cd omostation/projects/aetherforge
   ```
3. Create a virtual environment and install dependencies:
   ```bash
   uv sync
   ```
   Documentation tooling is optional. Install it before a strict documentation build:
   ```bash
   uv sync --extra docs
   ```
4. Run the test suite:
   ```bash
   uv run pytest
   ```

To build the documentation with warnings treated as errors, run:

```bash
uv run --extra docs mkdocs build --strict
```

## Project Structure

- `src/` — Source code
- `tests/` — Tests
- `docs/` — Documentation
- `README.md` — Project overview

## Coding Conventions

- Follow the existing style in the codebase.
- Add tests for new functionality.
- Keep documentation in sync with code changes.

## Submitting Changes

1. Open an issue to discuss large changes.
2. Create a feature branch from `main`.
3. Make focused commits with clear messages.
4. Ensure tests pass locally.
5. Open a pull request and fill out the template.

## Releasing

See [RELEASE.md](https://github.com/starlink-awaken/omostation-aetherforge/blob/main/RELEASE.md) for the release checklist.
