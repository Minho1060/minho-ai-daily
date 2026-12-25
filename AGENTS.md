# AGENTS.md — `minho-ai-daily`

## Project Overview

`minho-ai-daily` is a zero-dependency Python 3.9+ multi-source AI engineering daily digest focused on **Agent & Harness**, **RSI**, **Training & Post-Training**, **AI Infra**, and **Diffusion & Multimodal**.

- **SSOT archive**: `data/daily/YYYY-MM-DD.json`
- **Declarative config**: `site.config.json` (toggle/add sources, tracks, ranking weights, banned clichés)
- **Zero-build static site & Atom RSS**: `site/` (deployed via GitHub Pages)
- **Core CLI**: `python3 scripts/daily.py <sources|collect|curate|build|validate|eval|run>`

## Engineering Rules

1. **Zero third-party runtime dependencies**: Keep all code under `src/daily/` and `tests/` strictly Python 3.9+ standard library (`from __future__ import annotations`, no runtime `X | Y` inside `isinstance`, no `match/case`, no `tomllib`).
2. **Never commit secrets or local overrides**: API keys must stay in environment variables (`LLM_API_KEY`, `LLM_BASE_URL`, `LLM_MODEL`, `GITHUB_TOKEN`) or untracked `.env` / `site.config.local.json`.
3. **Anti-hallucination boundary**: Curated outputs reference candidates strictly by short ID (`E001`..`E080`). URLs, multi-source resonance links, and heat metrics are always hydrated deterministically by `src/daily/build.py`.
4. **Verify before committing**:
   ```bash
   python3 -m unittest discover -s tests -v
   python3 scripts/daily.py eval --mock
   python3 scripts/daily.py validate
   ```
5. **Local Agent Curation Mode**:
   ```bash
   python3 scripts/daily.py collect --out out/candidates.json --dump-for-agent
   # Write curated JSON to out/curated.json following the schema in src/daily/validate.py
   python3 scripts/daily.py build --candidates out/candidates.json --curated out/curated.json --curation-mode agent
   python3 scripts/daily.py validate
   ```
