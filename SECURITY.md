# Security Policy

## Reporting a Vulnerability

If you discover a security vulnerability in Caliper, please open a private security advisory on GitHub (`Security` -> `Advisories` -> `Report a vulnerability`) rather than a public issue.

## Safety & Governance Model

Caliper is designed for safe operation alongside autonomous AI agents:

- **No live ad-platform mutations:** Caliper never stores real ad-account credentials or mutates live campaigns.
- **Strict token separation:** The MCP server (`caliper mcp`) accepts only `agent` or `schedule` tokens and refuses human tokens. Agents can read, diagnose, simulate, design experiments, and create capped proposals, but cannot approve proposals.
- **Read-only safety caps:** Budget and holdout caps in `caliper.toml` `[safety]` are enforced server-side and cannot be modified by agents.
- **Deterministic provenance:** Every analysis run records an immutable `RunManifest` verifiable via `caliper replay <run_id>`.
