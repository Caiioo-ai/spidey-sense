# Contributing to `@caiioo/spidey-sense`

New ideas, bug reports, red-team bypasses, false-positive reports, harness adapters, and pull requests are all warmly welcome!

We open-sourced Spidey-Sense because long-running autonomous agents need practical, low-latency, open safety primitives — and no single team will discover every edge case alone.

## Great Places to Contribute

1. **Red-team bypasses & false positives** — Found a prompt-injection or secret-exfil bypass we missed, or a benign developer workflow that got flagged? Open an issue or PR with a minimal reproduction test case!
2. **Harness & framework adapters** — Native hooks, wrappers, or docs for Codex, Windsurf, Gemini CLI, OpenClaw, Aider, Cline, CrewAI, Python/Go/Rust runtimes, or HTTP/SSE MCP proxies.
3. **Bio-inspired circuit experiments** — Better tension/provenance graph dynamics, local embedding adapters, working-memory expectancy models, or ablation benchmarks.
4. **OS-sandbox pairings** — Reference recipes combining Spidey-Sense with Docker, Bubblewrap, macOS `sandbox-exec`, or read-only Postgres roles.

## Local Development

```bash
npm install
npm run build
npm run typecheck
npm test
```

## Notes on Upstream Sync (Anti-Drift)

The core Portia Spidey-Sense safety modules under `core/safety/` are also embedded in [Caiioo](https://caiioo.ai) and kept automatically in sync via Caiioo's anti-drift pipeline (recorded in `.spidey-sense-sync.json`).

- **You can still open PRs directly against this repository** — including changes to `core/safety/`!
- When we merge a community PR here, we upstream it into Caiioo so both stay in sync, and our automated sync workflow opens a PR rather than overwriting community commits.

## Code Principles

- **Zero cloud calls & zero telemetry** in the core guard.
- **Zero plaintext secrets** persisted in session files, audit logs, or error messages.
- **Zero-regex security physics & benign controls** — avoid rigid keyword/regex heuristic checkers; include benign control tests alongside attack tests.
- **Cross-runtime SDK core** — keep `src/guard.ts`, `src/learned-patterns.ts`, `src/normalize-tool.ts`, and `core/` free of Node-only APIs so the SDK bundle runs identically in Node, Bun, Deno, Cloudflare Workers, and browsers.
