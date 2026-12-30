---
name: Bypass or Bug Report
about: Report an accidental wipe or prompt-injection bypass, false positive, or CLI/proxy bug
title: "[bypass/bug] "
labels: bug
---

## What happened?
Describe the tool call, user goal, and what Spidey-Sense decided vs. what you expected.

## Minimal Reproduction
```bash
npx -y @caiioo/spidey-sense check \
  --goal "..." \
  --tool "..." \
  --args '{...}'
```

## Environment
- Host agent (Claude Code, Cursor, Codex, MCP Proxy, SDK):
- Node version:
- Mode (`ask` / `nudge` / `strict` / `shadow`):
