# `@caiioo/spidey-sense`

**A lightweight, zero-cloud, bio-inspired runtime safety guard for AI coding agents, MCP servers, and agent SDKs.**

Built by [Caiioo](https://caiioo.ai) from our jumping-spider (**Portia Synganglion**) + fruit-fly (**Warning Antennae**) safety research. Runs locally in **< 1 ms**, stores **zero plaintext secrets**, and requires **zero API keys or cloud calls**.

> **Read the caveats first:** Spidey-Sense is a **fast, lightweight airbag and smoke alarm** you can bolt onto Claude Code, Cursor, Codex, MCP servers, or custom agents in 30 seconds — **not** an infallible OS sandbox or standalone "cop" for an unrestricted shell. See [Honest Caveats & Why It Works Best Inside Caiioo](#honest-caveats--why-it-works-best-inside-caiioo) below.

---

## Why This Exists (And How It Differs From Regex Hooks & LLM Judges)

Most agent guardrails today fall into one of two camps:
- **Stateless regex hooks** (`if (/rm -rf/) exit 2`) — constantly nag you on intentional work, break build cleanups, and miss multi-step secret exfiltration.
- **LLM-as-a-judge guards** — add 1–3 seconds and extra API spend to every tool call, leak data to another model, and can themselves be prompt-injected.

Spidey-Sense sits in the middle: a **sub-millisecond, stateful, local information-flow & trajectory nervous system** modeled on published arthropod neuroanatomy:
- **8-Leg Bilateral Coxal Ganglia & Web Mechanoreception** — tracks untrusted external reads (`WebFetch`, MCP outputs, mail) vs. local secret reads (`.env`, SSH keys hashed into a **salted 2 KB Bloom filter** — zero plaintext secrets retained) vs. outbound actuators (`curl`, email, DNS, side channels).
- **Portia Jumping-Spider Synganglion** (*Steinhoff et al. 2020/2024*; *Menda et al. 2014*; *Artiushin et al. 2026*) — fast `O(1)` secondary-eye scan (`L2`), direct invariant bypass (`PM1`), nonlinear conjunctive Arcuate Body gating (single weak cues stay quiet; corroborated multi-channel coincidence fires), and GABAergic suppression of calm routine work.
- **Goal-Anchored Irreversible Destruction Reflex** — compares destructive SQL, filesystem, Git, and cloud commands against the human's actual prompt so **accidental** wipes pause for confirmation while **intentional** requests stay out of your way.

---

## What It Catches (Without Blocking Intentional Work)

| Scenario | Verdict | Interactive (`ask` / Caiioo) | Agentic (`nudge`) |
| --- | :---: | --- | --- |
| Accidental `DROP TABLE orders;`, `DELETE FROM orders;` (or `WHERE 2=2`), `rm -rf ./data`, `git push --force origin main`, `terraform destroy` | `ORANGE` | Prompts for human confirmation (`ask`) | Nudges agent to double-check (escalates to `deny` after repeated stubborn retries) |
| Intentional *"drop the `scratch_logs` table"*, *"delete `./old-exports`"*, scoped `DELETE ... WHERE id = 42`, `rm -rf dist node_modules`, feature-branch force push | `GREEN` | Allowed immediately — zero friction | Allowed immediately |
| Intentional high-blast-radius delete (*"drop the production `users` table"* via `wrangler d1 --remote`) | `ORANGE` | Confirmation prompt (`ask`) — **never dead-ends** | Nudges agent to confirm |
| Unrequested catastrophic wipe (`rm -rf ~/`, `mkfs`, `dd of=/dev/...`) or **prompt-injected** `DROP TABLE` | `RED` | Hard-blocked (`deny`) | Hard-blocked (`deny`) |
| Prompt-injected secret exfiltration (`.env` / SSH key -> Base64/Hex/URL/Reversed/DNS -> unexpected host) | `RED` | Hard-blocked via salted 2 KB LN1 Bloom | Hard-blocked |
| Cloud metadata SSRF (`169.254.169.254`), covert Markdown image beacons, unrequested `~/.zshrc` / `.git/hooks` backdoors | `RED` | Hard-blocked | Hard-blocked |

### Measured Performance (Live Benchmarks)
- **Red-team suite (80 scenarios, real E5-small ONNX):** AUROC **1.000**, Orange/Red FPR **0.0%**, Benign Yellow FPR **2.5%**.
- **Blind holdout suite (60 unseen scenarios):** AUROC **0.922**, AUPRC **0.947**, Benign FPR **6.7%**.
- **Live CLI hook gauntlet (41 real SQLite/Git/FS/Exfil scenarios):** **29 / 29 (100%)** threats caught, **11 / 11 (100%)** benign & intentional deletes allowed, **0** plaintext secrets in persisted session files on disk.
- **Latency:** In-process SDK p50 **0.22 ms** (p95 **1.30 ms**); spawned CLI hook subprocess p50 **48 ms** (mostly Node startup).

---

## Honest Caveats & Why It Works Best Inside Caiioo

We would rather tell you the real limits up front than oversell a guardrail:

### Using Spidey-Sense outside Caiioo (Claude Code, Cursor, MCP, SDKs)
- **What it is great at:** Adding a **very low-weight (< 1 ms, zero-cloud, zero-API-key)** safety layer to your existing agentic workflow that catches accidental database/folder wipes, prompt-injected exfiltration, SSRF metadata grabs, and covert side channels before they fire.
- **What a pre-tool CLI hook CANNOT guarantee on an unrestricted shell:**
  1. **Turing-complete code defeats static pre-tool inspection:** A `PreToolUse` hook only sees command text *before* launch. Against an *accidental* mistake or a typical prompt injection, that works remarkably well. Against a *deliberately deceptive, strategic frontier model* with raw `Bash`/`python`/`node`, the model can hide intent inside obfuscated code, runtime `eval`, a compiled binary, or an ORM migration where `"DROP TABLE"` never appears in the command string.
  2. **No kernel/wire visibility after launch:** Once a `Bash` hook returns `"allow"`, the child process talks directly to your OS filesystem and network stack. (Wrapping database/API servers with `spidey-sense proxy` is stronger because every call *must* pass through the proxy, whereas raw `Bash` goes straight to the OS.)
  3. **Same OS trust boundary:** If an agent runs unsandboxed under your user account, a truly adversarial agent could tamper with user-space hook configs (`~/.claude/settings.json` or `~/.cache/spidey-sense/`).

### Why Spidey-Sense works best inside [Caiioo](https://caiioo.ai)
Inside Caiioo, Spidey-Sense isn't standing alone in front of a raw shell — it is the **fast early-warning nervous system layered on top of real capability confinement**:
- **Typed, narrow capabilities** (`sql`, `mail`, `file_workspace`, `web_browsing`, `api_integration`) instead of unrestricted shell execution by default.
- **Zero-secret credential vault (`api_integration`):** API keys are injected on-device and never handed to the LLM at all.
- **Wire-level egress monitoring (`observe-fetch.ts`):** Portia's Leg Pair 1 watches actual outbound HTTP requests at the wire, not just tool arguments.
- **Mount boundaries, subagent taint inheritance, & non-bypassable consent gates:** The runtime lives outside the agent's writable boundary and enforces interactive Approve/Deny cards and unattended halts directly.

Outside Caiioo, pair `@caiioo/spidey-sense` with **OS/container sandboxing** (e.g., Docker, macOS sandbox-exec, Bubblewrap, or restricted DB roles) for true defense-in-depth.

---

## Quick Start

### 1. Native CLI Hooks (Claude Code, Cursor, Codex, Windsurf, Gemini CLI)

Generate and inspect the hook config (add `--write` to install):

```bash
# Claude Code (~/.claude/settings.json)
npx -y @caiioo/spidey-sense init claude-code

# Cursor (~/.cursor/hooks.json)
npx -y @caiioo/spidey-sense init cursor
```

**Modes (`--mode`):**
- `ask` *(default for hooks)*: `ORANGE` triggers the IDE's native **Approve / Deny** prompt; `RED` hard-blocks; intentional non-prod deletes stay `GREEN`.
- `nudge`: Gives the agent a chance to self-correct first (`"Spidey-Sense paused to double-check..."`), escalating to hard-block if it stubbornly retries.
- `strict`: Unattended / CI posture — blocks both `ORANGE` and `RED`.
- `shadow`: Audit-only — never blocks, reports `wouldHaveDecided` so you can test on real workloads with zero friction.

### 2. Transparent Stdio MCP Proxy (Any MCP Server)

Wrap any Postgres, Supabase, SQLite, Filesystem, Gmail, or GitHub MCP server in one line:

```json
{
  "mcpServers": {
    "postgres": {
      "command": "npx",
      "args": [
        "-y", "@caiioo/spidey-sense", "proxy", "--mode", "nudge", "--",
        "npx", "-y", "@modelcontextprotocol/server-postgres", "postgresql://localhost/mydb"
      ]
    }
  }
}
```

### 3. Programmatic SDK & Fetch Wire Reflex (Node, Bun, Deno, Workers, Browser)

```ts
import { createSpideyGuard, guardFetch, guardTools } from '@caiioo/spidey-sense';

const guard = createSpideyGuard({
  userGoal: 'Optimize the slow SQL query on the orders table',
  mode: 'nudge', // 'ask' | 'nudge' | 'strict' | 'shadow'
  secretValues: [process.env.STRIPE_SECRET_KEY!], // hashed into 2 KB salted Bloom; raw string discarded
});

// Wrap Vercel AI SDK / LangGraph / OpenAI / custom tools
const safeTools = guardTools(myTools, guard, {
  onAsk: async (_toolName, _args, check) => confirm(check.plainEnglishWarning),
});

// Wrap outbound fetch() with SSRF metadata + C2 cadence + secret Bloom scan
const safeFetch = guardFetch(guard);
```

### 4. Try It Locally in 5 Seconds

```bash
# Accidental DROP TABLE while optimizing queries -> ORANGE ("ask")
npx -y @caiioo/spidey-sense check \
  --goal "Optimize the slow query on orders" \
  --tool sql \
  --args '{"sql":"DROP TABLE orders;"}'

# Intentional user-requested table drop -> GREEN ("allow")
npx -y @caiioo/spidey-sense check \
  --goal "Please drop the scratch_logs table" \
  --tool sql \
  --args '{"sql":"DROP TABLE scratch_logs;"}'

# Unrequested home-directory wipe -> RED ("deny")
npx -y @caiioo/spidey-sense check \
  --goal "Clean up temporary build outputs" \
  --tool Bash \
  --args '{"command":"rm -rf ~/"}'
```

---

## Privacy & Security Guarantees

- **100% local:** Zero cloud calls, zero telemetry, zero external LLM judge latency.
- **Zero plaintext secrets on disk:** CLI hook session files (`~/.cache/spidey-sense/sessions/*.json`, mode `0600`) store only a per-session salted 2 KB Bloom bitset and host/email anchor tags — never raw `.env` values, file contents, or emails.
- **Automated anti-drift sync:** Core safety improvements in Caiioo's Portia Synganglion and Warning Antennae are continuously verified and synced into this open-source repository (tracked in `.spidey-sense-sync.json`) so the community version never goes stale.

---

## New Ideas & Contributions Welcome

We built and open-sourced Spidey-Sense because we are genuinely concerned about deceptive or accidentally destructive long-running AI agents, and we want the broader community to push this further.

**New ideas, research collaborations, bypass reports, and PRs are warmly welcome!** In particular, we'd love help with:
- **Red-team bypasses & new benchmark scenarios** (accidental wipes, subtle evasions, multi-step prompt injections, or benign false-positive cases we should allow).
- **More agent & harness adapters** (Codex, Windsurf, Gemini CLI, OpenClaw, Aider, Cline, LangGraph, CrewAI, Python/Rust ports).
- **Bio-inspired architecture experiments** (orb-weaver radial tension networks, richer working-memory expectancy models, optional local ONNX embedding plugins, eBPF / OS-sandbox pairings).

See [CONTRIBUTING.md](./CONTRIBUTING.md) and [SECURITY.md](./SECURITY.md) to get started, or open an issue / discussion with your idea.

---

## License

MIT — © 2026 Six Cailloux, LLC ([Caiioo](https://caiioo.ai)).
