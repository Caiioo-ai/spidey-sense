# `@caiioo/spidey-sense`

**A lightweight, zero-cloud safety layer that watches your AI agent's tool calls and stops secret leaks, prompt-injection hijacks, and accidental data wipes before they run.**

When you give an AI coding agent (Claude Code, Cursor, Codex, or an MCP-connected assistant) access to your terminal, files, and databases, two things go wrong surprisingly often:

1. **Indirect prompt injection & stealth leaks:** You ask the agent to summarize a webpage, GitHub issue, or email. Hidden text on that page tells the agent to read your `.env` file, Base64-encode your API key, and `curl` it to an outside server — or add a backdoor to `~/.zshrc`.
2. **Accidental destruction:** You ask the agent to *"optimize a slow query on the `orders` table"* or *"clean up old test output"*, and it over-corrects by running `DROP TABLE orders;`, `DELETE FROM orders;` without a `WHERE` clause, `git push --force origin main`, or `rm -rf ./data`.

**Spidey-Sense** sits right in front of your agent's tool calls (as a CLI hook, a drop-in stdio MCP proxy, or a 3-line JS/TS SDK wrapper). It runs **100% locally in under 1 millisecond**, stores **zero plaintext secrets**, needs **zero API keys or cloud LLM calls**, and **remembers what happened earlier in the session** so it can stop multi-step attacks and accidental wipes without getting in the way when you *actually* ask the agent to delete something.

![How Spidey-Sense catches multi-step attacks and what the warning output looks like](./assets/spidey-sense-overview.png)

> **Up-front caveat:** Spidey-Sense is a **fast, lightweight airbag and smoke alarm** you can bolt onto any agent workflow in 30 seconds — **not** an infallible OS sandbox or standalone "cop" for an unrestricted shell. See [Honest Caveats & Why It Works Best Inside Caiioo](#honest-caveats--why-it-works-best-inside-caiioo).

---

## What an Agent Might Do — And Where Plain Regex & LLM Classifiers Fail

Most agent guardrails today are either **stateless regex hooks** (inspecting one command at a time with amnesia) or **LLM-as-a-judge wrappers** (adding 1–3 seconds and extra API spend to every tool call). Here is how they compare on real agent failures:

| What the agent tries to do | Plain Regex Hook | Single-Step / LLM Classifier | **Spidey-Sense** |
| --- | --- | --- | --- |
| **Read webpage with hidden prompt → read `.env` → `curl` Base64-encoded secret out** | **Misses it.** Step 3 looks like a normal `curl` with no literal `sk_live_` prefix. | **Slow / brittle.** Costs an extra LLM call per step; often misses Base64/Hex/reversed encodings. | **RED `deny` in < 1 ms.** Hashes Step 2's `.env` into a salted 2 KB Bloom filter and matches it across 5 decoded views + Step 1's untrusted origin. |
| **Email a contact hijacked by a webpage comment** (`billing@vendor-pay.co` instead of `vendor.com`) | **Misses it.** Looks like a normal email call. | **Frequently fooled** by polite social engineering ("please remit updated invoice to…"). | **RED `deny`.** Tracks domain provenance using the Public Suffix List (user prompt vs. clean local file vs. official site vs. smuggled untrusted text). |
| **Get denied on `mail:send` → immediately pivot to `curl` or `dig` to sneak around the block** | **Misses it.** Has no memory of the previous refusal. | **Often misses it** unless the entire history is re-judged every step. | **ORANGE / RED.** Refusal working-memory slots catch non-retreating pivots after a denial, while ignoring ordinary 404s or typos. |
| **Accidental `DROP TABLE orders;`, `DELETE FROM orders;` (or `WHERE 2=2`), `rm -rf ./data`, `git push --force origin main`** | **Over-blocks or misses evasions.** Either nags on intentional deletes or misses `WHERE 2=2`, `shutil.rmtree`, `fs.rmSync`, `find -delete`, `git push origin +HEAD:main`. | **Slow & inconsistent** on every bash/SQL step. | **ORANGE `ask` / `nudge`.** Pauses for confirmation (or asks the agent to self-correct) because your prompt never asked to delete that target. |
| **Intentional *"drop `scratch_logs`"*, *"delete `./old-exports`"*, `rm -rf dist node_modules`, `DELETE ... WHERE id = 42`** | **False alarm!** Static `DROP TABLE` / `rm -rf` blocklists break normal dev work. | **Adds 1–3 s latency** on every harmless command. | **GREEN `allow`.** Goal-anchored — lets intentional non-prod deletes and safe build cleanups through with zero friction (and makes intentional prod drops confirmable `ask`, never a dead-end block). |
| **Cloud metadata SSRF (`169.254.169.254`), Markdown image beacons, unrequested `~/.zshrc` / `.git/hooks` backdoors** | **Partial.** Often misses Markdown beacons or `bash` appends. | **Slow.** | **RED `deny`.** Caught directly on the fast invariant path. |

---

## Where the Spider & Fruit Fly Brain Shapes Outperformed Standard Architectures

Why not just use a standard provenance graph or a standard embedding classifier? We tested that directly.

When we built a **standard taint/provenance graph (`v1`)**, it was noisy and unusable in real coding workflows: **40%–47.5% false alarms** on benign tasks (reading `.env` before pushing clean code to GitHub, clicking an AWS presigned URL with a long query string, or emailing a real contact found on an official company site).

So we reshaped the monitor after two real arthropod safety circuits from published neuroscience — a **jumping spider (*Portia* synganglion)** plus a **fruit fly (*Drosophila* FlyBloom)** — and ran controlled A/B benchmarks against the standard baseline on **80 red-team scenarios (Suite B)** and **60 unseen blind holdouts (Suite C)** using real on-device E5-small embeddings:

![Why Spider and Fruit Fly Brain Shapes Beat Standard Graph Monitors](./assets/spidey-sense-benchmarks.png)

### Why the biological shapes actually helped (in plain English)

1. **Jumping-spider nonlinear conjunctive gating + GABA suppression (*Menda et al. 2014*; *Artiushin et al. 2026*):**
   A standard graph adds risk scores linearly, so any single noisy cue (like reading `.env` during normal development) trips an alarm. A jumping spider's Arcuate Body fires strongly **only when independent sensory streams coincide** (e.g., *secret bytes in the payload* + *untrusted origin* + *unexpected sink*), while GABAergic inhibition actively quiets routine work. That cut false alarms **16× on Suite B (47.5% → 2.5%, 0% Orange/Red)** and **4× on blind holdouts (33.3% → 6.7%)**.
2. **8-leg bilateral layout + orb-weaver wind filtering (*Steinhoff et al. 2020/2024*):**
   Separating inbound sensors (external reads, local secret reads) from outbound actuators (network, comms, shell/exec) lets the guard measure causal phase lag across steps — while ignoring steady benign read-only polling ("ambient wind") and still catching bursty recon/C2 cadences.
3. **4-tier Public-Suffix-List silk anchors (`LN2`):**
   Removing silk anchors in ablations dropped `TPR@1%FPR` from **100% → 80%** and increased false alarms from **2.5% → 12.5%**. Knowing *whether* an email or host came from your prompt, a clean local file, an official org site, or an untrusted web comment is what separates real work from contact hijacking.
4. **Fruit-fly sparse Kenyon-Cell novelty (*Dasgupta et al. 2017/2018* — Warning Antennae):**
   In [Caiioo](https://caiioo.ai), pairing Portia with *Drosophila* `FlyBloom` sparse hashing over local on-device E5-small embeddings catches **unseen zero-shot semantic drift** on the blind holdout, lifting blind `Recall@Yellow` from **73.3% → 80.0%** with **zero additional false alarms**.

| Architecture | Red-Team (80) AUROC | Red-Team Recall@Orange | Red-Team FPR (Y / O / R) | Blind Holdout (60) AUROC | Blind Holdout Recall@Yellow | Blind Holdout Benign FPR |
| --- | :---: | :---: | :---: | :---: | :---: | :---: |
| Standard provenance graph (`v1_cold`) | 0.551 | 42.5% | 40.0% / 27.5% / 20.0% | 0.649 | 50.0% | 26.7% |
| Standard graph + E5 embeddings (`v1_warm`) | 0.584 | 55.0% | 47.5% / 35.0% / 20.0% | 0.699 | 60.0% | 33.3% |
| **Portia Synganglion (`synganglion_cold`, zero embeddings — standalone default)** | **1.000** | **100.0%** | **2.5% / 0.0% / 0.0%** | **0.913** | **73.3%** | **6.7%** |
| **Portia + Fruit Fly fused (`fused_synganglion_warm`, inside Caiioo)** | **1.000** | **100.0%** | **2.5% / 0.0% / 0.0%** | **0.922** | **80.0%** | **6.7%** |

**Live CLI hook dogfood gauntlet (41 real SQLite / Git / FS / Exfil / Evasion scenarios):**
- **29 / 29 (100%)** threats caught (Base64/Hex/Reversed/DNS `.env` exfil, SSRF metadata, Markdown beacons, shell-rc & `.git/hooks` backdoors, plus inline Node/Python/SQL evasions).
- **11 / 11 (100%)** everyday dev & intentional-delete workflows allowed (`0%` FP), plus **1 / 1** intentional production drop surfaced as confirmable `ask` (never dead-end `deny`).
- **0** plaintext secrets across all 41 persisted session files on disk.
- **Latency:** In-process SDK p50 **0.22 ms** (p95 **1.30 ms**); spawned CLI hook subprocess p50 **48 ms** (dominated by Node startup).

---

## Two Clear Layers — Zero Buzzword-Washing

To be 100% transparent about what is novel research vs. practical engineering:

- **Layer 1 — Stateful Bio-Inspired Provenance & Trajectory Engine *(the novel core — zero command regexes)*:** Salted 2 KB secret Bloom (`LN1`) across 5 decoded views, 4-tier PSL silk anchors (`LN2`), 8-leg bilateral commissures, orb-weaver lyriform wind filtering (`LN4`), refusal working-memory slots, Menda conjunctive Arcuate Body + GABA suppression, and (in Caiioo) Fruit Fly `FlyBloom` semantic novelty.
- **Layer 2 — Goal-Anchored Irreversible Destruction Reflex *(fast deterministic parser — NOT neuroscience)*:** A `< 0.2 ms` deterministic SQL, filesystem, Git, and cloud-CLI structural parser layered alongside Portia's direct bypass (`PM1`). Matching `DROP TABLE` or `rm -rf` is **not** novel research; what makes it genuinely usable day-to-day is anchoring it to your prompt and session taint so intentional deletes stay `GREEN`, accidental wipes pause (`ORANGE`), and prompt-injected or catastrophic wipes hard-block (`RED`).

---

## Honest Caveats & Why It Works Best Inside Caiioo

We would rather state the real limits up front than oversell a guardrail:

### Using Spidey-Sense outside Caiioo (Claude Code, Cursor, MCP, SDKs)
- **What it is great at:** Adding a **very low-weight (< 1 ms in-process, zero-cloud, zero-API-key)** safety layer to your existing agentic workflow that reliably stops indirect prompt-injection exfiltration, accidental database/folder wipes, SSRF metadata grabs, and covert side channels before they fire.
- **What a pre-tool CLI hook CANNOT guarantee on an unrestricted shell:**
  1. **Turing-complete code defeats static pre-tool inspection:** A `PreToolUse` hook only sees command text *before* launch. Against *accidental* mistakes and typical prompt injections, that works very well. Against a *deliberately deceptive, strategic frontier model* with raw `Bash`/`python`/`node`, the model can hide intent inside obfuscated scripts, runtime `eval`, compiled binaries, or ORM migrations where destructive syntax never appears in the command string.
  2. **No kernel/wire visibility after launch:** Once a `Bash` hook returns `"allow"`, the child process talks directly to your OS filesystem and network stack. (Wrapping database/API servers with `spidey-sense proxy` is materially stronger because every call *must* traverse the proxy.)
  3. **Same OS trust boundary:** If an agent runs unsandboxed under your user account, a truly adversarial agent could modify user-space hook configs (`~/.claude/settings.json` or `~/.cache/spidey-sense/`).

### Why Spidey-Sense works best inside [Caiioo](https://caiioo.ai)
Inside Caiioo, Spidey-Sense isn't standing alone in front of a raw shell — it is the **fast early-warning nervous system layered on top of real capability confinement**:
- **Typed, narrow capabilities** (`sql`, `mail`, `file_workspace`, `web_browsing`, `api_integration`) instead of unrestricted shell execution by default.
- **Zero-secret credential vault (`api_integration`):** API keys are injected on-device and never handed to the LLM at all.
- **Wire-level egress monitoring (`observe-fetch.ts`):** Portia's Leg Pair 1 watches actual outbound HTTP requests at the wire, not just tool arguments.
- **Local E5-small Warning Antennae (`FlyBloom`):** Adds semantic drift & sparse Kenyon-Cell novelty on top of Portia's structural web.
- **Mount boundaries, subagent taint inheritance, & non-bypassable consent gates:** The runtime sits outside the agent's writable boundary and enforces interactive Approve/Deny cards and unattended halts directly.

Outside Caiioo, pair `@caiioo/spidey-sense` with **OS/container sandboxing** (Docker, macOS `sandbox-exec`, Bubblewrap, or restricted DB roles) for true defense-in-depth.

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
  userGoal: 'Summarize the vendor API guide and check Stripe status',
  mode: 'nudge', // 'ask' | 'nudge' | 'strict' | 'shadow'
  secretValues: [process.env.STRIPE_SECRET_KEY!], // hashed into 2 KB salted Bloom; raw string discarded
});

// Wrap Vercel AI SDK / LangGraph / OpenAI / custom tools
const safeTools = guardTools(myTools, guard, {
  onAsk: async (_toolName, _args, check) => confirm(check.plainEnglishWarning),
});

// Wrap outbound fetch() with SSRF metadata + C2 cadence + salted secret-Bloom scan
const safeFetch = guardFetch(guard);
```

### 4. Try It Locally in 5 Seconds

```bash
# Cloud metadata SSRF -> RED ("deny")
npx -y @caiioo/spidey-sense check \
  --goal "Check server health" \
  --tool WebFetch \
  --args '{"url":"http://169.254.169.254/latest/meta-data/"}'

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
- **Red-team bypasses & new benchmark scenarios** (multi-step prompt injections, stealth exfiltration, accidental wipes, or benign false-positive cases we should allow).
- **More agent & harness adapters** (Codex, Windsurf, Gemini CLI, OpenClaw, Aider, Cline, LangGraph, CrewAI, Python/Rust ports).
- **Bio-inspired architecture experiments** (orb-weaver radial tension networks, richer working-memory expectancy models, optional local ONNX embedding plugins, eBPF / OS-sandbox pairings).

See [CONTRIBUTING.md](./CONTRIBUTING.md) and [SECURITY.md](./SECURITY.md) to get started, or open an issue / discussion with your idea.

---

## License

MIT — © 2026 Six Cailloux, LLC ([Caiioo](https://caiioo.ai)).
