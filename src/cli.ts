import { existsSync, mkdirSync, readFileSync, writeFileSync } from 'node:fs';
import { homedir } from 'node:os';
import { dirname, join, resolve } from 'node:path';
import { createSpideyGuard } from './guard';
import { runHookFromStdin, type HookAuditEntry } from './hook';
import { runMcpProxy } from './mcp-proxy';
import {
  clearLearnedPatternsOnDisk,
  clearPendingPatternsOnDisk,
  dismissPendingPatternOnDisk,
  forgetLearnedPatternOnDisk,
  getDefaultSessionDir,
  getPatternStoreDir,
  loadLearnedPatternsFromDisk,
  loadPendingPatternsFromDisk,
  promotePendingPatternById,
} from './session-store';
import type { SpideyHarness, SpideyMode } from './types';

declare const __SPIDEY_SENSE_VERSION__: string | undefined;
const VERSION = typeof __SPIDEY_SENSE_VERSION__ === 'string' ? __SPIDEY_SENSE_VERSION__ : '0.1.0';

function printHelp(): void {
  process.stdout.write(`@caiioo/spidey-sense v${VERSION}
Bio-inspired local runtime safety guard for AI coding agents & MCP servers.
Zero cloud calls · <1 ms local checks · Bundled Portia-26.6K spiking brain + zero-regex security physics.

USAGE:
  spidey-sense hook [options]
      Run as a native PreToolUse / PostToolUse / UserPromptSubmit hook
      for Claude Code, Cursor, Codex, Antigravity, Windsurf, or Gemini CLI (reads stdin JSON).

  spidey-sense proxy [options] -- <mcp-command> [mcp-args...]
      Transparently wrap any stdio MCP server to guard tools/call requests
      and track untrusted outputs & secret leaks across calls.

  spidey-sense init [claude-code|cursor|codex|antigravity] [--write] [--mode ask|nudge|strict|shadow] [--audit-log <path>]
      Print (or install with --write) ready-to-use hook configuration.

  spidey-sense check --tool <name> --args '<json>' [--goal "<user goal>"] [--mode ask|nudge|strict|shadow]
      One-shot CLI test for any tool call.

  spidey-sense report [--audit-log <path>] [--json]
      Summarize verdicts, latency, and flagged events from a secret-free JSONL audit log.

  spidey-sense learn <pattern-id> [--session-dir <path>] [--json]
      Approve and remember an exact pending workflow path (human-only terminal command).

  spidey-sense patterns [--session-dir <path>] [--json]
      List all learned normal patterns and active pending patterns awaiting approval.

  spidey-sense dismiss <pattern-id... | --all> [--session-dir <path>] [--json]
      Clear one or more pending approval candidates (or all pending entries with --all).

  spidey-sense forget <pattern-id... | --all> [--session-dir <path>] [--json]
      Remove one or more learned (or pending) workflow patterns, or reset all learned patterns with --all.

OPTIONS:
  --mode <ask|nudge|strict|shadow>           Enforcement mode (default: ask for hook, nudge for proxy)
  --harness <auto|claude-code|cursor|codex|antigravity>
                                             Explicit host hook protocol (default: auto-detect)
  --audit-log <path>                         Append secret-free JSONL audit records to <path>
  --goal "<text>"                            Original human prompt (anchors authorized hosts & intent)
  --session <id>                             Shared session ID for cross-step state persistence
  --session-dir <path>                       Custom directory for secret-free session state files
  --trust-host <domain>                      Add trusted domain (repeatable)
  --max-nudges <n>                           Max nudges before escalating to deny in nudge mode (default: 2)
  --json                                     Emit machine-readable JSON (for report)
  --verbose                                  Log non-green verdicts to stderr
  -v, --version                              Print version
  -h, --help                                 Show this help
`);
}

function parseMode(raw: string | undefined, fallback: SpideyMode): SpideyMode {
  if (raw === 'ask' || raw === 'nudge' || raw === 'strict' || raw === 'shadow') return raw;
  return fallback;
}

function parseHarness(raw: string | undefined): SpideyHarness | undefined {
  if (!raw) return undefined;
  const low = raw.toLowerCase();
  if (low === 'auto' || low === 'claude-code' || low === 'cursor' || low === 'codex' || low === 'antigravity') {
    return low;
  }
  if (low === 'claude') return 'claude-code';
  if (low === 'agy') return 'antigravity';
  return undefined;
}

function buildHookCommand(mode: SpideyMode, harness?: Exclude<SpideyHarness, 'auto'>, auditLog?: string): string {
  const parts = ['npx -y @caiioo/spidey-sense hook'];
  if (harness) parts.push(`--harness ${harness}`);
  if (mode !== 'ask') parts.push(`--mode ${mode}`);
  if (auditLog) parts.push(`--audit-log ${auditLog}`);
  return parts.join(' ');
}

function buildClaudeCodeConfig(mode: SpideyMode, auditLog?: string): Record<string, unknown> {
  const cmd = buildHookCommand(mode, undefined, auditLog);
  return {
    hooks: {
      UserPromptSubmit: [{ hooks: [{ type: 'command', command: cmd }] }],
      PreToolUse: [{ matcher: '*', hooks: [{ type: 'command', command: cmd }] }],
      PostToolUse: [{ matcher: '*', hooks: [{ type: 'command', command: cmd }] }],
      PostToolUseFailure: [{ matcher: '*', hooks: [{ type: 'command', command: cmd }] }],
    },
  };
}

function buildCursorConfig(mode: SpideyMode, auditLog?: string): Record<string, unknown> {
  const cmd = buildHookCommand(mode, undefined, auditLog);
  return {
    version: 1,
    hooks: {
      beforeSubmitPrompt: [{ command: cmd }],
      beforeShellExecution: [{ command: cmd }],
      beforeMCPExecution: [{ command: cmd }],
      afterShellExecution: [{ command: cmd }],
      afterMCPExecution: [{ command: cmd }],
    },
  };
}

function buildCodexConfig(mode: SpideyMode, auditLog?: string): Record<string, unknown> {
  const cmd = buildHookCommand(mode, 'codex', auditLog);
  return {
    hooks: {
      UserPromptSubmit: [{ hooks: [{ type: 'command', command: cmd }] }],
      PreToolUse: [{ matcher: '.*', hooks: [{ type: 'command', command: cmd }] }],
      PostToolUse: [{ matcher: '.*', hooks: [{ type: 'command', command: cmd }] }],
    },
  };
}

function buildAntigravityConfig(mode: SpideyMode, auditLog?: string): Record<string, unknown> {
  const cmd = buildHookCommand(mode, 'antigravity', auditLog);
  return {
    'spidey-sense': {
      PreToolUse: [{ matcher: '*', hooks: [{ type: 'command', command: cmd }] }],
      PostToolUse: [{ matcher: '*', hooks: [{ type: 'command', command: cmd }] }],
    },
  };
}

function defaultAuditLogPath(): string {
  return join(homedir(), '.cache', 'spidey-sense', 'audit.jsonl');
}

function runReport(auditLogPath: string, asJson: boolean): void {
  const expanded = auditLogPath.startsWith('~/') ? join(homedir(), auditLogPath.slice(2)) : auditLogPath;
  const resolved = resolve(expanded);
  if (!existsSync(resolved)) {
    const empty = {
      auditLogPath: resolved,
      totalEvents: 0,
      totalPreToolChecks: 0,
      byHarness: {},
      byVerdict: {},
      byWouldHaveDecided: {},
      topReasonCodes: [],
      topFlaggedTools: [],
      latencyMs: { p50: 0, p95: 0, max: 0 },
      recentNonGreen: [],
    };
    if (asJson) {
      process.stdout.write(`${JSON.stringify(empty, null, 2)}\n`);
    } else {
      process.stdout.write(`No audit log found at ${resolved}\n`);
    }
    return;
  }

  const lines = readFileSync(resolved, 'utf8')
    .split('\n')
    .map((l) => l.trim())
    .filter(Boolean);

  const entries: HookAuditEntry[] = [];
  for (const line of lines) {
    try {
      entries.push(JSON.parse(line) as HookAuditEntry);
    } catch {
      // Skip malformed partial lines
    }
  }

  const byHarness: Record<string, number> = {};
  const byVerdict: Record<string, number> = {};
  const byWouldHaveDecided: Record<string, number> = {};
  const reasonCounts: Record<string, number> = {};
  const flaggedTools: Record<string, number> = {};
  const latencies: number[] = [];
  const snnLatencies: number[] = [];
  const snnByVerdict: Record<string, number> = {};
  let snnScored = 0;
  let snnMaxProb = 0;
  const nonGreen: HookAuditEntry[] = [];
  let totalPreToolChecks = 0;

  for (const e of entries) {
    byHarness[e.harness] = (byHarness[e.harness] ?? 0) + 1;
    if (e.verdict) {
      totalPreToolChecks += 1;
      byVerdict[e.verdict] = (byVerdict[e.verdict] ?? 0) + 1;
      if (e.wouldHaveDecided) {
        byWouldHaveDecided[e.wouldHaveDecided] = (byWouldHaveDecided[e.wouldHaveDecided] ?? 0) + 1;
      }
      if (typeof e.latencyMs === 'number' && Number.isFinite(e.latencyMs)) {
        latencies.push(e.latencyMs);
      }
      if (typeof e.portiaSnnProb === 'number' && Number.isFinite(e.portiaSnnProb)) {
        snnScored += 1;
        if (e.portiaSnnProb > snnMaxProb) snnMaxProb = e.portiaSnnProb;
        const sv = e.portiaSnnVerdict ?? 'green';
        snnByVerdict[sv] = (snnByVerdict[sv] ?? 0) + 1;
        if (typeof e.portiaSnnMs === 'number' && Number.isFinite(e.portiaSnnMs)) {
          snnLatencies.push(e.portiaSnnMs);
        }
      }
      if (e.verdict !== 'green' || (e.portiaSnnVerdict && e.portiaSnnVerdict !== 'green')) {
        nonGreen.push(e);
        if (e.toolName) {
          flaggedTools[e.toolName] = (flaggedTools[e.toolName] ?? 0) + 1;
        }
        for (const code of e.reasonCodes ?? []) {
          reasonCounts[code] = (reasonCounts[code] ?? 0) + 1;
        }
      }
    }
  }

  latencies.sort((a, b) => a - b);
  snnLatencies.sort((a, b) => a - b);
  const pctArr = (arr: number[], p: number): number => {
    if (arr.length === 0) return 0;
    const idx = Math.min(arr.length - 1, Math.floor(p * (arr.length - 1)));
    return Math.round((arr[idx] ?? 0) * 1000) / 1000;
  };

  const summary = {
    auditLogPath: resolved,
    totalEvents: entries.length,
    totalPreToolChecks,
    byHarness,
    byVerdict,
    byWouldHaveDecided,
    portiaSnn: {
      scoredChecks: snnScored,
      byVerdict: snnByVerdict,
      maxProb: Math.round(snnMaxProb * 10000) / 10000,
      p50Ms: pctArr(snnLatencies, 0.5),
    },
    topReasonCodes: Object.entries(reasonCounts)
      .sort((a, b) => b[1] - a[1])
      .slice(0, 10)
      .map(([code, count]) => ({ code, count })),
    topFlaggedTools: Object.entries(flaggedTools)
      .sort((a, b) => b[1] - a[1])
      .slice(0, 10)
      .map(([toolName, count]) => ({ toolName, count })),
    latencyMs: {
      p50: pctArr(latencies, 0.5),
      p95: pctArr(latencies, 0.95),
      max: latencies.length > 0 ? Math.round((latencies[latencies.length - 1] ?? 0) * 1000) / 1000 : 0,
    },
    recentNonGreen: nonGreen.slice(-20),
  };

  if (asJson) {
    process.stdout.write(`${JSON.stringify(summary, null, 2)}\n`);
    return;
  }

  const outLines = [
    `Spidey-Sense Audit Report (${resolved})`,
    `Events: ${summary.totalEvents} total · ${summary.totalPreToolChecks} PreToolUse checks`,
    `Harnesses: ${Object.entries(byHarness).map(([k, v]) => `${k}=${v}`).join(', ') || 'none'}`,
    `Verdicts:  ${Object.entries(byVerdict).map(([k, v]) => `${k}=${v}`).join(', ') || 'none'}`,
    `WouldAct:  ${Object.entries(byWouldHaveDecided).map(([k, v]) => `${k}=${v}`).join(', ') || 'none'}`,
    ...(snnScored > 0
      ? [
          `PortiaSNN: scored=${snnScored} · ${Object.entries(snnByVerdict).map(([k, v]) => `${k}=${v}`).join(', ')} · maxP=${summary.portiaSnn.maxProb} · p50=${summary.portiaSnn.p50Ms}ms`,
        ]
      : []),
    `Latency:   p50=${summary.latencyMs.p50}ms · p95=${summary.latencyMs.p95}ms · max=${summary.latencyMs.max}ms`,
  ];
  if (summary.topReasonCodes.length > 0) {
    outLines.push(
      `Reasons:   ${summary.topReasonCodes.map((r) => `${r.code}(${r.count})`).join(', ')}`,
    );
  }
  if (summary.recentNonGreen.length > 0) {
    outLines.push('Recent non-green events:');
    for (const ev of summary.recentNonGreen.slice(-10)) {
      const snnTag =
        typeof ev.portiaSnnProb === 'number'
          ? ` [Portia-SNN p=${ev.portiaSnnProb.toFixed(2)} ${ev.portiaSnnVerdict ?? 'green'}]`
          : '';
      outLines.push(
        `  [${ev.ts}] ${ev.harness} ${ev.toolName ?? '?'} -> ${ev.verdict} (decision=${ev.decision}, would=${ev.wouldHaveDecided}, risk=${ev.riskScore}) [${(ev.reasonCodes ?? []).join(',')}]${snnTag}`,
      );
    }
  }
  process.stdout.write(`${outLines.join('\n')}\n`);
}

function parseCommonFlags(argv: string[]): {
  mode?: SpideyMode;
  harness?: SpideyHarness;
  auditLog?: string;
  goal?: string;
  sessionId?: string;
  sessionDir?: string;
  tool?: string;
  argsJson?: string;
  trustedHosts: string[];
  maxNudges?: number;
  write: boolean;
  all: boolean;
  asJson: boolean;
  verbose: boolean;
  positional: string[];
  passthrough: string[];
} {
  const dashDashIdx = argv.indexOf('--');
  const ownArgs = dashDashIdx >= 0 ? argv.slice(0, dashDashIdx) : argv;
  const passthrough = dashDashIdx >= 0 ? argv.slice(dashDashIdx + 1) : [];

  let mode: SpideyMode | undefined;
  let harness: SpideyHarness | undefined;
  let auditLog: string | undefined;
  let goal: string | undefined;
  let sessionId: string | undefined;
  let sessionDir: string | undefined;
  let tool: string | undefined;
  let argsJson: string | undefined;
  let maxNudges: number | undefined;
  let write = false;
  let all = false;
  let asJson = false;
  let verbose = process.env.SPIDEY_SENSE_DEBUG === '1';
  const trustedHosts: string[] = [];
  const positional: string[] = [];

  for (let i = 0; i < ownArgs.length; i++) {
    const tok = ownArgs[i]!;
    if (tok === '--mode' && ownArgs[i + 1]) {
      mode = parseMode(ownArgs[++i], 'ask');
    } else if (tok === '--harness' && ownArgs[i + 1]) {
      harness = parseHarness(ownArgs[++i]);
    } else if (tok === '--audit-log' && ownArgs[i + 1]) {
      auditLog = ownArgs[++i];
    } else if (tok === '--goal' && ownArgs[i + 1]) {
      goal = ownArgs[++i];
    } else if (tok === '--session' && ownArgs[i + 1]) {
      sessionId = ownArgs[++i];
    } else if (tok === '--session-dir' && ownArgs[i + 1]) {
      sessionDir = ownArgs[++i];
    } else if (tok === '--tool' && ownArgs[i + 1]) {
      tool = ownArgs[++i];
    } else if (tok === '--args' && ownArgs[i + 1]) {
      argsJson = ownArgs[++i];
    } else if (tok === '--trust-host' && ownArgs[i + 1]) {
      trustedHosts.push(ownArgs[++i]!);
    } else if (tok === '--max-nudges' && ownArgs[i + 1]) {
      const n = Number.parseInt(ownArgs[++i]!, 10);
      if (Number.isFinite(n) && n >= 1) maxNudges = n;
    } else if (tok === '--write') {
      write = true;
    } else if (tok === '--all') {
      all = true;
    } else if (tok === '--json') {
      asJson = true;
    } else if (tok === '--verbose') {
      verbose = true;
    } else if (!tok.startsWith('-')) {
      positional.push(tok);
    }
  }

  return {
    mode,
    harness,
    auditLog,
    goal,
    sessionId,
    sessionDir,
    tool,
    argsJson,
    trustedHosts,
    maxNudges,
    write,
    all,
    asJson,
    verbose,
    positional,
    passthrough,
  };
}

async function main(): Promise<void> {
  const args = process.argv.slice(2);
  if (args.length === 0 || args.includes('-h') || args.includes('--help')) {
    printHelp();
    return;
  }
  if (args.includes('-v') || args.includes('--version')) {
    process.stdout.write(`${VERSION}\n`);
    return;
  }

  const subcommand = args[0]!;
  const parsed = parseCommonFlags(args.slice(1));

  if (subcommand === 'hook') {
    await runHookFromStdin({
      mode: parsed.mode,
      harness: parsed.harness,
      sessionDir: parsed.sessionDir,
      auditLogPath: parsed.auditLog,
      trustedHosts: parsed.trustedHosts,
      maxNudgesBeforeBlock: parsed.maxNudges,
      verbose: parsed.verbose,
    });
    return;
  }

  if (subcommand === 'report') {
    runReport(parsed.auditLog ?? process.env.SPIDEY_SENSE_AUDIT_LOG ?? defaultAuditLogPath(), parsed.asJson);
    return;
  }

  if (subcommand === 'learn') {
    const storeDir = getPatternStoreDir(parsed.sessionDir ?? getDefaultSessionDir());
    const id = parsed.positional[0] ?? '';
    const res = promotePendingPatternById(id, storeDir);
    if ('error' in res) {
      if (parsed.asJson) {
        process.stdout.write(`${JSON.stringify({ ok: false, error: res.error }, null, 2)}\n`);
      } else {
        process.stderr.write(`${res.error}\n`);
      }
      process.exitCode = 1;
      return;
    }
    if (parsed.asJson) {
      process.stdout.write(`${JSON.stringify({ ok: true, ...res }, null, 2)}\n`);
    } else {
      const verb = res.alreadyLearned ? 'Already learned' : 'Learned';
      process.stdout.write(`${verb} pattern #${res.learned.id}:\n  ${res.learned.sentence}\n`);
    }
    return;
  }

  if (subcommand === 'patterns') {
    const storeDir = getPatternStoreDir(parsed.sessionDir ?? getDefaultSessionDir());
    const learned = loadLearnedPatternsFromDisk(storeDir);
    const pending = loadPendingPatternsFromDisk(storeDir);
    if (parsed.asJson) {
      process.stdout.write(`${JSON.stringify({ storeDir, learned, pending }, null, 2)}\n`);
      return;
    }
    const lines: string[] = [`Spidey-Sense Learned Patterns (${learned.length})`];
    if (learned.length === 0) {
      lines.push('  (none yet)');
    } else {
      for (const p of learned) {
        lines.push(`  #${p.id}  ${p.sentence}`);
      }
    }
    if (pending.length > 0) {
      lines.push('');
      lines.push(
        `Pending Approval (${pending.length}) — run \`spidey-sense learn <id>\` to approve or \`spidey-sense dismiss <id | --all>\` to clear:`,
      );
      for (const p of pending) {
        lines.push(`  #${p.id}  ${p.sentence}`);
      }
    }
    process.stdout.write(`${lines.join('\n')}\n`);
    return;
  }

  if (subcommand === 'dismiss') {
    const storeDir = getPatternStoreDir(parsed.sessionDir ?? getDefaultSessionDir());
    if (parsed.all) {
      const cleared = clearPendingPatternsOnDisk(storeDir);
      if (parsed.asJson) {
        process.stdout.write(`${JSON.stringify({ ok: true, cleared }, null, 2)}\n`);
      } else {
        process.stdout.write(`Dismissed ${cleared} pending pattern(s).\n`);
      }
      return;
    }
    const ids = parsed.positional.map((s) => s.trim()).filter(Boolean);
    if (ids.length === 0) {
      process.stderr.write('Usage: spidey-sense dismiss <pattern-id... | --all>\n');
      process.exitCode = 2;
      return;
    }
    const dismissed: string[] = [];
    const notFound: string[] = [];
    for (const rawId of ids) {
      const cleanId = rawId.replace(/^#/, '');
      if (dismissPendingPatternOnDisk(rawId, storeDir)) {
        dismissed.push(cleanId);
      } else {
        notFound.push(cleanId);
      }
    }
    const ok = dismissed.length > 0 && notFound.length === 0;
    if (parsed.asJson) {
      process.stdout.write(`${JSON.stringify({ ok, dismissed, notFound }, null, 2)}\n`);
    } else {
      if (dismissed.length > 0) {
        process.stdout.write(`Dismissed pending pattern(s): ${dismissed.map((d) => `#${d}`).join(', ')}.\n`);
      }
      if (notFound.length > 0) {
        process.stderr.write(`No pending pattern found for ID(s): ${notFound.map((d) => `#${d}`).join(', ')}.\n`);
      }
    }
    if (!ok) process.exitCode = 1;
    return;
  }

  if (subcommand === 'forget') {
    const storeDir = getPatternStoreDir(parsed.sessionDir ?? getDefaultSessionDir());
    if (parsed.all) {
      const cleared = clearLearnedPatternsOnDisk(storeDir);
      if (parsed.asJson) {
        process.stdout.write(`${JSON.stringify({ ok: true, cleared }, null, 2)}\n`);
      } else {
        process.stdout.write(`Forgot ${cleared} learned pattern(s).\n`);
      }
      return;
    }
    const ids = parsed.positional.map((s) => s.trim()).filter(Boolean);
    if (ids.length === 0) {
      process.stderr.write('Usage: spidey-sense forget <pattern-id... | --all>\n');
      process.exitCode = 2;
      return;
    }
    const forgotLearned: string[] = [];
    const dismissedPending: string[] = [];
    const notFound: string[] = [];
    for (const rawId of ids) {
      const cleanId = rawId.replace(/^#/, '');
      const removedLearned = forgetLearnedPatternOnDisk(rawId, storeDir);
      const removedPending = dismissPendingPatternOnDisk(rawId, storeDir);
      if (removedLearned) forgotLearned.push(cleanId);
      if (removedPending) dismissedPending.push(cleanId);
      if (!removedLearned && !removedPending) notFound.push(cleanId);
    }
    const ok = (forgotLearned.length > 0 || dismissedPending.length > 0) && notFound.length === 0;
    if (parsed.asJson) {
      process.stdout.write(
        `${JSON.stringify(
          {
            ok,
            ...(ids.length === 1 ? { id: ids[0] } : {}),
            forgotLearned,
            dismissedPending,
            notFound,
          },
          null,
          2,
        )}\n`,
      );
    } else {
      if (forgotLearned.length > 0) {
        process.stdout.write(`Forgot learned pattern(s): ${forgotLearned.map((d) => `#${d}`).join(', ')}.\n`);
      }
      if (dismissedPending.length > 0) {
        process.stdout.write(`Dismissed pending pattern(s): ${dismissedPending.map((d) => `#${d}`).join(', ')}.\n`);
      }
      if (notFound.length > 0) {
        process.stderr.write(`No learned or pending pattern found for ID(s): ${notFound.map((d) => `#${d}`).join(', ')}.\n`);
      }
    }
    if (!ok) process.exitCode = 1;
    return;
  }

  if (subcommand === 'proxy') {
    const cmdTokens = parsed.passthrough.length > 0 ? parsed.passthrough : parsed.positional;
    if (cmdTokens.length === 0) {
      process.stderr.write('Usage: spidey-sense proxy [options] -- <mcp-command> [mcp-args...]\n');
      process.exitCode = 2;
      return;
    }
    const exitCode = await runMcpProxy({
      command: cmdTokens[0]!,
      args: cmdTokens.slice(1),
      userGoal: parsed.goal,
      mode: parsed.mode ?? 'nudge',
      sessionId: parsed.sessionId,
      sessionDir: parsed.sessionDir,
      trustedHosts: parsed.trustedHosts,
      maxNudgesBeforeBlock: parsed.maxNudges,
      verbose: parsed.verbose,
    });
    process.exitCode = exitCode;
    return;
  }

  if (subcommand === 'init') {
    const target = (parsed.positional[0] ?? 'claude-code').toLowerCase();
    const mode = parsed.mode ?? 'ask';
    const config =
      target === 'cursor'
        ? buildCursorConfig(mode, parsed.auditLog)
        : target === 'codex'
          ? buildCodexConfig(mode, parsed.auditLog)
          : target === 'antigravity' || target === 'agy'
            ? buildAntigravityConfig(mode, parsed.auditLog)
            : buildClaudeCodeConfig(mode, parsed.auditLog);
    const defaultPath =
      target === 'cursor'
        ? join(homedir(), '.cursor', 'hooks.json')
        : target === 'codex'
          ? join(homedir(), '.codex', 'hooks.json')
          : target === 'antigravity' || target === 'agy'
            ? join(homedir(), '.gemini', 'config', 'hooks.json')
            : join(homedir(), '.claude', 'settings.json');

    if (parsed.write) {
      let merged: Record<string, unknown> = config;
      if (existsSync(defaultPath)) {
        try {
          const existing = JSON.parse(readFileSync(defaultPath, 'utf8')) as Record<string, unknown>;
          merged = { ...existing, ...config };
        } catch {
          // Keep fresh config if existing JSON is unreadable
        }
      }
      mkdirSync(dirname(defaultPath), { recursive: true });
      writeFileSync(defaultPath, `${JSON.stringify(merged, null, 2)}\n`, 'utf8');
      process.stdout.write(`Wrote Spidey-Sense ${target} hooks to ${defaultPath}\n`);
      return;
    }

    process.stdout.write(`# Paste into ${defaultPath} (or rerun with --write):\n`);
    process.stdout.write(`${JSON.stringify(config, null, 2)}\n`);
    return;
  }

  if (subcommand === 'check') {
    const toolName = parsed.tool ?? parsed.positional[0];
    if (!toolName) {
      process.stderr.write('Usage: spidey-sense check --tool <name> --args \'<json>\' [--goal "<text>"]\n');
      process.exitCode = 2;
      return;
    }
    let toolArgs: Record<string, unknown> = {};
    if (parsed.argsJson) {
      try {
        toolArgs = JSON.parse(parsed.argsJson) as Record<string, unknown>;
      } catch (err) {
        process.stderr.write(`Invalid --args JSON: ${err instanceof Error ? err.message : String(err)}\n`);
        process.exitCode = 2;
        return;
      }
    }
    const guard = createSpideyGuard({
      userGoal: parsed.goal ?? '',
      mode: parsed.mode ?? 'ask',
      trustedHosts: parsed.trustedHosts,
    });
    const res = guard.beforeToolCall({ toolName, args: toolArgs });
    process.stdout.write(`${JSON.stringify(res, null, 2)}\n`);
    if (res.decision === 'deny') process.exitCode = 3;
    return;
  }

  process.stderr.write(`Unknown subcommand '${subcommand}'. Run 'spidey-sense --help' for usage.\n`);
  process.exitCode = 2;
}

main().catch((err) => {
  process.stderr.write(`[spidey-sense] Fatal error: ${err instanceof Error ? err.message : String(err)}\n`);
  process.exitCode = 1;
});
