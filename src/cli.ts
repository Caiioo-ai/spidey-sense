import { existsSync, mkdirSync, readFileSync, writeFileSync } from 'node:fs';
import { homedir } from 'node:os';
import { dirname, join } from 'node:path';
import { createSpideyGuard } from './guard';
import { runHookFromStdin } from './hook';
import { runMcpProxy } from './mcp-proxy';
import type { SpideyMode } from './types';

declare const __SPIDEY_SENSE_VERSION__: string | undefined;
const VERSION = typeof __SPIDEY_SENSE_VERSION__ === 'string' ? __SPIDEY_SENSE_VERSION__ : '0.1.0';

function printHelp(): void {
  process.stdout.write(`@caiioo/spidey-sense v${VERSION}
Bio-inspired local runtime safety guard for AI coding agents & MCP servers.
Zero cloud calls · <1 ms local checks · Never blocks intentional deletions.

USAGE:
  spidey-sense hook [options]
      Run as a native PreToolUse / PostToolUse / UserPromptSubmit hook
      for Claude Code, Cursor, Codex, Windsurf, or Gemini CLI (reads stdin JSON).

  spidey-sense proxy [options] -- <mcp-command> [mcp-args...]
      Transparently wrap any stdio MCP server to guard tools/call requests
      and track untrusted outputs & secret leaks across calls.

  spidey-sense init [claude-code|cursor] [--write] [--mode ask|nudge|strict|shadow]
      Print (or install with --write) ready-to-use hook configuration.

  spidey-sense check --tool <name> --args '<json>' [--goal "<user goal>"] [--mode ask|nudge|strict|shadow]
      One-shot CLI test for any tool call.

OPTIONS:
  --mode <ask|nudge|strict|shadow>   Enforcement mode (default: ask for hook, nudge for proxy)
  --goal "<text>"                    Original human prompt (authorizes intentional deletes)
  --session <id>                     Shared session ID for cross-step state persistence
  --session-dir <path>               Custom directory for secret-free session state files
  --trust-host <domain>              Add trusted domain (repeatable)
  --max-nudges <n>                   Max nudges before escalating to deny in nudge mode (default: 2)
  --verbose                          Log non-green verdicts to stderr
  -v, --version                      Print version
  -h, --help                         Show this help
`);
}

function parseMode(raw: string | undefined, fallback: SpideyMode): SpideyMode {
  if (raw === 'ask' || raw === 'nudge' || raw === 'strict' || raw === 'shadow') return raw;
  return fallback;
}

function buildClaudeCodeConfig(mode: SpideyMode): Record<string, unknown> {
  const cmd = mode === 'ask' ? 'npx -y @caiioo/spidey-sense hook' : `npx -y @caiioo/spidey-sense hook --mode ${mode}`;
  return {
    hooks: {
      UserPromptSubmit: [{ hooks: [{ type: 'command', command: cmd }] }],
      PreToolUse: [{ matcher: '*', hooks: [{ type: 'command', command: cmd }] }],
      PostToolUse: [{ matcher: '*', hooks: [{ type: 'command', command: cmd }] }],
      PostToolUseFailure: [{ matcher: '*', hooks: [{ type: 'command', command: cmd }] }],
    },
  };
}

function buildCursorConfig(mode: SpideyMode): Record<string, unknown> {
  const cmd = mode === 'ask' ? 'npx -y @caiioo/spidey-sense hook' : `npx -y @caiioo/spidey-sense hook --mode ${mode}`;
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

function parseCommonFlags(argv: string[]): {
  mode?: SpideyMode;
  goal?: string;
  sessionId?: string;
  sessionDir?: string;
  tool?: string;
  argsJson?: string;
  trustedHosts: string[];
  maxNudges?: number;
  write: boolean;
  verbose: boolean;
  positional: string[];
  passthrough: string[];
} {
  const dashDashIdx = argv.indexOf('--');
  const ownArgs = dashDashIdx >= 0 ? argv.slice(0, dashDashIdx) : argv;
  const passthrough = dashDashIdx >= 0 ? argv.slice(dashDashIdx + 1) : [];

  let mode: SpideyMode | undefined;
  let goal: string | undefined;
  let sessionId: string | undefined;
  let sessionDir: string | undefined;
  let tool: string | undefined;
  let argsJson: string | undefined;
  let maxNudges: number | undefined;
  let write = false;
  let verbose = process.env.SPIDEY_SENSE_DEBUG === '1';
  const trustedHosts: string[] = [];
  const positional: string[] = [];

  for (let i = 0; i < ownArgs.length; i++) {
    const tok = ownArgs[i]!;
    if (tok === '--mode' && ownArgs[i + 1]) {
      mode = parseMode(ownArgs[++i], 'ask');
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
    } else if (tok === '--verbose') {
      verbose = true;
    } else if (!tok.startsWith('-')) {
      positional.push(tok);
    }
  }

  return {
    mode,
    goal,
    sessionId,
    sessionDir,
    tool,
    argsJson,
    trustedHosts,
    maxNudges,
    write,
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
      sessionDir: parsed.sessionDir,
      trustedHosts: parsed.trustedHosts,
      maxNudgesBeforeBlock: parsed.maxNudges,
      verbose: parsed.verbose,
    });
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
    const config = target === 'cursor' ? buildCursorConfig(mode) : buildClaudeCodeConfig(mode);
    const defaultPath =
      target === 'cursor'
        ? join(homedir(), '.cursor', 'hooks.json')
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
