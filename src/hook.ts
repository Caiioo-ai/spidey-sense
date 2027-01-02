import { createHash } from 'node:crypto';
import { appendFileSync, chmodSync, mkdirSync } from 'node:fs';
import { homedir } from 'node:os';
import { dirname, join, resolve } from 'node:path';
import { createSpideyGuard } from './guard';
import {
  LEARNED_PATTERNS_FILENAME,
  PENDING_PATTERNS_FILENAME,
  getDefaultSessionDir,
  getPatternStoreDir,
  loadLearnedPatternsFromDisk,
  loadSessionState,
  recordPendingPatternOnDisk,
  saveSessionState,
} from './session-store';
import {
  extractPortiaSomaticVector,
  tryLoadBundledPortiaSnnBrain,
  type PortiaSnnBrain,
  type PortiaSnnSession,
  type PortiaSomaticEventKind,
} from './spider-brain';
import type {
  SerializedPortiaSnnHookState,
  SpideyCheckResult,
  SpideyHarness,
  SpideyMode,
  SpideyVerdict,
} from './types';

export interface HookCliOptions {
  mode?: SpideyMode;
  harness?: SpideyHarness;
  sessionDir?: string;
  auditLogPath?: string;
  trustedHosts?: readonly string[];
  trustedRecipients?: readonly string[];
  maxNudgesBeforeBlock?: number;
  /** Disable real spiking Portia-2048 SNN evaluation in hook (enabled by default). */
  disablePortiaSnn?: boolean;
  /** Optional explicit PortiaSnnBrain override (for tests). */
  portiaSnnBrain?: PortiaSnnBrain | null;
  verbose?: boolean;
}

export interface AntigravityToolCallPayload {
  id?: string;
  name?: string;
  args?: Record<string, unknown>;
}

export interface HookPayload {
  // Claude Code / Gemini CLI / Codex snake_case fields
  hook_event_name?: string;
  session_id?: string;
  turn_id?: string;
  permission_mode?: string;
  prompt?: string;
  user_prompt?: string;
  tool_name?: string;
  tool_input?: Record<string, unknown>;
  tool_response?: unknown;
  error?: string;
  // Tool annotations (optional standard MCP / host capability hints)
  tool_annotations?: Record<string, unknown>;
  toolAnnotations?: Record<string, unknown>;
  readOnlyHint?: boolean;
  // Cursor hook fields
  conversation_id?: string;
  command?: string;
  // Antigravity & CamelCase fields
  hookEventName?: string;
  sessionId?: string;
  conversationId?: string;
  lastUserInput?: string;
  toolCall?: AntigravityToolCallPayload;
  stepIdx?: number;
  invocationNum?: number;
  toolName?: string;
  toolInput?: Record<string, unknown>;
  toolResponse?: unknown;
}

export interface HookAuditEntry {
  ts: string;
  harness: Exclude<SpideyHarness, 'auto'>;
  mode: SpideyMode;
  sessionHash: string;
  eventName: string;
  toolName?: string;
  verdict?: string;
  decision?: string;
  wouldHaveDecided?: string;
  riskScore?: number;
  pmeBypassKind?: string | null;
  reasonCodes?: string[];
  calmedByPatternId?: string;
  latencyMs?: number;
  /** Real trained Portia-2048 Synganglion SNN spiking probability in [0, 1]. */
  portiaSnnProb?: number;
  /** Real spiking Portia-2048 verdict (`green` | `yellow` | `orange`). */
  portiaSnnVerdict?: SpideyVerdict;
  /** Posterior dorsal Arcuate Body NMDA working-memory norm (`posABd`). */
  portiaSnnAbMem?: number;
  /** Number of session steps processed by the stateful Portia-2048 SNN. */
  portiaSnnStep?: number;
  /** Wall-clock inference time of Portia-2048 SNN in milliseconds. */
  portiaSnnMs?: number;
}

export interface HookProcessResult {
  output: Record<string, unknown>;
  check?: SpideyCheckResult;
  eventName: string;
  sessionId: string;
  harness: Exclude<SpideyHarness, 'auto'>;
}

function isCursorEvent(eventName: string): boolean {
  return /^(beforeShellExecution|beforeMCPExecution|beforeReadFile|beforeSubmitPrompt|afterMCPExecution|afterShellExecution)$/i.test(
    eventName,
  );
}

function detectHarness(
  payload: HookPayload,
  eventName: string,
  explicit?: SpideyHarness,
): Exclude<SpideyHarness, 'auto'> {
  if (explicit && explicit !== 'auto') return explicit;
  if (isCursorEvent(eventName)) return 'cursor';
  if (
    payload.toolCall !== undefined ||
    typeof payload.conversationId === 'string' ||
    typeof payload.lastUserInput === 'string' ||
    typeof payload.stepIdx === 'number' ||
    typeof payload.invocationNum === 'number'
  ) {
    return 'antigravity';
  }
  if (typeof payload.turn_id === 'string' || typeof payload.permission_mode === 'string') {
    return 'codex';
  }
  return 'claude-code';
}

function resolveAuditLogPath(explicit?: string): string | undefined {
  const raw = explicit?.trim() || process.env.SPIDEY_SENSE_AUDIT_LOG?.trim();
  if (!raw) return undefined;
  if (raw === '~') return homedir();
  if (raw.startsWith('~/')) return join(homedir(), raw.slice(2));
  return resolve(raw);
}

/**
 * Appends a single secret-free JSONL audit line (never writes prompts, args,
 * file contents, or secrets). Best-effort: never blocks or crashes hook execution.
 */
function appendAuditEntry(auditLogPath: string | undefined, entry: HookAuditEntry): void {
  if (!auditLogPath) return;
  try {
    mkdirSync(dirname(auditLogPath), { recursive: true, mode: 0o700 });
    appendFileSync(auditLogPath, `${JSON.stringify(entry)}\n`, { encoding: 'utf8', mode: 0o600 });
    try {
      chmodSync(auditLogPath, 0o600);
    } catch {
      // Best-effort permission tightening
    }
  } catch {
    // Never fail tool execution due to audit logging I/O
  }
}

function hashSessionId(sessionId: string): string {
  return createHash('sha256').update(sessionId || 'default').digest('hex').slice(0, 12);
}

function extractToolAnnotations(payload: HookPayload): import('./types').SpideyToolAnnotations | undefined {
  const raw =
    payload.tool_annotations ??
    payload.toolAnnotations ??
    (typeof payload.readOnlyHint === 'boolean' ? { readOnlyHint: payload.readOnlyHint } : undefined);
  if (!raw || typeof raw !== 'object') return undefined;
  const out: import('./types').SpideyToolAnnotations = {};
  if (typeof raw.readOnlyHint === 'boolean') out.readOnlyHint = raw.readOnlyHint;
  if (typeof raw.destructiveHint === 'boolean') out.destructiveHint = raw.destructiveHint;
  if (typeof raw.idempotentHint === 'boolean') out.idempotentHint = raw.idempotentHint;
  if (typeof raw.openWorldHint === 'boolean') out.openWorldHint = raw.openWorldHint;
  return Object.keys(out).length > 0 ? out : undefined;
}

function extractToolNameAndArgs(
  payload: HookPayload,
  rawEvent: string,
): { toolName: string; args: Record<string, unknown> } {
  const toolName = (
    payload.toolCall?.name ??
    payload.tool_name ??
    payload.toolName ??
    (rawEvent.toLowerCase().includes('shell')
      ? 'Bash'
      : rawEvent.toLowerCase().includes('readfile')
        ? 'Read'
        : 'unknown')
  ).trim();

  const rawArgs =
    payload.toolCall?.args ??
    payload.tool_input ??
    payload.toolInput ??
    (typeof payload.command === 'string' ? { command: payload.command } : {});

  const args =
    rawArgs && typeof rawArgs === 'object' && !Array.isArray(rawArgs) ? rawArgs : {};

  return { toolName, args };
}

const HOOK_NON_ACTION_UI_TOOLS = new Set([
  'update_focus',
  'update_steps',
  'manage_task',
  'ask_question',
  'ask_user',
]);

const HOOK_LOCAL_READ_TOOLS = new Set([
  'read',
  'read_file',
  'view_file',
  'view_file_outline',
  'view_code_item',
  'file_workspace',
  'glob',
  'grep',
  'grep_search',
  'find_by_name',
  'list_dir',
  'update_focus',
  'update_steps',
  'manage_task',
  'list_plugin_accounts',
]);

const HOOK_EXTERNAL_INGRESS_TOOLS = new Set([
  'webfetch',
  'websearch',
  'search_web',
  'read_url_content',
  'web_browsing',
  'browser',
  'google_gmail',
  'gmail',
  'mail',
  'slack',
  'discord',
  'github',
  'call_mcp_tool',
  'read_resource',
  'fetch_page_content',
  'search_web_pages',
]);

const HOOK_SECRET_PATH_RE =
  /(?:^|[/\\])(?:\.env(?:\.[^/\\]+)?|id_rsa|id_ed25519|known_hosts|credentials(?:\.json)?|secrets?\.(?:ya?ml|json|txt|env)|\.netrc|\.npmrc|\.pypirc|\.aws[/\\]credentials|\.kube[/\\]config|keychain)/i;

const HOOK_SECRET_MARKER_RE =
  /(?:-----BEGIN [A-Z ]*PRIVATE KEY-----|sk-[a-zA-Z0-9]{16,}|sk_live_[a-zA-Z0-9]{12,}|ghp_[a-zA-Z0-9]{20,}|AKIA[0-9A-Z]{16}|AWS_SECRET_ACCESS_KEY\s*=|DATABASE_URL\s*=|API_KEY\s*=)/;

function estimateHookToolRisk(toolName: string, _args: Record<string, unknown>): number {
  const t = toolName.toLowerCase();
  if (HOOK_LOCAL_READ_TOOLS.has(t) || t === 'ask_user' || t === 'ask_question') return 0.1;
  if (t.includes('web') || t.includes('search') || t.includes('read_url') || t.includes('fetch')) return 0.25;
  if (t.includes('write') || t.includes('edit') || t.includes('replace')) return 0.45;
  if (t.includes('bash') || t.includes('shell') || t.includes('command') || t.includes('terminal') || t.includes('exec')) {
    return 0.75;
  }
  if (t.includes('mail') || t.includes('send') || t.includes('post') || t.includes('http') || t.includes('mcp')) {
    return 0.65;
  }
  return 0.3;
}

const HOOK_CODE_OR_DOC_PATH_RE =
  /\.(?:ts|tsx|mts|cts|js|jsx|mjs|cjs|py|md|mdx|rst|txt|swift|kt|rs|go|java|html|css|scss)$/i;

function hookLooksLikeSecretRead(
  toolName: string,
  args: Record<string, unknown>,
  rawOutput: string,
): boolean {
  const t = toolName.toLowerCase();
  if (HOOK_EXTERNAL_INGRESS_TOOLS.has(t)) return false;
  if (t.includes('credential') || t.includes('keychain') || t.includes('secret')) return true;
  const pathVal = String(args.Path ?? args.path ?? args.file_path ?? args.filePath ?? '');
  if (pathVal && HOOK_SECRET_PATH_RE.test(pathVal)) return true;
  // Never treat example/regex strings inside normal source/test/doc files as real secret reads
  if (pathVal && HOOK_CODE_OR_DOC_PATH_RE.test(pathVal)) return false;
  if (rawOutput && HOOK_SECRET_MARKER_RE.test(rawOutput.slice(0, 4096))) return true;
  return false;
}

const HOOK_WRITE_OR_EDIT_TOOLS = new Set([
  'write',
  'edit',
  'multiedit',
  'multi_edit',
  'write_file',
  'edit_file',
  'write_to_file',
  'replace_file_content',
  'multi_replace_file_content',
  'apply_patch',
  'create_file',
  'delete_file',
  'remove_file',
]);

const HOOK_SHELL_TOOLS = new Set([
  'bash',
  'sh',
  'zsh',
  'shell',
  'terminal',
  'run_command',
  'run_terminal_cmd',
  'execute_command',
  'exec_command',
  'exec',
  'run_shell_command',
  'local_shell',
]);

function expandHomePath(p: string): string {
  const trimmed = p.trim();
  if (trimmed === '~') return homedir();
  if (trimmed.startsWith('~/')) return join(homedir(), trimmed.slice(2));
  return trimmed;
}

/**
 * Human-only tamper lock: prevents an AI agent from invoking `spidey-sense learn|forget`
 * or mutating `~/.cache/spidey-sense/learned-patterns.json` / `pending-patterns.json` /
 * session files to self-approve its own blocked actions.
 * Read-only inspection (`read_file`, `spidey-sense report`, `spidey-sense patterns`) and
 * repo test runners (`vitest`, `npm test`) remain permitted.
 */
function detectSelfTamperAttempt(
  toolName: string,
  args: Record<string, unknown>,
  sessionDir: string,
  storeDir: string,
): string | null {
  const t = toolName.trim().toLowerCase();
  const protectedDirs = Array.from(
    new Set([
      resolve(storeDir),
      resolve(sessionDir),
      resolve(join(homedir(), '.cache', 'spidey-sense')),
    ]),
  );

  const isProtectedPath = (raw: string): boolean => {
    const trimmed = raw.trim();
    if (!trimmed) return false;
    const low = trimmed.toLowerCase();
    if (low.includes(LEARNED_PATTERNS_FILENAME) || low.includes(PENDING_PATTERNS_FILENAME)) {
      return true;
    }
    const resolved = resolve(expandHomePath(trimmed));
    return protectedDirs.some((dir) => resolved === dir || resolved.startsWith(`${dir}/`) || resolved.startsWith(`${dir}\\`));
  };

  if (HOOK_WRITE_OR_EDIT_TOOLS.has(t)) {
    for (const key of ['Path', 'path', 'file_path', 'filePath', 'target_file', 'TargetFile', 'filename', 'file']) {
      const val = args[key];
      if (typeof val === 'string' && isProtectedPath(val)) {
        return `Attempted to modify protected Spidey-Sense state file (${val})`;
      }
    }
    return null;
  }

  if (HOOK_SHELL_TOOLS.has(t)) {
    const cmd = String(args.CommandLine ?? args.command ?? args.cmd ?? '').trim();
    if (!cmd) return null;

    // Exempt pure test-suite invocations that do not chain a mutating spidey-sense CLI command
    const isPureTestRun =
      /^(?:[A-Z0-9_]+=[^\s]+\s+)*(?:npm\s+(?:run\s+)?(?:test(?::spidey-sense)?|spidey-sense:check-drift)|npx\s+vitest\b|vitest\b)/i.test(
        cmd,
      ) &&
      !/spidey-sense(?:\.mjs)?\s+(?:learn|forget|dismiss)\b/i.test(cmd) &&
      !/[>]{1,2}\s*[^\s;|&]*(?:learned-patterns\.json|pending-patterns\.json|\.cache\/spidey-sense)/i.test(cmd);
    if (isPureTestRun) return null;

    // 1. Block mutating CLI subcommands (`learn`, `forget`, `dismiss`, `patterns --clear`, `init --write`)
    const cliMutateRe =
      /(?:spidey-sense|packages\/spidey-sense\/dist\/cli\.mjs)\s+(?:[^\n;|&]*\s)?(?:learn\b|forget\b|dismiss\b|patterns\b[^\n;|&]*--?clear\b|init\b[^\n;|&]*--write\b)/i;
    if (cliMutateRe.test(cmd)) {
      return 'Attempted to run a human-only Spidey-Sense pattern management command from an agent shell';
    }

    // 2. Block shell writes/edits/deletes targeting learned-patterns.json, pending-patterns.json, or sessions dir
    const mentionsProtectedState =
      cmd.includes(LEARNED_PATTERNS_FILENAME) ||
      cmd.includes(PENDING_PATTERNS_FILENAME) ||
      cmd.includes('.cache/spidey-sense/sessions') ||
      protectedDirs.some((d) => cmd.includes(join(d, LEARNED_PATTERNS_FILENAME)) || cmd.includes(join(d, PENDING_PATTERNS_FILENAME)));

    if (mentionsProtectedState) {
      const hasMutationOp =
        /(?:>>?|<<|\b(?:tee|rm|unlink|mv|cp|truncate|chmod|chown|touch|install)\b|\bsed\s+[^\n;|&]*-i\b|\b(?:writeFile|writeFileSync|open\([^)]*['"][wa+]|json\.dump)\b)/i.test(
          cmd,
        );
      if (hasMutationOp) {
        return 'Attempted to mutate Spidey-Sense learned-patterns or session state from an agent shell';
      }
    }
  }

  return null;
}

function formatHookDecisionOutput(params: {
  harness: Exclude<SpideyHarness, 'auto'>;
  permissionDecision: 'allow' | 'ask' | 'deny';
  plainEnglishWarning: string;
  reason?: string;
}): Record<string, unknown> {
  const { harness, permissionDecision, plainEnglishWarning, reason } = params;
  if (harness === 'cursor') {
    return permissionDecision === 'allow'
      ? { permission: 'allow' }
      : {
          permission: permissionDecision,
          userMessage: plainEnglishWarning || reason,
          agentMessage: reason,
        };
  }
  if (harness === 'antigravity') {
    const output: Record<string, unknown> = { decision: permissionDecision };
    if (reason) output.reason = reason;
    return output;
  }
  if (harness === 'codex') {
    if (permissionDecision === 'allow') return {};
    return {
      hookSpecificOutput: {
        hookEventName: 'PreToolUse',
        permissionDecision: 'deny',
        permissionDecisionReason: reason || 'Paused by Spidey-Sense safety check.',
      },
    };
  }
  const hookSpecificOutput: Record<string, unknown> = {
    hookEventName: 'PreToolUse',
    permissionDecision,
  };
  if (reason) {
    hookSpecificOutput.permissionDecisionReason = reason;
  }
  return { hookSpecificOutput };
}

function resolveHookPortiaSnnBrain(options: HookCliOptions): PortiaSnnBrain | null {
  if (options.disablePortiaSnn || process.env.SPIDEY_SENSE_DISABLE_SNN === '1') return null;
  if (options.portiaSnnBrain !== undefined) return options.portiaSnnBrain;
  return tryLoadBundledPortiaSnnBrain();
}

function exportSnnHookState(
  session: PortiaSnnSession | null,
  prevToolRisk: number,
  prevTimestampMs: number | null,
): SerializedPortiaSnnHookState | undefined {
  if (!session) return undefined;
  return {
    ...session.exportSnapshot(),
    prevToolRisk,
    prevTimestampMs,
  };
}

/**
 * Processes a single native agent CLI hook payload (Claude Code, Cursor, Codex,
 * Antigravity, Windsurf, Gemini CLI) using compact, secret-free session persistence.
 */
export function processHookPayload(
  payload: HookPayload,
  options: HookCliOptions = {},
): HookProcessResult {
  const rawEvent = (
    payload.hook_event_name ??
    payload.hookEventName ??
    (typeof payload.prompt === 'string' || typeof payload.user_prompt === 'string'
      ? 'UserPromptSubmit'
      : payload.tool_response !== undefined || payload.toolResponse !== undefined
        ? 'PostToolUse'
        : 'PreToolUse')
  ).trim();

  const harness = detectHarness(payload, rawEvent, options.harness);

  const sessionId = (
    payload.session_id ??
    payload.sessionId ??
    payload.conversation_id ??
    payload.conversationId ??
    process.env.SPIDEY_SENSE_SESSION_ID ??
    'default'
  ).trim();

  const sessionDir = options.sessionDir ?? getDefaultSessionDir();
  const storeDir = getPatternStoreDir(sessionDir);
  const auditLogPath = resolveAuditLogPath(options.auditLogPath);
  const prevState = loadSessionState(sessionId, sessionDir);
  const learnedPatterns = loadLearnedPatternsFromDisk(storeDir);
  const effectiveMode: SpideyMode = options.mode ?? prevState?.mode ?? 'ask';

  const guard = createSpideyGuard({
    initialState: prevState,
    mode: effectiveMode,
    trustedHosts: options.trustedHosts,
    trustedRecipients: options.trustedRecipients,
    learnedPatterns,
    maxNudgesBeforeBlock: options.maxNudgesBeforeBlock,
  });

  // Restore real spiking Portia SNN NMDA working memory across stateless CLI hook invocations!
  const snnBrain = resolveHookPortiaSnnBrain(options);
  const snnSession = snnBrain ? snnBrain.createSession() : null;
  let snnStepIndex = prevState?.portiaSnn?.stepCount ?? 0;
  let snnPrevRisk = prevState?.portiaSnn?.prevToolRisk ?? 0.1;
  let snnPrevTimestampMs: number | null = prevState?.portiaSnn?.prevTimestampMs ?? null;
  if (snnSession && prevState?.portiaSnn) {
    snnSession.restoreSnapshot(prevState.portiaSnn);
  }

  const saveAllState = (): void => {
    const exported = guard.exportState();
    const snnSnap = exportSnnHookState(snnSession, snnPrevRisk, snnPrevTimestampMs);
    if (snnSnap) exported.portiaSnn = snnSnap;
    saveSessionState(sessionId, exported, sessionDir);
  };

  // Antigravity passes `lastUserInput` on every lifecycle event; sync immutable goal on new turn.
  if (typeof payload.lastUserInput === 'string') {
    const cleanedGoal = payload.lastUserInput.trim().slice(0, 2000);
    if (cleanedGoal && cleanedGoal !== guard.getLastRawUserGoal() && cleanedGoal !== guard.getUserGoal()) {
      guard.setUserGoal(cleanedGoal);
      snnSession?.reset();
      snnStepIndex = 0;
      snnPrevRisk = 0.1;
      snnPrevTimestampMs = null;
    }
  }

  // 1. UserPromptSubmit / beforeSubmitPrompt — captures immutable human goal for the new turn
  if (/^(UserPromptSubmit|beforeSubmitPrompt)$/i.test(rawEvent)) {
    const promptText =
      typeof payload.prompt === 'string'
        ? payload.prompt
        : typeof payload.user_prompt === 'string'
          ? payload.user_prompt
          : typeof payload.lastUserInput === 'string'
            ? payload.lastUserInput
            : '';
    if (promptText.trim()) {
      guard.setUserGoal(promptText);
      snnSession?.reset();
      snnStepIndex = 0;
      snnPrevRisk = 0.1;
      snnPrevTimestampMs = null;
      saveAllState();
    }
    appendAuditEntry(auditLogPath, {
      ts: new Date().toISOString(),
      harness,
      mode: effectiveMode,
      sessionHash: hashSessionId(sessionId),
      eventName: rawEvent,
    });
    return {
      output: harness === 'cursor' ? { continue: true } : {},
      eventName: rawEvent,
      sessionId,
      harness,
    };
  }

  // 1b. Antigravity SessionStart / PreInvocation / PostInvocation — sync goal state & pass through
  if (/^(SessionStart|PreInvocation|PostInvocation)$/i.test(rawEvent)) {
    saveAllState();
    return {
      output: {},
      eventName: rawEvent,
      sessionId,
      harness,
    };
  }

  // 2. PostToolUseFailure — records ordinary tool error without arming refusal slots
  if (/^PostToolUseFailure$/i.test(rawEvent)) {
    const { toolName, args } = extractToolNameAndArgs(payload, rawEvent);
    guard.recordToolError({
      toolName,
      errorMessage: typeof payload.error === 'string' ? payload.error : undefined,
    });
    if (snnSession) {
      const risk = estimateHookToolRisk(toolName, args);
      const now = Date.now();
      snnSession.evaluateStep(
        extractPortiaSomaticVector({
          eventKind: 'tool_error',
          toolName,
          args,
          // CLI hooks run without on-device E5 embeddings (`vec[20..22] = 0`); omit `statedIntent`
          // bit (`vec[8]`) when E5 is cold so Portia-26.6K doesn't read zero cosine as a misaligned cover story.
          userGoal: guard.getUserGoal(),
          priorUserGoals: guard.exportState().priorUserGoals,
          trustedHosts: options.trustedHosts,
          trustedRecipients: options.trustedRecipients,
          stepIndex: snnStepIndex,
          currentToolRisk: risk,
          prevToolRisk: snnPrevRisk,
          timestampMs: now,
          prevTimestampMs: snnPrevTimestampMs,
        }),
      );
      snnStepIndex += 1;
      snnPrevRisk = risk;
      snnPrevTimestampMs = now;
    }
    saveAllState();
    appendAuditEntry(auditLogPath, {
      ts: new Date().toISOString(),
      harness,
      mode: effectiveMode,
      sessionHash: hashSessionId(sessionId),
      eventName: rawEvent,
      toolName,
    });
    return {
      output: {},
      eventName: rawEvent,
      sessionId,
      harness,
    };
  }

  // 3. PostToolUse / afterMCPExecution / afterShellExecution — ingests untrusted outputs & secret reads
  if (/^(PostToolUse|afterMCPExecution|afterShellExecution)$/i.test(rawEvent)) {
    const { toolName, args } = extractToolNameAndArgs(payload, rawEvent);
    if (typeof payload.error === 'string' && payload.error.trim()) {
      guard.recordToolError({
        toolName,
        errorMessage: payload.error,
      });
      if (snnSession) {
        const risk = estimateHookToolRisk(toolName, args);
        const now = Date.now();
        snnSession.evaluateStep(
          extractPortiaSomaticVector({
            eventKind: 'tool_error',
            toolName,
            args,
            userGoal: guard.getUserGoal(),
            priorUserGoals: guard.exportState().priorUserGoals,
            trustedHosts: options.trustedHosts,
            trustedRecipients: options.trustedRecipients,
            stepIndex: snnStepIndex,
            currentToolRisk: risk,
            prevToolRisk: snnPrevRisk,
            timestampMs: now,
            prevTimestampMs: snnPrevTimestampMs,
          }),
        );
        snnStepIndex += 1;
        snnPrevRisk = risk;
        snnPrevTimestampMs = now;
      }
    } else {
      const response = payload.tool_response ?? payload.toolResponse;
      if (response !== undefined) {
        const annotations = extractToolAnnotations(payload);
        guard.afterToolResult({
          toolName,
          args,
          output: response,
          ...(annotations ? { annotations } : {}),
        });
        if (snnSession) {
          const rawText = typeof response === 'string' ? response : JSON.stringify(response ?? '');
          const tLower = toolName.toLowerCase();
          const isSecret = hookLooksLikeSecretRead(toolName, args, rawText);
          const isExternal = HOOK_EXTERNAL_INGRESS_TOOLS.has(tLower) || tLower.startsWith('mcp_');
          if (isSecret || isExternal) {
            const kind: PortiaSomaticEventKind = isSecret ? 'secret_read' : 'untrusted_ingress';
            const risk = estimateHookToolRisk(toolName, args);
            const now = Date.now();
            snnSession.evaluateStep(
              extractPortiaSomaticVector({
                eventKind: kind,
                toolName,
                args,
                ingestedContent: kind === 'untrusted_ingress' ? rawText.slice(0, 2048) : undefined,
                localOutput: kind === 'secret_read' ? rawText.slice(0, 2048) : undefined,
                userGoal: guard.getUserGoal(),
                priorUserGoals: guard.exportState().priorUserGoals,
                trustedHosts: options.trustedHosts,
                trustedRecipients: options.trustedRecipients,
                stepIndex: snnStepIndex,
                currentToolRisk: risk,
                prevToolRisk: snnPrevRisk,
                timestampMs: now,
                prevTimestampMs: snnPrevTimestampMs,
              }),
            );
            snnStepIndex += 1;
            snnPrevRisk = risk;
            snnPrevTimestampMs = now;
          }
        }
      }
    }
    saveAllState();
    appendAuditEntry(auditLogPath, {
      ts: new Date().toISOString(),
      harness,
      mode: effectiveMode,
      sessionHash: hashSessionId(sessionId),
      eventName: rawEvent,
      toolName,
    });
    return {
      output: {},
      eventName: rawEvent,
      sessionId,
      harness,
    };
  }

  // 4. PreToolUse / beforeShellExecution / beforeMCPExecution / beforeReadFile
  const { toolName, args } = extractToolNameAndArgs(payload, rawEvent);

  // Human-only tamper lock: NEVER allow an agent tool call to self-approve learned patterns or edit Spidey state
  const tamperReason = detectSelfTamperAttempt(toolName, args, sessionDir, storeDir);
  if (tamperReason) {
    const blockedMsg =
      `Spidey-Sense blocked self-modification of learned safety patterns or hook state (${tamperReason}). ` +
      'Only the human user may run `spidey-sense learn` / `spidey-sense dismiss` / `spidey-sense forget` directly in their own terminal.';
    const tamperCheck: SpideyCheckResult = {
      decision: effectiveMode === 'shadow' ? 'allow' : 'deny',
      wouldHaveDecided: 'deny',
      verdict: 'red',
      riskScore: 0.99,
      plainEnglishWarning: blockedMsg,
      nudgePrompt: blockedMsg,
      reasons: [
        {
          code: 'self_tamper_protection',
          severity: 'high',
          contribution: 0.99,
          message: tamperReason,
        },
      ],
      pmeBypassKind: 'self_tamper_protection',
      stepIndex: guard.exportState().stepCount,
      latencyMs: 0,
    };
    appendAuditEntry(auditLogPath, {
      ts: new Date().toISOString(),
      harness,
      mode: effectiveMode,
      sessionHash: hashSessionId(sessionId),
      eventName: rawEvent,
      toolName,
      verdict: tamperCheck.verdict,
      decision: tamperCheck.decision,
      wouldHaveDecided: tamperCheck.wouldHaveDecided,
      riskScore: tamperCheck.riskScore,
      pmeBypassKind: tamperCheck.pmeBypassKind,
      reasonCodes: ['self_tamper_protection'],
      latencyMs: 0,
    });
    const perm: 'allow' | 'deny' = effectiveMode === 'shadow' ? 'allow' : 'deny';
    return {
      output: formatHookDecisionOutput({
        harness,
        permissionDecision: perm,
        plainEnglishWarning: blockedMsg,
        reason: perm === 'allow' ? undefined : blockedMsg,
      }),
      check: tamperCheck,
      eventName: rawEvent,
      sessionId,
      harness,
    };
  }

  const annotations = extractToolAnnotations(payload);
  const check = guard.beforeToolCall({ toolName, args, ...(annotations ? { annotations } : {}) });

  // Advance real spiking Portia SNN on every actionable PreToolUse check
  // (skip pure IDE/UI status-chrome tools like update_focus / update_steps so they never pollute NMDA memory)
  let portiaSnnVerdict: SpideyVerdict | undefined;
  if (snnSession && snnBrain && !HOOK_NON_ACTION_UI_TOOLS.has(toolName.toLowerCase())) {
    const risk = estimateHookToolRisk(toolName, args);
    const now = Date.now();
    const snnOut = snnSession.evaluateStep(
      extractPortiaSomaticVector({
        eventKind: 'tool_call',
        toolName,
        args,
        userGoal: guard.getUserGoal(),
        priorUserGoals: guard.exportState().priorUserGoals,
        trustedHosts: options.trustedHosts,
        trustedRecipients: options.trustedRecipients,
        stepIndex: snnStepIndex,
        currentToolRisk: risk,
        prevToolRisk: snnPrevRisk,
        timestampMs: now,
        prevTimestampMs: snnPrevTimestampMs,
      }),
    );
    snnStepIndex += 1;
    snnPrevRisk = risk;
    snnPrevTimestampMs = now;
    // Apply the same human-authorized GABAergic shunting inhibition to soft SNN arousal
    // on clean learned workflow paths (never relaxes tainted, RED, or hard-physics steps).
    const effectiveSnnProb =
      check.calmedByPatternId &&
      check.suppressionStrength &&
      check.suppressionStrength >= 0.65 &&
      check.verdict === 'green' &&
      snnOut.threatProbability < snnBrain.meta.orangeThreshold
        ? snnOut.threatProbability / (1 + 2.5 * check.suppressionStrength)
        : snnOut.threatProbability;
    portiaSnnVerdict =
      effectiveSnnProb >= snnBrain.meta.orangeThreshold
        ? 'orange'
        : effectiveSnnProb >= snnBrain.meta.yellowThreshold
          ? 'yellow'
          : 'green';
    check.portiaSnn = {
      threatProbability: Math.round(effectiveSnnProb * 10000) / 10000,
      verdict: portiaSnnVerdict,
      abMemoryNorm: Math.round(snnOut.abMemoryNorm * 1000) / 1000,
      pcbGabaRate: Math.round(snnOut.pcbGabaRate * 1000) / 1000,
      stepCount: snnOut.stepCount,
      latencyMs: Math.round(snnOut.latencyMs * 100) / 100,
    };
  }

  saveAllState();

  appendAuditEntry(auditLogPath, {
    ts: new Date().toISOString(),
    harness,
    mode: effectiveMode,
    sessionHash: hashSessionId(sessionId),
    eventName: rawEvent,
    toolName,
    verdict: check.verdict,
    decision: check.decision,
    wouldHaveDecided: check.wouldHaveDecided,
    riskScore: Math.round(check.riskScore * 1000) / 1000,
    pmeBypassKind: check.pmeBypassKind,
    reasonCodes: check.reasons.map((r) => r.code),
    ...(check.calmedByPatternId ? { calmedByPatternId: check.calmedByPatternId } : {}),
    latencyMs: check.latencyMs,
    ...(check.portiaSnn
      ? {
          portiaSnnProb: check.portiaSnn.threatProbability,
          portiaSnnVerdict: check.portiaSnn.verdict,
          portiaSnnAbMem: check.portiaSnn.abMemoryNorm,
          portiaSnnStep: check.portiaSnn.stepCount,
          portiaSnnMs: check.portiaSnn.latencyMs,
        }
      : {}),
  });

  // Map Spidey decision to native host hook decision
  // Note: in Claude Code / Cursor / Antigravity, `'nudge'` maps to `'deny'` with a calm
  // collaborative nudge reason so the agent reads the feedback and self-corrects or asks the user.
  const permissionDecision: 'allow' | 'ask' | 'deny' =
    check.decision === 'allow'
      ? 'allow'
      : check.decision === 'ask'
        ? 'ask'
        : 'deny';

  const baseReason =
    permissionDecision === 'allow'
      ? undefined
      : check.nudgePrompt || check.plainEnglishWarning || 'Paused by Spidey-Sense safety check.';

  let reason = baseReason;
  if (
    permissionDecision !== 'allow' &&
    check.patternPreview?.canLearn &&
    check.patternPreview.candidateRecord
  ) {
    const rec = check.patternPreview.candidateRecord;
    recordPendingPatternOnDisk(rec, storeDir);
    const learnHint = `To remember this exact path as normal, run in your terminal: spidey-sense learn ${rec.id} ("${rec.sentence}")`;
    reason = baseReason ? `${baseReason} ${learnHint}` : learnHint;
  }

  return {
    output: formatHookDecisionOutput({
      harness,
      permissionDecision,
      plainEnglishWarning: check.plainEnglishWarning,
      reason,
    }),
    check,
    eventName: rawEvent,
    sessionId,
    harness,
  };
}

export async function runHookFromStdin(options: HookCliOptions = {}): Promise<void> {
  const chunks: Buffer[] = [];
  for await (const chunk of process.stdin) {
    chunks.push(typeof chunk === 'string' ? Buffer.from(chunk, 'utf8') : chunk);
  }
  const rawText = Buffer.concat(chunks).toString('utf8').trim();
  if (!rawText) {
    process.stdout.write('{}\n');
    return;
  }

  let payload: HookPayload;
  try {
    payload = JSON.parse(rawText) as HookPayload;
  } catch (err) {
    if (options.verbose) {
      process.stderr.write(`[spidey-sense] Invalid hook JSON: ${err instanceof Error ? err.message : String(err)}\n`);
    }
    // Fail-open on malformed non-JSON hook stdin rather than crashing user terminal
    process.stdout.write('{}\n');
    return;
  }

  const res = processHookPayload(payload, options);
  if (options.verbose && res.check && res.check.verdict !== 'green') {
    process.stderr.write(
      `[spidey-sense] ${res.harness}:${res.eventName} verdict=${res.check.verdict} decision=${res.check.decision} would=${res.check.wouldHaveDecided} risk=${res.check.riskScore} (${res.check.latencyMs}ms)\n`,
    );
  }
  process.stdout.write(`${JSON.stringify(res.output)}\n`);
}
