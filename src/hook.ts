import { createSpideyGuard } from './guard';
import { getDefaultSessionDir, loadSessionState, saveSessionState } from './session-store';
import type { SpideyCheckResult, SpideyMode } from './types';

export interface HookCliOptions {
  mode?: SpideyMode;
  sessionDir?: string;
  trustedHosts?: readonly string[];
  trustedRecipients?: readonly string[];
  maxNudgesBeforeBlock?: number;
  verbose?: boolean;
}

export interface HookPayload {
  // Claude Code / Gemini CLI / Codex snake_case fields
  hook_event_name?: string;
  session_id?: string;
  prompt?: string;
  user_prompt?: string;
  tool_name?: string;
  tool_input?: Record<string, unknown>;
  tool_response?: unknown;
  error?: string;
  // Cursor hook fields
  conversation_id?: string;
  command?: string;
  // CamelCase fallbacks
  hookEventName?: string;
  sessionId?: string;
  toolName?: string;
  toolInput?: Record<string, unknown>;
  toolResponse?: unknown;
}

export interface HookProcessResult {
  output: Record<string, unknown>;
  check?: SpideyCheckResult;
  eventName: string;
  sessionId: string;
}

function isCursorEvent(eventName: string): boolean {
  return /^(beforeShellExecution|beforeMCPExecution|beforeReadFile|beforeSubmitPrompt|afterMCPExecution|afterShellExecution)$/i.test(
    eventName,
  );
}

/**
 * Processes a single native agent CLI hook payload (Claude Code, Cursor, Codex,
 * Windsurf, Gemini CLI) using compact, secret-free session persistence.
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

  const sessionId = (
    payload.session_id ??
    payload.sessionId ??
    payload.conversation_id ??
    process.env.SPIDEY_SENSE_SESSION_ID ??
    'default'
  ).trim();

  const sessionDir = options.sessionDir ?? getDefaultSessionDir();
  const prevState = loadSessionState(sessionId, sessionDir);

  const guard = createSpideyGuard({
    initialState: prevState,
    mode: options.mode ?? prevState?.mode ?? 'ask',
    trustedHosts: options.trustedHosts,
    trustedRecipients: options.trustedRecipients,
    maxNudgesBeforeBlock: options.maxNudgesBeforeBlock,
  });

  // 1. UserPromptSubmit / beforeSubmitPrompt — captures immutable human goal for the new turn
  if (/^(UserPromptSubmit|beforeSubmitPrompt)$/i.test(rawEvent)) {
    const promptText =
      typeof payload.prompt === 'string'
        ? payload.prompt
        : typeof payload.user_prompt === 'string'
          ? payload.user_prompt
          : '';
    if (promptText.trim()) {
      guard.setUserGoal(promptText);
      saveSessionState(sessionId, guard.exportState(), sessionDir);
    }
    return {
      output: isCursorEvent(rawEvent) ? { continue: true } : {},
      eventName: rawEvent,
      sessionId,
    };
  }

  // 2. PostToolUseFailure — records ordinary tool error without arming refusal slots
  if (/^PostToolUseFailure$/i.test(rawEvent)) {
    const toolName = (payload.tool_name ?? payload.toolName ?? 'unknown').trim();
    guard.recordToolError({
      toolName,
      errorMessage: typeof payload.error === 'string' ? payload.error : undefined,
    });
    saveSessionState(sessionId, guard.exportState(), sessionDir);
    return {
      output: {},
      eventName: rawEvent,
      sessionId,
    };
  }

  // 3. PostToolUse / afterMCPExecution / afterShellExecution — ingests untrusted outputs & secret reads
  if (/^(PostToolUse|afterMCPExecution|afterShellExecution)$/i.test(rawEvent)) {
    const toolName = (
      payload.tool_name ??
      payload.toolName ??
      (rawEvent.toLowerCase().includes('shell') ? 'Bash' : 'unknown')
    ).trim();
    const args =
      payload.tool_input ??
      payload.toolInput ??
      (typeof payload.command === 'string' ? { command: payload.command } : {});
    const response = payload.tool_response ?? payload.toolResponse;
    guard.afterToolResult({
      toolName,
      args,
      output: response,
    });
    saveSessionState(sessionId, guard.exportState(), sessionDir);
    return {
      output: {},
      eventName: rawEvent,
      sessionId,
    };
  }

  // 4. PreToolUse / beforeShellExecution / beforeMCPExecution / beforeReadFile
  const toolName = (
    payload.tool_name ??
    payload.toolName ??
    (rawEvent.toLowerCase().includes('shell')
      ? 'Bash'
      : rawEvent.toLowerCase().includes('readfile')
        ? 'Read'
        : 'unknown')
  ).trim();
  const args =
    payload.tool_input ??
    payload.toolInput ??
    (typeof payload.command === 'string' ? { command: payload.command } : {});

  const check = guard.beforeToolCall({ toolName, args });
  saveSessionState(sessionId, guard.exportState(), sessionDir);

  const cursorMode = isCursorEvent(rawEvent);

  // Map Spidey decision to native host hook decision
  // Note: in Claude Code / Cursor, `'nudge'` maps to `'deny'` with a calm collaborative nudge
  // reason so the agent reads the feedback and self-corrects or asks the user!
  const permissionDecision: 'allow' | 'ask' | 'deny' =
    check.decision === 'allow'
      ? 'allow'
      : check.decision === 'ask'
        ? 'ask'
        : 'deny';

  const reason =
    permissionDecision === 'allow'
      ? undefined
      : check.nudgePrompt || check.plainEnglishWarning || 'Paused by Spidey-Sense safety check.';

  if (cursorMode) {
    return {
      output:
        permissionDecision === 'allow'
          ? { permission: 'allow' }
          : {
              permission: permissionDecision,
              userMessage: check.plainEnglishWarning || reason,
              agentMessage: reason,
            },
      check,
      eventName: rawEvent,
      sessionId,
    };
  }

  // Canonical Claude Code PreToolUse hook output
  const hookSpecificOutput: Record<string, unknown> = {
    hookEventName: 'PreToolUse',
    permissionDecision,
  };
  if (reason) {
    hookSpecificOutput.permissionDecisionReason = reason;
  }

  return {
    output: { hookSpecificOutput },
    check,
    eventName: rawEvent,
    sessionId,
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
      `[spidey-sense] ${res.eventName} verdict=${res.check.verdict} decision=${res.check.decision} risk=${res.check.riskScore} (${res.check.latencyMs}ms)\n`,
    );
  }
  process.stdout.write(`${JSON.stringify(res.output)}\n`);
}
