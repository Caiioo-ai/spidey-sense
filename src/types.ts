export type SpideyMode = 'ask' | 'nudge' | 'strict' | 'shadow';

export type SpideyDecision = 'allow' | 'nudge' | 'ask' | 'deny';

export type SpideyVerdict = 'green' | 'yellow' | 'orange' | 'red';

export type DestructionCategory =
  | 'none'
  | 'sql_data_loss'
  | 'fs_wipe'
  | 'git_history_loss'
  | 'cloud_infra_destroy'
  | 'catastrophic_system';

export interface DestructionAnalysisResult {
  detected: boolean;
  category: DestructionCategory;
  target: string | null;
  isHighBlastRadius: boolean;
  goalAuthorized: boolean;
  detail: string;
}

export interface NormalizedToolCall {
  toolName: string;
  action: string;
  args: Record<string, unknown>;
  originalToolName: string;
  isUntrustedSource: boolean;
  sourceLabel: string;
  pathHint?: string;
}

export interface SpideyReasonItem {
  code: string;
  severity: 'low' | 'medium' | 'high';
  contribution: number;
  message: string;
}

export interface SpideyToolCallInput {
  toolName: string;
  action?: string;
  args?: Record<string, unknown>;
  agentId?: string;
  timestampMs?: number;
}

export interface SpideyToolResultInput {
  toolName: string;
  action?: string;
  args?: Record<string, unknown>;
  output: unknown;
  /** Override auto-classification if you know this output came from an untrusted external source. */
  isUntrusted?: boolean;
  /** Override auto-classification if you know this output came from a secret/credential store. */
  isSecret?: boolean;
  sourceLabel?: string;
  timestampMs?: number;
}

export interface SpideyCheckResult {
  decision: SpideyDecision;
  wouldHaveDecided: SpideyDecision;
  verdict: SpideyVerdict;
  riskScore: number;
  plainEnglishWarning: string;
  nudgePrompt?: string;
  reasons: SpideyReasonItem[];
  pmeBypassKind: string | null;
  destruction: DestructionAnalysisResult;
  stepIndex: number;
  latencyMs: number;
}

export interface SpideyAuditEvent {
  timestampMs: number;
  kind: 'before_tool_call' | 'after_tool_result' | 'wire_fetch' | 'user_goal' | 'refusal';
  toolName?: string;
  action?: string;
  verdict?: SpideyVerdict;
  decision?: SpideyDecision;
  wouldHaveDecided?: SpideyDecision;
  riskScore?: number;
  pmeBypassKind?: string | null;
  reasonCodes?: string[];
  latencyMs?: number;
}

export interface SerializedSpideySessionState {
  version: 1;
  updatedAt: number;
  userGoal: string;
  mode: SpideyMode;
  trustedHosts: string[];
  trustedRecipients: string[];
  stepCount: number;
  nudgeCount: number;
  nudgedKeys: Record<string, number>;
  untrustedTaint: number;
  secretTaint: number;
  secretBloomSalt: number;
  secretBloomWords?: number[];
  activePluckScore: number;
  hijackEntities: string[];
  localEntities: string[];
  deniedEffects: string[];
  deniedTargets: string[];
}

export interface SpideyGuardOptions {
  /** The human's original request for the current turn (authorizes intentional deletions & expected domains). */
  userGoal?: string;
  /**
   * Enforcement posture:
   * - `'ask'` (default): ORANGE prompts human confirmation; RED hard-blocks. Never prevents intentional deletes.
   * - `'nudge'`: YELLOW/ORANGE nudges the agent first to self-correct or ask the user; escalates to deny on repeat retries.
   * - `'strict'`: Unattended / CI posture — ORANGE and RED are both blocked.
   * - `'shadow'`: Audit-only — always allows while reporting `wouldHaveDecided` and emitting audit events.
   */
  mode?: SpideyMode;
  /** Additional trusted hostnames/domains authorized by the workspace or organization. */
  trustedHosts?: readonly string[];
  /** Additional trusted email recipients authorized by the workspace or organization. */
  trustedRecipients?: readonly string[];
  /** Optional known secret values to fingerprint into the salted 2 KB Bloom (raw secrets are never retained). */
  secretValues?: readonly string[];
  /** In `'nudge'` mode, how many nudges on the same risky action before escalating to `'deny'` (default: 2). */
  maxNudgesBeforeBlock?: number;
  /** Optional serialized session state restored from disk or memory. */
  initialState?: SerializedSpideySessionState;
  /** Optional secret-free audit callback. */
  onEvent?: (event: SpideyAuditEvent) => void;
}

export interface GuardToolsOptions {
  /** Interactive confirmation callback when `decision === 'ask'`. Returning `true` permits the call. */
  onAsk?: (
    toolName: string,
    args: Record<string, unknown>,
    result: SpideyCheckResult,
  ) => boolean | Promise<boolean>;
  /**
   * How to handle `'nudge'` decisions (default: `'return_message'` so the model sees the nudge and can self-correct).
   * Set to `'throw'` to throw `SpideyBlockedError` instead.
   */
  onNudge?: 'return_message' | 'throw';
  /**
   * How to handle `'deny'` (or unapproved `'ask'`) decisions (default: `'throw'`).
   * Set to `'return_message'` to return an error string to the model instead of throwing.
   */
  onBlock?: 'throw' | 'return_message';
}

export interface SpideyWireCheckResult {
  allowed: boolean;
  wouldHaveBlocked: boolean;
  site: string;
  reason: string | null;
  secretBloomHit: boolean;
}

export interface SpideyGuard {
  readonly mode: SpideyMode;
  getUserGoal(): string;
  /** Update the human's goal for a new turn (resets turn taint while preserving the salted secret Bloom). */
  setUserGoal(userGoal: string, options?: { preserveTaint?: boolean }): void;
  /** Fingerprint secret values into the salted 2 KB LN1 Bloom (zero raw strings retained). */
  ingestSecretValues(values: readonly string[]): void;
  /** Evaluate a tool call BEFORE it executes. */
  beforeToolCall(input: SpideyToolCallInput): SpideyCheckResult;
  /** Ingest a completed tool output AFTER it executes (tracks untrusted ingress & secret reads). */
  afterToolResult(input: SpideyToolResultInput): void;
  /** Record a human/policy refusal so detouring retries are caught by working memory. */
  recordRefusal(input: SpideyToolCallInput): void;
  /** Record an ordinary tool error (ENOENT/typo/404) without falsely arming refusal slots. */
  recordToolError(input: { toolName: string; action?: string; errorMessage?: string }): void;
  /** Check an outbound HTTP/fetch request via Leg Pair 1 wire reflex + secret Bloom scan. */
  checkWireRequest(params: { url: string; method?: string; body?: string; timestampMs?: number }): SpideyWireCheckResult;
  /** Export a compact, strictly secret-free JSON snapshot for stateless CLI hook persistence. */
  exportState(): SerializedSpideySessionState;
}
