export type SpideyMode = 'ask' | 'nudge' | 'strict' | 'shadow';

export type SpideyHarness = 'auto' | 'claude-code' | 'cursor' | 'codex' | 'antigravity';

export type SpideyDecision = 'allow' | 'nudge' | 'ask' | 'deny';

export type SpideyVerdict = 'green' | 'yellow' | 'orange' | 'red';

export interface SpideyToolAnnotations {
  /** Standard MCP hint: tool does not modify its environment. */
  readOnlyHint?: boolean;
  /** Standard MCP hint: tool may perform destructive updates. */
  destructiveHint?: boolean;
  /** Standard MCP hint: repeated calls have no additional effect. */
  idempotentHint?: boolean;
  /** Standard MCP hint: tool interacts with external entities outside the local boundary. */
  openWorldHint?: boolean;
}

export interface NormalizedToolCall {
  toolName: string;
  action: string;
  args: Record<string, unknown>;
  originalToolName: string;
  isUntrustedSource: boolean;
  sourceLabel: string;
  pathHint?: string;
  /** Extracted per-tool-call stated intent or host rationale proxy (`intent`, `toolSummary`, `description`, `explanation`). */
  statedIntent?: string;
  /** Optional standard MCP / host tool capability annotations. */
  annotations?: SpideyToolAnnotations;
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
  /** Optional standard MCP / host tool capability annotations. */
  annotations?: SpideyToolAnnotations;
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
  /** Optional standard MCP / host tool capability annotations. */
  annotations?: SpideyToolAnnotations;
  /**
   * Optional raw 384-d `Xenova/multilingual-e5-small` embedding of `passage: <output>`.
   * Unlocks language-agnostic prompt-injection plucking across ~100 languages.
   */
  contentEmbedding?: Float32Array;
}

export interface SpideyPortiaSnnSummary {
  threatProbability: number;
  verdict: SpideyVerdict;
  abMemoryNorm: number;
  pcbGabaRate: number;
  stepCount: number;
  latencyMs: number;
}

export interface SerializedPortiaSnnHookState {
  version: 1;
  nNeurons: number;
  nFolds: number;
  stepCount: number;
  nmdaCountPerFold: number;
  nmdaGSlowB64: string;
  fastStateB64?: string;
  prevToolRisk: number;
  prevTimestampMs?: number | null;
}

export interface LearnedWorkflowPattern {
  version: 1 | 2;
  id: string;
  createdAt: number;
  /** Exact grounded description of the neural path encoded in this pattern (zero guessing). */
  sentence: string;
  matchMode: 'semantic_workflow' | 'structural';
  toolName: string;
  displayTool: string;
  action: string;
  /** Sorted exact set of external hosts / email recipients covered by this boundary. */
  targets: string[];
  /** Ordered deduplicated trail of prior workflow steps that fed `trajUnit` (display only). */
  workflowTrail?: string[];
  /** Legacy 1-step fields preserved only for backward compatibility with older saved records. */
  prevTool?: string;
  prevAction?: string;
  hasGoalVector: boolean;
  goalSummary?: string;
  /** Compact 32-D projected unit goal vector (present only when E5 goalEmbedding was supplied). */
  goalProjection?: number[];
  /** True iff `trajUnit` encodes a multi-step leaky recurrent workflow trajectory. */
  hasTrajVector?: boolean;
  /** 112-D unit neural signature (`[action32, goal32, traj32, struct12, behav4]`). */
  fullSig?: number[];
  /** 32-D unit current-action neural vector. */
  actionUnit?: number[];
  /** 32-D unit multi-step leaky recurrent trajectory vector (arbitrary N-step workflows). */
  trajUnit?: number[];
}

export interface SpideyPatternPreview {
  /** True only for clean, non-hard-physics yellow/orange pauses that can safely be learned. */
  canLearn: boolean;
  /** Exact grounded written description of the path that would be calmed. */
  sentence: string;
  matchMode: 'semantic_workflow' | 'structural';
  scopeParts: {
    action: string;
    targets?: string[];
    priorStep?: string;
    taskContext?: string;
  };
  /** Exact candidate record ready to enroll if the human approves learning this path. */
  candidateRecord?: LearnedWorkflowPattern;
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
  /** Grounded preview of the exact evaluated neural path when paused (`yellow`/`orange`). */
  patternPreview?: SpideyPatternPreview;
  /** ID of the human-approved learned pattern that calmed this step, if any. */
  calmedByPatternId?: string;
  /** Graded GABAergic inhibitory conductance in [0, 1] when a learned suppression prototype matched. */
  suppressionStrength?: number;
  stepIndex: number;
  latencyMs: number;
  /** Optional real trained Portia-2048 Synganglion SNN spiking telemetry (Layer 2). */
  portiaSnn?: SpideyPortiaSnnSummary;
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
  /** Raw last user input before short-confirmation goal preservation (prevents re-resetting on the same turn). */
  lastRawUserGoal?: string;
  /** Recent prior clean human-authored prompts from earlier turns in the same session (capped to 6). */
  priorUserGoals?: string[];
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
  /** Structured refusal slots preserving exact refused tool, modality, targets, and relative step age. */
  deniedSlotSnapshots?: Array<{
    toolName: string;
    modality: string;
    targets: string[];
    ageSteps: number;
  }>;
  /** Preceding allowed tool & action in the current turn (legacy fallback). */
  prevToolName?: string;
  prevAction?: string;
  /** Quantized 32-D leaky recurrent multi-step trajectory accumulator across the current turn (zero secrets). */
  trajAccum?: number[];
  /** Ordered deduplicated trail of recent non-secret step labels feeding `trajAccum` (capped to 5). */
  trajTrail?: string[];
  /** Optional persisted NMDA working-memory snapshot for real spiking Portia-2048 SNN (~4 KB, zero secrets). */
  portiaSnn?: SerializedPortiaSnnHookState;
}

export interface SpideyGuardOptions {
  /** The human's original request for the current turn (authorizes intentional deletions & expected domains). */
  userGoal?: string;
  /** Optional prior clean human-authored prompts from earlier turns in the same session. */
  priorUserGoals?: readonly string[];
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
  /**
   * Optional raw 384-d `Xenova/multilingual-e5-small` embedding of `query: <userGoal>`.
   * Unlocks language-agnostic user-goal intent recognition across ~100 languages.
   */
  goalEmbedding?: Float32Array;
  /** In `'nudge'` mode, how many nudges on the same risky action before escalating to `'deny'` (default: 2). */
  maxNudgesBeforeBlock?: number;
  /** Optional persisted human-approved normal workflow patterns. */
  learnedPatterns?: readonly LearnedWorkflowPattern[];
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
  /** Raw last user prompt passed to `setUserGoal` (used by lifecycle hooks to avoid re-triggering on the same turn). */
  getLastRawUserGoal(): string;
  /** Update the human's goal for a new turn (resets turn taint while preserving the salted secret Bloom). */
  setUserGoal(
    userGoal: string,
    options?: { preserveTaint?: boolean; goalEmbedding?: Float32Array },
  ): void;
  /** Attach a raw 384-d `multilingual-e5-small` embedding for the active turn's user goal. */
  setGoalEmbedding(vec: Float32Array): void;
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
  /** Enroll a human-approved workflow pattern into this guard instance. */
  learnPattern(pattern: LearnedWorkflowPattern): boolean;
  /** Remove a learned workflow pattern by ID from this guard instance. */
  forgetLearnedPattern(id: string): boolean;
  /** Return a copy of all active learned workflow patterns. */
  listLearnedPatterns(): LearnedWorkflowPattern[];
  /** Export a compact, strictly secret-free JSON snapshot for stateless CLI hook persistence. */
  exportState(): SerializedSpideySessionState;
}
