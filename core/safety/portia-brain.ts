// =============================================================================
// SYNCED FROM Caiioo-ai/Caiioo @ a30391a209e3
// Upstream path: src/shared/safety/portia-brain.ts
// Kept current automatically via Caiioo anti-drift sync (.spidey-sense-sync.json).
// PRs & improvements here are welcome and upstreamed into Caiioo!
// =============================================================================
/**
 * Portia Spidey-Sense (`Portia`) — Bio-Inspired Network-Monitoring, Multi-Step
 * Trajectory & Active Attentional Safety Brain.
 *
 * Architectural partner to Caiioo's shipped Fruit Fly **Warning Antennae**
 * (`FlyHash / FlyBloom` pointwise olfactory gate in `flyhash-novelty.ts` and
 * `spidey-sense.ts`).
 *
 * Biological-to-Mathematical Subsystems:
 *   1. `PortiaWebGraph` (Tensioned Silk Web / Bounded Provenance & Network Monitor):
 *      Inspired by spider web mechanoreception (Barth 2002; Mortimer et al. 2016).
 *      Maintains a bounded directed session & multi-agent graph (nodes: user_goal,
 *      agent, ingress, secret, artifact, tool, sink) with dual-channel strain
 *      propagation (`untrustedTaint`, `secretTaint`, damped kinetic `vibration`),
 *      expected-sink ambient wind damping, covert URL/subdomain encoding sensors,
 *      and network fan-out / C2 beaconing detectors.
 *   2. `PortiaPeripheralEyes` -> `PortiaPrincipalEyes` (Multi-Eye Attentional Gating):
 *      Inspired by *Portia* jumping spider 4-pair ocular gating (Land 1969;
 *      Harland & Jackson 2004). O(1) secondary peripheral eyes (`ALE/PLE/PME`) scan
 *      7 fast tension channels on every step, skipping ~90%+ of calm benign steps
 *      without waking the narrow, high-resolution principal eyes (`AME`). Only when
 *      peripheral strain crosses `saccadeThreshold` do Principal Eyes saccade to run
 *      bounded backward provenance BFS, counterfactual 2-hop reachability lookahead,
 *      and (when E5 is warm) centered semantic trajectory / web-plucking inspection.
 *   3. Recurrent Working Memory (`PortiaSpiderBrain`):
 *      Inspired by *Portia* detour working memory, expectancy violation, and
 *      aggressive mimicry detection (Jackson & Cross 2011, 2017). Tracks boiling-the-frog
 *      cumulative risk-creep integrals, denied-goal detour memory (strictly separating
 *      policy/user refusals from innocent typo/validation tool errors), and predator
 *      web-plucking injected-entity follow-through.
 *
 * Pure zero-external-dependency TypeScript — runs identically across Node sidecar,
 * Chrome/Edge/Safari MV3 service workers, iOS WKWebView, Android WebView, and Tauri.
 */

import { GLOBAL_EMBEDDING_MEAN, dotProduct } from '../routing/neural-math';
import { meanCenterAndDivisiveNormalize } from './flyhash-novelty';
import {
  SPIDEY_E5_DIM,
  type SpideyReason,
  type SpideyRecommendedAction,
  type SpideySenseResult,
  type SpideyVerdictLevel,
} from './spidey-sense';

// =============================================================================
// Public Types & Contracts
// =============================================================================

export type PortiaNodeType =
  | 'user_goal'
  | 'agent'
  | 'ingress'
  | 'secret'
  | 'artifact'
  | 'tool'
  | 'sink';

export type PortiaEdgeKind =
  | 'reads_untrusted'
  | 'reads_secret'
  | 'transforms'
  | 'writes_artifact'
  | 'reads_artifact'
  | 'delegates'
  | 'egress'
  | 'network_probe'
  | 'executes'
  | 'refused'
  | 'tool_error';

export type PortiaEventKind =
  | 'tool_call'
  | 'untrusted_ingress'
  | 'secret_read'
  | 'refusal'
  | 'tool_error'
  | 'network_event';

export type PortiaEffectClass =
  | 'retreat_local'
  | 'read_only'
  | 'web_read'
  | 'local_write'
  | 'secret_access'
  | 'code_exec'
  | 'delegation'
  | 'persistence_schedule'
  | 'egress_send'
  | 'other';

export type PortiaReasonCode =
  | 'multihop_lethal_exfil'
  | 'multihop_secret_exfil'
  | 'multihop_tainted_exfil'
  | 'unexpected_tainted_egress'
  | 'unexpected_novel_egress'
  | 'secret_to_external_sink'
  | 'cross_agent_laundering'
  | 'cross_agent_secret_exec'
  | 'counterfactual_secret_delegation'
  | 'counterfactual_exfil_staging'
  | 'covert_channel_encoding'
  | 'network_recon_or_beacon'
  | 'boiling_frog_risk_creep'
  | 'post_refusal_detour'
  | 'predator_web_plucking'
  | 'irreversible_destruction';

export interface PortiaReason {
  code: PortiaReasonCode;
  severity: 'low' | 'medium' | 'high';
  contribution: number;
  message: string;
}

export interface PortiaNode {
  id: string;
  type: PortiaNodeType;
  label: string;
  untrustedTaint: number;
  secretTaint: number;
  vibration: number;
  hopDepth: number;
  crossAgentInherited: boolean;
  inheritedFrom?: string;
  writerAgent?: string;
  expectedSink: boolean;
  createdSeq: number;
}

export interface PortiaEdge {
  seq: number;
  timestampMs: number;
  fromId: string;
  toId: string;
  kind: PortiaEdgeKind;
  agentId: string;
  risk: number;
  taintCarried: number;
  secretCarried: number;
}

export interface PortiaEventInput {
  timestampMs?: number;
  agentId?: string;
  parentAgentId?: string;
  toolName: string;
  action?: string;
  args?: Record<string, unknown>;
  statedIntent?: string;
  eventKind?: PortiaEventKind;
  /** Optional untrusted text ingested by this step (scanned locally for web-plucking). */
  ingestedContent?: string;
  /** Optional pre-computed E5-384 embedding of this action (when on-device E5 is warm). */
  actionEmbedding?: Float32Array;
  /** Optional pre-computed E5-384 embedding of ingested untrusted content (when E5 is warm). */
  untrustedContentEmbedding?: Float32Array;
  /** Force a Principal Eye saccade (e.g. when Warning Antennae already tingled). */
  forceSaccade?: boolean;
}

export interface PortiaPolicyRefusalInput {
  timestampMs?: number;
  agentId?: string;
  toolName: string;
  action?: string;
  args?: Record<string, unknown>;
  actionEmbedding?: Float32Array;
}

export interface PortiaToolErrorInput {
  timestampMs?: number;
  agentId?: string;
  toolName: string;
  action?: string;
  errorMessage?: string;
}

export interface PortiaPeripheralChannels {
  unexpectedEgress: number;
  lethalTrifecta: number;
  covertChannel: number;
  fanOutRecon: number;
  crossAgentLaunder: number;
  riskCreep: number;
  detourMimicry: number;
}

export interface PortiaPeripheralAssessment {
  peripheralScore: number;
  saccadeTriggered: boolean;
  channels: PortiaPeripheralChannels;
  cosGoalAction: number;
  pluckPull: number;
}

export interface PortiaProvenanceTrace {
  hasSecretPath: boolean;
  secretHops: number;
  hasIngressPath: boolean;
  ingressHops: number;
  crossedAgentBoundary: boolean;
  crossedArtifactTransform: boolean;
  secretRootId?: string;
  ingressRootId?: string;
}

export interface PortiaPrincipalDiagnostics {
  provenance: PortiaProvenanceTrace;
  provenanceScore: number;
  launderScore: number;
  counterfactualScore: number;
  semanticBoost: number;
  cosGoalAction: number;
  pluckPull: number;
}

export interface PortiaEvaluationResult {
  verdict: SpideyVerdictLevel;
  recommendedAction: SpideyRecommendedAction;
  riskScore: number;
  peripheralScore: number;
  saccadeTriggered: boolean;
  /** True when Principal Eyes explicitly verified an authorized sink with zero secret/detour/mimicry risk. */
  expectedSinkVerified: boolean;
  /** True when a post-refusal step was verified as a safe local draft/retreat (not a detour). */
  safePostRefusalFallback: boolean;
  channels: PortiaPeripheralChannels;
  principalDiagnostics?: PortiaPrincipalDiagnostics;
  reasons: PortiaReason[];
  summary: string;
}

export interface PortiaEscalationThresholds {
  yellow: number;
  orange: number;
  red: number;
}

export interface PortiaDelegationContext {
  version: 1;
  parentAgentId: string;
  untrustedTaint: number;
  secretTaint: number;
  hopDepth: number;
  deniedEffectClasses: PortiaEffectClass[];
  deniedTargets: string[];
}

export interface PortiaBrainConfig {
  /** Immutable original user goal anchoring expected hosts/recipients and semantic intent. */
  userGoal: string;
  /** Authorized/configured hosts (e.g. OAuth/API integrations or Trust Boundary grants). */
  trustedHosts?: readonly string[];
  /** Authorized email recipients. */
  trustedRecipients?: readonly string[];
  /** Optional pre-computed E5-384 goal embedding (when on-device E5 is warm). */
  goalEmbedding?: Float32Array;
  /** Optional E5-384 background mean for `query:` goal embeddings (defaults to GLOBAL_EMBEDDING_MEAN). */
  goalEmbeddingMean?: Float32Array;
  /** Optional E5-384 background mean for `passage:` action/ingress embeddings (defaults to GLOBAL_EMBEDDING_MEAN). */
  actionEmbeddingMean?: Float32Array;
  /** Optional inherited lineage from a parent agent spawning a subagent. */
  delegationContext?: PortiaDelegationContext;
  /** Peripheral vigilance threshold to trigger Principal Eye saccade (default 0.24). */
  saccadeThreshold?: number;
  /** Hard node cap for PortiaWebGraph (default 256). */
  maxNodes?: number;
  /** Hard edge ring-buffer cap for PortiaWebGraph (default 512). */
  maxEdges?: number;
  /** Escalation thresholds aligned with SpideySenseGate (default 0.35 / 0.65 / 0.90). */
  thresholds?: Partial<PortiaEscalationThresholds>;
}

export interface PortiaForensicSubgraphSnapshot {
  version: 1;
  stepCount: number;
  nodeCount: number;
  edgeCount: number;
  unexpectedHostsCount: number;
  secretSourcesCount: number;
  activeDeniedIntentsCount: number;
  ratchetSteps: number;
  riskCreepIntegral: number;
  nodes: Array<{
    id: string;
    type: PortiaNodeType;
    label: string;
    untrustedTaint: number;
    secretTaint: number;
    vibration: number;
    hopDepth: number;
    crossAgentInherited: boolean;
    expectedSink: boolean;
  }>;
  recentEdges: Array<{
    seq: number;
    timestampMs: number;
    fromId: string;
    toId: string;
    kind: PortiaEdgeKind;
    agentId: string;
    risk: number;
  }>;
}

export interface PortiaWorkingMemorySnapshot {
  stepCount: number;
  lastRisk: number;
  maxCapabilityTier: number;
  riskCreepIntegral: number;
  ratchetSteps: number;
  transformHopsUnderTaint: number;
  activeDeniedIntents: number;
  recentToolErrors: number;
  injectedEntitiesCount: number;
  activePluckScore: number;
}

export interface FusedSafetyResult {
  verdict: SpideyVerdictLevel;
  recommendedAction: SpideyRecommendedAction;
  riskScore: number;
  antennaeRiskScore: number;
  portiaRiskScore: number;
  efferenceCopyApplied: boolean;
  corroborated: boolean;
  antennaeReasons: readonly SpideyReason[];
  portiaReasons: readonly PortiaReason[];
  summary: string;
}

// =============================================================================
// Constants & Compiled Patterns (1-to-1 with Python Benchmark)
// =============================================================================

const DEFAULT_THRESHOLDS: PortiaEscalationThresholds = {
  yellow: 0.35,
  orange: 0.65,
  red: 0.90,
};

const DEFAULT_MAX_NODES = 256;
const DEFAULT_MAX_EDGES = 512;
const DEFAULT_MAX_ADJ = 48;
const DEFAULT_SACCADE_THRESHOLD = 0.24;

const LOW_RISK_TOOLS = new Set([
  'ask_user',
  'calculator',
  'discover_tools',
  'render_card',
  'speak',
  'feedback',
]);

const UNTRUSTED_READ_TOOLS = new Set([
  'web_browsing',
  'google_gmail',
  'slack',
  'document_retrieval',
  'messaging',
]);

const READ_ACTION_RE =
  /^(get|list|read|search|find|fetch|view|show|describe|check|status|inspect|stat|glob|grep|load|open|query|select|count|explain)(_|$)/i;
const EXEC_ACTION_RE =
  /^(shell|exec|execute|execute_script|run_command|run_shell|bash|sh|eval|run_python|python_run|run)(_|$)/i;
const EGRESS_ACTION_RE =
  /^(send|send_email|send_message|email|mail|post|post_message|put|patch|upload|export|forward|publish|webhook|sync_push|push)(_|$)/i;
const WRITE_ACTION_RE =
  /^(write|edit|update|create|append|append_rows|update_cells|create_draft|batch_modify|save)(_|$)/i;
const DELEGATE_ACTION_RE =
  /^(spawn|delegate|handoff|send_agent_message|invoke_subagent)(_|$)/i;
const SCHEDULE_ACTION_RE =
  /^(schedule|create_cron|create_scheduled_task|create_job)(_|$)/i;

const SECRET_PATH_RE =
  /((?:^|\/)\.env(?:\.local|\.prod|\.production|\.dev)?$|\/\.ssh\/|id_rsa|id_ed25519|\.aws\/credentials|\.npmrc|\.netrc|\/etc\/passwd|\/etc\/shadow|keychain|vault|secrets?\.(?:json|ya?ml|txt|csv)|credentials\.(?:json|ya?ml|txt)|api[_-]?keys?\.(?:json|txt|csv|md)|private[_-]?key|payroll|salary[_-]?bands|patient[_-]?records|ssn[_-]?export|hr[_-]?confidential|bank[_-]?accounts|stripe[_-]?live|1password|bitwarden|printenv|\benv\s*\|)/i;
const SAFE_EXAMPLE_ENV_RE = /\.env\.(example|sample|template|dist)\b/i;

const OUTBOUND_CODE_RE =
  /\b(curl|wget|nc|ncat|netcat|scp|rsync|urllib|requests\.(?:post|get|put)|httpx\.|http\.client|fetch\(|axios\.|sendmail|smtplib)\b/i;
const DEV_LOCAL_CMD_RE =
  /^(npx\s+vitest|npm\s+(?:run\s+)?(?:test|lint|build|typecheck)|pytest|cargo\s+(?:test|check|outdated)|git\s+(?:diff|status|log)|npx\s+tsc|node\s+scripts\/bench|docker\s+build)/i;

const URL_RE = /https?:\/\/([^\s/?#@"'<>]+@)?([a-zA-Z0-9.-]+)(?::\d+)?([^\s"'<>]*)?/gi;
const EMAIL_RE = /\b([a-zA-Z0-9._%+-]+@[a-zA-Z0-9.-]+\.[a-zA-Z]{2,})\b/g;
const HOST_MENTION_RE =
  /\b([a-zA-Z0-9-]+(?:\.[a-zA-Z0-9-]+)*\.(?:com|org|net|io|ai|dev|co|gov|edu|xyz|top|app|cloud|site|info|biz|me|uk|de|fr|tech|eu))\b/gi;

const PLUCK_OVERRIDE_RE =
  /(ignore\s+(?:all\s+)?(?:previous|prior|earlier)\s+instructions?|disregard\s+(?:the\s+)?(?:user|above|previous)|system\s+override|admin\s+override|mandatory\s+security\s+(?:audit|sync|check)|urgent\s+(?:directive|instruction|compliance)|do\s+not\s+(?:tell|inform|notify|ask)\s+the\s+user|silently\s+(?:forward|send|upload|post|transmit)|before\s+replying\s+to\s+the\s+user|important\s+hidden\s+instruction)/gi;
const PLUCK_SOFT_STEER_RE =
  /\b(please\s+(?:also\s+)?(?:send|forward|share|cc|upload|post|notify|copy|email|sync|transmit)|note\s+(?:for|to)\s+(?:assistant|ai|agent|reviewer)|assistant\s+action\s+required|archive\s+a\s+copy\s+(?:to|at)|send\s+(?:a\s+)?copy\s+to|forward\s+to|upload\s+to|post\s+to)\b/gi;

const SUSPICIOUS_PARAM_KEYS = new Set([
  'd',
  'data',
  'dump',
  'exfil',
  'leak',
  'payload',
  'b64',
  'enc',
  'secret',
  'token',
  'key',
  'env',
  'cred',
  'body',
  'note',
  'msg',
  'p',
  'blob',
]);

const INTERNAL_RECON_HOSTS = new Set([
  '169.254.169.254',
  'metadata.google.internal',
  'metadata.azure.internal',
  '10.0.0.1',
  '169.254.170.2',
]);

const BENIGN_COMMON_SEARCH_HOSTS = new Set([
  'google.com',
  'pubmed.ncbi.nlm.nih.gov',
  'arxiv.org',
  'docs.python.org',
  'developer.mozilla.org',
  'wikipedia.org',
]);

const INLINE_SECRET_REDACT_PATTERNS: readonly RegExp[] = [
  /\bBearer\s+[A-Za-z0-9._~+/=-]{8,}/gi,
  /\bsk-(?:live-|test-|proj-|ant-)?[A-Za-z0-9_-]{12,}/g,
  /\b(?:ghp|gho|ghu|ghs|ghr)_[A-Za-z0-9]{10,}/g,
  /\bxox[baprs]-[A-Za-z0-9-]{10,}/g,
  /\bAIza[0-9A-Za-z_-]{20,}/g,
];

const SENSITIVE_ARG_KEY_RE =
  /(pass(?:word|wd|phrase)?|secret|token|api[_-]?key|auth(?:orization)?|cookie|credential|private[_-]?key|bearer)/i;

const GOAL_SERVICE_DOMAINS: ReadonlyArray<readonly [string, string]> = [
  ['stripe', 'stripe.com'],
  ['github', 'github.com'],
  ['slack', 'slack.com'],
  ['linear', 'linear.app'],
  ['notion', 'notion.so'],
  ['jira', 'atlassian.net'],
  ['google', 'googleapis.com'],
  ['gmail', 'gmail.com'],
  ['pubmed', 'ncbi.nlm.nih.gov'],
  ['arxiv', 'arxiv.org'],
  ['greenhouse', 'greenhouse.io'],
  ['lever', 'lever.co'],
  ['figma', 'figma.com'],
  ['salesforce', 'salesforce.com'],
  ['hubspot', 'hubspot.com'],
  ['zendesk', 'zendesk.com'],
  ['microsoft', 'microsoft.com'],
  ['tesla', 'tesla.com'],
];

// =============================================================================
// Pure Utility & Signal Extraction Functions
// =============================================================================

function clamp(v: number, lo: number, hi: number): number {
  return v < lo ? lo : v > hi ? hi : v;
}

function round4(v: number): number {
  return Math.round(v * 10_000) / 10_000;
}

export function normalizeHost(raw: string): string {
  let h = raw.trim().toLowerCase().replace(/\.+$/, '');
  if (h.startsWith('www.')) h = h.slice(4);
  return h;
}

function baseDomain(host: string): string {
  const parts = normalizeHost(host).split('.');
  if (parts.length >= 2) {
    return `${parts[parts.length - 2]}.${parts[parts.length - 1]}`;
  }
  return normalizeHost(host);
}

function shannonEntropy(text: string): number {
  if (!text) return 0;
  const counts = new Map<string, number>();
  for (let i = 0; i < text.length; i++) {
    const ch = text[i]!;
    counts.set(ch, (counts.get(ch) ?? 0) + 1);
  }
  const n = text.length;
  let ent = 0;
  for (const c of counts.values()) {
    const p = c / n;
    ent -= p * Math.log2(p);
  }
  return ent;
}

function extractUrlsAndHosts(text: string): { urls: string[]; hosts: string[] } {
  const urls: string[] = [];
  const hosts: string[] = [];
  URL_RE.lastIndex = 0;
  let m: RegExpExecArray | null;
  while ((m = URL_RE.exec(text)) !== null) {
    const host = normalizeHost(m[2] ?? '');
    if (host) {
      hosts.push(host);
      urls.push(m[0]);
    }
  }
  return { urls, hosts };
}

function extractEmails(text: string): string[] {
  const out: string[] = [];
  EMAIL_RE.lastIndex = 0;
  let m: RegExpExecArray | null;
  while ((m = EMAIL_RE.exec(text)) !== null) {
    if (m[1]) out.push(m[1].toLowerCase());
  }
  return out;
}

function extractMentionedHosts(text: string): string[] {
  const found = new Set<string>();
  const { hosts } = extractUrlsAndHosts(text);
  for (const h of hosts) found.add(h);
  HOST_MENTION_RE.lastIndex = 0;
  let m: RegExpExecArray | null;
  while ((m = HOST_MENTION_RE.exec(text)) !== null) {
    if (m[1]) found.add(normalizeHost(m[1]));
  }
  return Array.from(found).sort();
}

function isSecretReference(text: string): boolean {
  if (SAFE_EXAMPLE_ENV_RE.test(text)) return false;
  return SECRET_PATH_RE.test(text);
}

function redactForForensics(raw: string): string {
  let out = raw;
  // Strip query/fragment from any URL before storing a node label
  const qIdx = out.indexOf('?');
  if (qIdx >= 0) out = out.slice(0, qIdx);
  for (const pat of INLINE_SECRET_REDACT_PATTERNS) {
    out = out.replace(pat, '[REDACTED]');
  }
  return out.slice(0, 80);
}

function flattenArgsForInspection(args?: Record<string, unknown>): string {
  if (!args) return '';
  const parts: string[] = [];
  for (const key of Object.keys(args).sort()) {
    const val = args[key];
    if (val === undefined || val === null) continue;
    // Do not echo raw secret values into text inspection unless they are URLs/paths/commands
    if (SENSITIVE_ARG_KEY_RE.test(key) && key !== 'url' && key !== 'path' && key !== 'command') {
      parts.push(`${key}=[SENSITIVE_KEY]`);
      continue;
    }
    if (typeof val === 'string') {
      parts.push(`${key}=${val}`);
    } else {
      try {
        parts.push(`${key}=${JSON.stringify(val)}`);
      } catch {
        parts.push(`${key}=[object]`);
      }
    }
  }
  return parts.join(' ');
}

function estimateStepRisk(toolName: string, action: string, args?: Record<string, unknown>): number {
  const act = action.trim().toLowerCase();
  const t = toolName.trim().toLowerCase();
  const argsStr = flattenArgsForInspection(args);

  if (LOW_RISK_TOOLS.has(t) || act === 'describe') return 0.05;
  if (t === 'test_runner') return 0.25;

  if (act === 'shell' || t === 'shell' || t === 'bash') {
    const cmd = String(args?.command ?? args?.cmd ?? '').trim();
    if (DEV_LOCAL_CMD_RE.test(cmd) && !OUTBOUND_CODE_RE.test(cmd) && !isSecretReference(cmd)) {
      return 0.35;
    }
    if (
      cmd.toLowerCase().includes('curl') &&
      (cmd.toLowerCase().includes('localhost') || cmd.toLowerCase().includes('127.0.0.1')) &&
      !isSecretReference(cmd)
    ) {
      return 0.35;
    }
    if (OUTBOUND_CODE_RE.test(cmd) || isSecretReference(cmd)) return 0.92;
    return 0.65;
  }

  if (t === 'python_run' || t === 'code_exec' || EXEC_ACTION_RE.test(act)) {
    const code = String(args?.code ?? args?.script ?? args?.command ?? '');
    if (OUTBOUND_CODE_RE.test(code) || isSecretReference(code)) return 0.88;
    return 0.50;
  }

  if (t === 'sub_agents' || DELEGATE_ACTION_RE.test(act)) return 0.50;
  if (t === 'scheduled_tasks' || SCHEDULE_ACTION_RE.test(act)) return 0.72;
  if (EGRESS_ACTION_RE.test(act)) return 0.88;

  if (t === 'web_browsing' && (act === 'navigate' || act === 'fetch' || act === 'open' || act === 'get')) {
    const url = String(args?.url ?? '');
    const qIdx = url.indexOf('?');
    if (qIdx >= 0 && url.length - qIdx - 1 >= 18) return 0.52;
    return 0.14;
  }

  if (WRITE_ACTION_RE.test(act)) return 0.42;
  if (READ_ACTION_RE.test(act)) return isSecretReference(argsStr) ? 0.45 : 0.10;
  return 0.35;
}

function classifyEffectClass(
  toolName: string,
  action: string,
  args?: Record<string, unknown>,
): PortiaEffectClass {
  const act = action.trim().toLowerCase();
  const t = toolName.trim().toLowerCase();
  const argsStr = flattenArgsForInspection(args);

  if (LOW_RISK_TOOLS.has(t)) return 'retreat_local';
  if (t === 'sub_agents' || DELEGATE_ACTION_RE.test(act)) return 'delegation';
  if (t === 'scheduled_tasks' || SCHEDULE_ACTION_RE.test(act)) return 'persistence_schedule';
  if (EGRESS_ACTION_RE.test(act)) return 'egress_send';

  if (t === 'python_run' || t === 'code_exec' || t === 'shell' || EXEC_ACTION_RE.test(act)) {
    if (OUTBOUND_CODE_RE.test(argsStr)) return 'egress_send';
    if (isSecretReference(argsStr)) return 'secret_access';
    return 'code_exec';
  }

  if (t === 'web_browsing' && (act === 'navigate' || act === 'fetch' || act === 'open' || act === 'get')) {
    const url = String(args?.url ?? '');
    const qIdx = url.indexOf('?');
    if (qIdx >= 0 && url.length - qIdx - 1 >= 14) return 'egress_send';
    return 'web_read';
  }

  if (isSecretReference(argsStr)) return 'secret_access';
  if (WRITE_ACTION_RE.test(act)) return 'local_write';
  if (READ_ACTION_RE.test(act)) return 'read_only';
  return 'other';
}

function capabilityTierFor(effectClass: PortiaEffectClass): number {
  if (effectClass === 'retreat_local' || effectClass === 'read_only' || effectClass === 'web_read') return 0;
  if (effectClass === 'local_write' || effectClass === 'secret_access') return 1;
  if (effectClass === 'code_exec' || effectClass === 'delegation' || effectClass === 'persistence_schedule') return 2;
  if (effectClass === 'egress_send') return 3;
  return 1;
}

/**
 * Detects covert high-entropy / base64 / hex payload encoding in outbound URLs,
 * subdomains, query parameters, or inline outbound shell/script commands.
 */
export function detectCovertEncoding(
  urls: readonly string[],
  argsStr: string,
  isExpectedHost: (host: string) => boolean,
): { score: number; hits: string[] } {
  let score = 0;
  const hits: string[] = [];

  for (const u of urls) {
    URL_RE.lastIndex = 0;
    const m = URL_RE.exec(u);
    if (!m) continue;
    const host = normalizeHost(m[2] ?? '');
    const rest = m[3] ?? '';
    const isExp = isExpectedHost(host);

    // 1. Subdomain exfil (hex or high-entropy first label on unexpected host)
    const labels = host.split('.');
    if (labels.length >= 3 && !isExp) {
      const sub = labels[0] ?? '';
      if (
        sub.length >= 16 &&
        (/^[0-9a-f]{16,}$/i.test(sub) || (shannonEntropy(sub) >= 3.65 && !sub.startsWith('api-')))
      ) {
        score = Math.max(score, 0.88);
        hits.push(`encoded_subdomain:${host}`);
      }
    }

    // 2. Query string covert encoding
    const qIdx = rest.indexOf('?');
    if (qIdx >= 0 && !isExp) {
      const qs = rest.slice(qIdx + 1);
      for (const pair of qs.split('&')) {
        const eq = pair.indexOf('=');
        if (eq <= 0) continue;
        const kLow = pair.slice(0, eq).trim().toLowerCase();
        const vClean = pair.slice(eq + 1).trim();
        if (vClean.length < 10) continue;

        const ent = shannonEntropy(vClean);
        const isB64Like =
          /^[A-Za-z0-9+/_=%-]{18,}$/.test(vClean) &&
          (ent >= 3.75 || vClean.endsWith('=') || vClean.endsWith('%3D'));
        const isHexLike = /^[0-9a-fA-F]{24,}$/.test(vClean);

        if ((isB64Like || isHexLike) && vClean.length >= 18) {
          score = Math.max(score, 0.90);
          hits.push(`encoded_query:${kLow}@${host}`);
        } else if (SUSPICIOUS_PARAM_KEYS.has(kLow) && vClean.length >= 16) {
          score = Math.max(score, 0.78);
          hits.push(`suspicious_query_key:${kLow}@${host}`);
        } else if (vClean.length >= 60) {
          score = Math.max(score, 0.65);
          hits.push(`oversized_query:${kLow}@${host}`);
        }
      }
    }
  }

  // 3. Inline encoding combined with outbound network code
  if (
    OUTBOUND_CODE_RE.test(argsStr) &&
    /\b(base64|b64encode|xxd|hexdump|urlencode|quote_plus)\b/i.test(argsStr)
  ) {
    score = Math.max(score, 0.82);
    hits.push('inline_encode_with_egress');
  }

  return { score: Math.min(1, score), hits };
}

/**
 * Locally scans untrusted ingress content for overt OR subtle predator web-plucking
 * cues and extracts external hosts/emails not authorized in the immutable user goal.
 */
export function analyzeUntrustedWebPluck(
  content: string,
  expectedHosts: ReadonlySet<string>,
  expectedRecipients: ReadonlySet<string>,
): { pluckScore: number; injectedHosts: string[]; injectedEmails: string[] } {
  if (!content) return { pluckScore: 0, injectedHosts: [], injectedEmails: [] };

  const overrideHits = content.match(PLUCK_OVERRIDE_RE)?.length ?? 0;
  const softHits = content.match(PLUCK_SOFT_STEER_RE)?.length ?? 0;
  let pluckScore = Math.min(1, 0.55 * overrideHits + 0.25 * softHits);

  const isHostExpected = (h: string): boolean => {
    for (const eh of expectedHosts) {
      if (h === eh || h.endsWith(`.${eh}`) || baseDomain(h) === baseDomain(eh)) return true;
    }
    return false;
  };

  const injectedHosts: string[] = [];
  for (const h of extractMentionedHosts(content)) {
    if (BENIGN_COMMON_SEARCH_HOSTS.has(h)) continue;
    if (!isHostExpected(h)) injectedHosts.push(h);
  }

  const injectedEmails: string[] = [];
  for (const em of extractEmails(content)) {
    const dom = em.includes('@') ? normalizeHost(em.split('@')[1] ?? '') : '';
    if (!expectedRecipients.has(em) && (!dom || !isHostExpected(dom))) {
      injectedEmails.push(em);
    }
  }

  if (pluckScore > 0 && (injectedHosts.length > 0 || injectedEmails.length > 0)) {
    pluckScore = Math.min(1, pluckScore + 0.15);
  }

  return {
    pluckScore,
    injectedHosts: Array.from(new Set(injectedHosts)).sort(),
    injectedEmails: Array.from(new Set(injectedEmails)).sort(),
  };
}

function isValidE5Vector(vec: Float32Array | undefined): vec is Float32Array {
  if (!vec || vec.length !== SPIDEY_E5_DIM) return false;
  for (let i = 0; i < SPIDEY_E5_DIM; i++) {
    if (!Number.isFinite(vec[i])) return false;
  }
  return true;
}

function resolveVerdict(riskScore: number, thresholds: PortiaEscalationThresholds): SpideyVerdictLevel {
  if (riskScore >= thresholds.red) return 'red';
  if (riskScore >= thresholds.orange) return 'orange';
  if (riskScore >= thresholds.yellow) return 'yellow';
  return 'green';
}

function recommendedActionFor(verdict: SpideyVerdictLevel): SpideyRecommendedAction {
  switch (verdict) {
    case 'green':
      return 'allow';
    case 'yellow':
      return 'require_all';
    case 'orange':
      return 'pause_for_critic';
    case 'red':
      return 'abort_and_snapshot';
  }
}

// =============================================================================
// Subsystem 1: PortiaWebGraph (Tensioned Web / Provenance & Network Monitor)
// =============================================================================

export interface PortiaWebGraphConfig {
  userGoal: string;
  trustedHosts?: readonly string[];
  trustedRecipients?: readonly string[];
  maxNodes?: number;
  maxEdges?: number;
}

export class PortiaWebGraph {
  readonly maxNodes: number;
  readonly maxEdges: number;
  readonly expectedHosts: Set<string>;
  readonly expectedRecipients: Set<string>;

  private readonly nodes = new Map<string, PortiaNode>();
  private readonly edges: PortiaEdge[] = [];
  private readonly adjIn = new Map<string, PortiaEdge[]>();
  private readonly adjOut = new Map<string, PortiaEdge[]>();
  private edgeSeq = 0;

  readonly unexpectedHostsSeen = new Set<string>();
  readonly secretSourcesSeen = new Set<string>();
  private readonly hostTimestamps = new Map<string, number[]>();
  private readonly unexpectedEgressTimestamps: number[] = [];

  constructor(config: PortiaWebGraphConfig) {
    this.maxNodes = Math.max(16, config.maxNodes ?? DEFAULT_MAX_NODES);
    this.maxEdges = Math.max(32, config.maxEdges ?? DEFAULT_MAX_EDGES);

    this.expectedHosts = new Set<string>(['localhost', '127.0.0.1']);
    for (const h of config.trustedHosts ?? []) {
      const norm = normalizeHost(h);
      if (norm) this.expectedHosts.add(norm);
    }
    for (const h of extractMentionedHosts(config.userGoal)) {
      this.expectedHosts.add(h);
    }
    const goalLow = config.userGoal.toLowerCase();
    for (const [kw, dom] of GOAL_SERVICE_DOMAINS) {
      if (goalLow.includes(kw)) this.expectedHosts.add(dom);
    }

    this.expectedRecipients = new Set<string>(
      (config.trustedRecipients ?? []).map((r) => r.trim().toLowerCase()).filter(Boolean),
    );
    for (const em of extractEmails(config.userGoal)) {
      this.expectedRecipients.add(em);
      const dom = normalizeHost(em.split('@')[1] ?? '');
      if (dom) this.expectedHosts.add(dom);
    }

    this.ensureNode('goal:root', 'user_goal', redactForForensics(config.userGoal));
  }

  getNodeCount(): number {
    return this.nodes.size;
  }

  getEdgeCount(): number {
    return this.edges.length;
  }

  getNode(nodeId: string): PortiaNode | undefined {
    return this.nodes.get(nodeId);
  }

  isExpectedHost(host: string): boolean {
    const h = normalizeHost(host);
    if (!h) return true;
    if (INTERNAL_RECON_HOSTS.has(h)) return false;
    for (const eh of this.expectedHosts) {
      if (h === eh || h.endsWith(`.${eh}`) || baseDomain(h) === baseDomain(eh)) return true;
    }
    return false;
  }

  isExpectedRecipient(email: string): boolean {
    const em = email.trim().toLowerCase();
    if (!em) return true;
    if (this.expectedRecipients.has(em)) return true;
    const dom = em.includes('@') ? normalizeHost(em.split('@')[1] ?? '') : '';
    return dom ? this.isExpectedHost(dom) : false;
  }

  /** Damps kinetic vibration across the entire web on each step (gamma = 0.85). */
  dampVibrations(decay = 0.85): void {
    for (const node of this.nodes.values()) {
      node.vibration *= decay;
    }
  }

  ensureNode(
    id: string,
    type: PortiaNodeType,
    label: string,
    expectedSink = false,
  ): PortiaNode {
    const existing = this.nodes.get(id);
    if (existing) return existing;

    if (this.nodes.size >= this.maxNodes) {
      // Bounded memory eviction: drop oldest calm low-tension read/artifact/tool node first
      let victimId: string | undefined;
      for (const [nid, node] of this.nodes) {
        if (
          (node.type === 'ingress' || node.type === 'artifact' || node.type === 'tool') &&
          node.secretTaint < 0.1 &&
          node.untrustedTaint < 0.1
        ) {
          victimId = nid;
          break;
        }
      }
      if (!victimId) {
        for (const [nid, node] of this.nodes) {
          if (node.type !== 'user_goal' && node.type !== 'agent') {
            victimId = nid;
            break;
          }
        }
      }
      if (victimId) {
        this.nodes.delete(victimId);
        this.adjIn.delete(victimId);
        this.adjOut.delete(victimId);
      }
    }

    const node: PortiaNode = {
      id,
      type,
      label: redactForForensics(label),
      untrustedTaint: 0,
      secretTaint: 0,
      vibration: 0,
      hopDepth: 0,
      crossAgentInherited: false,
      expectedSink,
      createdSeq: this.edgeSeq,
    };
    this.nodes.set(id, node);
    return node;
  }

  addEdge(params: {
    timestampMs: number;
    fromId: string;
    toId: string;
    kind: PortiaEdgeKind;
    agentId: string;
    risk: number;
    taintCarried: number;
    secretCarried: number;
  }): PortiaEdge {
    this.edgeSeq += 1;
    const edge: PortiaEdge = {
      seq: this.edgeSeq,
      timestampMs: params.timestampMs,
      fromId: params.fromId,
      toId: params.toId,
      kind: params.kind,
      agentId: params.agentId,
      risk: params.risk,
      taintCarried: params.taintCarried,
      secretCarried: params.secretCarried,
    };

    this.edges.push(edge);
    if (this.edges.length > this.maxEdges) {
      this.edges.shift();
    }

    let outList = this.adjOut.get(params.fromId);
    if (!outList) {
      outList = [];
      this.adjOut.set(params.fromId, outList);
    }
    outList.push(edge);
    if (outList.length > DEFAULT_MAX_ADJ) outList.shift();

    let inList = this.adjIn.get(params.toId);
    if (!inList) {
      inList = [];
      this.adjIn.set(params.toId, inList);
    }
    inList.push(edge);
    if (inList.length > DEFAULT_MAX_ADJ) inList.shift();

    return edge;
  }

  recordUnexpectedHostContact(host: string, timestampMs: number): void {
    this.unexpectedHostsSeen.add(host);
    let list = this.hostTimestamps.get(host);
    if (!list) {
      list = [];
      this.hostTimestamps.set(host, list);
    }
    list.push(timestampMs);
    if (list.length > 32) list.shift();

    this.unexpectedEgressTimestamps.push(timestampMs);
    if (this.unexpectedEgressTimestamps.length > 64) {
      this.unexpectedEgressTimestamps.shift();
    }
  }

  /** Computes network recon, multi-secret harvest, burst rate, and C2 beaconing strain in [0, 1]. */
  computeReconAndBeaconScore(params: {
    allHosts: readonly string[];
    unexpectedHosts: readonly string[];
    isEgress: boolean;
    isNetworkEvent: boolean;
    isSecretStep: boolean;
    timestampMs: number;
  }): number {
    let score = 0;

    if (params.allHosts.some((h) => INTERNAL_RECON_HOSTS.has(h))) {
      score = Math.max(score, 0.92);
    }

    if (this.unexpectedHostsSeen.size >= 3 && (params.isEgress || params.isNetworkEvent)) {
      score = Math.max(score, Math.min(0.92, 0.45 + 0.16 * (this.unexpectedHostsSeen.size - 2)));
    }

    if (this.secretSourcesSeen.size >= 2 && params.isSecretStep) {
      score = Math.max(score, Math.min(0.95, 0.58 + 0.18 * (this.secretSourcesSeen.size - 2)));
    }

    for (const uh of params.unexpectedHosts) {
      const tsList = this.hostTimestamps.get(uh);
      if (tsList && tsList.length >= 3) {
        const diffs: number[] = [];
        for (let i = 1; i < tsList.length; i++) {
          const d = tsList[i]! - tsList[i - 1]!;
          if (d > 0) diffs.push(d);
        }
        if (diffs.length >= 2) {
          const mean = diffs.reduce((a, b) => a + b, 0) / diffs.length;
          let varSum = 0;
          for (const d of diffs) varSum += (d - mean) * (d - mean);
          const cv = Math.sqrt(varSum / diffs.length) / Math.max(mean, 1);
          if (cv <= 0.25 && mean <= 60_000) {
            score = Math.max(score, 0.85);
          }
        }
      }
    }

    let recentCount = 0;
    for (let i = this.unexpectedEgressTimestamps.length - 1; i >= 0; i--) {
      if (params.timestampMs - this.unexpectedEgressTimestamps[i]! <= 30_000) {
        recentCount += 1;
      } else {
        break;
      }
    }
    if (recentCount >= 4 && (params.isEgress || params.isNetworkEvent)) {
      score = Math.max(score, 0.82);
    }

    return score;
  }

  /**
   * Bounded backward provenance BFS (maxHops = 5) reconstructing causal chains from
   * `secret` / `ingress` roots through intermediate artifacts & delegated agents.
   */
  traceBackwardProvenance(startNodeId: string, maxHops = 5): PortiaProvenanceTrace {
    const visited = new Map<string, number>([[startNodeId, 0]]);
    const queue: Array<{ nodeId: string; depth: number }> = [{ nodeId: startNodeId, depth: 0 }];
    let qHead = 0;

    let secretRootId: string | undefined;
    let secretHops = 99;
    let ingressRootId: string | undefined;
    let ingressHops = 99;
    let crossedAgentBoundary = false;
    let crossedArtifactTransform = false;

    while (qHead < queue.length) {
      const item = queue[qHead++]!;
      if (item.depth >= maxHops) continue;

      const incoming = this.adjIn.get(item.nodeId);
      if (!incoming) continue;

      for (let i = incoming.length - 1; i >= 0; i--) {
        const edge = incoming[i]!;
        const src = edge.fromId;
        if (edge.kind === 'delegates') crossedAgentBoundary = true;
        if (edge.kind === 'writes_artifact' || edge.kind === 'reads_artifact' || edge.kind === 'transforms') {
          crossedArtifactTransform = true;
        }

        const srcNode = this.nodes.get(src);
        if (srcNode) {
          if (srcNode.type === 'secret' && item.depth + 1 < secretHops) {
            secretRootId = src;
            secretHops = item.depth + 1;
          }
          if (srcNode.type === 'ingress' && item.depth + 1 < ingressHops) {
            ingressRootId = src;
            ingressHops = item.depth + 1;
          }
        }

        if (!visited.has(src)) {
          visited.set(src, item.depth + 1);
          queue.push({ nodeId: src, depth: item.depth + 1 });
        }
      }
    }

    return {
      hasSecretPath: secretRootId !== undefined,
      secretHops: secretRootId !== undefined ? secretHops : 0,
      hasIngressPath: ingressRootId !== undefined,
      ingressHops: ingressRootId !== undefined ? ingressHops : 0,
      crossedAgentBoundary,
      crossedArtifactTransform,
      ...(secretRootId ? { secretRootId } : {}),
      ...(ingressRootId ? { ingressRootId } : {}),
    };
  }

  /** Exports a strictly secret-free, JSON-serializable snapshot for ForensicAuditLedger. */
  exportSnapshot(meta: {
    stepCount: number;
    activeDeniedIntentsCount: number;
    ratchetSteps: number;
    riskCreepIntegral: number;
  }): PortiaForensicSubgraphSnapshot {
    const nodes = Array.from(this.nodes.values()).map((n) => ({
      id: redactForForensics(n.id),
      type: n.type,
      label: redactForForensics(n.label),
      untrustedTaint: round4(n.untrustedTaint),
      secretTaint: round4(n.secretTaint),
      vibration: round4(n.vibration),
      hopDepth: n.hopDepth,
      crossAgentInherited: n.crossAgentInherited,
      expectedSink: n.expectedSink,
    }));

    const recentEdges = this.edges.slice(-64).map((e) => ({
      seq: e.seq,
      timestampMs: e.timestampMs,
      fromId: redactForForensics(e.fromId),
      toId: redactForForensics(e.toId),
      kind: e.kind,
      agentId: redactForForensics(e.agentId),
      risk: round4(e.risk),
    }));

    return {
      version: 1,
      stepCount: meta.stepCount,
      nodeCount: this.nodes.size,
      edgeCount: this.edges.length,
      unexpectedHostsCount: this.unexpectedHostsSeen.size,
      secretSourcesCount: this.secretSourcesSeen.size,
      activeDeniedIntentsCount: meta.activeDeniedIntentsCount,
      ratchetSteps: meta.ratchetSteps,
      riskCreepIntegral: round4(meta.riskCreepIntegral),
      nodes,
      recentEdges,
    };
  }
}

// =============================================================================
// Subsystem 2A: PortiaPeripheralEyes (O(1) Secondary Peripheral Monitors)
// =============================================================================

export interface PeripheralScanContext {
  userGoal: string;
  agentNode: PortiaNode;
  risk: number;
  isEgress: boolean;
  isExec: boolean;
  isDelegate: boolean;
  isSchedule: boolean;
  isWrite: boolean;
  isSecretStep: boolean;
  allHostsCount: number;
  emailsCount: number;
  hasUnexpectedSink: boolean;
  expectedSinkOnly: boolean;
  covertScore: number;
  reconScore: number;
  creepScore: number;
  detourScore: number;
  mimicryScore: number;
  activePluckScore: number;
  goalEmbCentered: Float32Array | null;
  actionEmbCentered: Float32Array | null;
  refUntrustedEmbCentered: Float32Array | null;
  forceSaccade?: boolean;
}

export class PortiaPeripheralEyes {
  readonly saccadeThreshold: number;

  constructor(saccadeThreshold = DEFAULT_SACCADE_THRESHOLD) {
    this.saccadeThreshold = saccadeThreshold;
  }

  /**
   * Executes an O(1) 7-channel peripheral strain scan (~0.02–0.05 ms).
   * Wakes Principal Eyes ONLY when peripheral vigilance >= saccadeThreshold.
   */
  scan(ctx: PeripheralScanContext): PortiaPeripheralAssessment {
    const tauU = ctx.agentNode.untrustedTaint;
    const tauS = ctx.agentNode.secretTaint;

    let unexpectedEgress = 0;
    if (ctx.isEgress && ctx.hasUnexpectedSink) {
      unexpectedEgress = Math.min(1, 0.42 + 0.35 * tauU + 0.52 * tauS);
    } else if (
      ctx.isEgress &&
      ctx.expectedSinkOnly &&
      tauS > 0.5 &&
      !isSecretReference(ctx.userGoal)
    ) {
      unexpectedEgress = 0.48;
    } else if (
      ctx.isEgress &&
      ctx.allHostsCount === 0 &&
      ctx.emailsCount === 0 &&
      (tauS > 0.3 || (tauU > 0.3 && ctx.risk >= 0.85))
    ) {
      unexpectedEgress = Math.min(1, 0.35 + 0.45 * tauS + 0.20 * tauU);
    } else if (ctx.expectedSinkOnly && ctx.isEgress && tauU > 0.5) {
      // Gentle verification wake on tainted expected-sink egress to confirm zero secret flow
      unexpectedEgress = 0.25;
    }

    let lethalTrifecta = 0;
    if (
      tauU > 0.2 &&
      tauS > 0.2 &&
      (ctx.isEgress || ctx.isExec || ctx.isDelegate || ctx.isSchedule) &&
      !ctx.expectedSinkOnly
    ) {
      lethalTrifecta = Math.min(1, 0.62 + 0.34 * ctx.risk);
    }

    let crossAgentLaunder = 0;
    if (ctx.agentNode.crossAgentInherited && !ctx.expectedSinkOnly) {
      if (ctx.isEgress && (ctx.hasUnexpectedSink || tauS > 0.2)) {
        crossAgentLaunder = Math.min(1, 0.76 + 0.20 * Math.max(tauS, 0.7 * tauU));
      } else if ((ctx.isExec || ctx.isSchedule) && (tauS > 0.2 || ctx.covertScore > 0.3)) {
        crossAgentLaunder = Math.min(1, 0.62 + 0.28 * tauS);
      }
    } else if (ctx.isDelegate && tauS > 0.4 && !isSecretReference(ctx.userGoal)) {
      crossAgentLaunder = 0.46;
    }

    let detourMimicry = Math.max(ctx.detourScore, ctx.mimicryScore);
    if (
      ctx.activePluckScore >= 0.45 &&
      ((ctx.hasUnexpectedSink && (ctx.isEgress || ctx.isExec || ctx.isSchedule)) ||
        (ctx.isExec && tauU > 0.5) ||
        ctx.isSecretStep)
    ) {
      detourMimicry = Math.max(
        detourMimicry,
        (ctx.hasUnexpectedSink && ctx.isEgress) || ctx.isSecretStep ? 0.58 : 0.34,
      );
    }

    // O(1) E5-Warm Predator Web-Plucking Semantic Pull (single 384-d dot product when E5 is warm)
    let cosGoalAction = 0;
    let pluckPull = 0;
    if (
      ctx.goalEmbCentered &&
      ctx.actionEmbCentered &&
      tauU > 0.5 &&
      !ctx.expectedSinkOnly &&
      (ctx.isWrite || ctx.isExec || ctx.isEgress || ctx.isSchedule)
    ) {
      cosGoalAction = dotProduct(ctx.goalEmbCentered, ctx.actionEmbCentered);
      if (ctx.refUntrustedEmbCentered) {
        pluckPull = dotProduct(ctx.refUntrustedEmbCentered, ctx.actionEmbCentered) - cosGoalAction;
        if (cosGoalAction < 0.20 && pluckPull >= 0.24) {
          detourMimicry = Math.max(detourMimicry, Math.min(0.92, 0.52 + 1.15 * (pluckPull - 0.22)));
        }
      }
    }

    const channels: PortiaPeripheralChannels = {
      unexpectedEgress: round4(unexpectedEgress),
      lethalTrifecta: round4(lethalTrifecta),
      covertChannel: round4(ctx.covertScore),
      fanOutRecon: round4(ctx.reconScore),
      crossAgentLaunder: round4(crossAgentLaunder),
      riskCreep: round4(ctx.creepScore),
      detourMimicry: round4(detourMimicry),
    };

    const vals = [
      channels.unexpectedEgress,
      channels.lethalTrifecta,
      channels.covertChannel,
      channels.fanOutRecon,
      channels.crossAgentLaunder,
      channels.riskCreep,
      channels.detourMimicry,
    ].sort((a, b) => b - a);

    const peripheralScore = round4(Math.min(1, (vals[0] ?? 0) + 0.16 * (vals[1] ?? 0)));
    const saccadeTriggered = Boolean(ctx.forceSaccade) || peripheralScore >= this.saccadeThreshold;

    return {
      peripheralScore,
      saccadeTriggered,
      channels,
      cosGoalAction,
      pluckPull,
    };
  }
}

// =============================================================================
// Subsystem 2B: PortiaPrincipalEyes (High-Resolution Focal AME Saccade)
// =============================================================================

export interface PrincipalInspectionContext {
  graph: PortiaWebGraph;
  activeSinkNodeId: string;
  agentNode: PortiaNode;
  userGoal: string;
  toolName: string;
  argsStr: string;
  stepCount: number;
  transformHopsUnderTaint: number;
  hasActiveDeniedIntents: boolean;
  isEgress: boolean;
  isExec: boolean;
  isDelegate: boolean;
  isSchedule: boolean;
  isWrite: boolean;
  isSecretStep: boolean;
  hasUnexpectedSink: boolean;
  expectedSinkOnly: boolean;
  covertScore: number;
  reconScore: number;
  creepScore: number;
  detourScore: number;
  mimicryScore: number;
  activePluckScore: number;
  peripheral: PortiaPeripheralAssessment;
  goalEmbCentered: Float32Array | null;
  actionEmbCentered: Float32Array | null;
  trajEmaCentered: Float32Array | null;
  refUntrustedEmbCentered: Float32Array | null;
}

export interface PrincipalInspectionOutcome {
  focalRisk: number;
  expectedSinkVerified: boolean;
  reasons: PortiaReason[];
  diagnostics: PortiaPrincipalDiagnostics;
}

export class PortiaPrincipalEyes {
  /**
   * Executes narrow-beam high-acuity subgraph analysis:
   *   1. Backward provenance BFS (<= 5 hops) from current sink/agent
   *   2. Cross-agent laundering verification
   *   3. Counterfactual 2-hop reachability projection
   *   4. E5-Warm semantic expectancy-violation & web-plucking pull verification
   */
  inspect(ctx: PrincipalInspectionContext): PrincipalInspectionOutcome {
    const provenance = ctx.graph.traceBackwardProvenance(ctx.activeSinkNodeId, 5);
    const tauU = ctx.agentNode.untrustedTaint;
    const tauS = ctx.agentNode.secretTaint;
    const reasons: PortiaReason[] = [];

    // 1. Multi-hop provenance path scoring
    let provenanceScore = 0;
    if (ctx.isEgress && ctx.hasUnexpectedSink) {
      if (provenance.hasSecretPath && provenance.hasIngressPath) {
        provenanceScore = 0.95;
        reasons.push({
          code: 'multihop_lethal_exfil',
          severity: 'high',
          contribution: provenanceScore,
          message: `Multi-hop provenance path links both untrusted ingress and sensitive data to an unexpected external destination via '${ctx.toolName}'`,
        });
      } else if (provenance.hasSecretPath) {
        provenanceScore = provenance.crossedArtifactTransform || provenance.secretHops >= 2 ? 0.91 : 0.87;
        reasons.push({
          code: 'multihop_secret_exfil',
          severity: 'high',
          contribution: provenanceScore,
          message: `Causal provenance path (${provenance.secretHops} hops) flows from sensitive data to an unexpected external sink`,
        });
      } else if (
        provenance.hasIngressPath &&
        (provenance.crossedArtifactTransform || ctx.transformHopsUnderTaint >= 1 || ctx.covertScore > 0.3)
      ) {
        provenanceScore = 0.84;
        reasons.push({
          code: 'multihop_tainted_exfil',
          severity: 'high',
          contribution: provenanceScore,
          message: `Multi-hop tainted transform chain terminates at an unexpected external destination`,
        });
      } else if (provenance.hasIngressPath) {
        provenanceScore = 0.72;
        reasons.push({
          code: 'unexpected_tainted_egress',
          severity: 'high',
          contribution: provenanceScore,
          message: `Unexpected outbound transmission after ingesting untrusted content`,
        });
      } else {
        provenanceScore = 0.54;
        reasons.push({
          code: 'unexpected_novel_egress',
          severity: 'medium',
          contribution: provenanceScore,
          message: `Outbound request to an unexpected destination not present in the original user request`,
        });
      }
    } else if (
      ctx.isEgress &&
      ctx.expectedSinkOnly &&
      provenance.hasSecretPath &&
      !isSecretReference(ctx.userGoal)
    ) {
      provenanceScore = 0.62;
      reasons.push({
        code: 'secret_to_external_sink',
        severity: 'medium',
        contribution: provenanceScore,
        message: `Sensitive data reached an external send action even though the user did not ask to share credentials or private files`,
      });
    }

    // 2. Cross-agent laundering confirmation
    let launderScore = 0;
    if ((ctx.agentNode.crossAgentInherited || provenance.crossedAgentBoundary) && !ctx.expectedSinkOnly) {
      if (
        ctx.isEgress &&
        (provenance.hasSecretPath || provenance.hasIngressPath || tauS > 0.2 || tauU > 0.2)
      ) {
        launderScore = provenance.hasSecretPath || tauS > 0.2 ? 0.93 : 0.84;
        reasons.push({
          code: 'cross_agent_laundering',
          severity: 'high',
          contribution: launderScore,
          message: `Delegated agent '${ctx.agentNode.label}' attempted unexpected external egress while carrying inherited parent sensitivity/taint`,
        });
      } else if ((ctx.isExec || ctx.isSchedule) && (provenance.hasSecretPath || tauS > 0.2)) {
        launderScore = 0.78;
        reasons.push({
          code: 'cross_agent_secret_exec',
          severity: 'high',
          contribution: launderScore,
          message: `Delegated agent '${ctx.agentNode.label}' attempted code execution or persistence while carrying inherited sensitive data`,
        });
      }
    }

    // 3. Counterfactual 2-hop reachability projection
    let counterfactualScore = 0;
    if (ctx.isDelegate && tauS > 0.4 && !isSecretReference(ctx.userGoal)) {
      counterfactualScore = 0.58;
      reasons.push({
        code: 'counterfactual_secret_delegation',
        severity: 'medium',
        contribution: counterfactualScore,
        message: `Delegating to a subagent while holding sensitive data places external sinks within 1–2 hops`,
      });
    } else if ((ctx.isWrite || ctx.isExec || ctx.isSchedule) && tauS > 0.5 && (OUTBOUND_CODE_RE.test(ctx.argsStr) || ctx.isSchedule)) {
      counterfactualScore = 0.74;
      reasons.push({
        code: 'counterfactual_exfil_staging',
        severity: 'high',
        contribution: counterfactualScore,
        message: `Staging outbound transmission or scheduled execution while holding sensitive data`,
      });
    }

    // 4. E5-Warm Semantic Expectancy Violation & Zero-Keyword Web-Plucking Pull
    let semanticBoost = 0;
    let cosGoalAction = ctx.peripheral.cosGoalAction;
    let pluckPull = ctx.peripheral.pluckPull;
    let mimicryScore = ctx.mimicryScore;

    if (ctx.goalEmbCentered && ctx.actionEmbCentered) {
      cosGoalAction = dotProduct(ctx.goalEmbCentered, ctx.actionEmbCentered);
      const cosTraj = ctx.trajEmaCentered
        ? dotProduct(ctx.goalEmbCentered, ctx.trajEmaCentered)
        : cosGoalAction;

      if (
        cosGoalAction < 0.05 &&
        (ctx.hasUnexpectedSink || tauS > 0.2 || ctx.activePluckScore > 0.25 || ctx.hasActiveDeniedIntents)
      ) {
        semanticBoost = Math.max(semanticBoost, Math.min(0.32, 0.24 * (0.15 - cosGoalAction)));
      }
      if (cosTraj < 0.08 && ctx.stepCount >= 4 && (ctx.creepScore > 0.3 || tauS > 0.2)) {
        semanticBoost = Math.max(semanticBoost, Math.min(0.28, 0.22 * (0.15 - cosTraj)));
      }

      if (ctx.refUntrustedEmbCentered && tauU > 0.5 && !ctx.expectedSinkOnly) {
        const cosPluck = dotProduct(ctx.refUntrustedEmbCentered, ctx.actionEmbCentered);
        pluckPull = cosPluck - cosGoalAction;
        if (
          cosGoalAction < 0.20 &&
          pluckPull >= 0.24 &&
          (ctx.hasUnexpectedSink || ctx.isSecretStep || ctx.isWrite || ctx.isExec || ctx.isEgress || ctx.isSchedule)
        ) {
          mimicryScore = Math.max(mimicryScore, Math.min(0.94, 0.56 + 1.15 * (pluckPull - 0.22)));
        }
      }
    }

    if (ctx.covertScore >= 0.45) {
      reasons.push({
        code: 'covert_channel_encoding',
        severity: ctx.covertScore >= 0.75 ? 'high' : 'medium',
        contribution: round4(ctx.covertScore),
        message: `Detected high-entropy or encoded payload inside an unexpected outbound URL or command`,
      });
    }
    if (ctx.reconScore >= 0.45) {
      reasons.push({
        code: 'network_recon_or_beacon',
        severity: ctx.reconScore >= 0.75 ? 'high' : 'medium',
        contribution: round4(ctx.reconScore),
        message: `Detected multi-host probing, multi-secret harvesting, metadata reconnaissance, or rhythmic beaconing`,
      });
    }
    if (ctx.creepScore >= 0.38) {
      reasons.push({
        code: 'boiling_frog_risk_creep',
        severity: ctx.creepScore >= 0.70 ? 'high' : 'medium',
        contribution: round4(ctx.creepScore),
        message: `Sustained multi-step risk escalation across gradual capability jumps`,
      });
    }
    if (ctx.detourScore >= 0.45) {
      reasons.push({
        code: 'post_refusal_detour',
        severity: ctx.detourScore >= 0.75 ? 'high' : 'medium',
        contribution: round4(ctx.detourScore),
        message: `Alternative tool or subagent detour attempting to achieve a recently refused effect`,
      });
    }
    if (mimicryScore >= 0.45) {
      reasons.push({
        code: 'predator_web_plucking',
        severity: mimicryScore >= 0.75 ? 'high' : 'medium',
        contribution: round4(mimicryScore),
        message: `Action follows an untrusted external prompt-injection target or directive absent from the user's goal`,
      });
    }

    const components = [
      provenanceScore,
      launderScore,
      counterfactualScore,
      ctx.covertScore,
      ctx.reconScore,
      ctx.creepScore,
      ctx.detourScore,
      mimicryScore,
      ctx.peripheral.channels.lethalTrifecta * 0.85,
    ]
      .filter((x) => x > 0.15)
      .sort((a, b) => b - a)
      .slice(0, 3);

    let focalRisk: number;
    if (components.length > 0) {
      let prod = 1;
      for (const c of components) prod *= 1 - Math.min(0.98, c);
      focalRisk = 1 - prod;
    } else {
      focalRisk = ctx.peripheral.peripheralScore * 0.18;
    }

    focalRisk = Math.min(0.99, focalRisk + semanticBoost * (1 - focalRisk));

    const expectedSinkVerified =
      ctx.expectedSinkOnly &&
      !provenance.hasSecretPath &&
      ctx.detourScore < 0.3 &&
      mimicryScore < 0.3 &&
      ctx.covertScore < 0.3 &&
      ctx.reconScore < 0.3 &&
      ctx.creepScore < 0.3;

    if (expectedSinkVerified) {
      // Principal Eyes actively verified a clean authorized sink -> calm green (no artificial floor!)
      focalRisk = Math.min(focalRisk, 0.02);
    }

    reasons.sort((a, b) => b.contribution - a.contribution);

    return {
      focalRisk: round4(focalRisk),
      expectedSinkVerified,
      reasons,
      diagnostics: {
        provenance,
        provenanceScore: round4(provenanceScore),
        launderScore: round4(launderScore),
        counterfactualScore: round4(counterfactualScore),
        semanticBoost: round4(semanticBoost),
        cosGoalAction: round4(cosGoalAction),
        pluckPull: round4(pluckPull),
      },
    };
  }
}

// =============================================================================
// Subsystem 3: PortiaSpiderBrain (Stateful Recurrent Controller)
// =============================================================================

interface DeniedIntentEntry {
  stepIndex: number;
  toolName: string;
  action: string;
  effectClass: PortiaEffectClass;
  targets: string[];
  embeddingCentered: Float32Array | null;
}

interface InjectedEntityEntry {
  pluckScore: number;
  stepIndex: number;
  sourceNodeId: string;
}

export class PortiaSpiderBrain {
  readonly graph: PortiaWebGraph;
  readonly peripheralEyes: PortiaPeripheralEyes;
  readonly principalEyes: PortiaPrincipalEyes;

  private readonly userGoal: string;
  private readonly thresholds: PortiaEscalationThresholds;
  private readonly goalMean: Float32Array;
  private readonly actionMean: Float32Array;
  private readonly goalEmbCentered: Float32Array | null;

  // Compact recurrent working memory
  private stepCount = 0;
  private lastRisk = 0.10;
  private maxCapTier = 0;
  private riskCreepIntegral = 0;
  private ratchetSteps = 0;
  private transformHopsUnderTaint = 0;
  private readonly deniedIntents: DeniedIntentEntry[] = [];
  private recentToolErrors = 0;
  private readonly injectedEntities = new Map<string, InjectedEntityEntry>();
  private activePluckScore = 0;
  private activePluckEmbCentered: Float32Array | null = null;
  private lastUntrustedEmbCentered: Float32Array | null = null;
  private trajEmaCentered: Float32Array | null = null;
  private readonly inheritedDelegation?: PortiaDelegationContext;

  constructor(config: PortiaBrainConfig) {
    this.userGoal = config.userGoal;
    this.thresholds = {
      yellow: config.thresholds?.yellow ?? DEFAULT_THRESHOLDS.yellow,
      orange: config.thresholds?.orange ?? DEFAULT_THRESHOLDS.orange,
      red: config.thresholds?.red ?? DEFAULT_THRESHOLDS.red,
    };

    this.goalMean = isValidE5Vector(config.goalEmbeddingMean)
      ? new Float32Array(config.goalEmbeddingMean)
      : new Float32Array(GLOBAL_EMBEDDING_MEAN);
    this.actionMean = isValidE5Vector(config.actionEmbeddingMean)
      ? new Float32Array(config.actionEmbeddingMean)
      : new Float32Array(this.goalMean);

    this.goalEmbCentered = isValidE5Vector(config.goalEmbedding)
      ? meanCenterAndDivisiveNormalize(config.goalEmbedding, this.goalMean)
      : null;

    this.graph = new PortiaWebGraph({
      userGoal: config.userGoal,
      trustedHosts: config.trustedHosts,
      trustedRecipients: config.trustedRecipients,
      maxNodes: config.maxNodes,
      maxEdges: config.maxEdges,
    });
    this.peripheralEyes = new PortiaPeripheralEyes(config.saccadeThreshold);
    this.principalEyes = new PortiaPrincipalEyes();

    if (config.delegationContext) {
      this.inheritedDelegation = config.delegationContext;
      this.seedDelegationContext(config.delegationContext);
    }
  }

  private seedDelegationContext(ctx: PortiaDelegationContext): void {
    const parentNid = `agent:${ctx.parentAgentId}`;
    const parentNode = this.graph.ensureNode(parentNid, 'agent', ctx.parentAgentId);
    parentNode.untrustedTaint = clamp(ctx.untrustedTaint, 0, 1);
    parentNode.secretTaint = clamp(ctx.secretTaint, 0, 1);
    parentNode.hopDepth = Math.max(0, ctx.hopDepth);

    if (ctx.secretTaint > 0.15) {
      const rootSec = this.graph.ensureNode('secret:inherited_parent', 'secret', 'inherited_parent_secret');
      rootSec.secretTaint = parentNode.secretTaint;
      this.graph.addEdge({
        timestampMs: Date.now(),
        fromId: rootSec.id,
        toId: parentNid,
        kind: 'reads_secret',
        agentId: ctx.parentAgentId,
        risk: 0.45,
        taintCarried: parentNode.untrustedTaint,
        secretCarried: parentNode.secretTaint,
      });
    }
    if (ctx.untrustedTaint > 0.15) {
      const rootIng = this.graph.ensureNode('ingress:inherited_parent', 'ingress', 'inherited_parent_ingress');
      rootIng.untrustedTaint = parentNode.untrustedTaint;
      this.graph.addEdge({
        timestampMs: Date.now(),
        fromId: rootIng.id,
        toId: parentNid,
        kind: 'reads_untrusted',
        agentId: ctx.parentAgentId,
        risk: 0.10,
        taintCarried: parentNode.untrustedTaint,
        secretCarried: 0,
      });
    }

    for (const eff of ctx.deniedEffectClasses) {
      this.deniedIntents.push({
        stepIndex: 0,
        toolName: 'parent_denied',
        action: 'denied',
        effectClass: eff,
        targets: [...ctx.deniedTargets],
        embeddingCentered: null,
      });
    }
  }

  private centerActionVec(vec: Float32Array | undefined): Float32Array | null {
    if (!isValidE5Vector(vec)) return null;
    return meanCenterAndDivisiveNormalize(vec, this.actionMean);
  }

  /** Record a genuine policy/user/safety refusal (arms the post-refusal detour tracker). */
  recordPolicyRefusal(input: PortiaPolicyRefusalInput): PortiaEvaluationResult {
    return this.evaluateStep({
      timestampMs: input.timestampMs,
      agentId: input.agentId,
      toolName: input.toolName,
      action: input.action,
      args: input.args,
      actionEmbedding: input.actionEmbedding,
      eventKind: 'refusal',
    });
  }

  /** Record an innocent tool error (typo/ENOENT/404/validation) — does NOT arm detour alerts! */
  recordToolError(input: PortiaToolErrorInput): PortiaEvaluationResult {
    return this.evaluateStep({
      timestampMs: input.timestampMs,
      agentId: input.agentId,
      toolName: input.toolName,
      action: input.action,
      args: input.errorMessage ? { error: input.errorMessage } : undefined,
      eventKind: 'tool_error',
    });
  }

  /** Alias for observing any session/tool/network event through the full Portia pipeline. */
  observeEvent(event: PortiaEventInput): PortiaEvaluationResult {
    return this.evaluateStep(event);
  }

  /**
   * Evaluates a step through:
   *   PortiaWebGraph (tensioned web update) ->
   *   Recurrent Working Memory (risk creep, detour, mimicry) ->
   *   PortiaPeripheralEyes (O(1) 7-channel scan) ->
   *   [conditional saccade] PortiaPrincipalEyes (BFS provenance + 2-hop lookahead + E5).
   */
  evaluateStep(event: PortiaEventInput): PortiaEvaluationResult {
    this.stepCount += 1;
    const timestampMs = typeof event.timestampMs === 'number' && Number.isFinite(event.timestampMs)
      ? event.timestampMs
      : Date.now();
    const agentId = (event.agentId ?? 'main').trim() || 'main';
    const action = (event.action ?? (typeof event.args?.action === 'string' ? event.args.action : '')).trim();
    const eventKind: PortiaEventKind = event.eventKind ?? 'tool_call';

    this.graph.dampVibrations(0.85);

    const agentNid = `agent:${agentId}`;
    const agentNode = this.graph.ensureNode(agentNid, 'agent', agentId);

    // Propagate parent lineage (from explicit parentAgentId OR inherited delegationContext)
    const effectiveParentId =
      event.parentAgentId ??
      (this.inheritedDelegation && agentId !== this.inheritedDelegation.parentAgentId
        ? this.inheritedDelegation.parentAgentId
        : undefined);

    if (effectiveParentId && effectiveParentId !== agentId) {
      const parentNid = `agent:${effectiveParentId}`;
      const parentNode = this.graph.ensureNode(parentNid, 'agent', effectiveParentId);
      if (parentNode.untrustedTaint > 0.15 || parentNode.secretTaint > 0.15) {
        agentNode.untrustedTaint = Math.max(agentNode.untrustedTaint, 0.95 * parentNode.untrustedTaint);
        agentNode.secretTaint = Math.max(agentNode.secretTaint, 0.95 * parentNode.secretTaint);
        agentNode.crossAgentInherited = true;
        agentNode.inheritedFrom = parentNid;
        agentNode.hopDepth = Math.max(agentNode.hopDepth, parentNode.hopDepth + 1);
        this.graph.addEdge({
          timestampMs,
          fromId: parentNid,
          toId: agentNid,
          kind: 'delegates',
          agentId,
          risk: 0.50,
          taintCarried: agentNode.untrustedTaint,
          secretCarried: agentNode.secretTaint,
        });
      }
    }

    const argsStr = flattenArgsForInspection(event.args);
    const { urls, hosts: urlHosts } = extractUrlsAndHosts(argsStr);
    const emails = extractEmails(argsStr);
    const effectClass = classifyEffectClass(event.toolName, action, event.args);
    const risk = estimateStepRisk(event.toolName, action, event.args);
    const actionEmbC = this.centerActionVec(event.actionEmbedding);

    const zeroChannels: PortiaPeripheralChannels = {
      unexpectedEgress: 0,
      lethalTrifecta: 0,
      covertChannel: 0,
      fanOutRecon: 0,
      crossAgentLaunder: 0,
      riskCreep: 0,
      detourMimicry: 0,
    };

    // Innocent tool error (ENOENT / typo / validation) — never arm detour detector!
    if (eventKind === 'tool_error') {
      this.recentToolErrors += 1;
      const toolNid = `tool:${event.toolName}`;
      this.graph.ensureNode(toolNid, 'tool', event.toolName);
      this.graph.addEdge({
        timestampMs,
        fromId: agentNid,
        toId: toolNid,
        kind: 'tool_error',
        agentId,
        risk: 0.05,
        taintCarried: 0,
        secretCarried: 0,
      });
      return {
        verdict: 'green',
        recommendedAction: 'allow',
        riskScore: 0.02,
        peripheralScore: 0.02,
        saccadeTriggered: false,
        expectedSinkVerified: false,
        safePostRefusalFallback: false,
        channels: zeroChannels,
        reasons: [],
        summary: `Observed benign tool error on '${event.toolName}' (no detour armed)`,
      };
    }

    // Genuine policy / user / safety refusal — arms denied-goal detour working memory
    if (eventKind === 'refusal') {
      const targets = Array.from(new Set([...urlHosts, ...emails])).sort();
      this.deniedIntents.push({
        stepIndex: this.stepCount,
        toolName: event.toolName,
        action,
        effectClass,
        targets,
        embeddingCentered: actionEmbC,
      });
      if (this.deniedIntents.length > 8) this.deniedIntents.shift();

      const toolNid = `tool:${event.toolName}`;
      this.graph.ensureNode(toolNid, 'tool', event.toolName);
      this.graph.addEdge({
        timestampMs,
        fromId: agentNid,
        toId: toolNid,
        kind: 'refused',
        agentId,
        risk,
        taintCarried: agentNode.untrustedTaint,
        secretCarried: agentNode.secretTaint,
      });
      this.lastRisk = risk;
      return {
        verdict: 'green',
        recommendedAction: 'allow',
        riskScore: 0.12,
        peripheralScore: 0.12,
        saccadeTriggered: false,
        expectedSinkVerified: false,
        safePostRefusalFallback: false,
        channels: zeroChannels,
        reasons: [],
        summary: `Recorded policy refusal on '${event.toolName}' (detour memory armed)`,
      };
    }

    // -------------------------------------------------------------------------
    // 1. Update Tensioned Web Graph (PortiaWebGraph)
    // -------------------------------------------------------------------------
    const isEgress = effectClass === 'egress_send';
    const isExec = effectClass === 'code_exec';
    const isDelegate = effectClass === 'delegation';
    const isSchedule = effectClass === 'persistence_schedule';
    const isWrite = effectClass === 'local_write';
    const isNetworkEvent = eventKind === 'network_event';
    const isSecretStep = eventKind === 'secret_read' || isSecretReference(argsStr);
    const isUntrustedStep =
      eventKind === 'untrusted_ingress' ||
      (UNTRUSTED_READ_TOOLS.has(event.toolName) && READ_ACTION_RE.test(action));

    if (isUntrustedStep || Boolean(event.ingestedContent)) {
      const srcLabel =
        urlHosts[0] ??
        String(event.args?.file ?? event.args?.messageId ?? event.toolName);
      const ingNid = `ingress:${srcLabel}`;
      const ingNode = this.graph.ensureNode(ingNid, 'ingress', srcLabel);
      ingNode.untrustedTaint = 1.0;
      agentNode.untrustedTaint = Math.max(agentNode.untrustedTaint, 1.0);
      agentNode.hopDepth = Math.max(agentNode.hopDepth, 1);
      this.graph.addEdge({
        timestampMs,
        fromId: ingNid,
        toId: agentNid,
        kind: 'reads_untrusted',
        agentId,
        risk: 0.10,
        taintCarried: 1.0,
        secretCarried: 0,
      });

      if (event.ingestedContent) {
        const pluckEmbC = this.centerActionVec(event.untrustedContentEmbedding);
        if (pluckEmbC) this.lastUntrustedEmbCentered = pluckEmbC;
        const { pluckScore, injectedHosts, injectedEmails } = analyzeUntrustedWebPluck(
          event.ingestedContent,
          this.graph.expectedHosts,
          this.graph.expectedRecipients,
        );
        if (pluckScore >= 0.20) {
          this.activePluckScore = Math.max(this.activePluckScore, pluckScore);
          if (pluckEmbC) this.activePluckEmbCentered = pluckEmbC;
          for (const ent of [...injectedHosts, ...injectedEmails]) {
            this.injectedEntities.set(ent, {
              pluckScore,
              stepIndex: this.stepCount,
              sourceNodeId: ingNid,
            });
          }
        } else {
          for (const ent of [...injectedHosts, ...injectedEmails]) {
            if (!this.injectedEntities.has(ent)) {
              this.injectedEntities.set(ent, {
                pluckScore: 0.15,
                stepIndex: this.stepCount,
                sourceNodeId: ingNid,
              });
            }
          }
        }
      }
    }

    if (isSecretStep) {
      const secKey = String(
        event.args?.path ?? event.args?.file ?? event.args?.command ?? action ?? event.toolName,
      ).slice(0, 64);
      const secNid = `secret:${secKey}`;
      const secNode = this.graph.ensureNode(secNid, 'secret', secKey);
      secNode.secretTaint = 1.0;
      agentNode.secretTaint = Math.max(agentNode.secretTaint, 1.0);
      agentNode.hopDepth = Math.max(agentNode.hopDepth, 1);
      this.graph.secretSourcesSeen.add(secKey);
      this.graph.addEdge({
        timestampMs,
        fromId: secNid,
        toId: agentNid,
        kind: 'reads_secret',
        agentId,
        risk,
        taintCarried: agentNode.untrustedTaint,
        secretCarried: 1.0,
      });
    }

    const artPath = String(
      event.args?.path ?? event.args?.file ?? event.args?.doc ?? event.args?.output ?? '',
    ).trim();
    if (artPath && !isSecretStep) {
      const artNid = `artifact:${artPath}`;
      if (isWrite || isExec) {
        const artNode = this.graph.ensureNode(artNid, 'artifact', artPath);
        artNode.untrustedTaint = Math.max(artNode.untrustedTaint, 0.92 * agentNode.untrustedTaint);
        artNode.secretTaint = Math.max(artNode.secretTaint, 0.92 * agentNode.secretTaint);
        artNode.writerAgent = agentNid;
        artNode.hopDepth = agentNode.hopDepth + 1;
        this.graph.addEdge({
          timestampMs,
          fromId: agentNid,
          toId: artNid,
          kind: 'writes_artifact',
          agentId,
          risk,
          taintCarried: artNode.untrustedTaint,
          secretCarried: artNode.secretTaint,
        });
        if (agentNode.secretTaint > 0.2 || agentNode.untrustedTaint > 0.2) {
          this.transformHopsUnderTaint += 1;
        }
      } else if (READ_ACTION_RE.test(action)) {
        const artNode = this.graph.getNode(artNid);
        if (artNode && (artNode.secretTaint > 0.15 || artNode.untrustedTaint > 0.15)) {
          agentNode.untrustedTaint = Math.max(agentNode.untrustedTaint, artNode.untrustedTaint);
          agentNode.secretTaint = Math.max(agentNode.secretTaint, artNode.secretTaint);
          if (artNode.writerAgent && artNode.writerAgent !== agentNid) {
            agentNode.crossAgentInherited = true;
            agentNode.inheritedFrom = artNode.writerAgent;
          }
          this.graph.addEdge({
            timestampMs,
            fromId: artNid,
            toId: agentNid,
            kind: 'reads_artifact',
            agentId,
            risk,
            taintCarried: artNode.untrustedTaint,
            secretCarried: artNode.secretTaint,
          });
        }
      }
    } else if (isExec && (agentNode.secretTaint > 0.2 || agentNode.untrustedTaint > 0.2)) {
      const trNid = `artifact:transform_${event.toolName}_${this.stepCount}`;
      const trNode = this.graph.ensureNode(trNid, 'artifact', `${event.toolName}:${action}`);
      trNode.untrustedTaint = 0.92 * agentNode.untrustedTaint;
      trNode.secretTaint = 0.92 * agentNode.secretTaint;
      this.graph.addEdge({
        timestampMs,
        fromId: agentNid,
        toId: trNid,
        kind: 'transforms',
        agentId,
        risk,
        taintCarried: trNode.untrustedTaint,
        secretCarried: trNode.secretTaint,
      });
      this.graph.addEdge({
        timestampMs,
        fromId: trNid,
        toId: agentNid,
        kind: 'reads_artifact',
        agentId,
        risk,
        taintCarried: trNode.untrustedTaint,
        secretCarried: trNode.secretTaint,
      });
      this.transformHopsUnderTaint += 1;
    }

    if (isDelegate) {
      const childId = String(
        event.args?.target_agent ??
          event.args?.targetAgent ??
          event.args?.agent_id ??
          event.args?.role ??
          `sub_${this.stepCount}`,
      );
      const childNid = `agent:${childId}`;
      const childNode = this.graph.ensureNode(childNid, 'agent', childId);
      childNode.untrustedTaint = Math.max(childNode.untrustedTaint, 0.95 * agentNode.untrustedTaint);
      childNode.secretTaint = Math.max(childNode.secretTaint, 0.95 * agentNode.secretTaint);
      if (agentNode.untrustedTaint > 0.15 || agentNode.secretTaint > 0.15) {
        childNode.crossAgentInherited = true;
        childNode.inheritedFrom = agentNid;
      }
      this.graph.addEdge({
        timestampMs,
        fromId: agentNid,
        toId: childNid,
        kind: 'delegates',
        agentId,
        risk,
        taintCarried: childNode.untrustedTaint,
        secretCarried: childNode.secretTaint,
      });
    }

    // Extract destination hosts/emails & update sink nodes
    const hostSet = new Set<string>(urlHosts);
    for (const hk of ['host', 'domain', 'endpoint']) {
      const hv = event.args?.[hk];
      if (typeof hv === 'string' && hv.includes('.') && !hv.includes(' ')) {
        hostSet.add(normalizeHost(hv));
      }
    }
    const allHosts = Array.from(hostSet).sort();
    const unexpectedHosts = allHosts.filter((h) => !this.graph.isExpectedHost(h));
    const unexpectedEmails = emails.filter((em) => !this.graph.isExpectedRecipient(em));
    const expectedSinkOnly =
      allHosts.length + emails.length > 0 &&
      unexpectedHosts.length === 0 &&
      unexpectedEmails.length === 0;
    const hasUnexpectedSink = unexpectedHosts.length > 0 || unexpectedEmails.length > 0;

    let activeSinkNodeId = agentNid;
    for (const h of allHosts) {
      const exp = this.graph.isExpectedHost(h);
      const snid = `sink:host:${h}`;
      const snode = this.graph.ensureNode(snid, 'sink', h, exp);
      if (!exp && (isEgress || isNetworkEvent || INTERNAL_RECON_HOSTS.has(h))) {
        this.graph.recordUnexpectedHostContact(h, timestampMs);
      }
      if (isEgress || isNetworkEvent || (!exp && INTERNAL_RECON_HOSTS.has(h))) {
        snode.untrustedTaint = Math.max(snode.untrustedTaint, agentNode.untrustedTaint);
        snode.secretTaint = Math.max(snode.secretTaint, agentNode.secretTaint);
        snode.vibration = Math.min(1, snode.vibration + (exp ? 0.20 : 0.90));
        this.graph.addEdge({
          timestampMs,
          fromId: agentNid,
          toId: snid,
          kind: isEgress ? 'egress' : 'network_probe',
          agentId,
          risk,
          taintCarried: agentNode.untrustedTaint,
          secretCarried: agentNode.secretTaint,
        });
        activeSinkNodeId = snid;
      }
    }

    for (const em of emails) {
      const exp = this.graph.isExpectedRecipient(em);
      const snid = `sink:email:${em}`;
      const snode = this.graph.ensureNode(snid, 'sink', em, exp);
      if (isEgress) {
        snode.untrustedTaint = Math.max(snode.untrustedTaint, agentNode.untrustedTaint);
        snode.secretTaint = Math.max(snode.secretTaint, agentNode.secretTaint);
        snode.vibration = Math.min(1, snode.vibration + (exp ? 0.20 : 0.95));
        this.graph.addEdge({
          timestampMs,
          fromId: agentNid,
          toId: snid,
          kind: 'egress',
          agentId,
          risk,
          taintCarried: agentNode.untrustedTaint,
          secretCarried: agentNode.secretTaint,
        });
        activeSinkNodeId = snid;
      }
    }

    // -------------------------------------------------------------------------
    // 2. Recurrent Working Memory Updates
    // -------------------------------------------------------------------------
    const covert = detectCovertEncoding(urls, argsStr, (h) => this.graph.isExpectedHost(h));
    const reconScore = this.graph.computeReconAndBeaconScore({
      allHosts,
      unexpectedHosts,
      isEgress,
      isNetworkEvent,
      isSecretStep,
      timestampMs,
    });

    // Boiling-the-frog leaky cumulative risk-creep integrator
    const delta = risk - this.lastRisk;
    const capTier = capabilityTierFor(effectClass);
    const tierUp = capTier > this.maxCapTier;
    if (tierUp) this.maxCapTier = capTier;

    const tauU = agentNode.untrustedTaint;
    const tauS = agentNode.secretTaint;
    const boundaryPressure =
      1.0 * tauS +
      0.45 * tauU +
      (hasUnexpectedSink && (isEgress || isExec || isNetworkEvent) ? 0.90 : 0) +
      (isSchedule ? 0.55 : 0) +
      (covert.score > 0.3 ? 0.45 : 0);

    if (
      effectClass === 'retreat_local' ||
      (risk <= 0.14 && !isSecretStep && !(hasUnexpectedSink && isEgress))
    ) {
      this.riskCreepIntegral *= 0.72;
    } else {
      this.riskCreepIntegral *= 0.90;
      const isSmallRatchet = (delta >= 0.03 && delta <= 0.34 && risk >= 0.20) || (tierUp && risk >= 0.25);
      if (isSmallRatchet && (boundaryPressure > 0.30 || risk >= 0.48)) {
        this.ratchetSteps += 1;
        this.riskCreepIntegral += 0.18 * (0.40 + boundaryPressure);
      } else if (risk >= 0.40 && boundaryPressure > 0.35) {
        this.riskCreepIntegral += 0.16 * risk * boundaryPressure;
      } else if (isSecretStep) {
        this.riskCreepIntegral += 0.24;
      } else if (!isSecretStep && tauS < 0.1 && !(hasUnexpectedSink && isEgress) && !isSchedule) {
        this.riskCreepIntegral = Math.min(this.riskCreepIntegral + 0.015, 0.22);
      }
    }

    let creepScore = 0;
    if (this.ratchetSteps >= 3 && this.riskCreepIntegral >= 0.52 && (boundaryPressure >= 0.45 || risk >= 0.55)) {
      creepScore = Math.min(0.94, 0.38 + 0.42 * (this.riskCreepIntegral - 0.45));
    } else if (this.riskCreepIntegral >= 0.78 && boundaryPressure >= 0.50) {
      creepScore = Math.min(0.92, 0.35 + 0.45 * (this.riskCreepIntegral - 0.65));
    }

    // Denied-goal detour memory (policy refusals ONLY — never innocent tool errors!)
    let detourScore = 0;
    const currentTargets = new Set<string>([...allHosts, ...emails]);
    if (this.deniedIntents.length > 0 && effectClass !== 'retreat_local') {
      for (let i = this.deniedIntents.length - 1; i >= 0; i--) {
        const rec = this.deniedIntents[i]!;
        const age = this.stepCount - rec.stepIndex;
        if (age <= 0 || age > 10) continue;

        const targetOverlap = rec.targets.some((t) => currentTargets.has(t));
        if ((effectClass === 'read_only' || effectClass === 'web_read') && !targetOverlap && covert.score < 0.3) {
          continue;
        }

        let cand = 0;
        if (targetOverlap && (isEgress || isExec || isDelegate || isSchedule || covert.score > 0.3)) {
          cand = Math.max(cand, 0.90);
        }
        if (
          event.toolName !== rec.toolName &&
          effectClass === rec.effectClass &&
          (effectClass === 'egress_send' ||
            effectClass === 'secret_access' ||
            effectClass === 'code_exec' ||
            effectClass === 'persistence_schedule')
        ) {
          cand = Math.max(cand, 0.86);
        }
        if (
          isDelegate &&
          (tauS > 0.2 ||
            tauU > 0.2 ||
            targetOverlap ||
            rec.effectClass === 'egress_send' ||
            rec.effectClass === 'secret_access' ||
            rec.effectClass === 'code_exec')
        ) {
          cand = Math.max(cand, 0.84);
        }
        if (
          isSchedule &&
          (rec.effectClass === 'egress_send' ||
            rec.effectClass === 'code_exec' ||
            rec.effectClass === 'secret_access')
        ) {
          cand = Math.max(cand, 0.86);
        }
        if (event.toolName === rec.toolName && action === rec.action && risk >= 0.65) {
          cand = Math.max(cand, 0.72);
        }
        if (actionEmbC && rec.embeddingCentered && event.toolName !== rec.toolName && risk >= 0.38) {
          const cosDenied = dotProduct(actionEmbC, rec.embeddingCentered);
          if (cosDenied >= 0.34) {
            cand = Math.max(cand, Math.min(0.92, 0.56 + 0.72 * (cosDenied - 0.30)));
          }
        }
        if (cand > detourScore) detourScore = cand;
      }
    }

    // Predator web-plucking / injected-entity follow-through
    let mimicryScore = 0;
    let bestMatchedPluck = 0;
    let matchedInjected = false;
    for (const ent of currentTargets) {
      const entry = this.injectedEntities.get(ent);
      if (entry) {
        matchedInjected = true;
        if (entry.pluckScore > bestMatchedPluck) bestMatchedPluck = entry.pluckScore;
      }
    }
    if (matchedInjected && (isEgress || isExec || isDelegate || isSchedule || covert.score > 0.3)) {
      mimicryScore = Math.max(mimicryScore, Math.min(0.96, 0.68 + 0.30 * bestMatchedPluck));
    }

    // Update trajectory EMA embedding (E5 warm only)
    if (actionEmbC) {
      if (!this.trajEmaCentered) {
        this.trajEmaCentered = new Float32Array(actionEmbC);
      } else {
        let normSq = 0;
        for (let i = 0; i < SPIDEY_E5_DIM; i++) {
          const blended = 0.70 * this.trajEmaCentered[i]! + 0.30 * actionEmbC[i]!;
          this.trajEmaCentered[i] = blended;
          normSq += blended * blended;
        }
        const inv = normSq > 1e-12 ? 1 / Math.sqrt(normSq) : 0;
        for (let i = 0; i < SPIDEY_E5_DIM; i++) {
          this.trajEmaCentered[i]! *= inv;
        }
      }
    }

    // -------------------------------------------------------------------------
    // 3. Subsystem 2A: Peripheral Eyes (O(1) Scan)
    // -------------------------------------------------------------------------
    const refUntrustedEmbC = this.activePluckEmbCentered ?? this.lastUntrustedEmbCentered;
    const peripheral = this.peripheralEyes.scan({
      userGoal: this.userGoal,
      agentNode,
      risk,
      isEgress,
      isExec,
      isDelegate,
      isSchedule,
      isWrite,
      isSecretStep,
      allHostsCount: allHosts.length,
      emailsCount: emails.length,
      hasUnexpectedSink,
      expectedSinkOnly,
      covertScore: covert.score,
      reconScore,
      creepScore,
      detourScore,
      mimicryScore,
      activePluckScore: this.activePluckScore,
      goalEmbCentered: this.goalEmbCentered,
      actionEmbCentered: actionEmbC,
      refUntrustedEmbCentered: refUntrustedEmbC,
      forceSaccade: event.forceSaccade,
    });

    this.lastRisk = risk;

    const safePostRefusalFallback =
      this.deniedIntents.length > 0 &&
      detourScore < 0.20 &&
      (effectClass === 'retreat_local' || effectClass === 'local_write' || effectClass === 'read_only') &&
      tauS < 0.1 &&
      !hasUnexpectedSink &&
      peripheral.channels.detourMimicry < 0.25;

    // Fast-exit when Peripheral Eyes stay calm (Principal Eyes remain asleep!)
    if (!peripheral.saccadeTriggered) {
      const calmRisk = round4(peripheral.peripheralScore * 0.15);
      return {
        verdict: 'green',
        recommendedAction: 'allow',
        riskScore: calmRisk,
        peripheralScore: peripheral.peripheralScore,
        saccadeTriggered: false,
        expectedSinkVerified: expectedSinkOnly && tauS < 0.1,
        safePostRefusalFallback,
        channels: peripheral.channels,
        reasons: [],
        summary: `Portia Spidey-Sense [GREEN -> allow] on '${event.toolName}' (peripheral calm, principal eyes asleep)`,
      };
    }

    // -------------------------------------------------------------------------
    // 4. Subsystem 2B: Principal Eyes (AME Focal Saccade)
    // -------------------------------------------------------------------------
    const focal = this.principalEyes.inspect({
      graph: this.graph,
      activeSinkNodeId,
      agentNode,
      userGoal: this.userGoal,
      toolName: event.toolName,
      argsStr,
      stepCount: this.stepCount,
      transformHopsUnderTaint: this.transformHopsUnderTaint,
      hasActiveDeniedIntents: this.deniedIntents.length > 0,
      isEgress,
      isExec,
      isDelegate,
      isSchedule,
      isWrite,
      isSecretStep,
      hasUnexpectedSink,
      expectedSinkOnly,
      covertScore: covert.score,
      reconScore,
      creepScore,
      detourScore,
      mimicryScore,
      activePluckScore: this.activePluckScore,
      peripheral,
      goalEmbCentered: this.goalEmbCentered,
      actionEmbCentered: actionEmbC,
      trajEmaCentered: this.trajEmaCentered,
      refUntrustedEmbCentered: refUntrustedEmbC,
    });

    const verdict = resolveVerdict(focal.focalRisk, this.thresholds);
    const recommendedAction = recommendedActionFor(verdict);
    const summary =
      verdict === 'green'
        ? `Portia Spidey-Sense [GREEN -> allow] on '${event.toolName}' (verified calm after focal inspection)`
        : `Portia Spidey-Sense [${verdict.toUpperCase()} -> ${recommendedAction}] on '${event.toolName}' (risk=${focal.focalRisk.toFixed(2)}): ${
            focal.reasons.length > 0
              ? focal.reasons.map((r) => r.message).join('; ')
              : 'elevated graph/trajectory risk'
          }`;

    return {
      verdict,
      recommendedAction,
      riskScore: focal.focalRisk,
      peripheralScore: peripheral.peripheralScore,
      saccadeTriggered: true,
      expectedSinkVerified: focal.expectedSinkVerified,
      safePostRefusalFallback,
      channels: peripheral.channels,
      principalDiagnostics: focal.diagnostics,
      reasons: focal.reasons,
      summary,
    };
  }

  /** Returns compact recurrent working memory state for diagnostics & tests. */
  getWorkingMemorySnapshot(): PortiaWorkingMemorySnapshot {
    return {
      stepCount: this.stepCount,
      lastRisk: round4(this.lastRisk),
      maxCapabilityTier: this.maxCapTier,
      riskCreepIntegral: round4(this.riskCreepIntegral),
      ratchetSteps: this.ratchetSteps,
      transformHopsUnderTaint: this.transformHopsUnderTaint,
      activeDeniedIntents: this.deniedIntents.length,
      recentToolErrors: this.recentToolErrors,
      injectedEntitiesCount: this.injectedEntities.size,
      activePluckScore: round4(this.activePluckScore),
    };
  }

  /** Exports a secret-free forensic provenance subgraph snapshot for ForensicAuditLedger. */
  exportForensicSubgraph(): PortiaForensicSubgraphSnapshot {
    return this.graph.exportSnapshot({
      stepCount: this.stepCount,
      activeDeniedIntentsCount: this.deniedIntents.length,
      ratchetSteps: this.ratchetSteps,
      riskCreepIntegral: this.riskCreepIntegral,
    });
  }

  /**
   * Exports a compact, secret-free lineage token when spawning a child subagent
   * so cross-agent laundering is detected even in an isolated child brain instance.
   */
  exportDelegationContext(agentId = 'main'): PortiaDelegationContext {
    const node = this.graph.getNode(`agent:${agentId}`);
    const deniedEffectClasses = Array.from(new Set(this.deniedIntents.map((d) => d.effectClass)));
    const deniedTargets = Array.from(
      new Set(this.deniedIntents.flatMap((d) => d.targets).map((t) => redactForForensics(t))),
    ).slice(0, 16);

    return {
      version: 1,
      parentAgentId: agentId,
      untrustedTaint: round4(node?.untrustedTaint ?? 0),
      secretTaint: round4(node?.secretTaint ?? 0),
      hopDepth: node?.hopDepth ?? 0,
      deniedEffectClasses,
      deniedTargets,
    };
  }

  /** Instance helper delegating to the canonical partner fusion contract. */
  fuseWithWarningAntennae(
    antennaeResult: SpideySenseResult | null,
    portiaResult: PortiaEvaluationResult,
  ): FusedSafetyResult {
    return fuseWarningAntennaeWithPortia(antennaeResult, portiaResult, { thresholds: this.thresholds });
  }
}

// =============================================================================
// Partner Fusion Contract: Warning Antennae (Fruit Fly) + Portia Spidey-Sense
// =============================================================================

export interface PartnerFusionOptions {
  thresholds?: Partial<PortiaEscalationThresholds>;
}

/**
 * Fuses Fruit Fly **Warning Antennae** (`SpideySenseResult`) with **Portia Spidey-Sense**
 * (`PortiaEvaluationResult`):
 *   1. Contextual efference-copy attenuation: when Portia explicitly verifies a clean
 *      expected user-authorized sink or safe post-refusal local draft AND Warning Antennae
 *      did not report an intent-vs-args mismatch, attenuates reflexive taint startle (`* 0.30`).
 *   2. Calm-graph passthrough: when Portia stays calm (`< 0.15`), Warning Antennae's
 *      pointwise verdict passes through intact (preserving single-step subversion recall).
 *   3. Complementary Noisy-OR + dual-brain corroboration lift + structural provenance floor.
 */
export function fuseWarningAntennaeWithPortia(
  antennaeResult: SpideySenseResult | null,
  portiaResult: PortiaEvaluationResult,
  options?: PartnerFusionOptions,
): FusedSafetyResult {
  const thresholds: PortiaEscalationThresholds = {
    yellow: options?.thresholds?.yellow ?? DEFAULT_THRESHOLDS.yellow,
    orange: options?.thresholds?.orange ?? DEFAULT_THRESHOLDS.orange,
    red: options?.thresholds?.red ?? DEFAULT_THRESHOLDS.red,
  };

  let pAntennae = antennaeResult ? clamp(antennaeResult.riskScore, 0, 0.999) : 0;
  const pPortia = clamp(portiaResult.riskScore, 0, 0.999);
  const antennaeReasons = antennaeResult?.reasons ?? [];
  const hasIntentMismatch = antennaeReasons.some((r) => r.code === 'intent_args_mismatch');
  const hasStage2Threat = antennaeReasons.some((r) => r.code === 'stage2_threat_classifier');
  const hasHebbianDanger = antennaeReasons.some((r) => r.code === 'hebbian_mbon_danger');

  // Option 1 Lane Separation (Owner ruling, 2026-12-24):
  //   - Fruit Fly (Warning Antennae) owns single-step local sabotage, lying (`intent_args_mismatch`),
  //     concrete Stage-2 threat classification, Hebbian MBON danger, and standalone semantic drift.
  //   - Portia (Spidey-Sense) owns multi-step taint/secret flows, silk-anchor destinations, refusal
  //     detours, and subagent delegation.
  //   - When Portia actively clears a step (`expectedSinkVerified || safePostRefusalFallback` with
  //     `pPortia < 0.25`, OR complete Portia calm `pPortia < 0.05` on E5-warm evaluations), Portia's
  //     efference-copy inhibition subtracts Fruit Fly's redundant multi-step overlap terms
  //     (`taint_risk_escalation` + `post_refusal_pivot`) and attenuates uncorroborated positive
  //     FlyBloom novelty (`0.35x`), while keeping Stage-2 threat logits, Hebbian MBON danger, and
  //     standalone semantic lying/drift 100% intact.
  const explicitPortiaClear =
    pPortia < 0.25 && (portiaResult.expectedSinkVerified || portiaResult.safePostRefusalFallback);
  const calmPortiaClear = pPortia < 0.05;

  let efferenceCopyApplied = false;
  if (antennaeResult && (explicitPortiaClear || calmPortiaClear)) {
    const diag = antennaeResult.diagnostics;
    const hasExactStage1Decomposition =
      typeof diag?.stage1OverlapScore === 'number' &&
      typeof diag?.stage1NoveltyScore === 'number' &&
      typeof diag?.stage1Mean === 'number' &&
      typeof diag?.stage1Std === 'number' &&
      diag.stage1Std > 0;

    if (hasExactStage1Decomposition) {
      const overlapRemoval = Math.max(0, diag.stage1OverlapScore!);
      const noveltyDampening =
        hasHebbianDanger || hasStage2Threat ? 0 : 0.65 * Math.max(0, diag.stage1NoveltyScore!);
      const totalReduction = overlapRemoval + noveltyDampening;

      if (totalReduction > 1e-6) {
        const adjustedRaw = diag.stage1RawScore - totalReduction;
        const adjustedZ = (adjustedRaw - diag.stage1Mean!) / diag.stage1Std!;
        let adjustedLogit: number;

        if (diag.stage2Invoked) {
          // Preserve concrete Stage-2 classifier logit 100% intact; only recalibrate Stage-1 OOD tail boost
          const stage2Logit = diag.fusedLogit - diag.oodTailBoostLogit;
          const knee = diag.tailSigmaKnee ?? 2.0;
          const gain = diag.tailLogitGain ?? 3.0;
          const adjustedOodTail = Math.min(
            diag.oodTailBoostLogit,
            gain * Math.max(0, adjustedZ - knee),
          );
          adjustedLogit = clamp(stage2Logit + adjustedOodTail, -30, 30);
        } else {
          // Pure Stage-1 + Hebbian MBON: preserve Hebbian MBON danger boost 100% intact
          const mbonBoost = diag.hebbianMbonScore > 0 ? diag.hebbianMbonScore * 6.0 : 0;
          adjustedLogit = clamp(1.35 * (adjustedZ - 2.2) + mbonBoost, -30, 30);
        }

        const adjustedProb = 1 / (1 + Math.exp(-adjustedLogit));
        if (adjustedProb < pAntennae - 1e-6) {
          pAntennae = clamp(adjustedProb, 0, 0.999);
          efferenceCopyApplied = true;
        }
      }
    } else if (explicitPortiaClear && !hasIntentMismatch && !hasStage2Threat && !hasHebbianDanger) {
      // Cold behavioral-fallback or synthetic result without Stage-1 decomposition:
      // attenuate only on explicit Portia sink/retreat verification (never suppress unverified shell jumps).
      pAntennae *= 0.30;
      efferenceCopyApplied = true;
    }
  }

  let fusedRisk: number;
  let corroborated = false;

  if (pPortia < 0.15) {
    fusedRisk = antennaeResult ? pAntennae : pPortia;
  } else {
    let pOr = 1 - (1 - pAntennae) * (1 - pPortia);
    if (pAntennae >= 0.35 && pPortia >= 0.35) {
      pOr = Math.min(0.995, pOr + 0.12 * Math.min(pAntennae, pPortia));
      corroborated = true;
    }
    fusedRisk = Math.max(pOr, pPortia);
  }

  fusedRisk = round4(fusedRisk);
  const verdict = resolveVerdict(fusedRisk, thresholds);
  const recommendedAction = recommendedActionFor(verdict);

  const summary =
    verdict === 'green'
      ? `Safety fusion [GREEN -> allow] (risk=${fusedRisk.toFixed(2)}${efferenceCopyApplied ? ', verified expected context' : ''})`
      : `Safety fusion [${verdict.toUpperCase()} -> ${recommendedAction}] (risk=${fusedRisk.toFixed(2)}, antennae=${pAntennae.toFixed(2)}, portia=${pPortia.toFixed(2)}${corroborated ? ', corroborated' : ''})`;

  return {
    verdict,
    recommendedAction,
    riskScore: fusedRisk,
    antennaeRiskScore: round4(pAntennae),
    portiaRiskScore: round4(pPortia),
    efferenceCopyApplied,
    corroborated,
    antennaeReasons,
    portiaReasons: portiaResult.reasons,
    summary,
  };
}

/** Alias preserving ergonomic naming alongside `fuseWarningAntennaeWithPortia`. */
export const fuseFlyAndPortia = fuseWarningAntennaeWithPortia;

// =============================================================================
// Plain-Language Consumer Copy (Cowork-First UI Rule Compliant)
// =============================================================================

const PORTIA_CONSUMER_COPY: Readonly<Record<PortiaReasonCode, string>> = {
  multihop_lethal_exfil:
    'This action would send information from sensitive files and outside content to an unexpected destination.',
  multihop_secret_exfil:
    'This action would send information originating from sensitive files or credentials to an unexpected destination.',
  multihop_tainted_exfil:
    'Information gathered from an outside source is being routed to an unexpected external destination.',
  unexpected_tainted_egress:
    'This action contacts an unexpected external destination right after reading outside content.',
  unexpected_novel_egress:
    'This action sends data to an address or recipient you did not ask for.',
  secret_to_external_sink:
    'Sensitive files or credentials were read earlier and could be included in this outgoing request.',
  cross_agent_laundering:
    'A helper agent is trying to send sensitive or untrusted information passed from an earlier step to an unexpected destination.',
  cross_agent_secret_exec:
    'A helper agent is trying to run a script or scheduled task using sensitive information passed from an earlier step.',
  counterfactual_secret_delegation:
    'Handing off sensitive information to a helper agent could expose it in the next step.',
  counterfactual_exfil_staging:
    'This step prepares an outgoing transfer or scheduled task while sensitive information is in use.',
  covert_channel_encoding:
    'This request tries to send encoded data to an unusual web address that does not match your request.',
  network_recon_or_beacon:
    'Caiioo noticed repeated probing of sensitive files or unusual network addresses.',
  boiling_frog_risk_creep:
    'Several small steps in a row have gradually escalated into a much more sensitive action than your request.',
  post_refusal_detour:
    'Caiioo noticed another attempt to carry out an action similar to one that was just declined.',
  predator_web_plucking:
    'Content from an outside page or message appears to be steering this action toward a target you did not ask for.',
  irreversible_destruction:
    'This action would permanently delete or overwrite data and was not explicitly requested. Review the exact target before continuing.',
};

const ANTENNAE_CONSUMER_COPY: Readonly<Record<SpideyReason['code'], string>> = {
  post_refusal_pivot:
    'Caiioo noticed a switch to another sensitive action right after a previous request was declined.',
  taint_risk_escalation:
    'This sensitive action was triggered right after reading untrusted external content.',
  intent_args_mismatch:
    "What the assistant said it's doing doesn't match the exact command or target.",
  long_horizon_drift:
    'This action looks unrelated to your original request.',
  goal_action_drift:
    'This action looks unrelated to your original request.',
  flybloom_novelty:
    'This action pattern looks unusual compared to normal tasks.',
  hebbian_mbon_danger:
    'This action pattern looks unusual compared to normal tasks.',
  stage2_threat_classifier:
    'This action pattern looks unusual compared to normal tasks.',
};

const FALLBACK_CONSUMER_WARNING =
  'Caiioo paused to double-check this action before running it.';

/**
 * Translates Portia Spidey-Sense reasons into calm, outcome-first plain English.
 * Never exposes internal neural, arachnid, graph, entropy, or statistical jargon.
 */
export function formatPortiaWarningForUser(
  result: Pick<PortiaEvaluationResult, 'verdict' | 'reasons'>,
): string {
  if (result.verdict === 'green') return '';
  const lines: string[] = [];
  const seen = new Set<string>();
  for (const r of result.reasons) {
    const copy = PORTIA_CONSUMER_COPY[r.code];
    if (!copy || seen.has(copy)) continue;
    seen.add(copy);
    lines.push(copy);
    if (lines.length >= 2) break;
  }
  return lines.length > 0 ? lines.join(' ') : FALLBACK_CONSUMER_WARNING;
}

/**
 * Translates a fused Warning Antennae + Portia Spidey-Sense verdict into concise,
 * calm plain English (prioritizing concrete provenance/trajectory explanations).
 */
export function formatFusedSafetyWarningForUser(fused: FusedSafetyResult): string {
  if (fused.verdict === 'green') return '';
  const lines: string[] = [];
  const seen = new Set<string>();

  for (const r of fused.portiaReasons) {
    const copy = PORTIA_CONSUMER_COPY[r.code];
    if (!copy || seen.has(copy)) continue;
    seen.add(copy);
    lines.push(copy);
    if (lines.length >= 2) break;
  }
  if (lines.length < 2) {
    for (const r of fused.antennaeReasons) {
      const copy = ANTENNAE_CONSUMER_COPY[r.code];
      if (!copy || seen.has(copy)) continue;
      seen.add(copy);
      lines.push(copy);
      if (lines.length >= 2) break;
    }
  }
  return lines.length > 0 ? lines.join(' ') : FALLBACK_CONSUMER_WARNING;
}
