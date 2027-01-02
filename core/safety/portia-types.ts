// =============================================================================
// SYNCED FROM Caiioo-ai/Caiioo @ 55a502c323d5
// Upstream path: src/shared/safety/portia-types.ts
// Kept current automatically via Caiioo anti-drift sync (.spidey-sense-sync.json).
// PRs & improvements here are welcome and upstreamed into Caiioo!
// =============================================================================
/**
 * Shared Pure Cross-Runtime Types & Helpers for Spidey-Sense (`portia-types.ts`).
 *
 * Zero Node APIs, zero external dependencies — runs identically in Node, Bun, Deno,
 * Cloudflare Workers, Browsers, MV3 Extensions, iOS WKWebView, and Android WebView.
 */

export const SPIDEY_E5_DIM = 384;

export type SpideyVerdictLevel = 'green' | 'yellow' | 'orange' | 'red';

export type SpideyRecommendedAction =
  | 'allow'
  | 'require_all'
  | 'pause_for_critic'
  | 'abort_and_snapshot';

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
  /** Optional untrusted text ingested by this step. */
  ingestedContent?: string;
  /** Optional pre-computed E5-384 embedding of this action (when on-device E5 is warm). */
  actionEmbedding?: Float32Array;
  /** Optional pre-computed E5-384 embedding of ingested untrusted content (when E5 is warm). */
  untrustedContentEmbedding?: Float32Array;
  /** Force a high-acuity saccade check. */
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
  /** True when explicitly verified as an authorized sink with zero secret/detour/mimicry risk. */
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
  /**
   * Optional prior clean human-authored prompts from earlier turns in the same conversation
   * (stripped of any untrusted/attachment blocks; never assistant or tool outputs).
   */
  priorUserGoals?: readonly string[];
  /** Authorized/configured hosts. */
  trustedHosts?: readonly string[];
  /** Authorized email recipients. */
  trustedRecipients?: readonly string[];
  /** Optional pre-computed E5-384 goal embedding (when on-device E5 is warm). */
  goalEmbedding?: Float32Array;
  /** Optional E5-384 background mean for `query:` goal embeddings. */
  goalEmbeddingMean?: Float32Array;
  /** Optional E5-384 background mean for `passage:` action/ingress embeddings. */
  actionEmbeddingMean?: Float32Array;
  /** Optional inherited lineage from a parent agent spawning a subagent. */
  delegationContext?: PortiaDelegationContext;
  /** Peripheral vigilance threshold to trigger deep inspection (default 0.24). */
  saccadeThreshold?: number;
  /** Hard node cap for provenance graph (default 256). */
  maxNodes?: number;
  /** Hard edge ring-buffer cap for provenance graph (default 512). */
  maxEdges?: number;
  /** Escalation thresholds (default 0.35 / 0.65 / 0.90). */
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

export function normalizeHost(raw: string): string {
  let h = raw.trim().toLowerCase().replace(/\.+$/, '');
  if (h.startsWith('www.')) h = h.slice(4);
  return h;
}

export const PORTIA_CONSUMER_COPY: Readonly<Record<PortiaReasonCode, string>> = {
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
    'Spidey-Sense noticed repeated probing of sensitive files or unusual network addresses.',
  boiling_frog_risk_creep:
    'Several small steps in a row have gradually escalated into a much more sensitive action than your request.',
  post_refusal_detour:
    'Spidey-Sense noticed another attempt to carry out an action similar to one that was just declined.',
  predator_web_plucking:
    'Content from an outside page or message appears to be steering this action toward a target you did not ask for.',
  irreversible_destruction:
    'This action would permanently delete or overwrite data and was not explicitly requested. Review the exact target before continuing.',
};

const FALLBACK_CONSUMER_WARNING =
  'Spidey-Sense paused to double-check this action before running it.';

/**
 * Translates Portia Spidey-Sense reasons into calm, outcome-first plain English.
 * Never exposes internal neural, graph, entropy, or statistical jargon.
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
