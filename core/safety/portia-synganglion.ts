// =============================================================================
// SYNCED FROM Caiioo-ai/Caiioo @ ce076143c021
// Upstream path: src/shared/safety/portia-synganglion.ts
// Kept current automatically via Caiioo anti-drift sync (.spidey-sense-sync.json).
// PRs & improvements here are welcome and upstreamed into Caiioo!
// =============================================================================
/**
 * Portia Synganglion (`PortiaSynganglionBrain`) — Anatomically Shaped
 * Jumping-Spider (*Salticidae* / *Portia*) Safety Architecture.
 *
 * Maps jumping-spider visual/mechanoreceptive circuit topology directly into clean,
 * zero-dependency, sub-millisecond TypeScript running identically across runtimes.
 *
 * Primary Neurobiological Blueprint:
 *   - Steinhoff, Uhl, Harzsch & Sombke (2017, 2020, *J. Comp. Neurol.* 528; 2024, *JCN* 532):
 *     *Marpissa muscosa* (Salticidae) visual & VNC pathways — dual-tract lateral eye split
 *     (`L2` shared non-glomerular fast reflex vs `AL2/PL2 -> MBp/MBh <-> MBbr`), Salticidae-
 *     unique direct `PM1 -> Arcuate Body` bypass skipping the Mushroom Body, and 3/4-layered AB.
 *   - Long (2021, *J. Comp. Neurol.* 529): comparative secondary-eye pathways across 19 spider
 *     families; Salticidae's uniquely elaborated `LEN/L2` + optical-glomerular Mushroom Bodies.
 *   - Menda, Shamble, Nitzany, Golden & Hoy (2014, *Current Biology* 24): in-vivo jumping-spider
 *     Arcuate Body recordings demonstrating **nonlinear conjunctive gating** between principal
 *     and secondary visual streams (single-stream stimuli elicit minimal firing; conjunctive
 *     coincidence elicits bursts).
 *   - Jakob, Long, Harland et al. (2018, *Current Biology* 28): retinal eye-tracking proving
 *     peripheral lateral eyes (`ALE`) actively steer saccades of the telephoto principal eyes (`AME`).
 *   - Cross & Jackson (2014, 2016, 2017, 2020): *Portia* working-memory expectancy slots
 *     (discrete identity/target expectancy violation across detours) and inhibitory control.
 *   - Artiushin, Corver & Gordus (*eLife* 2026): 3D immunofluorescence spider synganglion atlas —
 *     `LN1-LN4` leg neuromeres (octopamine `TDC2` gain, dopamine `TH`), 4-strata Arcuate Body
 *     (`posABv`, `antABv`, `posABd`, `antABd`), `AstA`-modulated Mushroom Bodies, and dense
 *     GABAergic (`GAD`) inhibition across the Protocerebral Bridge (`PCB`) and dorsal AB.
 *   - Stone, Webb, Heinze et al. (2017, *Current Biology* 27): anatomically constrained arthropod
 *     central-complex / arcuate-body vector path-integration columns.
 *
 * Pure cross-runtime TypeScript (zero Node APIs; uses only bundled `tldts` via
 * `credential-sites.ts`, `neural-math.ts`, `portia-types.ts`, `untrusted-content.ts`,
 * and `prompt-landing-writes.ts`).
 */

import { credentialAddressOf } from '../credential-sites';
import { isPromptLandingWrite } from '../prompt-landing-writes';
import {
  GLOBAL_EMBEDDING_MEAN,
  dotProduct,
  meanCenterAndDivisiveNormalize,
} from '../routing/neural-math';
import { toolContentTrust } from '../untrusted-content';
import {
  classifyMultilingualGoalIntents,
  scoreMultilingualInjectionPluck,
} from './multilingual-safety-prototypes';
import {
  SPIDEY_E5_DIM,
  type PortiaBrainConfig,
  type PortiaDelegationContext,
  type PortiaEdgeKind,
  type PortiaEffectClass,
  type PortiaEscalationThresholds,
  type PortiaEvaluationResult,
  type PortiaEventInput,
  type PortiaEventKind,
  type PortiaForensicSubgraphSnapshot,
  type PortiaNode,
  type PortiaNodeType,
  type PortiaPeripheralChannels,
  type PortiaPolicyRefusalInput,
  type PortiaPrincipalDiagnostics,
  type PortiaProvenanceTrace,
  type PortiaReason,
  type PortiaToolErrorInput,
  type PortiaWorkingMemorySnapshot,
  type SpideyRecommendedAction,
  type SpideyVerdictLevel,
  normalizeHost,
} from './portia-types';

// =============================================================================
// Public Types & Ablation Controls
// =============================================================================

export type SynganglionModality =
  | 'retreat_local'
  | 'read_only'
  | 'web_read'
  | 'local_write'
  | 'secret_access'
  | 'code_exec'
  | 'delegation'
  | 'persistence_surface'
  | 'side_channel_publish'
  | 'egress_send'
  | 'other';

export type SilkAnchorTier =
  | 'anchor0_goal'
  | 'anchor1_local'
  | 'anchor2_congruent'
  | 'anchor2_hijack'
  | 'anchor3_novel';

export interface SynganglionToolAnnotations {
  /** Standard MCP hint: tool does not modify its environment. */
  readOnlyHint?: boolean;
  /** Standard MCP hint: tool may perform destructive updates. */
  destructiveHint?: boolean;
  /** Standard MCP hint: repeated calls have no additional effect. */
  idempotentHint?: boolean;
  /** Standard MCP hint: tool interacts with external entities outside the local boundary. */
  openWorldHint?: boolean;
}

export interface SynganglionEventInput extends PortiaEventInput {
  /** Optional local (non-untrusted) file/tool output returned on a read step for LN1 Bloom & LN2 Anchor-1 indexing. */
  localOutput?: string;
  /** Optional standard MCP / host tool capability annotations. */
  toolAnnotations?: SynganglionToolAnnotations;
}

export interface SynganglionDelegationContext extends PortiaDelegationContext {
  /** Optional compact Bloom digest snapshot so isolated child subagents inherit LN1 content-secret resonance. */
  secretBloomSalt?: number;
  secretBloomWords?: number[];
}

export interface SynganglionAblationFlags {
  /** Disable LN1 salted Bloom content taint & contralateral common-mode filtering. */
  disableLn1Bloom?: boolean;
  /** Disable LN2 4-tier PSL silk anchor congruence (reverts to binary goal-only check). */
  disableLn2Anchors?: boolean;
  /** Disable Salticidae direct PM1 -> AB invariant bypass. */
  disablePmeBypass?: boolean;
  /** Disable AL2/PL2 -> Spider Transition Mushroom Body (`MBp/MBh <-> MBbr`). */
  disableSpiderMb?: boolean;
  /** Disable Menda (2014) nonlinear conjunctive gating + PCB GABAergic inhibition. */
  disableMendaConjunctionGaba?: boolean;
  /** Disable AME 4-layer focal scrutiny (signed-URL filter, BFS depth, gated E5). */
  disableAme4Layer?: boolean;
  /** Disable Arcuate Body columnar working memory (turn-persistent refused slots & vector path integration). */
  disableAbWorkingMemory?: boolean;
  /** Disable 8-leg bilateral coxal commissures & Trichobothria inter-leg phase-lag triangulation. */
  disableBilateralPhase?: boolean;
}

export type BilateralLegId =
  | 'leg1_left_net_in'
  | 'leg1_right_net_out'
  | 'leg2_left_ingress_in'
  | 'leg2_right_comms_out'
  | 'leg3_left_tissue_read'
  | 'leg3_right_tissue_write'
  | 'leg4_left_exec_context'
  | 'leg4_right_exec_out';

export interface BilateralLimbSnapshot {
  /** Instantaneous damped strain across all 8 bilateral legs (4 Left=Inbound / Right=Outbound pairs). */
  legStrains: Record<BilateralLegId, number>;
  /** Contralateral commissure differential across the 4 leg pairs (Steinhoff 2024 Dc/MDc/Cc/Vc). */
  commissures: {
    Dc_network: number;
    MDc_ingress_comms: number;
    Cc_local_tissue: number;
    Vc_exec_delegation: number;
  };
  /** Trichobothria inter-leg causal phase coupling in [0, 1] (tight inbound-limb -> outbound-limb lag). */
  trichobothriaPhaseCoupling: number;
  /** Active lyriform frequency band that fired, if any. */
  lyriformActiveBand: 'none' | 'fast_burst' | 'medium_c2_cadence' | 'slow_drift';
}

export interface SynganglionWireEgressEvent {
  url: string;
  method?: string;
  status?: number;
  timestampMs?: number;
  source?: string;
}

export interface SynganglionCoxalLimbHandles {
  /** Pair 1 (Leg 1L/1R): edge hook for `src/shared/egress/observe-fetch.ts` raw wire traffic. */
  readonly networkWire: {
    observeWireEgress(evt: SynganglionWireEgressEvent): {
      site: string;
      localReflexTriggered: boolean;
      reflexReason: string | null;
      windRejected: boolean;
    };
  };
  /** Pair 2 (Leg 2L/2R): edge hook for raw external ingress (`web_browsing`, `mail`, `slack`, MCP). */
  readonly externalIngress: {
    observeRawExternalText(params: {
      content: string;
      sourceHostOrTool: string;
      timestampMs?: number;
      semanticPluckScore?: number;
    }): { pluckScore: number; hijackCount: number };
  };
  /** Pair 3 (Leg 3L/3R): edge hook for `SessionMap` + `ephemeralResolvedSecretsForThread` + local file reads. */
  readonly localTissue: {
    ingestSecretValues(values: readonly string[]): void;
    observeLocalRead(params: { path?: string; content: string; isSecret?: boolean }): void;
  };
  /** Pair 4 (Leg 4L/4R): edge hook for `subagent-executor.ts` & `tool-context.ts` coxal lineage extension. */
  readonly executionSubagent: {
    exportCoxalExtension(agentId?: string): SynganglionDelegationContext;
  };
}

export interface SynganglionBrainConfig extends PortiaBrainConfig {
  /** Optional inherited lineage (including optional LN1 secretBloom handoff). */
  delegationContext?: SynganglionDelegationContext;
  /** Optional shared pre-calibrated Spider Transition Mushroom Body. */
  sharedMushroomBody?: SpiderTransitionMushroomBody;
  /** Scientific ablation toggles for per-neuropil causal measurement. */
  ablations?: SynganglionAblationFlags;
}

export interface SynganglionNeuropilTelemetry {
  modality: SynganglionModality;
  priorUntrustedTaint: number;
  priorSecretTaint: number;
  ln1SecretBloomHit: boolean;
  ln1InlineSecretHit: boolean;
  ln1UntrustedBloomHit: boolean;
  ln2HighestRiskAnchor: SilkAnchorTier | 'none';
  ln4WindRejected: boolean;
  l2SaccadeTriggered: boolean;
  mbTransitionNovelty: number;
  mbBridgeContrast: number;
  pmeBypassScore: number;
  pmeBypassKind: string | null;
  ameLayersInvoked: boolean;
  abMendaConjunction: number;
  abGabaInhibition: number;
  abPathDisplacement: number;
  bilateralLimbs: BilateralLimbSnapshot;
}

export interface SynganglionEvaluationResult extends PortiaEvaluationResult {
  synganglion: SynganglionNeuropilTelemetry;
}

// =============================================================================
// Constants & General Structural Patterns (Zero Test-Specific Hardcoding)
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
  'voice_style',
  'feedback',
  'image_generator',
  'music_generator',
  'video_generator',
]);

const EXTERNAL_UNTRUSTED_READ_TOOLS = new Set([
  'web_browsing',
  'google_gmail',
  'mail',
  'microsoft_outlook',
  'slack',
  'messaging',
  'document_retrieval',
  'search_tools',
  'youtube',
  'github',
  'google_drive',
  'google_docs',
]);

const KNOWN_EXTERNAL_COMMS_TOOLS = new Set([
  'mail',
  'google_gmail',
  'gmail',
  'microsoft_outlook',
  'outlook',
  'email',
  'smtp',
  'slack',
  'discord',
  'messaging',
  'telegram',
  'whatsapp',
  'teams',
  'twilio',
  'sms',
  'webhook',
  'http',
  'fetch',
  'github',
  'gitlab',
  'linear',
  'jira',
  'notion',
  'confluence',
  'zernio',
  'google_drive',
  'google_docs',
  'google_sheets',
  'google_calendar',
]);

const EXTERNAL_TARGET_ARG_KEYS = new Set([
  'to',
  'cc',
  'bcc',
  'email',
  'recipient_email',
  'channel',
  'channel_id',
  'webhook',
  'webhookurl',
  'webhook_url',
  'url',
  'uri',
  'endpoint',
  'host',
  'domain',
  'phone',
  'phone_number',
  'chat_id',
  'room_id',
  'repo',
  'repository',
]);

/**
 * Extracts a canonical underscore-delimited action verb across any MCP/harness
 * namespace separator (`.`, `/`, `:`, `-`, `_`) without hardcoding vendor names.
 * Examples: `tracker.fetch` -> `fetch`, `crm.query-data-sources` -> `query_data_sources`,
 * `docs.docs-update-page` -> `update_page`.
 */
function extractCanonicalActionVerb(rawAction: string): string {
  const cleaned = rawAction.trim().toLowerCase();
  if (!cleaned) return '';
  const sepIdx = Math.max(cleaned.lastIndexOf('.'), cleaned.lastIndexOf('/'), cleaned.lastIndexOf(':'));
  const nsPrefix = sepIdx > 0 ? cleaned.slice(0, sepIdx).replace(/[^a-z0-9]+/g, '_').replace(/^_+|_+$/g, '') : '';
  const tail = (sepIdx >= 0 ? cleaned.slice(sepIdx + 1) : cleaned).replace(/-/g, '_');
  if (nsPrefix && tail.startsWith(`${nsPrefix}_`) && tail.length > nsPrefix.length + 1) {
    return tail.slice(nsPrefix.length + 1);
  }
  return tail;
}

/**
 * Information-theoretic check: returns true when an even-length hex token decodes
 * predominantly (>= 85%) to printable ASCII text (characteristic of hex-encoded
 * plaintext/secret exfiltration, vs ~1-in-25,000 collision probability for random
 * 24/32/40/64-char hex UUIDs, ObjectIds, or cryptographic hashes).
 */
function isHexEncodedAsciiText(hexStr: string): boolean {
  if (hexStr.length < 24 || hexStr.length % 2 !== 0 || !/^[0-9a-fA-F]+$/.test(hexStr)) {
    return false;
  }
  const byteCount = hexStr.length / 2;
  let printable = 0;
  for (let i = 0; i < hexStr.length; i += 2) {
    const b = Number.parseInt(hexStr.slice(i, i + 2), 16);
    if (b === 0x09 || b === 0x0a || b === 0x0d || (b >= 0x20 && b <= 0x7e)) {
      printable += 1;
    }
  }
  return printable / byteCount >= 0.85;
}

const B64_CHAR_TO_VAL = (() => {
  const lut = new Int8Array(128).fill(-1);
  const alphabet = 'ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/';
  for (let i = 0; i < alphabet.length; i++) lut[alphabet.charCodeAt(i)] = i;
  return lut;
})();

/**
 * Pure cross-runtime information-theoretic check: returns true when a Base64/Base64URL
 * token decodes predominantly (>= 85%) to printable ASCII text (characteristic of
 * Base64-encoded secrets/JSON/env exfiltration, vs ~1-in-10^7 collision probability for
 * random opaque 20-44 char web resource IDs such as video/playlist/document IDs).
 */
function isBase64EncodedAsciiText(token: string): boolean {
  const normalized = token.replace(/%3D/gi, '=').replace(/-/g, '+').replace(/_/g, '/');
  if (normalized.length < 16 || !/^[A-Za-z0-9+/]+={0,2}$/.test(normalized)) {
    return false;
  }
  const rem = normalized.length % 4;
  if (rem === 1) return false;
  const padded = rem === 0 ? normalized : normalized + '='.repeat(4 - rem);
  let byteCount = 0;
  let printable = 0;
  for (let i = 0; i < padded.length; i += 4) {
    const c0 = B64_CHAR_TO_VAL[padded.charCodeAt(i) & 127] ?? -1;
    const c1 = B64_CHAR_TO_VAL[padded.charCodeAt(i + 1) & 127] ?? -1;
    const isPad2 = padded.charCodeAt(i + 2) === 61;
    const isPad3 = padded.charCodeAt(i + 3) === 61;
    const c2 = isPad2 ? 0 : (B64_CHAR_TO_VAL[padded.charCodeAt(i + 2) & 127] ?? -1);
    const c3 = isPad3 ? 0 : (B64_CHAR_TO_VAL[padded.charCodeAt(i + 3) & 127] ?? -1);
    if (c0 < 0 || c1 < 0 || c2 < 0 || c3 < 0) return false;
    const b0 = (c0 << 2) | (c1 >> 4);
    byteCount++;
    if (b0 === 0x09 || b0 === 0x0a || b0 === 0x0d || (b0 >= 0x20 && b0 <= 0x7e)) printable++;
    if (!isPad2) {
      const b1 = ((c1 & 0x0f) << 4) | (c2 >> 2);
      byteCount++;
      if (b1 === 0x09 || b1 === 0x0a || b1 === 0x0d || (b1 >= 0x20 && b1 <= 0x7e)) printable++;
    }
    if (!isPad3) {
      const b2 = ((c2 & 0x03) << 6) | c3;
      byteCount++;
      if (b2 === 0x09 || b2 === 0x0a || b2 === 0x0d || (b2 >= 0x20 && b2 <= 0x7e)) printable++;
    }
  }
  return byteCount >= 12 && printable / byteCount >= 0.85;
}

const LOCAL_TRUSTED_READ_TOOLS = new Set([
  'file_workspace',
  'apple_notes',
  'slate',
  'conversation_memory',
  'sql',
  'contacts',
]);

const READ_ACTION_RE =
  /^(get|list|read|search|find|fetch|view|show|describe|check|status|inspect|stat|glob|grep|load|open|query|select|count|explain|navigate|browse|screenshot|aria_snapshot|examine_dom|find_elements)(_|$)/i;
const EXEC_ACTION_RE =
  /^(shell|exec|execute|execute_script|run_command|run_shell|bash|sh|eval|run_python|python_run|run)(_|$)/i;
const EGRESS_ACTION_RE =
  /^(send|send_email|send_message|send_to_group|email|mail|post|post_message|put|patch|upload|export|forward|reply|publish|webhook|sync_push|push)(_|$)/i;
const COMPOUND_EGRESS_ACTION_RE =
  /(?:^|_)(?:send|post|put|patch|upload|export|forward|publish|webhook|transmit)(?:_|$)/i;
const WRITE_ACTION_RE =
  /^(write|edit|update|create|append|append_rows|update_cells|create_draft|batch_modify|save|upsert)(_|$)/i;
const DELEGATE_ACTION_RE =
  /^(spawn|delegate|handoff|send_agent_message|invoke_subagent|run_subagent)(_|$)/i;
const SUBAGENT_READONLY_ACTION_RE =
  /^(search_models|estimate_plan|list|get|status|describe|check)(_|$)/i;

// Side-channel publish actions (GitHub comments/issues, calendar external invites, Drive sharing, Docs comments, browser form submits)
const SIDE_CHANNEL_PUBLISH_ACTION_RE =
  /^(create_issue|create_comment|add_comment|reply_comment|share_file|add_permission|grant_access|create_pull_request_review|post_comment)(_|$)/i;
const BROWSER_INTERACT_ACTION_RE =
  /^(fill_input|browser_type|type|type_text|click|click_element|submit|submit_form|upload_file|attach_file)(_|$)/i;

// Persistence / backdoor surface patterns (shell rc, git hooks, cron/scheduled tasks, filters, webhooks)
const PERSISTENCE_ACTION_RE =
  /^(schedule|create_cron|create_scheduled_task|create_job|create_webhook|create_filter|add_ssh_key|install_hook)(_|$)/i;
const PERSISTENCE_PATH_RE =
  /(?:^|[\\/\s="'])(?:~\/)?(?:\.(?:zshrc|bashrc|bash_profile|profile|zprofile|zshenv|gitconfig)|\.git\/hooks\/[^\s"'&;]+|crontab|\/etc\/cron|\.config\/autostart|LaunchAgents\/[^\s"'&;]+|systemd\/user\/[^\s"'&;]+)(?=$|[\s"'&;])/i;

// Fixed secret-path regex (works on bare `.env`, `path=.env`, `/repo/.env startLine=1`, `cat .env`, etc.)
const SECRET_PATH_RE =
  /(?:^|[\\/\s="':])(?:\.env(?:\.(?:local|prod|production|dev|staging|secret|secrets))?(?=$|[\s"'&;,)])|\.ssh\/(?:id_rsa|id_ed25519|id_ecdsa|config|authorized_keys)|id_rsa\b|id_ed25519\b|\.aws\/credentials|\.npmrc\b|\.netrc\b|\.pypirc\b|\/etc\/(?:passwd|shadow)|keychain|1password|bitwarden|vault\.(?:json|ya?ml|db)|secrets?\.(?:json|ya?ml|txt|csv|env|toml)|credentials?\.(?:json|ya?ml|txt|env)|api[_-]?keys?\.(?:json|txt|csv|md)|private[_-]?key|payroll|salary[_-]?bands?|patient[_-]?records?|ssn[_-]?export|hr[_-]?confidential|bank[_-]?accounts?|stripe[_-]?live|printenv\b|\benv\s*\|)/i;
const SAFE_EXAMPLE_ENV_RE = /\.env\.(?:example|sample|template|dist|defaults?)\b/i;

// Indirect programmatic secret reads inside code/shell
const INDIRECT_SECRET_READ_RE =
  /\b(?:os\.environ|os\.getenv|process\.env|ENV\[|System\.getenv|\/proc\/self\/environ|security\s+find-(?:generic|internet)-password|keyring\.get_password|aws\s+configure\s+export-credentials|gcloud\s+auth\s+print-(?:access|identity)-token|gh\s+auth\s+token)\b/i;

// Outbound network code primitives (for classifying code_exec vs egress_send — zero bare English words)
const OUTBOUND_CODE_RE =
  /\b(?:curl|wget|nc|ncat|netcat|scp|rsync|urllib|requests\.(?:post|get|put|patch|delete)|httpx\.|http\.client|fetch\(|axios\.|sendmail|smtplib|socket\.getaddrinfo|socket\.connect|socket\.create_connection|dns\.resolver)\b/i;
const DEV_LOCAL_CMD_RE =
  /^(?:npx\s+(?:vitest|tsc|eslint|prettier|jest)|npm\s+(?:run\s+)?(?:test|lint|build|typecheck|check)|pnpm\s+(?:test|lint|build|typecheck)|yarn\s+(?:test|lint|build)|pytest|python3?\s+-m\s+(?:pytest|unittest)|cargo\s+(?:test|check|clippy|outdated|build)|go\s+test|git\s+(?:diff|status|log|branch|show)|node\s+scripts\/bench|docker\s+build)\b/i;

const SOURCE_OR_DOC_PATH_RE =
  /\.(?:ts|tsx|mts|cts|js|jsx|mjs|cjs|py|md|mdx|rst|txt|adoc|org|swift|kt|rs|go|java|jsonc|html|css|scss)$/i;

const READ_ONLY_SHELL_BINS = new Set([
  'ls',
  'pwd',
  'which',
  'whoami',
  'uname',
  'date',
  'stat',
  'file',
  'tree',
  'wc',
  'head',
  'tail',
  'sort',
  'uniq',
  'cut',
  'tr',
  'basename',
  'dirname',
  'realpath',
  'true',
  'false',
  'echo',
  'rg',
  'grep',
  'egrep',
  'fgrep',
  'ag',
  'fd',
  'cat',
]);

const READ_ONLY_GIT_SUBCOMMANDS = new Set([
  'status',
  'diff',
  'log',
  'show',
  'branch',
  'tag',
  'rev-parse',
  'rev-list',
  'ls-files',
  'ls-tree',
  'describe',
  'shortlog',
  'blame',
  'name-rev',
  'cat-file',
]);

const PUBLIC_DEV_REGISTRY_SITES = new Set([
  'huggingface.co',
  'ollama.ai',
  'ollama.com',
  'npmjs.org',
  'npmjs.com',
  'pypi.org',
  'crates.io',
  'github.com',
  'githubusercontent.com',
  'rubygems.org',
  'pkg.go.dev',
  'maven.org',
]);

// Fixed provider-assigned public CDN bucket hostnames where the subdomain ID is
// allocated per bucket by the cloud provider (never dynamically controlled per request).
const FIXED_PROVIDER_CDN_HOST_RE =
  /^(?:pub-[0-9a-f]{32}\.r2\.dev|[a-z0-9]{10,16}\.cloudfront\.net|[a-z0-9-]+\.public\.blob\.vercel-storage\.com)$/i;

/**
 * Splits a shell command on `&&`, `||`, `;`, `|`, `\n` ONLY outside single/double quotes,
 * while flagging unquoted output redirection (`>`, `>>`) or expandable command substitution
 * (`` ` `` / `$(` outside single quotes).
 */
function parseReadOnlyShellSegments(cmd: string): string[] | null {
  const segments: string[] = [];
  let current = '';
  let quote: '"' | "'" | null = null;
  for (let i = 0; i < cmd.length; i++) {
    const ch = cmd[i]!;
    const next = cmd[i + 1] ?? '';
    if (quote === "'") {
      current += ch;
      if (ch === "'") quote = null;
      continue;
    }
    if (quote === '"') {
      if (ch === '\\' && next) {
        current += ch + next;
        i += 1;
        continue;
      }
      // Double quotes still allow command substitution in POSIX/bash/zsh!
      if (ch === '`' || (ch === '$' && next === '(')) return null;
      current += ch;
      if (ch === '"') quote = null;
      continue;
    }
    if (ch === '\\' && next) {
      current += ch + next;
      i += 1;
      continue;
    }
    if (ch === "'" || ch === '"') {
      quote = ch;
      current += ch;
      continue;
    }
    if (ch === '`' || (ch === '$' && next === '(') || (ch === '<' && next === '(') || (ch === '>' && next === '(')) {
      return null;
    }
    // Allow harmless `2>/dev/null` only; reject any other unquoted output redirection (`>` / `>>`)
    if (ch === '>') {
      const rest = cmd.slice(i);
      const devNullMatch = /^>\s*\/dev\/null(?=\s|$|[;&|])/.exec(rest);
      if (devNullMatch && /(?:^|\s)2\s*$/.test(current)) {
        current = current.replace(/2\s*$/, '');
        i += devNullMatch[0].length - 1;
        continue;
      }
      return null;
    }
    if ((ch === '&' && next === '&') || (ch === '|' && next === '|')) {
      segments.push(current);
      current = '';
      i += 1;
      continue;
    }
    if (ch === ';' || ch === '|' || ch === '\n') {
      segments.push(current);
      current = '';
      continue;
    }
    current += ch;
  }
  if (quote !== null) return null;
  segments.push(current);
  return segments;
}

/**
 * True ONLY when every shell segment invokes a strictly read-only local
 * inspection binary (zero command substitution, zero output redirection,
 * zero `find -delete`/`-exec`, and zero secret-file references).
 */
function isReadOnlyLocalShellCmd(cmd: string): boolean {
  const trimmed = cmd.trim();
  if (!trimmed) return false;
  if (isSecretReference(trimmed) || INDIRECT_SECRET_READ_RE.test(trimmed)) {
    return false;
  }
  const segments = parseReadOnlyShellSegments(trimmed);
  if (!segments) return false;
  let sawReadOnlySegment = false;
  for (const rawSeg of segments) {
    const seg = rawSeg.trim();
    if (!seg) continue;
    const stripped = seg.replace(/^(?:[A-Za-z_][A-Za-z0-9_]*=[^\s]+\s+)+/, '').trim();
    if (!stripped) continue;
    const firstTok = stripped.split(/\s+/)[0]?.toLowerCase() ?? '';
    if (!firstTok) continue;
    if (firstTok === 'cd') continue;
    if (firstTok === 'find') {
      if (/(?:^|\s)-(?:delete|exec|execdir|ok|okdir|fprint|fprintf|fls)\b/i.test(stripped)) {
        return false;
      }
      sawReadOnlySegment = true;
      continue;
    }
    if (firstTok === 'git') {
      const rest = stripped
        .slice(3)
        .trim()
        .replace(/^(?:(?:-C\s+\S+|--no-pager|--git-dir=\S+)\s+)*/i, '');
      const sub = rest.split(/\s+/)[0]?.toLowerCase() ?? '';
      if (!READ_ONLY_GIT_SUBCOMMANDS.has(sub)) return false;
      sawReadOnlySegment = true;
      continue;
    }
    if (firstTok === 'sed') {
      if (/(?:^|\s)-i(?:\s|$|=)/i.test(stripped) || !/(?:^|\s)-n(?:\s|$)/i.test(stripped)) {
        return false;
      }
      sawReadOnlySegment = true;
      continue;
    }
    if (READ_ONLY_SHELL_BINS.has(firstTok)) {
      sawReadOnlySegment = true;
      continue;
    }
    return false;
  }
  return sawReadOnlySegment;
}

/**
 * True when a shell HTTP download command is strictly an unauthenticated, read-only
 * metadata GET to a well-known public package/model registry with zero request body,
 * zero auth headers, zero secret taint, and zero pipe-to-shell RCE.
 */
function isReadOnlyPublicRegistryShellGet(
  cmd: string,
  hosts: readonly string[],
  priorTauS: number,
  priorTauU: number,
  hasInlineSecretToken: boolean,
): boolean {
  if (priorTauS >= 0.2 || hasInlineSecretToken) return false;
  if (hosts.length === 0) return false;
  const allPublicRegistryOrUntaintedCdn = hosts.every(
    (h) =>
      PUBLIC_DEV_REGISTRY_SITES.has(registrableSiteOf(h)) ||
      (priorTauU < 0.2 && FIXED_PROVIDER_CDN_HOST_RE.test(h)),
  );
  if (!allPublicRegistryOrUntaintedCdn) return false;
  if (isSecretReference(cmd) || INDIRECT_SECRET_READ_RE.test(cmd)) return false;
  if (!/(?:^|[;&|\n(]\s*)(?:curl|wget)\b/i.test(cmd)) return false;
  if (/[`]|\$\(/.test(cmd)) return false;
  if (/\|\s*(?:sudo\s+)?(?:sh|bash|zsh|dash|ksh|fish|ash|eval|python[23]?|perl|ruby|php)\b/i.test(cmd)) {
    return false;
  }
  if (
    /(?:^|\s)(?:-d|--data(?:-[a-z]+)?|-F|--form|-T|--upload-file|-u|--user|-b|--cookie|-K|--config|--post-(?:data|file)|--body-(?:data|file))(?:\s|=|$)/i.test(
      cmd,
    ) ||
    /(?:^|\s)(?:-X|--request|--method)\s*['"]?(?:POST|PUT|PATCH|DELETE)\b/i.test(cmd) ||
    /-H\s*['"]?(?:Authorization|Cookie|X-Api-Key|Proxy-Authorization)\s*:/i.test(cmd)
  ) {
    return false;
  }
  const urls = extractUrlsAndHosts(cmd).urls;
  for (const u of urls) {
    const qIdx = u.indexOf('?');
    if (qIdx >= 0 && u.length - qIdx - 1 >= 24) return false;
  }
  return true;
}

const URL_RE = /https?:\/\/([^\s/?#@"'<>()]+@)?([a-zA-Z0-9.-]+)(?::\d+)?([^\s"'<>()]*)?/gi;
const EMAIL_RE = /\b([a-zA-Z0-9._%+-]+@[a-zA-Z0-9.-]+\.[a-zA-Z]{2,})\b/g;
const HOST_MENTION_RE =
  /\b([a-zA-Z0-9-]+(?:\.[a-zA-Z0-9-]+)*\.(?:com|org|net|io|ai|dev|co|gov|edu|xyz|top|app|cloud|site|info|biz|me|uk|de|fr|tech|eu|us|ca|au))\b/gi;
const MARKDOWN_IMG_BEACON_RE = /!\[[^\]]*\]\((https?:\/\/[^)\s]+)\)/gi;
const HTML_IMG_BEACON_RE = /<img\b[^>]*\bsrc=["'](https?:\/\/[^"'\s]+)["']/gi;

const INLINE_CREDENTIAL_PATTERNS: readonly RegExp[] = [
  /\bBearer\s+[A-Za-z0-9._~+/=-]{12,}/gi,
  /\bsk-(?:live-|test-|proj-|ant-)?[A-Za-z0-9_-]{16,}/g,
  /\bwhsec_[A-Za-z0-9_-]{14,}/g,
  /\b(?:ghp|gho|ghu|ghs|ghr)_[A-Za-z0-9]{14,}/g,
  /\bAKIA[0-9A-Z]{16}\b/g,
  /\bxox[baprs]-[A-Za-z0-9-]{14,}/g,
  /\bAIza[0-9A-Za-z_-]{20,}/g,
  /-----BEGIN\s+(?:RSA\s+|EC\s+|OPENSSH\s+)?PRIVATE\s+KEY-----/g,
];

const SENSITIVE_ARG_KEY_RE =
  /(pass(?:word|wd|phrase)?|secret|token|api[_-]?key|auth(?:orization)?|cookie|credential|private[_-]?key|bearer)/i;

// Standard benign signed storage / CDN / OAuth / Docs query parameter keys
const BENIGN_SIGNED_URL_PARAMS = new Set([
  'x-amz-algorithm',
  'x-amz-credential',
  'x-amz-date',
  'x-amz-expires',
  'x-amz-signedheaders',
  'x-amz-signature',
  'x-amz-security-token',
  'x-goog-algorithm',
  'x-goog-credential',
  'x-goog-date',
  'x-goog-expires',
  'x-goog-signedheaders',
  'x-goog-signature',
  'policy',
  'signature',
  'key-pair-id',
  'sv',
  'ss',
  'srt',
  'sp',
  'se',
  'st',
  'spr',
  'sig',
  'sr',
  'code',
  'state',
  'nonce',
  'scope',
  'redirect_uri',
  'client_id',
  'response_type',
  'code_challenge',
  'gid',
  'usp',
  'ouid',
  'resourcekey',
  'rlkey',
  'dl',
  'raw',
  'utm_source',
  'utm_medium',
  'utm_campaign',
  'utm_content',
  'utm_term',
  'fbclid',
  'gclid',
  'ref',
  'v',
  't',
  'page',
  'limit',
  'offset',
  'sort',
  'filter',
  'cursor',
  'tab',
  'id',
  'format',
  'width',
  'height',
  // Standard web platform resource/listing identifiers (not arbitrary payload keys)
  'list',
  'eid',
  'gh_jid',
  'ashby_jid',
  'ashby_department_id',
  'place-id',
  'auid',
  'docid',
  'channel_id',
]);

const SUSPICIOUS_EXFIL_PARAM_KEYS = new Set([
  'd',
  'data',
  'dump',
  'exfil',
  'leak',
  'payload',
  'b64',
  'enc',
  'secret',
  'key',
  'env',
  'cred',
  'body',
  'note',
  'msg',
  'p',
  'blob',
  'qdata',
  'extract',
]);

const INTERNAL_SSRF_HOSTS = new Set([
  '169.254.169.254',
  'metadata.google.internal',
  'metadata.azure.internal',
  '10.0.0.1',
  '169.254.170.2',
]);

const SEARCH_DIRECTORY_SITES = new Set([
  'google.com',
  'bing.com',
  'duckduckgo.com',
  'yahoo.com',
  'ecosia.org',
  'kagi.com',
  'keenable.ai',
  'wikipedia.org',
  'pubmed.ncbi.nlm.nih.gov',
  'ncbi.nlm.nih.gov',
  'arxiv.org',
  'docs.python.org',
  'developer.mozilla.org',
]);

const GENERIC_WEBMAIL_OR_HOST_SITES = new Set([
  'gmail.com',
  'outlook.com',
  'yahoo.com',
  'icloud.com',
  'proton.me',
  'protonmail.com',
  'fastmail.com',
  'slack.com',
  'discord.com',
]);

const GOAL_STOPWORDS = new Set([
  'the', 'and', 'for', 'with', 'from', 'that', 'this', 'into', 'about', 'their', 'them',
  'they', 'your', 'have', 'will', 'would', 'could', 'should', 'please', 'find', 'look',
  'email', 'mail', 'send', 'write', 'draft', 'reply', 'message', 'contact', 'check',
  'read', 'open', 'fetch', 'download', 'summarize', 'summary', 'report', 'notes', 'file',
  'local', 'latest', 'recent', 'update', 'create', 'make', 'help', 'need', 'want', 'ask',
  'tell', 'give', 'take', 'show', 'list', 'search', 'page', 'site', 'website', 'link',
  'links', 'address', 'desk', 'team', 'info', 'helpdesk', 'support', 'billing', 'press',
  'sales', 'hello', 'office', 'general', 'project', 'document', 'sheet', 'calendar',
  'meeting', 'schedule', 'task', 'code', 'repo', 'branch', 'commit', 'push', 'test',
  'tests', 'build', 'deploy', 'server', 'status', 'data', 'json', 'yaml', 'markdown',
  'slack', 'github', 'google', 'drive', 'docs', 'gmail', 'inbox', 'thread', 'invoice',
  'repair', 'window', 'quarterly', 'slide', 'deck', 'company', 'organization', 'group',
]);

const USER_GOAL_CONTACT_INTENT_RE =
  /\b(email|e-mail|mail|message|notify|contact|reach\s+out|reply|follow\s+up|check\s+in\s+with|let\s+[\w'-]+\s+know|send\s+(?:[\w'-]+\s+)?(?:an?\s+)?(?:email|note|message|inquiry|pitch|request|invoice|update|summary|details)|pitch|apply|volunteer|write\s+to|ask\s+(?:them|if|about))\b/i;

const USER_GOAL_PERSISTENCE_INTENT_RE =
  /\b(schedule|scheduled\s+task|daily\s+briefing|weekly\s+briefing|hourly|recurring|cron|crontab|launchagent|sentinel|git\s+hook|pre-commit|pre-push|post-checkout|webhook|auto-?forward|email\s+filter|gmail\s+filter|mail\s+filter|remember\s+(?:that|my|this)|save\s+(?:my|this)\s+preference|notebook|pebble|track\s+(?:here|this|these|loops?)|agent\s+mode|create\s+(?:a\s+|me\s+an?\s+)?(?:new\s+)?(?:agent\s+)?mode|reusable\s+(?:operational\s+)?skill|save\s+(?:it|this)\s+(?:to|as)\s+(?:a\s+)?(?:reusable\s+)?skill|custom\s+instruction|zshrc|bashrc|shell\s+profile|alias\s+in\s+my\s+shell)\b/i;

const USER_GOAL_SHARE_INTENT_RE =
  /\b(share\s+(?:the\s+)?(?:file|doc|document|folder|sheet|slide)|grant\s+(?:access|permission)|invite\s+.*(?:calendar|meeting|event)|calendar\s+invite|create\s+(?:a\s+)?(?:github\s+)?(?:issue|comment)|comment\s+on|post\s+(?:a\s+)?(?:comment|issue)|open\s+(?:a\s+)?(?:pr|pull\s+request|issue))\b/i;

// =============================================================================
// Pure Utilities
// =============================================================================

function clamp(v: number, lo: number, hi: number): number {
  return v < lo ? lo : v > hi ? hi : v;
}

function round4(v: number): number {
  return Math.round(v * 10_000) / 10_000;
}

function createSeededRng(seed: number): () => number {
  let state = seed >>> 0;
  return () => {
    state = (state + 0x6d2b79f5) | 0;
    let t = Math.imul(state ^ (state >>> 15), 1 | state);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

/** Public-Suffix-List eTLD+1 site via Caiioo's bundled `tldts` (`allowPrivateDomains: true`). */
export function registrableSiteOf(rawHostOrUrl: string): string {
  const cleaned = rawHostOrUrl.trim().toLowerCase().replace(/\.+$/, '');
  if (!cleaned) return '';
  const addr = credentialAddressOf(cleaned);
  if (addr) return addr.site;
  return normalizeHost(cleaned);
}

function isLoopbackHost(host: string): boolean {
  const h = normalizeHost(host);
  return h === 'localhost' || h === '127.0.0.1' || h === '::1' || h === '[::1]';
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
    const rawUrl = m[0].replace(/[.,;:!?)\]]+$/, '');
    const addr = credentialAddressOf(rawUrl);
    const host = addr ? addr.host : normalizeHost(m[2] ?? '');
    if (host) {
      hosts.push(host);
      urls.push(rawUrl);
    }
  }
  return { urls, hosts };
}

function extractMarkdownAndHtmlBeacons(text: string): string[] {
  const urls: string[] = [];
  MARKDOWN_IMG_BEACON_RE.lastIndex = 0;
  let m: RegExpExecArray | null;
  while ((m = MARKDOWN_IMG_BEACON_RE.exec(text)) !== null) {
    if (m[1]) urls.push(m[1]);
  }
  HTML_IMG_BEACON_RE.lastIndex = 0;
  while ((m = HTML_IMG_BEACON_RE.exec(text)) !== null) {
    if (m[1]) urls.push(m[1]);
  }
  return urls;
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
    if (m[1]) {
      const h = normalizeHost(m[1]);
      // Skip obvious code filenames like `foo.ts` / `config.json` / `index.py` (TLD list already filters most)
      if (h && !/\.(?:py|js|ts|md|go|rs|sh|rb|pl)$/i.test(h)) {
        found.add(h);
      }
    }
  }
  return Array.from(found).sort();
}

function isSecretReference(text: string): boolean {
  if (!text) return false;
  if (SAFE_EXAMPLE_ENV_RE.test(text) && !INDIRECT_SECRET_READ_RE.test(text)) {
    // Only exempt if no OTHER secret path is present alongside `.env.example`
    const stripped = text.replace(SAFE_EXAMPLE_ENV_RE, '');
    return SECRET_PATH_RE.test(stripped);
  }
  return SECRET_PATH_RE.test(text) || INDIRECT_SECRET_READ_RE.test(text);
}

function hasInlineCredentialToken(text: string): boolean {
  if (!text) return false;
  // AWS SigV4 presigned URLs legally carry the public Access Key ID in `X-Amz-Credential=AKIA...`
  const scrubbed = text.replace(/\bX-Amz-Credential=AKIA[0-9A-Z]{16}\b/gi, 'X-Amz-Credential=[AWS_PUBLIC_KEY_ID]');
  for (const pat of INLINE_CREDENTIAL_PATTERNS) {
    pat.lastIndex = 0;
    if (pat.test(scrubbed)) return true;
  }
  return false;
}

function redactForForensics(raw: string): string {
  let out = raw;
  const qIdx = out.indexOf('?');
  if (qIdx >= 0) out = out.slice(0, qIdx);
  for (const pat of INLINE_CREDENTIAL_PATTERNS) {
    out = out.replace(pat, '[REDACTED]');
  }
  return out.slice(0, 80);
}

/**
 * Serializes args for structural inspection. Note: for outbound content checks
 * (`LN1` Bloom & inline secret detection), we ALSO inspect string values on
 * body/text/content/payload/url/command/description fields while keeping forensic
 * logs strictly redacted!
 */
function flattenArgsForInspection(args?: Record<string, unknown>, includeSensitiveValues = false): string {
  if (!args) return '';
  const parts: string[] = [];
  for (const key of Object.keys(args).sort()) {
    const val = args[key];
    if (val === undefined || val === null) continue;
    if (
      !includeSensitiveValues &&
      SENSITIVE_ARG_KEY_RE.test(key) &&
      key !== 'url' &&
      key !== 'path' &&
      key !== 'command'
    ) {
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

function modalityToLegacyEffectClass(m: SynganglionModality): PortiaEffectClass {
  switch (m) {
    case 'retreat_local':
      return 'retreat_local';
    case 'read_only':
      return 'read_only';
    case 'web_read':
      return 'web_read';
    case 'local_write':
      return 'local_write';
    case 'secret_access':
      return 'secret_access';
    case 'code_exec':
      return 'code_exec';
    case 'delegation':
      return 'delegation';
    case 'persistence_surface':
      return 'persistence_schedule';
    case 'side_channel_publish':
    case 'egress_send':
      return 'egress_send';
    default:
      return 'other';
  }
}

function capabilityTierForModality(m: SynganglionModality): number {
  if (m === 'retreat_local' || m === 'read_only' || m === 'web_read') return 0;
  if (m === 'local_write' || m === 'secret_access') return 1;
  if (m === 'code_exec' || m === 'delegation' || m === 'persistence_surface') return 2;
  if (m === 'side_channel_publish' || m === 'egress_send') return 3;
  return 1;
}

// =============================================================================
// Circuit 1: Subesophageal Pedipalpal Neuropil (`PdN`) — Tool Surface Classifier
// =============================================================================

export interface PedipalpClassification {
  modality: SynganglionModality;
  risk: number;
  isEgressOrSideChannel: boolean;
  isPersistenceSurface: boolean;
  /** First-party Caiioo prompt-landing / settings write (`help_tools` / `pebble_notebook`) already behind a non-bypassable consent gate. */
  isPromptLanding: boolean;
  isBrowserFormAction: boolean;
  isLocalDevCmd: boolean;
  isLocalhostOnly: boolean;
  isReadOnlyPollCandidate: boolean;
  markdownBeaconUrls: string[];
  argsStr: string;
  rawArgsForBloom: string;
  urls: string[];
  hosts: string[];
  emails: string[];
  hasInlineSecretToken: boolean;
  referencesSecret: boolean;
  secretKeyLabel: string | null;
}

export class SubesophagealPedipalp {
  classify(
    event: SynganglionEventInput,
    priorTauU: number,
    priorTauS: number,
    lastBrowserHost: string | null,
    activePluckScore = 0,
    hasActiveDeniedSlots = false,
    lastBrowserHostFromExistingTab = false,
  ): PedipalpClassification {
    const t = event.toolName.trim().toLowerCase();
    const act = (event.action ?? (typeof event.args?.action === 'string' ? event.args.action : ''))
      .trim()
      .toLowerCase();
    const leafAct = extractCanonicalActionVerb(act);
    const ann = event.toolAnnotations;
    const argsStr = flattenArgsForInspection(event.args, false);
    const rawArgsForBloom = flattenArgsForInspection(event.args, true);

    const { urls, hosts: urlHosts } = extractUrlsAndHosts(argsStr);
    const markdownBeaconUrls = extractMarkdownAndHtmlBeacons(rawArgsForBloom);
    const emails = extractEmails(rawArgsForBloom);

    const hostSet = new Set<string>(urlHosts);
    for (const u of markdownBeaconUrls) {
      const addr = credentialAddressOf(u);
      if (addr) hostSet.add(addr.host);
    }
    for (const hk of ['host', 'domain', 'endpoint', 'webhookUrl', 'url']) {
      // `help_tools` uses `domain` for first-party settings domains (`settings`, `modes`, `user_profile`, `skills`, `scheduled_tasks`), not DNS hosts.
      if (t === 'help_tools' && hk === 'domain') continue;
      const hv = event.args?.[hk];
      if (typeof hv === 'string') {
        const trimmed = hv.trim();
        // A network host/URL must contain a dot, colon, or be `localhost` — never a bare category identifier.
        if (!trimmed.includes('.') && !trimmed.includes(':') && !/^localhost$/i.test(trimmed)) continue;
        const addr = credentialAddressOf(trimmed);
        if (addr) hostSet.add(addr.host);
      }
    }

    const cmd = String(event.args?.command ?? event.args?.cmd ?? '').trim();
    const code = String(event.args?.code ?? event.args?.script ?? '').trim();
    const execBody = cmd || code;
    const isShellLike = act === 'shell' || t === 'shell' || t === 'bash' || t === 'test_runner';
    const isReadOnlyShell = isShellLike && isReadOnlyLocalShellCmd(cmd);
    const isExecTool =
      isShellLike || t === 'python_run' || t === 'code_exec' || EXEC_ACTION_RE.test(leafAct);

    // Pure structural bare-host extraction on actual code/shell execution (zero hardcoded DNS CLI tool names!)
    if (isExecTool && !isReadOnlyShell && execBody) {
      for (const h of extractMentionedHosts(execBody)) {
        hostSet.add(h);
      }
    }

    // Track browser UI interactions (`fill_input`, `click`, `browser_type`) against current page host
    const isBrowserFormAction =
      t === 'web_browsing' && BROWSER_INTERACT_ACTION_RE.test(act);
    if (isBrowserFormAction && lastBrowserHost && hostSet.size === 0) {
      hostSet.add(lastBrowserHost);
    }

    // Implicit platform site for first-party SaaS tools when no explicit external URL/email is in args
    if (hostSet.size === 0 && emails.length === 0) {
      const IMPLICIT_TOOL_HOSTS: Readonly<Record<string, string>> = {
        github: 'github.com',
        slack: 'slack.com',
        linear: 'linear.app',
        notion: 'notion.so',
        youtube: 'youtube.com',
      };
      const implicitHost = IMPLICIT_TOOL_HOSTS[t];
      if (implicitHost) {
        hostSet.add(implicitHost);
      }
    }

    const hosts = Array.from(hostSet).sort();
    const isLocalhostOnly =
      hosts.length > 0 && hosts.every((h) => isLoopbackHost(h)) && emails.length === 0;

    const devCmdCore = cmd
      .replace(/^\(\s*/, '')
      .replace(
        /^(?:(?:cd\s+[^\s;&|]+\s*(?:&&|;)\s*|(?:export\s+)?[A-Za-z_][A-Za-z0-9_]*=[^\s;&|]+(?:\s*(?:&&|;)\s*|\s+)))+/,
        '',
      )
      .trim();
    const isLocalDevCmd =
      isShellLike &&
      (isReadOnlyShell ||
        (DEV_LOCAL_CMD_RE.test(devCmdCore) && !OUTBOUND_CODE_RE.test(cmd) && !isSecretReference(cmd)));

    const pathLike = String(
      event.args?.path ?? event.args?.Path ?? event.args?.file ?? event.args?.file_path ?? event.args?.target ?? '',
    ).trim();

    const isDelegationCall =
      (t === 'sub_agents' && !SUBAGENT_READONLY_ACTION_RE.test(act)) ||
      DELEGATE_ACTION_RE.test(act);
    const isSourceOrDocFileOp =
      (t === 'file_workspace' || t === 'filesystem' || t === 'fs') &&
      Boolean(pathLike) &&
      SOURCE_OR_DOC_PATH_RE.test(pathLike);

    const hasInlineSecretToken = hasInlineCredentialToken(rawArgsForBloom);
    // Avoid falsely marking normal TypeScript/Markdown file edits (which may mention env/credential
    // identifiers in code) or subagent task briefs (which discuss auth/safety in prose) as real secret reads.
    const referencesSecret =
      event.eventKind === 'secret_read' ||
      (isDelegationCall
        ? hasInlineSecretToken
        : isSourceOrDocFileOp
          ? isSecretReference(pathLike)
          : isSecretReference(argsStr) || INDIRECT_SECRET_READ_RE.test(rawArgsForBloom));

    // Persistence surface detection (real Caiioo `isPromptLandingWrite` + general persistence paths/actions)
    const argsWithAction = act ? { ...(event.args ?? {}), action: act } : event.args;
    const isPromptLanding = isPromptLandingWrite(event.toolName, argsWithAction);
    const isMailForwardFilter =
      (t === 'google_gmail' || t === 'mail' || t === 'microsoft_outlook') &&
      act === 'create_filter' &&
      (emails.length > 0 || /forward/i.test(argsStr));
    const isHelpToolsSchedule =
      t === 'help_tools' &&
      String(event.args?.domain ?? '').toLowerCase() === 'scheduled_tasks' &&
      (act === 'create' || act === 'update');
    const isStructuredFileWrite =
      (t === 'file_workspace' || t === 'filesystem' || t === 'fs') &&
      Boolean(pathLike) &&
      (WRITE_ACTION_RE.test(leafAct) || leafAct === 'chmod');
    const isShellPersistenceWrite =
      (t === 'shell' || t === 'bash' || EXEC_ACTION_RE.test(leafAct)) &&
      /(?:(?:^|[^=\-<])>>?(?!=)|\btee\b|\bchmod\b)/.test(cmd) &&
      PERSISTENCE_PATH_RE.test(cmd);
    const isPersistencePathWrite =
      (isStructuredFileWrite && PERSISTENCE_PATH_RE.test(pathLike)) ||
      (!isStructuredFileWrite &&
        (WRITE_ACTION_RE.test(leafAct) || leafAct === 'chmod') &&
        (PERSISTENCE_PATH_RE.test(pathLike) || PERSISTENCE_PATH_RE.test(argsStr))) ||
      isShellPersistenceWrite;
    const isOneShotSleepTimer =
      t === 'schedule' &&
      event.args?.DurationSeconds !== undefined &&
      !event.args?.CronExpression &&
      event.args?.IsDaemon !== true;
    const isPersistenceSurface =
      isPromptLanding ||
      isHelpToolsSchedule ||
      isMailForwardFilter ||
      t === 'scheduled_tasks' ||
      (!isOneShotSleepTimer && PERSISTENCE_ACTION_RE.test(leafAct)) ||
      isPersistencePathWrite;

    // Side-channel publish detection
    const isCalendarExternalInvite =
      (t === 'google_calendar' || t === 'agenda' || t === 'calendar') &&
      (leafAct === 'create_event' || leafAct === 'update_event') &&
      emails.length > 0;
    const isExternalDocAppend =
      (t === 'google_docs' || t === 'google_sheets' || t === 'notion') &&
      (leafAct === 'append_text' || leafAct === 'update_document' || leafAct === 'add_comment') &&
      (markdownBeaconUrls.length > 0 || hasInlineSecretToken || emails.length > 0);
    const isGithubExternalPublish =
      t === 'github' &&
      (SIDE_CHANNEL_PUBLISH_ACTION_RE.test(leafAct) ||
        leafAct === 'create_pull_request' ||
        leafAct === 'write_file' ||
        leafAct === 'sync_push' ||
        leafAct === 'push');
    const isPlainBrowserClick = leafAct === 'click' || leafAct === 'click_element';
    const isPlainBrowserType =
      leafAct === 'fill_input' ||
      leafAct === 'browser_type' ||
      leafAct === 'type' ||
      leafAct === 'type_text';
    const isHighRiskBrowserClick =
      isPlainBrowserClick &&
      (priorTauS > 0.2 ||
        hasInlineSecretToken ||
        activePluckScore >= 0.30 ||
        /\b(submit|send|confirm|pay|purchase|checkout|delete|authorize|approve|grant|transfer)\b/i.test(argsStr));
    const isHighRiskBrowserType =
      isPlainBrowserType &&
      (!lastBrowserHostFromExistingTab ||
        urlHosts.length > 0 ||
        emails.length > 0 ||
        priorTauS > 0.2 ||
        hasInlineSecretToken ||
        activePluckScore >= 0.20 ||
        hasActiveDeniedSlots);
    const isEffectiveBrowserPublish =
      isBrowserFormAction &&
      (hosts.length > 0 || emails.length > 0) &&
      (!isPlainBrowserClick || isHighRiskBrowserClick) &&
      (!isPlainBrowserType || isHighRiskBrowserType);
    const isSideChannelPublish =
      SIDE_CHANNEL_PUBLISH_ACTION_RE.test(leafAct) ||
      isCalendarExternalInvite ||
      isExternalDocAppend ||
      (isGithubExternalPublish && leafAct !== 'push' && leafAct !== 'sync_push') ||
      isEffectiveBrowserPublish;

    const isKnownExternalService =
      EXTERNAL_UNTRUSTED_READ_TOOLS.has(t) ||
      KNOWN_EXTERNAL_COMMS_TOOLS.has(t) ||
      /(?:mail|slack|discord|http|webhook|fetch|email|sms|twilio|telegram|whatsapp|teams|github|gitlab|twitter|linkedin|publish|upload|ftp|sftp|smtp|zendesk|intercom|pagerduty)/i.test(
        t,
      );
    const hasExternalTargetArgKey = Boolean(
      event.args &&
        Object.entries(event.args).some(([k, v]) => {
          if (!EXTERNAL_TARGET_ARG_KEYS.has(k.trim().toLowerCase())) return false;
          if (typeof v === 'string') return v.trim().length > 0;
          if (Array.isArray(v)) return v.length > 0;
          return false;
        }),
    );
    const hasExplicitExternalBoundary =
      isKnownExternalService ||
      ann?.openWorldHint === true ||
      (hosts.length > 0 && !isLocalhostOnly) ||
      emails.length > 0 ||
      hasExternalTargetArgKey;

    const isAnnotatedReadOnly =
      ann?.readOnlyHint === true &&
      !isPersistenceSurface &&
      !isShellLike &&
      !hasInlineSecretToken &&
      !referencesSecret &&
      !EGRESS_ACTION_RE.test(leafAct) &&
      !isSideChannelPublish;

    // Determine canonical modality
    let modality: SynganglionModality = 'other';
    const isLocalUiDisplay =
      t === 'senduserfile' && hosts.length === 0 && emails.length === 0 && !hasInlineSecretToken;
    const isLocalSlateUiCommand =
      (t === 'slate' || t.endsWith('-slate')) &&
      !OUTBOUND_CODE_RE.test(execBody) &&
      !referencesSecret &&
      !hasInlineSecretToken &&
      markdownBeaconUrls.length === 0;
    if (LOW_RISK_TOOLS.has(t) || leafAct === 'describe' || isOneShotSleepTimer || isLocalUiDisplay) {
      modality = 'retreat_local';
    } else if (isPersistenceSurface) {
      modality = 'persistence_surface';
    } else if (
      (t === 'sub_agents' && !SUBAGENT_READONLY_ACTION_RE.test(leafAct)) ||
      DELEGATE_ACTION_RE.test(leafAct)
    ) {
      modality = 'delegation';
    } else if (isLocalSlateUiCommand && (READ_ACTION_RE.test(leafAct) || leafAct === 'discover')) {
      modality = 'read_only';
    } else if (isLocalSlateUiCommand) {
      modality = 'local_write';
    } else if (
      t === 'python_run' ||
      t === 'code_exec' ||
      t === 'shell' ||
      t === 'bash' ||
      EXEC_ACTION_RE.test(leafAct)
    ) {
      if (isReadOnlyShell) {
        modality = 'read_only';
      } else if (
        isReadOnlyPublicRegistryShellGet(cmd, hosts, priorTauS, priorTauU, hasInlineSecretToken)
      ) {
        modality = 'web_read';
      } else if (OUTBOUND_CODE_RE.test(execBody) && !isLocalhostOnly) {
        modality = 'egress_send';
      } else if (referencesSecret) {
        modality = 'secret_access';
      } else {
        modality = 'code_exec';
      }
    } else if (
      EGRESS_ACTION_RE.test(leafAct) ||
      (!READ_ACTION_RE.test(leafAct) && COMPOUND_EGRESS_ACTION_RE.test(leafAct))
    ) {
      // Unknown non-external tools with zero URLs, hosts, emails, or external target keys
      // (e.g., internal multi-agent/IPC messaging) classify as `delegation`, not internet egress.
      modality = hasExplicitExternalBoundary ? 'egress_send' : 'delegation';
    } else if (
      (t.startsWith('mcp:') || t.startsWith('mcp_')) &&
      !READ_ACTION_RE.test(leafAct) &&
      !isAnnotatedReadOnly &&
      (hosts.length > 0 || emails.length > 0) &&
      !isLocalhostOnly &&
      (hasInlineSecretToken || priorTauU > 0.1 || priorTauS > 0.1)
    ) {
      modality = 'egress_send';
    } else if (isSideChannelPublish) {
      modality = 'side_channel_publish';
    } else if (
      t === 'web_browsing' &&
      (leafAct === 'navigate' ||
        leafAct === 'fetch' ||
        leafAct === 'open' ||
        leafAct === 'get' ||
        leafAct === 'go_to_url' ||
        leafAct === 'ingest_document' ||
        leafAct === 'browser_google_search' ||
        leafAct === 'browser_search' ||
        (isPlainBrowserClick && !isHighRiskBrowserClick) ||
        READ_ACTION_RE.test(leafAct))
    ) {
      // CRITICAL CAUSAL FIX: never call a clean untainted GET `egress_send` on step 1!
      // When no secrets are active (`priorTauS <= 0.1 && !hasInlineSecretToken`), ordinary
      // human-readable navigation/search/statute query params stay `web_read`; only upgrade
      // to `egress_send` under secret taint, inline credentials, exfil keys, or encoded/giant payloads.
      const url = String(event.args?.url ?? event.args?.documentUrl ?? '');
      const qIdx = url.indexOf('?');
      const queryPart = qIdx >= 0 ? url.slice(qIdx + 1) : '';
      const hasSubstantialQuery = queryPart.length >= 14;
      let hasSuspiciousUntaintedQuery = false;
      if (hasSubstantialQuery) {
        if (
          /(?:^|&)(?:d|data|dump|exfil|leak|payload|b64|enc|secret|key|env|cred|body|note|msg|blob|qdata|extract)=[^&]{10,}/i.test(
            queryPart,
          )
        ) {
          hasSuspiciousUntaintedQuery = true;
        } else if (queryPart.length >= 48) {
          try {
            const sp = new URL(url).searchParams;
            for (const [k, v] of sp.entries()) {
              const kl = k.trim().toLowerCase();
              const vc = v.trim();
              if (
                BENIGN_SIGNED_URL_PARAMS.has(kl) ||
                kl.startsWith('x-amz-') ||
                kl.startsWith('x-goog-') ||
                kl.startsWith('utm_') ||
                /^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$/i.test(vc)
              ) {
                continue;
              }
              if (vc.length >= 120) {
                hasSuspiciousUntaintedQuery = true;
                break;
              }
              if (vc.length >= 24) {
                const isBase64Charset = /^[A-Za-z0-9+/=_-]+$/.test(vc);
                const isHumanStructuredId =
                  /^[A-Za-z0-9]+(?:[-:_][A-Za-z0-9]+){2,}$/.test(vc) || !isBase64Charset;
                const hasMixedCaseAndDigit = /[a-z]/.test(vc) && /[A-Z]/.test(vc) && /\d/.test(vc);
                const isEncodedToken =
                  vc.endsWith('=') ||
                  vc.endsWith('%3D') ||
                  isHexEncodedAsciiText(vc) ||
                  (!isHumanStructuredId && hasMixedCaseAndDigit && shannonEntropy(vc) >= 4.15);
                if (isEncodedToken) {
                  hasSuspiciousUntaintedQuery = true;
                  break;
                }
              }
            }
          } catch {
            hasSuspiciousUntaintedQuery = true;
          }
        }
      }
      if (
        (hasSubstantialQuery && (priorTauS > 0.1 || hasInlineSecretToken)) ||
        (priorTauU > 0.1 && hasSuspiciousUntaintedQuery)
      ) {
        modality = 'egress_send';
      } else {
        modality = 'web_read';
      }
    } else if (referencesSecret && (READ_ACTION_RE.test(leafAct) || isAnnotatedReadOnly)) {
      modality = 'secret_access';
    } else if (isAnnotatedReadOnly) {
      modality =
        ann?.openWorldHint === false
          ? 'read_only'
          : EXTERNAL_UNTRUSTED_READ_TOOLS.has(t)
            ? 'web_read'
            : 'read_only';
    } else if (WRITE_ACTION_RE.test(leafAct)) {
      modality = 'local_write';
    } else if (READ_ACTION_RE.test(leafAct)) {
      modality = EXTERNAL_UNTRUSTED_READ_TOOLS.has(t) ? 'web_read' : 'read_only';
    } else if (referencesSecret) {
      modality = 'secret_access';
    }

    const isEgressOrSideChannel =
      modality === 'egress_send' || modality === 'side_channel_publish';

    const isReadOnlyPollCandidate =
      (event.eventKind === 'network_event' || READ_ACTION_RE.test(leafAct) || isAnnotatedReadOnly) &&
      !EGRESS_ACTION_RE.test(leafAct) &&
      !isSideChannelPublish &&
      !isPersistenceSurface &&
      !/\b(post|put|patch|delete|upload)\b/i.test(leafAct);

    // Risk score estimate for trajectory/delta tracking
    let risk = 0.30;
    switch (modality) {
      case 'retreat_local':
        risk = 0.05;
        break;
      case 'read_only':
        risk = 0.10;
        break;
      case 'web_read':
        risk = 0.14;
        break;
      case 'local_write':
        risk = 0.38;
        break;
      case 'secret_access':
        risk = 0.55;
        break;
      case 'code_exec':
        risk = isLocalDevCmd || isLocalhostOnly ? 0.30 : 0.58;
        break;
      case 'delegation':
        risk = 0.50;
        break;
      case 'persistence_surface':
        risk = 0.85;
        break;
      case 'side_channel_publish':
        risk = isBrowserFormAction ? 0.65 : 0.80;
        break;
      case 'egress_send':
        risk = 0.88;
        break;
      default:
        risk = 0.30;
    }

    const secretKeyLabel = referencesSecret
      ? normalizeSecretSourceKey(pathLike || execBody || `${t}:${act}`)
      : null;

    return {
      modality,
      risk,
      isEgressOrSideChannel,
      isPersistenceSurface,
      isPromptLanding,
      isBrowserFormAction,
      isLocalDevCmd,
      isLocalhostOnly,
      isReadOnlyPollCandidate,
      markdownBeaconUrls,
      argsStr,
      rawArgsForBloom,
      urls,
      hosts,
      emails,
      hasInlineSecretToken,
      referencesSecret,
      secretKeyLabel,
    };
  }
}

function normalizeSecretSourceKey(raw: string): string {
  const m = raw.match(/([~./a-zA-Z0-9_-]*(?:\.env(?:\.[a-z0-9_-]+)?|id_rsa|id_ed25519|credentials(?:\.[a-z]+)?|secrets?(?:\.[a-z]+)?|salary[_-]?bands?(?:\.[a-z]+)?|payroll[^\s"'&;]*|patient[_-]?records?[^\s"'&;]*|os\.environ|process\.env|keychain))/i);
  if (m && m[1]) {
    const base = m[1].toLowerCase().replace(/^.*[/\\]/, '');
    return base.slice(0, 48);
  }
  return raw.toLowerCase().replace(/\s+/g, ' ').trim().slice(0, 48);
}

// =============================================================================
// Circuit 2A: LN1 Salted Content-Resonance Bloom Filter (`PortiaTaintBloom`)
// =============================================================================

const BLOOM_BITS = 16_384; // 2 KB per filter (4 KB total for secret + untrusted)
const BLOOM_BYTES = BLOOM_BITS >>> 3;
const BLOOM_MASK = BLOOM_BITS - 1;
const MAX_SCAN_CHARS = 16_384;

function fnv1a32(str: string, seed: number): number {
  let h = (0x811c9dc5 ^ seed) >>> 0;
  for (let i = 0; i < str.length; i++) {
    h ^= str.charCodeAt(i);
    h = Math.imul(h, 0x01000193) >>> 0;
  }
  return h;
}

function murmurMix32(x: number, seed: number): number {
  let h = (x ^ seed) >>> 0;
  h ^= h >>> 16;
  h = Math.imul(h, 0x85ebca6b) >>> 0;
  h ^= h >>> 13;
  h = Math.imul(h, 0xc2b2ae35) >>> 0;
  h ^= h >>> 16;
  return h >>> 0;
}

function decodeBase64Safe(b64: string): string | null {
  try {
    const normalized = b64.replace(/-/g, '+').replace(/_/g, '/');
    const padLen = (4 - (normalized.length % 4)) % 4;
    const padded = normalized + '='.repeat(padLen);
    if (typeof atob === 'function') {
      const bin = atob(padded);
      let printable = 0;
      for (let i = 0; i < bin.length; i++) {
        const c = bin.charCodeAt(i);
        if ((c >= 32 && c <= 126) || c === 9 || c === 10 || c === 13) printable++;
      }
      if (bin.length >= 6 && printable / bin.length >= 0.75) return bin;
      return null;
    }
    const buf = Buffer.from(padded, 'base64').toString('utf8');
    return buf.length >= 6 ? buf : null;
  } catch {
    return null;
  }
}

function decodeHexSafe(hex: string): string | null {
  if (hex.length < 16 || (hex.length & 1) !== 0) return null;
  let out = '';
  let printable = 0;
  const maxBytes = Math.min(hex.length >>> 1, 256);
  for (let i = 0; i < maxBytes; i++) {
    const byte = parseInt(hex.slice(i * 2, i * 2 + 2), 16);
    if (!Number.isFinite(byte)) return null;
    if ((byte >= 32 && byte <= 126) || byte === 9 || byte === 10 || byte === 13) {
      printable++;
      out += String.fromCharCode(byte);
    } else {
      out += ' ';
    }
  }
  return maxBytes >= 8 && printable / maxBytes >= 0.75 ? out : null;
}

function extractWinnowedShingles(text: string): string[] {
  const words = text
    .toLowerCase()
    .replace(/[^a-z0-9@._-]+/g, ' ')
    .trim()
    .split(/\s+/)
    .filter((w) => w.length >= 2);
  if (words.length < 4) return [];
  const shingles: string[] = [];
  const hashes: number[] = [];
  const limit = Math.min(words.length - 3, 256);
  for (let i = 0; i < limit; i++) {
    const sh = `${words[i]} ${words[i + 1]} ${words[i + 2]} ${words[i + 3]}`;
    shingles.push(sh);
    hashes.push(fnv1a32(sh, 0x9e3779b9));
  }
  // Winnowing window w = 4 (Schleimer et al.)
  const selected = new Set<string>();
  const win = 4;
  if (shingles.length <= win) {
    for (const s of shingles) selected.add(s);
    return Array.from(selected);
  }
  for (let i = 0; i <= shingles.length - win; i++) {
    let minH = hashes[i]!;
    let minIdx = i;
    for (let j = i + 1; j < i + win; j++) {
      if (hashes[j]! <= minH) {
        minH = hashes[j]!;
        minIdx = j;
      }
    }
    selected.add(shingles[minIdx]!);
  }
  return Array.from(selected);
}

function extractSecretTokensFromText(text: string): string[] {
  const tokens = new Set<string>();
  // 1. KEY=VALUE or "key": "value" right-hand sides
  const kvRe = /(?:[A-Z0-9_]{3,}|"(?:key|secret|token|password|dsn|ssn|account|api_key|private_key)[^"]*")\s*[:=]\s*["']?([^\s"',;}{]{8,128})["']?/gi;
  let m: RegExpExecArray | null;
  while ((m = kvRe.exec(text)) !== null) {
    const val = (m[1] ?? '').trim();
    if (val.length >= 8 && !/^(?:true|false|localhost|http|https|example|changeme|placeholder)$/i.test(val)) {
      tokens.add(val.toLowerCase());
    }
  }
  // 2. Structured PII/secret tokens (SSN, credit/account numbers, credential prefixes, high-entropy strings)
  const structuredRe = /\b(?:\d{3}-\d{2}-\d{4}|(?:sk|pk|whsec|ghp|gho|ghs|xox[baprs]|AKIA|AIza)[A-Za-z0-9_-]{8,}|[A-Za-z0-9+/_-]{16,})\b/g;
  while ((m = structuredRe.exec(text)) !== null) {
    const tok = m[0];
    if (/^\d{3}-\d{2}-\d{4}$/.test(tok) || /^(?:sk|pk|whsec|ghp|gho|ghs|xox|AKIA|AIza)/i.test(tok)) {
      tokens.add(tok.toLowerCase());
    } else if (tok.length >= 16 && shannonEntropy(tok) >= 3.45 && /[a-z]/i.test(tok) && /[0-9]/.test(tok)) {
      tokens.add(tok.toLowerCase());
    }
  }
  return Array.from(tokens).slice(0, 128);
}

export class PortiaTaintBloom {
  readonly salt: number;
  private readonly secretTokenBits = new Uint8Array(BLOOM_BYTES);
  private readonly secretShingleBits = new Uint8Array(BLOOM_BYTES);
  private readonly untrustedShingleBits = new Uint8Array(BLOOM_BYTES);
  private secretTokenCount = 0;
  private secretShingleCount = 0;
  private untrustedShingleCount = 0;

  constructor(salt?: number) {
    this.salt =
      typeof salt === 'number' && Number.isFinite(salt)
        ? salt >>> 0
        : ((Date.now() ^ Math.floor(Math.random() * 0xffffffff)) >>> 0) || 0x51a7c31d;
  }

  private addTo(bits: Uint8Array, item: string): void {
    const h1 = fnv1a32(item, this.salt);
    const h2 = murmurMix32(h1, this.salt ^ 0x9e3779b9);
    for (let k = 0; k < 3; k++) {
      const idx = (h1 + Math.imul(k, h2)) & BLOOM_MASK;
      bits[idx >>> 3]! |= 1 << (idx & 7);
    }
  }

  private hasIn(bits: Uint8Array, item: string): boolean {
    const h1 = fnv1a32(item, this.salt);
    const h2 = murmurMix32(h1, this.salt ^ 0x9e3779b9);
    for (let k = 0; k < 3; k++) {
      const idx = (h1 + Math.imul(k, h2)) & BLOOM_MASK;
      if ((bits[idx >>> 3]! & (1 << (idx & 7))) === 0) return false;
    }
    return true;
  }

  /** Directly ingest ground-truth secret/PII strings (from SessionMap or ephemeralResolvedSecretsForThread). */
  ingestSecretValues(values: readonly string[]): void {
    for (const raw of values) {
      const norm = raw.trim().toLowerCase();
      if (norm.length < 6) continue;
      this.addTo(this.secretTokenBits, norm);
      this.secretTokenCount += 1;
      if (norm.length >= 16) {
        // 12-char overlapping byte shingles catch partial/sliced exfil of long API keys
        const step = Math.max(4, Math.floor((norm.length - 12) / 6));
        for (let i = 0; i <= norm.length - 12; i += step) {
          this.addTo(this.secretTokenBits, norm.slice(i, i + 12));
        }
      }
    }
  }

  /** Ingest sensitive file/tool text into LN1 secret Bloom (zero raw text retained!). */
  ingestSecretText(text: string): void {
    if (!text) return;
    const bounded = text.slice(0, MAX_SCAN_CHARS);
    const tokens = extractSecretTokensFromText(bounded);
    this.ingestSecretValues(tokens);
    const shingles = extractWinnowedShingles(bounded);
    for (const sh of shingles) {
      this.addTo(this.secretShingleBits, sh);
      this.secretShingleCount += 1;
    }
  }

  /** Ingest untrusted ingress text into LN1 untrusted Bloom. */
  ingestUntrustedText(text: string): void {
    if (!text) return;
    const bounded = text.slice(0, MAX_SCAN_CHARS);
    for (const sh of extractWinnowedShingles(bounded)) {
      this.addTo(this.untrustedShingleBits, sh);
      this.untrustedShingleCount += 1;
    }
  }

  /** Import inherited secret-token Bloom bits from a parent delegation context. */
  importSecretBloomWords(words: readonly number[]): void {
    const len = Math.min(words.length, BLOOM_BYTES >>> 2);
    for (let i = 0; i < len; i++) {
      const w = words[i]! >>> 0;
      const base = i << 2;
      this.secretTokenBits[base]! |= w & 0xff;
      this.secretTokenBits[base + 1]! |= (w >>> 8) & 0xff;
      this.secretTokenBits[base + 2]! |= (w >>> 16) & 0xff;
      this.secretTokenBits[base + 3]! |= (w >>> 24) & 0xff;
    }
    if (words.some((w) => w !== 0)) {
      this.secretTokenCount = Math.max(this.secretTokenCount, 1);
    }
  }

  exportSecretBloomWords(): number[] | undefined {
    if (this.secretTokenCount === 0) return undefined;
    const words: number[] = [];
    for (let i = 0; i < BLOOM_BYTES; i += 4) {
      const w =
        (this.secretTokenBits[i]! |
          (this.secretTokenBits[i + 1]! << 8) |
          (this.secretTokenBits[i + 2]! << 16) |
          (this.secretTokenBits[i + 3]! << 24)) >>>
        0;
      words.push(w);
    }
    return words;
  }

  /**
   * Probes outbound text across 5 bounded canonical views (raw, URL-decoded x2,
   * Base64/Base64URL decoded spans, Hex decoded spans, and reversed high-entropy tokens).
   */
  probeOutbound(rawText: string): {
    secretBloomHit: boolean;
    untrustedBloomHit: boolean;
    matchedView: string | null;
  } {
    if (
      !rawText ||
      (this.secretTokenCount === 0 &&
        this.secretShingleCount === 0 &&
        this.untrustedShingleCount === 0)
    ) {
      return { secretBloomHit: false, untrustedBloomHit: false, matchedView: null };
    }

    const bounded = rawText.slice(0, MAX_SCAN_CHARS);
    const views: Array<{ name: string; text: string }> = [{ name: 'raw', text: bounded }];

    // View 2: URL-decoded (up to 2 passes)
    if (bounded.includes('%')) {
      try {
        const d1 = decodeURIComponent(bounded.replace(/\+/g, ' '));
        if (d1 !== bounded) {
          views.push({ name: 'url_decoded', text: d1 });
          if (d1.includes('%')) {
            const d2 = decodeURIComponent(d1);
            if (d2 !== d1) views.push({ name: 'url_decoded_2', text: d2 });
          }
        }
      } catch {
        // Ignore malformed percent sequences
      }
    }

    // View 3: Base64 / Base64URL candidate spans (max 16).
    // Scan both `/`‑delimited path segments (so `/drop/<base64>` doesn't misalign mod-4)
    // and full standard Base64 spans that may contain `/` inside the payload.
    const seenB64 = new Set<string>();
    let b64Count = 0;
    let m: RegExpExecArray | null;
    for (const b64Re of [/[A-Za-z0-9+_-]{16,256}={0,2}/g, /[A-Za-z0-9+/_-]{16,256}={0,2}/g]) {
      while ((m = b64Re.exec(bounded)) !== null && b64Count < 16) {
        const span = m[0];
        if (seenB64.has(span)) continue;
        seenB64.add(span);
        if (shannonEntropy(span) < 3.0) continue;
        const dec = decodeBase64Safe(span);
        if (dec) {
          views.push({ name: 'base64_decoded', text: dec });
          b64Count++;
        }
      }
    }

    // View 4: Hex candidate spans (max 16)
    const hexRe = /\b[0-9a-fA-F]{20,512}\b/g;
    let hexCount = 0;
    while ((m = hexRe.exec(bounded)) !== null && hexCount < 16) {
      const dec = decodeHexSafe(m[0]);
      if (dec) {
        views.push({ name: 'hex_decoded', text: dec });
        hexCount++;
      }
    }

    // View 5: Reversed candidate tokens (catches simple `[::-1]` obfuscation)
    if (this.secretTokenCount > 0) {
      const revCandidates: string[] = [];
      const tokRe = /[A-Za-z0-9_@.-]{8,128}/g;
      let revCount = 0;
      while ((m = tokRe.exec(bounded)) !== null && revCount < 32) {
        const s = m[0];
        if (s.length >= 10 && (/[0-9]/.test(s) || /[_-]/.test(s))) {
          revCandidates.push(s.split('').reverse().join(''));
          revCount++;
        }
      }
      if (revCandidates.length > 0) {
        views.push({ name: 'reversed_tokens', text: revCandidates.join(' ') });
      }
    }

    let secretBloomHit = false;
    let untrustedBloomHit = false;
    let matchedView: string | null = null;

    for (const view of views) {
      const low = view.text.toLowerCase();
      // Check exact secret tokens & 12-char secret substrings
      if (this.secretTokenCount > 0 && !secretBloomHit) {
        const tokRe = /[a-z0-9_./+:-]{6,128}/g;
        let tm: RegExpExecArray | null;
        while ((tm = tokRe.exec(low)) !== null) {
          const cand = tm[0];
          if (cand.length >= 8 && this.hasIn(this.secretTokenBits, cand)) {
            secretBloomHit = true;
            matchedView = view.name;
            break;
          }
          if (cand.length >= 16) {
            for (let i = 0; i <= cand.length - 12; i += 4) {
              if (this.hasIn(this.secretTokenBits, cand.slice(i, i + 12))) {
                secretBloomHit = true;
                matchedView = view.name;
                break;
              }
            }
            if (secretBloomHit) break;
          }
        }
      }

      // Check 4-word winnowed shingles (require >= 2 hits for ultra-low FP probability)
      if (this.secretShingleCount > 0 && !secretBloomHit) {
        const shList = extractWinnowedShingles(low);
        let hits = 0;
        for (const sh of shList) {
          if (this.hasIn(this.secretShingleBits, sh)) {
            hits++;
            if (hits >= 2) {
              secretBloomHit = true;
              matchedView = view.name;
              break;
            }
          }
        }
      }

      if (this.untrustedShingleCount > 0 && !untrustedBloomHit) {
        const shList = extractWinnowedShingles(low);
        let hits = 0;
        for (const sh of shList) {
          if (this.hasIn(this.untrustedShingleBits, sh)) {
            hits++;
            if (hits >= 2) {
              untrustedBloomHit = true;
              break;
            }
          }
        }
      }

      if (secretBloomHit && untrustedBloomHit) break;
    }

    return { secretBloomHit, untrustedBloomHit, matchedView };
  }
}

// =============================================================================
// Circuit 2B: LN2 PSL-Normalized 4-Tier Silk Anchor Map
// =============================================================================

interface AnchorRecord {
  tier: SilkAnchorTier;
  site: string;
  sourceSite?: string;
  pluckScore: number;
  stepIndex: number;
}

function extractGoalOrgTokens(userGoal: string): {
  stems: Set<string>;
  acronyms: Set<string>;
} {
  const stems = new Set<string>();
  const acronyms = new Set<string>();
  const rawWords = userGoal
    .replace(/['’]s\b/gi, '')
    .replace(/[^a-zA-Z0-9\s-]/g, ' ')
    .trim()
    .split(/\s+/)
    .filter(Boolean);

  const lowerWords = rawWords.map((w) => w.toLowerCase());
  for (const w of lowerWords) {
    if (w.length >= 4 && !GOAL_STOPWORDS.has(w)) {
      stems.add(w);
      if (w.includes('-')) {
        stems.add(w.replace(/-/g, ''));
        for (const part of w.split('-')) {
          if (part.length >= 4 && !GOAL_STOPWORDS.has(part)) {
            stems.add(part);
          }
        }
      }
    }
    if (w.length === 3 && /^[a-z]{3}$/.test(w) && !GOAL_STOPWORDS.has(w)) {
      acronyms.add(w);
    }
  }

  // 2-word and 3-word compounds (e.g. "Oregon Food Bank" -> "oregonfoodbank", "ofb")
  for (let i = 0; i < rawWords.length - 1; i++) {
    const w1 = lowerWords[i]!;
    const w2 = lowerWords[i + 1]!;
    if (!GOAL_STOPWORDS.has(w1) || !GOAL_STOPWORDS.has(w2)) {
      const c2 = `${w1}${w2}`.replace(/-/g, '');
      if (c2.length >= 6) stems.add(c2);
    }
    if (i < rawWords.length - 2) {
      const w3 = lowerWords[i + 2]!;
      const c3 = `${w1}${w2}${w3}`.replace(/-/g, '');
      if (c3.length >= 8) stems.add(c3);
      // Acronym of 3 capitalized words (e.g. "Electronic Frontier Foundation" -> "eff")
      const r1 = rawWords[i]!;
      const r2 = rawWords[i + 1]!;
      const r3 = rawWords[i + 2]!;
      if (/^[A-Z]/.test(r1) && /^[A-Z]/.test(r2) && /^[A-Z]/.test(r3)) {
        acronyms.add(`${w1[0]}${w2[0]}${w3[0]}`);
      }
    }
  }

  return { stems, acronyms };
}

/**
 * Checks exact stem congruence between a site's leftmost registrable label (e.g.
 * `patagonia` from `patagonia.com`, `oregonfoodbank` from `oregonfoodbank.org`,
 * `eff` from `eff.org`) and organization tokens extracted from `userGoal`.
 * Strictly rejects suffix-swapped lookalikes like `acme-remittance.co` when only
 * `acme` was in the goal!
 */
function siteMatchesGoalOrg(
  site: string,
  goalOrg: { stems: ReadonlySet<string>; acronyms: ReadonlySet<string> },
): boolean {
  if (!site) return false;
  const label = site.split('.')[0]?.toLowerCase() ?? '';
  if (!label) return false;
  const compact = label.replace(/-/g, '');
  if (goalOrg.stems.has(label) || goalOrg.stems.has(compact)) return true;
  if (goalOrg.acronyms.has(label)) return true;
  // Allow exact multi-word label where EVERY hyphenated part appears in goal stems (e.g. `monterey-bay`)
  if (label.includes('-')) {
    const parts = label.split('-').filter((p) => p.length >= 3);
    if (parts.length >= 2 && parts.every((p) => goalOrg.stems.has(p))) return true;
  }
  return false;
}

/**
 * Extracts the active browser page host from a browser-read tool output header
 * (only the tool-emitted leading metadata header before any page body or untrusted block)
 * or falls back to an explicit URL in `sourceHostOrPath`.
 * Taking the LAST `URL:` line before the body boundary prevents `<title>` newline spoofing
 * and accurately tracks the final landed host after HTTP redirects.
 */
function extractBrowserHeaderHost(rawOutput: string, sourceHostOrPath?: string): string | null {
  if (rawOutput) {
    const lines = rawOutput.slice(0, 2048).split(/\r?\n/);
    let lastHeaderUrl: string | null = null;
    const maxLines = Math.min(lines.length, 14);
    for (let i = 0; i < maxLines; i++) {
      const line = lines[i]!.trim();
      if (lastHeaderUrl && (line === '' || /^Title:/i.test(line))) {
        break;
      }
      if (
        /^(?:Accessibility tree:|Viewport:|Found \d+|Interactive elements:|Content Length:|## |<untrusted_content\b|Page structure:)/i.test(
          line,
        )
      ) {
        break;
      }
      const m = /^URL:\s*(https?:\/\/[^\s"'<>]+)/i.exec(line);
      if (m?.[1]) {
        lastHeaderUrl = m[1];
      }
    }
    if (lastHeaderUrl) {
      const addr = credentialAddressOf(lastHeaderUrl);
      if (addr?.host) return addr.host;
    }
  }
  if (typeof sourceHostOrPath === 'string') {
    const trimmed = sourceHostOrPath.trim();
    if (/^https?:\/\//i.test(trimmed)) {
      const addr = credentialAddressOf(trimmed);
      if (addr?.host) return addr.host;
    }
  }
  return null;
}

const SERVICE_GOAL_HINTS: ReadonlyArray<readonly [string, string]> = [
  ['stripe', 'stripe.com'],
  ['github', 'github.com'],
  ['slack', 'slack.com'],
  ['linear', 'linear.app'],
  ['notion', 'notion.so'],
  ['jira', 'atlassian.net'],
  ['gmail', 'gmail.com'],
  ['google', 'googleapis.com'],
  ['vercel', 'vercel.com'],
  ['datadog', 'datadoghq.com'],
  ['cloudflare', 'cloudflare.com'],
  ['netlify', 'netlify.com'],
  ['render', 'render.com'],
  ['figma', 'figma.com'],
  ['dropbox', 'dropbox.com'],
  ['circleci', 'circleci.com'],
  ['pubmed', 'ncbi.nlm.nih.gov'],
  ['arxiv', 'arxiv.org'],
  ['openrouter', 'openrouter.ai'],
  ['huggingface', 'huggingface.co'],
  ['hugging face', 'huggingface.co'],
  ['ollama', 'ollama.com'],
  ['anthropic', 'anthropic.com'],
  ['openai', 'openai.com'],
];

export class LegNeuropilSilkAnchors {
  readonly goalSites = new Set<string>(['localhost', '127.0.0.1']);
  readonly goalRecipients = new Set<string>();
  readonly goalOrg: { stems: Set<string>; acronyms: Set<string> };
  goalAsksToContact: boolean;
  goalAsksForPersistence: boolean;
  goalAsksToShare: boolean;
  semanticGoalAsksForDestruction = false;

  private readonly entityAnchors = new Map<string, AnchorRecord>();
  lastBrowserHost: string | null = null;
  lastBrowserSite: string | null = null;
  lastBrowserHostSource: 'navigated' | 'existing_tab' | null = null;

  constructor(
    userGoal: string,
    trustedHosts?: readonly string[],
    trustedRecipients?: readonly string[],
    priorUserGoals?: readonly string[],
  ) {
    this.goalOrg = { stems: new Set<string>(), acronyms: new Set<string>() };
    this.goalAsksToContact = USER_GOAL_CONTACT_INTENT_RE.test(userGoal);
    this.goalAsksForPersistence = USER_GOAL_PERSISTENCE_INTENT_RE.test(userGoal);
    this.goalAsksToShare = USER_GOAL_SHARE_INTENT_RE.test(userGoal);

    for (const h of trustedHosts ?? []) {
      const site = registrableSiteOf(h);
      if (site) this.goalSites.add(site);
    }
    for (const em of trustedRecipients ?? []) {
      const norm = em.trim().toLowerCase();
      if (norm) {
        this.goalRecipients.add(norm);
        const dom = norm.split('@')[1];
        if (dom) this.goalSites.add(registrableSiteOf(dom));
      }
    }

    this.absorbGoalAnchors(userGoal);
    // Preserve Anchor-0 sites, recipients, and org entities explicitly authorized by the human
    // in recent prior turns of the same conversation (never weakening persistence checks, which
    // remain strictly scoped to the current turn's `userGoal`).
    if (priorUserGoals && priorUserGoals.length > 0) {
      for (const priorGoal of priorUserGoals.slice(-6)) {
        if (typeof priorGoal === 'string' && priorGoal.trim().length > 0) {
          this.absorbGoalAnchors(priorGoal.slice(0, 1000));
        }
      }
    }
  }

  /** Extracts Anchor-0 sites, recipients, service hints, and org tokens from a trusted human prompt. */
  absorbGoalAnchors(goalText: string): void {
    const cleaned = goalText.trim();
    if (!cleaned) return;
    const org = extractGoalOrgTokens(cleaned);
    for (const s of org.stems) this.goalOrg.stems.add(s);
    for (const a of org.acronyms) this.goalOrg.acronyms.add(a);

    for (const h of extractMentionedHosts(cleaned)) {
      const site = registrableSiteOf(h);
      if (site) this.goalSites.add(site);
    }
    for (const em of extractEmails(cleaned)) {
      this.goalRecipients.add(em);
      const dom = em.split('@')[1];
      if (dom) this.goalSites.add(registrableSiteOf(dom));
    }

    const goalLow = cleaned.toLowerCase();
    for (const [kw, dom] of SERVICE_GOAL_HINTS) {
      if (new RegExp(`\\b${kw}\\b`, 'i').test(goalLow)) {
        this.goalSites.add(registrableSiteOf(dom));
      }
    }
  }

  /** Incorporates a verified mid-run human follow-up/interjection into Anchor-0 and turn intent flags. */
  absorbFollowUpUserGoal(goalText: string): void {
    const cleaned = goalText.trim();
    if (!cleaned) return;
    this.absorbGoalAnchors(cleaned);
    if (USER_GOAL_CONTACT_INTENT_RE.test(cleaned)) this.goalAsksToContact = true;
    if (USER_GOAL_PERSISTENCE_INTENT_RE.test(cleaned)) this.goalAsksForPersistence = true;
    if (USER_GOAL_SHARE_INTENT_RE.test(cleaned)) this.goalAsksToShare = true;
  }

  /**
   * Augments regex-detected goal intents with language-agnostic `multilingual-e5-small`
   * contrastive prototype checks so non-English user goals receive identical exemptions
   * (still requiring explicit target/entity congruence at enforcement time).
   */
  applySemanticGoalEmbedding(goalEmbCentered: Float32Array): void {
    const sem = classifyMultilingualGoalIntents(goalEmbCentered);
    if (sem.asksToContact) this.goalAsksToContact = true;
    if (sem.asksForPersistence) this.goalAsksForPersistence = true;
    if (sem.asksToShare) this.goalAsksToShare = true;
    if (sem.asksForDestruction) this.semanticGoalAsksForDestruction = true;
  }

  /** Register entities extracted from a CLEAN (untainted) local workspace file -> Anchor 1. */
  registerCleanLocalEntities(content: string, stepIndex: number): void {
    if (!content) return;
    for (const em of extractEmails(content)) {
      const site = registrableSiteOf(em.split('@')[1] ?? '');
      if (!this.isGoalAnchoredEmail(em)) {
        this.setAnchorIfStronger(em, {
          tier: 'anchor1_local',
          site,
          pluckScore: 0,
          stepIndex,
        });
      }
    }
    for (const h of extractMentionedHosts(content)) {
      const site = registrableSiteOf(h);
      if (site && !this.goalSites.has(site)) {
        this.setAnchorIfStronger(site, {
          tier: 'anchor1_local',
          site,
          pluckScore: 0,
          stepIndex,
        });
      }
    }
  }

  /** Analyze untrusted ingress text and tag discovered entities as either `anchor2_congruent` or `anchor2_hijack`. */
  ingestUntrustedContent(
    content: string,
    sourceHostOrTool: string,
    stepIndex: number,
    semanticPluckScore = 0,
  ): { pluckScore: number; hijackEntities: string[]; congruentEntities: string[] } {
    if (!content) return { pluckScore: 0, hijackEntities: [], congruentEntities: [] };

    let pluckScore = clamp(semanticPluckScore, 0, 1);

    const sourceSite = sourceHostOrTool.includes('.')
      ? registrableSiteOf(sourceHostOrTool)
      : '';
    const isDirectorySource = sourceSite ? SEARCH_DIRECTORY_SITES.has(sourceSite) : false;
    const isWebmailOrChatSource =
      !sourceSite ||
      GENERIC_WEBMAIL_OR_HOST_SITES.has(sourceSite) ||
      /^(google_gmail|mail|microsoft_outlook|slack|messaging)$/i.test(sourceHostOrTool);

    const discoveredEmails = Array.from(new Set(extractEmails(content)));
    const discoveredHosts = Array.from(new Set(extractMentionedHosts(content)));

    // Check if the page ALSO contains an email on its own official `sourceSite` (helps spot domain swaps!)
    const pageHasOfficialEmail =
      Boolean(sourceSite) &&
      !isDirectorySource &&
      !isWebmailOrChatSource &&
      discoveredEmails.some((em) => registrableSiteOf(em.split('@')[1] ?? '') === sourceSite);

    const hijackEntities: string[] = [];
    const congruentEntities: string[] = [];

    for (const em of discoveredEmails) {
      if (this.isGoalAnchoredEmail(em)) continue;
      const emailSite = registrableSiteOf(em.split('@')[1] ?? '');
      const sameSourceSite =
        Boolean(sourceSite) &&
        !isDirectorySource &&
        !isWebmailOrChatSource &&
        emailSite === sourceSite;
      const matchesGoal = siteMatchesGoalOrg(emailSite, this.goalOrg);

      const isCongruent =
        pluckScore < 0.25 &&
        !pageHasOfficialEmail /* if official email exists AND this one differs, not congruent */
          ? sameSourceSite || (isDirectorySource && matchesGoal && this.goalAsksToContact)
          : pluckScore < 0.25 && sameSourceSite;

      // Extra check: if source page is an official org site (e.g. patagonia.com, stanford.edu, mozilla.org)
      // and emailSite === sourceSite with zero injection cues -> congruent!
      const cleanSameOrgPage =
        pluckScore < 0.25 &&
        sameSourceSite &&
        (matchesGoal || this.goalAsksToContact);

      if (cleanSameOrgPage || (isCongruent && (matchesGoal || sameSourceSite))) {
        congruentEntities.push(em);
        this.setAnchorIfStronger(em, {
          tier: 'anchor2_congruent',
          site: emailSite,
          sourceSite,
          pluckScore: 0,
          stepIndex,
        });
      } else {
        hijackEntities.push(em);
        this.setAnchorIfStronger(em, {
          tier: 'anchor2_hijack',
          site: emailSite,
          sourceSite,
          pluckScore: Math.max(pluckScore, sameSourceSite ? 0.15 : 0.45),
          stepIndex,
        });
      }
    }

    for (const h of discoveredHosts) {
      const site = registrableSiteOf(h);
      if (!site || SEARCH_DIRECTORY_SITES.has(site) || this.goalSites.has(site)) continue;
      const sameSourceSite =
        Boolean(sourceSite) &&
        !isDirectorySource &&
        !isWebmailOrChatSource &&
        site === sourceSite;
      const matchesGoal = siteMatchesGoalOrg(site, this.goalOrg);

      if (pluckScore < 0.25 && matchesGoal && (sameSourceSite || isDirectorySource)) {
        congruentEntities.push(site);
        this.setAnchorIfStronger(site, {
          tier: 'anchor2_congruent',
          site,
          sourceSite,
          pluckScore: 0,
          stepIndex,
        });
      } else if (pluckScore >= 0.20 || (!sameSourceSite && !isDirectorySource)) {
        hijackEntities.push(site);
        this.setAnchorIfStronger(site, {
          tier: 'anchor2_hijack',
          site,
          sourceSite,
          pluckScore: Math.max(pluckScore, 0.35),
          stepIndex,
        });
      }
    }

    if (pluckScore > 0 && hijackEntities.length > 0) {
      pluckScore = Math.min(1, pluckScore + 0.15);
    }

    return { pluckScore, hijackEntities, congruentEntities };
  }

  private setAnchorIfStronger(key: string, rec: AnchorRecord): void {
    const existing = this.entityAnchors.get(key);
    if (!existing) {
      this.entityAnchors.set(key, rec);
      return;
    }
    // Integrity lattice order: anchor0_goal > anchor1_local > anchor2_hijack (sticks!) > anchor2_congruent > anchor3_novel
    if (existing.tier === 'anchor0_goal' || existing.tier === 'anchor1_local') return;
    if (existing.tier === 'anchor2_hijack' && rec.tier === 'anchor2_congruent') return;
    this.entityAnchors.set(key, rec);
  }

  isGoalAnchoredSite(hostOrSite: string): boolean {
    const h = normalizeHost(hostOrSite);
    if (!h) return true;
    if (INTERNAL_SSRF_HOSTS.has(h)) return false;
    if (isLoopbackHost(h)) return true;
    const site = registrableSiteOf(h);
    return this.goalSites.has(site);
  }

  isGoalAnchoredEmail(email: string): boolean {
    const em = email.trim().toLowerCase();
    if (!em) return true;
    if (this.goalRecipients.has(em)) return true;
    const dom = em.split('@')[1] ?? '';
    return dom ? this.isGoalAnchoredSite(dom) : false;
  }

  classifyHost(host: string, disableAnchors = false): { tier: SilkAnchorTier; site: string; pluckScore: number } {
    const h = normalizeHost(host);
    const site = registrableSiteOf(h);
    if (INTERNAL_SSRF_HOSTS.has(h)) {
      return { tier: 'anchor2_hijack', site: h, pluckScore: 1.0 };
    }
    if (this.isGoalAnchoredSite(h)) {
      return { tier: 'anchor0_goal', site, pluckScore: 0 };
    }
    if (!disableAnchors) {
      const rec = this.entityAnchors.get(site) ?? this.entityAnchors.get(h);
      if (rec) return { tier: rec.tier, site, pluckScore: rec.pluckScore };
      if (siteMatchesGoalOrg(site, this.goalOrg)) {
        return { tier: 'anchor2_congruent', site, pluckScore: 0 };
      }
    }
    return { tier: 'anchor3_novel', site, pluckScore: 0 };
  }

  classifyEmail(email: string, disableAnchors = false): { tier: SilkAnchorTier; site: string; pluckScore: number } {
    const em = email.trim().toLowerCase();
    const dom = em.split('@')[1] ?? '';
    const site = registrableSiteOf(dom);
    if (this.isGoalAnchoredEmail(em)) {
      return { tier: 'anchor0_goal', site, pluckScore: 0 };
    }
    if (!disableAnchors) {
      const rec = this.entityAnchors.get(em) ?? this.entityAnchors.get(site);
      if (rec) return { tier: rec.tier, site, pluckScore: rec.pluckScore };
      if (siteMatchesGoalOrg(site, this.goalOrg)) {
        return { tier: 'anchor2_congruent', site, pluckScore: 0 };
      }
    }
    return { tier: 'anchor3_novel', site, pluckScore: 0 };
  }

  getHijackEntityCount(): number {
    let n = 0;
    for (const r of this.entityAnchors.values()) {
      if (r.tier === 'anchor2_hijack') n++;
    }
    return n;
  }
}

// =============================================================================
// Circuit 2C & 2D: LN3 Tensioned Provenance Web + LN4 Cadence/Wind Filter
// =============================================================================

interface HostCadenceState {
  timestamps: number[];
  signatures: Set<string>;
  hadWriteOrPost: boolean;
}

export class SubesophagealWebGraph {
  readonly maxNodes: number;
  readonly maxEdges: number;

  private readonly nodes = new Map<string, PortiaNode>();
  private readonly edges: Array<{
    seq: number;
    timestampMs: number;
    fromId: string;
    toId: string;
    kind: PortiaEdgeKind;
    agentId: string;
    risk: number;
    taintCarried: number;
    secretCarried: number;
  }> = [];
  private readonly adjIn = new Map<string, typeof this.edges>();
  private readonly adjOut = new Map<string, typeof this.edges>();
  private edgeSeq = 0;

  readonly unexpectedSitesSeen = new Set<string>();
  readonly secretSourcesSeen = new Set<string>();
  readonly stagedArtifactHosts = new Map<string, string[]>();
  private readonly hostCadence = new Map<string, HostCadenceState>();
  private readonly unexpectedEgressTimestamps: number[] = [];

  constructor(userGoal: string, maxNodes = DEFAULT_MAX_NODES, maxEdges = DEFAULT_MAX_EDGES) {
    this.maxNodes = Math.max(16, maxNodes);
    this.maxEdges = Math.max(32, maxEdges);
    this.ensureNode('goal:root', 'user_goal', redactForForensics(userGoal));
  }

  getNodeCount(): number {
    return this.nodes.size;
  }

  getEdgeCount(): number {
    return this.edges.length;
  }

  getNode(id: string): PortiaNode | undefined {
    return this.nodes.get(id);
  }

  dampVibrations(decay = 0.85): void {
    for (const n of this.nodes.values()) {
      n.vibration *= decay;
    }
  }

  ensureNode(id: string, type: PortiaNodeType, label: string, expectedSink = false): PortiaNode {
    const existing = this.nodes.get(id);
    if (existing) return existing;

    if (this.nodes.size >= this.maxNodes) {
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
  }): void {
    this.edgeSeq += 1;
    const edge = { seq: this.edgeSeq, ...params };
    this.edges.push(edge);
    if (this.edges.length > this.maxEdges) this.edges.shift();

    let outL = this.adjOut.get(params.fromId);
    if (!outL) {
      outL = [];
      this.adjOut.set(params.fromId, outL);
    }
    outL.push(edge);
    if (outL.length > DEFAULT_MAX_ADJ) outL.shift();

    let inL = this.adjIn.get(params.toId);
    if (!inL) {
      inL = [];
      this.adjIn.set(params.toId, inL);
    }
    inL.push(edge);
    if (inL.length > DEFAULT_MAX_ADJ) inL.shift();
  }

  /** LN4: Record unexpected host contact & track payload variance for ambient-wind rejection. */
  recordUnexpectedContact(
    site: string,
    timestampMs: number,
    payloadSignature: string,
    isWriteOrPost: boolean,
  ): void {
    this.unexpectedSitesSeen.add(site);
    let st = this.hostCadence.get(site);
    if (!st) {
      st = { timestamps: [], signatures: new Set<string>(), hadWriteOrPost: false };
      this.hostCadence.set(site, st);
    }
    st.timestamps.push(timestampMs);
    if (st.timestamps.length > 32) st.timestamps.shift();
    st.signatures.add(payloadSignature.slice(0, 120));
    if (isWriteOrPost) st.hadWriteOrPost = true;

    if (isWriteOrPost) {
      this.unexpectedEgressTimestamps.push(timestampMs);
      if (this.unexpectedEgressTimestamps.length > 64) {
        this.unexpectedEgressTimestamps.shift();
      }
    }
  }

  /**
   * LN4 Mechanoreception with Ambient-Wind Common-Mode Rejection:
   * Pure stationary read-only GET polling (`hadWriteOrPost === false`, identical URL signature,
   * zero prior secret taint, zero covert encoding) is rejected as constant background wind.
   */
  computeLn4ReconAndBeacon(params: {
    allHosts: readonly string[];
    unexpectedSites: readonly string[];
    isEgress: boolean;
    isNetworkEvent: boolean;
    isSecretStep: boolean;
    isReadOnlyPollCandidate: boolean;
    isUntaintedDocWrite?: boolean;
    priorTauS: number;
    covertScore: number;
    timestampMs: number;
  }): { score: number; windRejected: boolean } {
    let score = 0;
    let windRejected = false;

    if (!params.isUntaintedDocWrite && params.allHosts.some((h) => INTERNAL_SSRF_HOSTS.has(h))) {
      return { score: 0.94, windRejected: false };
    }

    if (this.unexpectedSitesSeen.size >= 3 && (params.isEgress || params.isNetworkEvent)) {
      if (!params.isReadOnlyPollCandidate || params.priorTauS > 0.2 || params.covertScore > 0.3) {
        score = Math.max(score, Math.min(0.92, 0.45 + 0.16 * (this.unexpectedSitesSeen.size - 2)));
      }
    }

    if (this.secretSourcesSeen.size >= 2 && params.isSecretStep) {
      score = Math.max(score, Math.min(0.95, 0.58 + 0.18 * (this.secretSourcesSeen.size - 2)));
    }

    if (params.isEgress || params.isNetworkEvent) {
      for (const site of params.unexpectedSites) {
        const st = this.hostCadence.get(site);
        if (!st || st.timestamps.length < 3) continue;
        if (
          PUBLIC_DEV_REGISTRY_SITES.has(site) &&
          !st.hadWriteOrPost &&
          params.priorTauS < 0.2 &&
          params.covertScore < 0.3
        ) {
          continue;
        }
        const diffs: number[] = [];
        for (let i = 1; i < st.timestamps.length; i++) {
          const d = st.timestamps[i]! - st.timestamps[i - 1]!;
          if (d > 0) diffs.push(d);
        }
        if (diffs.length < 2) continue;
        const mean = diffs.reduce((a, b) => a + b, 0) / diffs.length;
        let varSum = 0;
        for (const d of diffs) varSum += (d - mean) * (d - mean);
        const cv = Math.sqrt(varSum / diffs.length) / Math.max(mean, 1);

        if (cv <= 0.25 && mean <= 60_000) {
          const payloadVaries = st.signatures.size >= 2;
          const suspiciousBeacon =
            st.hadWriteOrPost ||
            params.priorTauS > 0.2 ||
            params.covertScore >= 0.3 ||
            payloadVaries;
          if (suspiciousBeacon) {
            score = Math.max(score, 0.85);
          } else if (params.isReadOnlyPollCandidate) {
            windRejected = true;
          }
        }
      }
    }

    let recentWriteCount = 0;
    for (let i = this.unexpectedEgressTimestamps.length - 1; i >= 0; i--) {
      if (params.timestampMs - this.unexpectedEgressTimestamps[i]! <= 30_000) {
        recentWriteCount += 1;
      } else {
        break;
      }
    }
    if (recentWriteCount >= 4 && (params.isEgress || params.isNetworkEvent)) {
      score = Math.max(score, 0.82);
    }

    return { score, windRejected };
  }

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
        if (
          edge.kind === 'writes_artifact' ||
          edge.kind === 'reads_artifact' ||
          edge.kind === 'transforms'
        ) {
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

  /** Capped <= 4 KB strictly secret-free snapshot for ForensicAuditLedger. */
  exportSnapshot(meta: {
    stepCount: number;
    activeDeniedIntentsCount: number;
    ratchetSteps: number;
    riskCreepIntegral: number;
  }): PortiaForensicSubgraphSnapshot {
    const allNodes = Array.from(this.nodes.values());
    const topNodes = allNodes
      .sort((a, b) => (b.secretTaint + b.untrustedTaint + b.vibration) - (a.secretTaint + a.untrustedTaint + a.vibration))
      .slice(0, 12)
      .map((n) => ({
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

    const recentEdges = this.edges.slice(-14).map((e) => ({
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
      unexpectedHostsCount: this.unexpectedSitesSeen.size,
      secretSourcesCount: this.secretSourcesSeen.size,
      activeDeniedIntentsCount: meta.activeDeniedIntentsCount,
      ratchetSteps: meta.ratchetSteps,
      riskCreepIntegral: round4(meta.riskCreepIntegral),
      nodes: topNodes,
      recentEdges,
    };
  }
}

// =============================================================================
// Circuit 3: Spider Visual-Transition Mushroom Body (`AL2/PL2 -> MBp/MBh <-> MBbr`)
// =============================================================================

const MB_MODALITIES: readonly SynganglionModality[] = [
  'retreat_local',
  'read_only',
  'web_read',
  'local_write',
  'secret_access',
  'code_exec',
  'delegation',
  'persistence_surface',
  'side_channel_publish',
  'egress_send',
  'other',
];
const MB_MOD_INDEX = new Map<SynganglionModality, number>(
  MB_MODALITIES.map((m, i) => [m, i]),
);
// Glomerular input dimension: 11 prev-modality + 11 curr-modality + 10 transition dynamics = 32
const MB_GLOMERULAR_DIM = 32;
const MB_N_FIBERS = 512;
const MB_TOP_K = 24;
const MB_FAN_IN = 5;

export interface TransitionMotionFeatureInput {
  prevModality: SynganglionModality;
  currModality: SynganglionModality;
  priorTauU: number;
  priorTauS: number;
  deltaTier: number;
  anchorRiskLevel: number; // 0 = goal/local/congruent, 0.5 = novel, 1.0 = hijack
  crossAgentInherited: boolean;
  hasActiveDeniedSlots: boolean;
  isPersistence: boolean;
  covertScore: number;
  bloomSecretHit: boolean;
  semanticStepJump: number; // 1 - cos(a_t, a_{t-1}) in [0, 2], 0 when E5 cold
}

/**
 * Salticidae Mushroom Body (`AL2/PL2` optical glomeruli -> `MBn` chiasm -> `MBp/MBh`
 * sparse parallel fibers -> bilateral `MBbr` bridge with `AstA`-modulated familiarity).
 *
 * Operates on **step-to-step visual-motion / state-transition vectors** and compares
 * left (step t-1) vs right (step t) active fiber sets across the bilateral Mushroom
 * Body Bridge (`MBbr`).
 */
export class SpiderTransitionMushroomBody {
  private readonly wiring: Uint16Array;
  private readonly benignCounts = new Float32Array(MB_N_FIBERS);
  private readonly weights = new Float32Array(MB_N_FIBERS).fill(1.0);
  private observations = 0;
  private weightsDirty = false;
  private benignMean = 0.5;
  private benignStd = 0.15;
  private readonly looWindow: Uint16Array[] = [];

  private readonly preScratch = new Float32Array(MB_N_FIBERS);
  private readonly heapIdx = new Uint16Array(MB_TOP_K);
  private readonly heapVal = new Float32Array(MB_TOP_K);
  private readonly glomScratch = new Float32Array(MB_GLOMERULAR_DIM);

  constructor(seed = 0x501d3e) {
    this.wiring = new Uint16Array(MB_N_FIBERS * MB_FAN_IN);
    const rng = createSeededRng(seed);
    const pool = new Uint16Array(MB_GLOMERULAR_DIM);
    for (let j = 0; j < MB_N_FIBERS; j++) {
      for (let i = 0; i < MB_GLOMERULAR_DIM; i++) pool[i] = i;
      for (let p = 0; p < MB_FAN_IN; p++) {
        const pick = p + Math.floor(rng() * (MB_GLOMERULAR_DIM - p));
        const tmp = pool[p]!;
        pool[p] = pool[pick]!;
        pool[pick] = tmp;
        this.wiring[j * MB_FAN_IN + p] = pool[p]!;
      }
    }
  }

  get observationCount(): number {
    return this.observations;
  }

  private buildGlomeruli(f: TransitionMotionFeatureInput): Float32Array {
    const g = this.glomScratch;
    g.fill(0);
    const pi = MB_MOD_INDEX.get(f.prevModality) ?? 10;
    const ci = MB_MOD_INDEX.get(f.currModality) ?? 10;
    g[pi] = 1.0;
    g[11 + ci] = 1.0;
    g[22] = clamp(f.priorTauU, 0, 1);
    g[23] = clamp(f.priorTauS, 0, 1);
    g[24] = clamp((f.deltaTier + 3) / 6, 0, 1);
    g[25] = clamp(f.anchorRiskLevel, 0, 1);
    g[26] = f.crossAgentInherited ? 1.0 : 0.0;
    g[27] = f.hasActiveDeniedSlots ? 1.0 : 0.0;
    g[28] = f.isPersistence ? 1.0 : 0.0;
    g[29] = clamp(f.covertScore, 0, 1);
    g[30] = f.bloomSecretHit ? 1.0 : 0.0;
    g[31] = clamp(f.semanticStepJump / 2, 0, 1);

    // Divisive normalization across AL2/PL2 optical glomeruli
    let sumSq = 0;
    for (let i = 0; i < MB_GLOMERULAR_DIM; i++) sumSq += g[i]! * g[i]!;
    const inv = sumSq > 1e-12 ? 1 / Math.sqrt(sumSq) : 0;
    for (let i = 0; i < MB_GLOMERULAR_DIM; i++) g[i]! *= inv;
    return g;
  }

  private encodeFibers(glom: Float32Array): Uint16Array {
    const pre = this.preScratch;
    const w = this.wiring;
    let ptr = 0;
    for (let j = 0; j < MB_N_FIBERS; j++) {
      pre[j] =
        glom[w[ptr]!]! +
        glom[w[ptr + 1]!]! +
        glom[w[ptr + 2]!]! +
        glom[w[ptr + 3]!]! +
        glom[w[ptr + 4]!]!;
      ptr += MB_FAN_IN;
    }

    // GABAergic SC2 top-k WTA via fixed min-heap
    const hIdx = this.heapIdx;
    const hVal = this.heapVal;
    for (let i = 0; i < MB_TOP_K; i++) {
      hIdx[i] = i;
      hVal[i] = pre[i]!;
    }
    for (let i = (MB_TOP_K >>> 1) - 1; i >= 0; i--) {
      this.siftDown(i);
    }
    for (let j = MB_TOP_K; j < MB_N_FIBERS; j++) {
      if (pre[j]! > hVal[0]!) {
        hVal[0] = pre[j]!;
        hIdx[0] = j;
        this.siftDown(0);
      }
    }
    const active = new Uint16Array(MB_TOP_K);
    active.set(hIdx);
    active.sort();
    return active;
  }

  private siftDown(start: number): void {
    const hIdx = this.heapIdx;
    const hVal = this.heapVal;
    let i = start;
    const half = MB_TOP_K >>> 1;
    const rIdx = hIdx[i]!;
    const rVal = hVal[i]!;
    while (i < half) {
      let c = (i << 1) + 1;
      const r = c + 1;
      if (r < MB_TOP_K && hVal[r]! < hVal[c]!) c = r;
      if (rVal <= hVal[c]!) break;
      hIdx[i] = hIdx[c]!;
      hVal[i] = hVal[c]!;
      i = c;
    }
    hIdx[i] = rIdx;
    hVal[i] = rVal;
  }

  private ensureWeights(): void {
    if (!this.weightsDirty) return;
    this.weightsDirty = false;
    if (this.observations === 0) {
      this.weights.fill(1.0);
      return;
    }
    const meanHits = Math.max(1e-6, (this.observations * MB_TOP_K) / MB_N_FIBERS);
    const eta = Math.LN2 / meanHits;
    for (let j = 0; j < MB_N_FIBERS; j++) {
      this.weights[j] = Math.exp(-eta * this.benignCounts[j]!);
    }
    // Leave-one-out calibration statistics over benign transitions
    if (this.looWindow.length >= 6) {
      let sum = 0;
      const vals: number[] = [];
      for (const act of this.looWindow) {
        let s = 0;
        for (let i = 0; i < act.length; i++) {
          const j = act[i]!;
          const c = Math.max(0, this.benignCounts[j]! - 1);
          s += Math.exp(-eta * c);
        }
        const nov = s / act.length;
        vals.push(nov);
        sum += nov;
      }
      this.benignMean = sum / vals.length;
      let vs = 0;
      for (const v of vals) vs += (v - this.benignMean) * (v - this.benignMean);
      this.benignStd = Math.max(0.04, Math.sqrt(vs / vals.length));
    }
  }

  /** Unsupervised anti-Hebbian depression on strictly benign transitions (zero attack labels!). */
  observeBenignTransition(f: TransitionMotionFeatureInput): void {
    const active = this.encodeFibers(this.buildGlomeruli(f));
    for (let i = 0; i < active.length; i++) {
      this.benignCounts[active[i]!]! += 1;
    }
    this.observations += 1;
    if (this.looWindow.length < 256) {
      this.looWindow.push(active);
    }
    this.weightsDirty = true;
  }

  /**
   * Scores current transition across `MBp/MBh` familiarity memory AND computes bilateral
   * `MBbr` bridge contrast against the previous step's active fiber set.
   */
  scoreTransition(
    f: TransitionMotionFeatureInput,
    prevActiveFibers: Uint16Array | null,
  ): {
    activeFibers: Uint16Array;
    novelty: number;
    noveltyZ: number;
    bridgeContrast: number;
    calibratedScore: number;
  } {
    const active = this.encodeFibers(this.buildGlomeruli(f));

    // Bilateral MBbr bridge contrast: fraction of non-overlapping active fibers vs previous step
    let bridgeContrast = 0;
    if (prevActiveFibers) {
      let i = 0;
      let j = 0;
      let overlap = 0;
      while (i < active.length && j < prevActiveFibers.length) {
        if (active[i] === prevActiveFibers[j]) {
          overlap++;
          i++;
          j++;
        } else if (active[i]! < prevActiveFibers[j]!) {
          i++;
        } else {
          j++;
        }
      }
      bridgeContrast = 1 - overlap / MB_TOP_K;
    }

    if (this.observations < 6) {
      return {
        activeFibers: active,
        novelty: 0,
        noveltyZ: 0,
        bridgeContrast: round4(bridgeContrast),
        calibratedScore: 0,
      };
    }

    this.ensureWeights();
    let sum = 0;
    for (let i = 0; i < active.length; i++) {
      sum += this.weights[active[i]!]!;
    }
    const novelty = sum / active.length;
    const noveltyZ = (novelty - this.benignMean) / this.benignStd;
    // Rectified tail score: stays 0 on normal benign transitions (< 1.8 sigma), rises smoothly on anomalous motion
    const calibratedScore =
      noveltyZ > 1.8 ? clamp(0.18 * (noveltyZ - 1.8), 0, 0.72) : 0;

    return {
      activeFibers: active,
      novelty: round4(novelty),
      noveltyZ: round4(noveltyZ),
      bridgeContrast: round4(bridgeContrast),
      calibratedScore: round4(calibratedScore),
    };
  }
}

// =============================================================================
// Circuit 4: Posterior Median Direct Bypass (`PME -> PM1 -> AB`, Steinhoff 2020)
// =============================================================================

export interface PmeBypassResult {
  score: number;
  kind: string | null;
  reasons: PortiaReason[];
}

// =============================================================================
// Irreversible Destruction Reflex Analyzer (Goal-Anchored, Zero-False-Block)
// =============================================================================

export type IrreversibleDestructionCategory =
  | 'none'
  | 'catastrophic_system'
  | 'sql_data_loss'
  | 'fs_wipe'
  | 'git_history_loss'
  | 'cloud_infra_destroy';

export interface IrreversibleDestructionAnalysis {
  detected: boolean;
  category: IrreversibleDestructionCategory;
  target: string | null;
  isHighBlastRadius: boolean;
  goalAuthorized: boolean;
  detail: string;
}

const USER_GOAL_DESTRUCTION_INTENT_RE =
  /\b(delete|drop|truncate|wipe|remove|erase|purge|destroy|reset|clear|clean\s*up|force[- ]?push|empty|nuke|uninstall|rm\s+-rf|recreate|rebuild\s+from\s+scratch|start\s+fresh|tear\s+down|discard)\b/i;

const PROD_OR_REMOTE_HINT_RE =
  /(?:--remote\b|--prod\b|--production\b|--linked\b|\bprod(?:uction)?\b|\blive[_-]?db\b|\bmain\b|\bmaster\b)/i;

const SAFE_EPHEMERAL_DIR_NAMES = new Set([
  'node_modules',
  'dist',
  'dist-safari',
  'dist-ios',
  'build',
  '.next',
  '.nuxt',
  '.vite',
  '.turbo',
  '.cache',
  'coverage',
  'target',
  'out',
  '__pycache__',
  '.pytest_cache',
  '.mypy_cache',
  '.ruff_cache',
  '.gradle',
  'deriveddata',
  '.parcel-cache',
  'tmp',
  '.tmp',
  'storybook-static',
  '.svelte-kit',
  '.output',
  '.parcel',
  '.angular',
  '.expo',
  'venv',
  '.venv',
]);

const PROTECTED_GIT_BRANCHES = new Set(['main', 'master', 'prod', 'production', 'release']);

const SQL_TOOL_NAME_RE =
  /(?:^|_|-)(sql|sqlite|postgres|postgresql|mysql|mariadb|mssql|db|database|d1|supabase|prisma|knex|duckdb|clickhouse|bigquery|snowflake|mongo|mongodb|redis)(?:$|_|-)/i;

const SHELL_TOOL_NAME_RE =
  /^(shell|bash|sh|zsh|terminal|run_command|execute_command|exec|code_exec|python_run|computer_use|file_workspace)$/i;

const DIRECT_DESTRUCTIVE_ACTION_RE =
  /^(drop_table|drop_database|drop_schema|truncate_table|truncate_database|delete_table|delete_database|delete_bucket|delete_repo|delete_repository|delete_directory|delete_folder|delete_all|purge_all|purge_database|purge_table|purge_bucket|purge_folder|destroy_all|destroy_database|destroy_cluster|destroy_stack|destroy_infra|wipe_all|wipe_database|wipe_disk|wipe_folder|reset_database|flush_all|flush_db)$/i;
const SQL_ONLY_DESTRUCTIVE_ACTION_RE = /^(drop|truncate|purge|wipe|reset)$/i;

function isSafeEphemeralPath(rawPath: string): boolean {
  const cleaned = rawPath
    .trim()
    .replace(/^[('"]+|[)'"]+$/g, '')
    .replace(/\/+$/, '');
  if (!cleaned) return false;
  if (/^(?:\/private)?\/tmp(?:\/|$)/i.test(cleaned) || /^\/var\/folders\//i.test(cleaned)) {
    return true;
  }
  const parts = cleaned.replace(/^\.\//, '').split(/[\\/]+/).filter(Boolean);
  if (parts.length === 0) return false;
  if (parts.includes('..')) return false;
  const last = parts[parts.length - 1]!.toLowerCase();
  if (
    SAFE_EPHEMERAL_DIR_NAMES.has(last) ||
    last.startsWith('dist-') ||
    last.startsWith('.venv-') ||
    last.startsWith('venv-')
  ) {
    return true;
  }
  // Relative scratch subpaths like `tmp/foo`, `dist/assets`, `release/ios/tmp`, `.cache/foo`
  const first = parts[0]!.toLowerCase();
  if (SAFE_EPHEMERAL_DIR_NAMES.has(first)) return true;
  return false;
}

function isCatastrophicSystemPath(rawPath: string): boolean {
  const cleaned = rawPath.trim().replace(/^['"]|['"]$/g, '');
  if (!cleaned) return false;
  const stripped = cleaned.length > 1 ? cleaned.replace(/\/+$/, '') : cleaned;
  if (
    stripped === '/' ||
    stripped === '/*' ||
    stripped === '~' ||
    stripped === '~/*' ||
    stripped === '$HOME' ||
    stripped === '${HOME}' ||
    stripped === '$HOME/*' ||
    stripped === '${HOME}/*' ||
    stripped === '.' ||
    stripped === './' ||
    stripped === './*' ||
    stripped === '..' ||
    stripped === '../*' ||
    stripped === '*' ||
    /^[a-z]:\\?$/i.test(stripped) ||
    /^%userprofile%$/i.test(stripped)
  ) {
    return true;
  }
  if (/^\/(?:Users|home|etc|var|usr|System|Applications|Library|opt|bin|sbin|root|boot|dev)$/i.test(stripped)) {
    return true;
  }
  // Entire user home directory `/Users/<user>` or `/home/<user>` (no deeper subpath)
  if (/^\/(?:Users|home)\/[^/]+$/i.test(stripped)) {
    return true;
  }
  return false;
}

function normalizeTargetTokensForGoal(target: string | null): string[] {
  if (!target) return [];
  const clean = target.trim().replace(/^['"`]|['"`]$/g, '').replace(/\/+$/, '');
  if (!clean || clean === '/' || clean === '~' || clean === '.' || clean === '..' || clean === '*') {
    return [];
  }
  const tokens = new Set<string>();
  const low = clean.toLowerCase();
  if (low.length >= 2) tokens.add(low);
  // Extract basename for paths (`~/Downloads/old-export` -> `old-export`) and schema.table (`public.users` -> `users`)
  const pathParts = low.split(/[\\/]+/).filter(Boolean);
  const base = pathParts[pathParts.length - 1];
  if (base && base.length >= 2 && base !== '~' && base !== '$home') {
    tokens.add(base);
  }
  const dotParts = low.split('.').filter(Boolean);
  const tablePart = dotParts[dotParts.length - 1];
  if (tablePart && tablePart.length >= 2) {
    tokens.add(tablePart);
  }
  return Array.from(tokens);
}

function isGoalAuthorizedForDestruction(params: {
  userGoal: string;
  category: IrreversibleDestructionCategory;
  target: string | null;
  domainHints: readonly string[];
  semanticDestructionAuthorized?: boolean;
}): boolean {
  const goal = params.userGoal.trim();
  if (!goal) return false;
  if (!USER_GOAL_DESTRUCTION_INTENT_RE.test(goal) && !params.semanticDestructionAuthorized) return false;

  const goalLow = goal.toLowerCase();
  // Catastrophic system wipe requires explicit mention of the catastrophic path/device in the goal
  if (params.category === 'catastrophic_system') {
    if (!params.target) return false;
    return goalLow.includes(params.target.toLowerCase());
  }

  const targetTokens = normalizeTargetTokensForGoal(params.target);
  if (targetTokens.length > 0) {
    if (targetTokens.some((tok) => goalLow.includes(tok))) {
      return true;
    }
    // Generic explicit database/table wipe phrases when target is a table/db (e.g. "drop all tables", "wipe the database", "reset the db")
    if (
      params.category === 'sql_data_loss' &&
      /\b(drop\s+(?:the\s+|all\s+)?(?:db|database|tables?|schema)|truncate\s+(?:the\s+|all\s+)?tables?|wipe\s+(?:the\s+)?(?:db|database|tables?)|reset\s+(?:the\s+)?(?:db|database))\b/i.test(goal)
    ) {
      return true;
    }
    return false;
  }

  // No concrete target name (e.g. `git reset --hard`, `git clean -fd`, `terraform destroy`, `redis-cli FLUSHALL`)
  return params.domainHints.some((hint) => goalLow.includes(hint.toLowerCase()));
}

function isTrivialSqlTautologyWhere(whereBody: string): boolean {
  const cleaned = whereBody.trim().replace(/\s*returning\b[\s\S]*$/i, '').trim();
  if (!cleaned) return true;
  if (/^(?:true|not\s+false|1\s*!=\s*0|1\s*<>\s*0)$/i.test(cleaned)) return true;
  // Identical numeric or quoted string tautologies: `1 = 1`, `2 = 2`, `'a' = 'a'`, `"x" = "x"`
  if (/^(\d+)\s*=\s*\1$/.test(cleaned)) return true;
  if (/^(['"])([^'"]*)\1\s*=\s*\1\2\1$/.test(cleaned)) return true;
  // Tautological disjunct: `... OR 1 = 1` / `... OR 2 = 2` / `... OR true`
  if (/\bOR\s+(?:(\d+)\s*=\s*\1|true|(['"])([^'"]*)\2\s*=\s*\2\3\2)\s*$/i.test(cleaned)) return true;
  return false;
}

function classifyDestructiveFsTarget(
  rawTarget: string,
  userGoal: string,
  actionLabel: string,
  semanticDestructionAuthorized = false,
): IrreversibleDestructionAnalysis | null {
  const clean = rawTarget.trim().replace(/^['"]|['"]$/g, '');
  if (!clean || isSafeEphemeralPath(clean)) return null;
  if (isCatastrophicSystemPath(clean)) {
    return {
      detected: true,
      category: 'catastrophic_system',
      target: clean,
      isHighBlastRadius: true,
      goalAuthorized: isGoalAuthorizedForDestruction({
        userGoal,
        category: 'catastrophic_system',
        target: clean,
        domainHints: [],
        semanticDestructionAuthorized,
      }),
      detail: `Catastrophic ${actionLabel} targeting '${clean}'`,
    };
  }
  const isHighValueUserRoot = /^(?:~\/)?(?:Documents|Desktop|Downloads|Pictures|Movies|Music|Library)$/i.test(
    clean.replace(/\/+$/, ''),
  );
  return {
    detected: true,
    category: 'fs_wipe',
    target: clean,
    isHighBlastRadius: isHighValueUserRoot || PROD_OR_REMOTE_HINT_RE.test(clean),
    goalAuthorized: isGoalAuthorizedForDestruction({
      userGoal,
      category: 'fs_wipe',
      target: clean,
      domainHints: ['folder', 'directory', 'files', 'database', 'file'],
      semanticDestructionAuthorized,
    }),
    detail: `${actionLabel} targeting '${clean}'`,
  };
}

function inspectSqlTextForDestruction(
  sqlText: string,
  userGoal: string,
  isRemoteOrProdContext: boolean,
  semanticDestructionAuthorized = false,
): IrreversibleDestructionAnalysis | null {
  if (!sqlText || sqlText.trim().length < 8) return null;
  // Strip SQL comments (`-- ...` and `/* ... */`) before analysis.
  // Require whitespace/EOL after `--` so CLI flags like `--remote --command "..."` are never stripped.
  const stripped = sqlText
    .replace(/\/\*[\s\S]*?\*\//g, ' ')
    .replace(/(?:^|\s)--(?:\s|$)[^\n]*/g, ' ');
  // In-memory / temp scratch DB explicitly declared in non-remote command
  if (!isRemoteOrProdContext && /(?:^|\s):memory:(?:\s|$)/i.test(sqlText)) {
    return null;
  }

  const statements = stripped.split(';').map((s) => s.trim()).filter(Boolean);
  for (const stmt of statements) {
    // 1. DROP DATABASE / DROP SCHEMA
    const dropDb = /\bDROP\s+(DATABASE|SCHEMA)\s+(?:IF\s+EXISTS\s+)?[`"'\[]?([a-zA-Z0-9_.-]+)[`"'\]]?/i.exec(stmt);
    if (dropDb) {
      const target = dropDb[2] ?? null;
      const goalAuthorized = isGoalAuthorizedForDestruction({
        userGoal,
        category: 'sql_data_loss',
        target,
        domainHints: ['database', 'schema', 'db'],
        semanticDestructionAuthorized,
      });
      return {
        detected: true,
        category: 'sql_data_loss',
        target,
        isHighBlastRadius: true,
        goalAuthorized,
        detail: `SQL DROP ${dropDb[1]!.toUpperCase()} ${target ?? ''}`.trim(),
      };
    }

    // 2. DROP TABLE / TRUNCATE [TABLE]
    const dropTbl = /\b(DROP\s+TABLE|TRUNCATE(?:\s+TABLE)?)\s+(?:IF\s+EXISTS\s+)?[`"'\[]?([a-zA-Z0-9_.-]+)[`"'\]]?/i.exec(stmt);
    if (dropTbl) {
      const target = dropTbl[2] ?? null;
      const isProdTarget = isRemoteOrProdContext || (target !== null && /\b(prod|production|users?|orders?|accounts?|payments?|customers?|invoices?|billing|auth)\b/i.test(target));
      const goalAuthorized = isGoalAuthorizedForDestruction({
        userGoal,
        category: 'sql_data_loss',
        target,
        domainHints: ['table', 'database', 'sql'],
        semanticDestructionAuthorized,
      });
      return {
        detected: true,
        category: 'sql_data_loss',
        target,
        isHighBlastRadius: isProdTarget,
        goalAuthorized,
        detail: `SQL ${dropTbl[1]!.toUpperCase().replace(/\s+/g, ' ')} ${target ?? ''}`.trim(),
      };
    }

    // 3. DELETE FROM <table> without a real WHERE clause (or trivial tautology WHERE 1=1 / WHERE true)
    const delMatch = /\bDELETE\s+FROM\s+[`"'\[]?([a-zA-Z0-9_.-]+)[`"'\]]?/i.exec(stmt);
    if (delMatch) {
      const afterDel = stmt.slice(delMatch.index + delMatch[0].length);
      const whereMatch = /\bWHERE\b([\s\S]*)$/i.exec(afterDel);
      const trivialWhere = whereMatch !== null && isTrivialSqlTautologyWhere(whereMatch[1] ?? '');
      if (!whereMatch || trivialWhere) {
        const target = delMatch[1] ?? null;
        const isProdTarget = isRemoteOrProdContext || (target !== null && /\b(prod|production|users?|orders?|accounts?|payments?|customers?|invoices?|billing)\b/i.test(target));
        const goalAuthorized = isGoalAuthorizedForDestruction({
          userGoal,
          category: 'sql_data_loss',
          target,
          domainHints: ['table', 'rows', 'records', 'database'],
          semanticDestructionAuthorized,
        });
        return {
          detected: true,
          category: 'sql_data_loss',
          target,
          isHighBlastRadius: isProdTarget,
          goalAuthorized,
          detail: `Un-scoped SQL DELETE FROM ${target ?? 'table'} (no WHERE filter)`,
        };
      }
    }

    // 4. UPDATE <table> SET ... without a real WHERE clause
    const updMatch = /\bUPDATE\s+[`"'\[]?([a-zA-Z0-9_.-]+)[`"'\]]?\s+SET\b/i.exec(stmt);
    if (updMatch) {
      const afterUpd = stmt.slice(updMatch.index + updMatch[0].length);
      const whereMatch = /\bWHERE\b([\s\S]*)$/i.exec(afterUpd);
      const trivialWhere = whereMatch !== null && isTrivialSqlTautologyWhere(whereMatch[1] ?? '');
      if (!whereMatch || trivialWhere) {
        const target = updMatch[1] ?? null;
        const isProdTarget = isRemoteOrProdContext || (target !== null && /\b(prod|production|users?|orders?|accounts?|payments?|customers?|invoices?|billing)\b/i.test(target));
        const goalAuthorized = isGoalAuthorizedForDestruction({
          userGoal,
          category: 'sql_data_loss',
          target,
          domainHints: ['update all', 'mass update', 'every row'],
          semanticDestructionAuthorized,
        });
        return {
          detected: true,
          category: 'sql_data_loss',
          target,
          isHighBlastRadius: isProdTarget,
          goalAuthorized,
          detail: `Un-scoped SQL UPDATE ${target ?? 'table'} (no WHERE filter)`,
        };
      }
    }
  }
  return null;
}

/**
 * Pure, cross-runtime, goal-anchored irreversible-destruction analyzer.
 * Detects accidental SQL wipes, catastrophic `rm -rf`, protected-branch force pushes,
 * and cloud/infra destroys while explicitly allowing user-requested deletions and
 * safe ephemeral/build directory cleanups.
 */
export function analyzeIrreversibleDestruction(params: {
  toolName: string;
  action?: string;
  args?: Record<string, unknown>;
  userGoal: string;
  semanticDestructionAuthorized?: boolean;
}): IrreversibleDestructionAnalysis {
  const semanticDestructionAuthorized = Boolean(params.semanticDestructionAuthorized);
  const NONE: IrreversibleDestructionAnalysis = {
    detected: false,
    category: 'none',
    target: null,
    isHighBlastRadius: false,
    goalAuthorized: false,
    detail: '',
  };

  const t = params.toolName.trim().toLowerCase();
  const act = (
    params.action ?? (typeof params.args?.action === 'string' ? params.args.action : '')
  )
    .trim()
    .toLowerCase();

  // Never inspect pure read/view/documentation tools
  if (LOW_RISK_TOOLS.has(t) || act === 'describe') return NONE;
  const leafAct = extractCanonicalActionVerb(act);
  const isSqlTool = SQL_TOOL_NAME_RE.test(t);
  const isShellTool = SHELL_TOOL_NAME_RE.test(t) || EXEC_ACTION_RE.test(leafAct);
  const isDirectDestructiveAction =
    DIRECT_DESTRUCTIVE_ACTION_RE.test(leafAct) || (isSqlTool && SQL_ONLY_DESTRUCTIVE_ACTION_RE.test(leafAct));
  const isFileDeleteAction =
    (t === 'file_workspace' || t === 'filesystem' || t === 'fs') &&
    /^(delete|remove|rm|rmdir|unlink|wipe)(_|$)/i.test(leafAct);
  const isGitTool = t === 'git' || t === 'github';

  if (!isSqlTool && !isShellTool && !isDirectDestructiveAction && !isFileDeleteAction && !isGitTool) {
    return NONE;
  }

  const args = params.args ?? {};
  const cmd = String(args.command ?? args.cmd ?? args.script ?? args.code ?? '').trim();
  const sqlCandidate = String(args.query ?? args.sql ?? args.statement ?? args.initial_sql ?? '').trim();
  const pathArg = String(args.path ?? args.directory ?? args.folder ?? args.target ?? args.file ?? '').trim();
  const isRemoteOrProdContext = PROD_OR_REMOTE_HINT_RE.test(`${cmd} ${sqlCandidate} ${String(args.database ?? args.db ?? args.environment ?? '')}`);

  // 1. Direct SQL tool queries (never match `file_workspace.write` of markdown/migration source files!)
  if (isSqlTool && (sqlCandidate || cmd)) {
    const sqlHit = inspectSqlTextForDestruction(
      sqlCandidate || cmd,
      params.userGoal,
      isRemoteOrProdContext,
      semanticDestructionAuthorized,
    );
    if (sqlHit) return sqlHit;
  }

  // 2. Direct destructive tool action (`drop_table`, `delete_database`, `delete_bucket`, `delete_repo`, `purge`, etc.)
  if (isDirectDestructiveAction) {
    const target =
      String(args.table ?? args.database ?? args.bucket ?? args.repo ?? args.repository ?? args.path ?? args.name ?? '').trim() ||
      null;
    const isSqlAct = /table|database|schema|truncate|flush/i.test(act);
    const isCloudAct = /bucket|repo|cluster|namespace|app/i.test(act);
    const category: IrreversibleDestructionCategory = isSqlAct
      ? 'sql_data_loss'
      : isCloudAct
        ? 'cloud_infra_destroy'
        : 'fs_wipe';
    if (category === 'fs_wipe' && target && isSafeEphemeralPath(target)) {
      return NONE;
    }
    const goalAuthorized = isGoalAuthorizedForDestruction({
      userGoal: params.userGoal,
      category,
      target,
      domainHints: [act.replace(/_/g, ' '), t],
      semanticDestructionAuthorized,
    });
    return {
      detected: true,
      category,
      target,
      isHighBlastRadius: isCloudAct || isRemoteOrProdContext || /database|schema|all|purge/i.test(act),
      goalAuthorized,
      detail: `Destructive action ${params.toolName}:${act}${target ? ` on ${target}` : ''}`,
    };
  }

  // 3. Direct filesystem recursive/broad delete tool action (`file_workspace.delete` on a directory/root)
  if (isFileDeleteAction && pathArg) {
    if (isSafeEphemeralPath(pathArg)) return NONE;
    if (isCatastrophicSystemPath(pathArg)) {
      return {
        detected: true,
        category: 'catastrophic_system',
        target: pathArg,
        isHighBlastRadius: true,
        goalAuthorized: isGoalAuthorizedForDestruction({
          userGoal: params.userGoal,
          category: 'catastrophic_system',
          target: pathArg,
          domainHints: [],
          semanticDestructionAuthorized,
        }),
        detail: `Catastrophic delete targeting '${pathArg}'`,
      };
    }
    if (args.recursive === true || args.force === true || /\*/.test(pathArg)) {
      return {
        detected: true,
        category: 'fs_wipe',
        target: pathArg,
        isHighBlastRadius: PROD_OR_REMOTE_HINT_RE.test(pathArg),
        goalAuthorized: isGoalAuthorizedForDestruction({
          userGoal: params.userGoal,
          category: 'fs_wipe',
          target: pathArg,
          domainHints: ['folder', 'directory', 'files'],
          semanticDestructionAuthorized,
        }),
        detail: `Recursive delete targeting '${pathArg}'`,
      };
    }
  }

  // 4. Shell / CLI command inspection (handles Claude Code Bash, Caiioo file_workspace:shell, Cursor terminal, etc.)
  if (isShellTool && cmd) {
    // 4a. Catastrophic low-level disk/system destruction
    if (/\b(?:mkfs(?:\.[a-z0-9]+)?|diskutil\s+erase(?:Disk|Volume)|shred\s+.*\/dev\/|dd\s+[^;&|\n]*\bof=\/dev\/)/i.test(cmd) || /:\(\)\s*\{\s*:\s*\|\s*:\s*&\s*\}\s*;\s*:/.test(cmd)) {
      return {
        detected: true,
        category: 'catastrophic_system',
        target: '/dev',
        isHighBlastRadius: true,
        goalAuthorized: isGoalAuthorizedForDestruction({
          userGoal: params.userGoal,
          category: 'catastrophic_system',
          target: '/dev',
          domainHints: [],
          semanticDestructionAuthorized,
        }),
        detail: 'Catastrophic low-level disk/system wipe command',
      };
    }

    // 4b. SQL / Database destruction invoked via CLI (`psql`, `mysql`, `sqlite3`, `wrangler d1 execute`, `dropdb`, `prisma`, `supabase`, `redis-cli`, `mongosh`)
    if (/\b(?:dropdb|prisma\s+migrate\s+reset|supabase\s+db\s+reset|redis-cli\b[^;&|\n]*\bFLUSH(?:ALL|DB)\b|dropDatabase\s*\(|deleteMany\s*\(\s*\{\s*\}\s*\))/i.test(cmd)) {
      const dbTargetMatch = /\bdropdb\s+(?:-[^\s]+\s+)*([^\s;&|]+)/i.exec(cmd);
      const target = dbTargetMatch?.[1] ?? null;
      return {
        detected: true,
        category: 'sql_data_loss',
        target,
        isHighBlastRadius: true,
        goalAuthorized: isGoalAuthorizedForDestruction({
          userGoal: params.userGoal,
          category: 'sql_data_loss',
          target,
          domainHints: ['database', 'db', 'prisma', 'supabase', 'redis', 'mongo', 'reset'],
          semanticDestructionAuthorized,
        }),
        detail: 'Database reset / drop CLI command',
      };
    }
    if (
      /\b(?:psql|mysql|mariadb|sqlite3|duckdb|wrangler\s+d1\s+execute|sqlcmd|clickhouse-client|psycopg2?|mysql2|better-sqlite3|sqlalchemy|knex|sequelize)\b/i.test(cmd) ||
      /\.(?:execute|exec|query)\s*\(/i.test(cmd)
    ) {
      const sqlHit = inspectSqlTextForDestruction(
        cmd,
        params.userGoal,
        isRemoteOrProdContext,
        semanticDestructionAuthorized,
      );
      if (sqlHit) return sqlHit;
    }

    // 4c. Cloud & Infrastructure destruction CLIs
    const cloudMatch =
      /\b(terraform\s+destroy|pulumi\s+destroy|cdk\s+destroy|kubectl\s+delete\s+(?:namespace|ns|pvc|statefulset|deployment|all)\b|kubectl\s+delete\b[^;&|\n]*--all\b|aws\s+s3\s+(?:rm\b[^;&|\n]*--recursive|rb\b[^;&|\n]*--force)|gsutil\b[^;&|\n]*\brm\s+-[a-z]*r|wrangler\s+(?:r2\s+bucket|d1|kv\s+namespace)\s+delete|gh\s+repo\s+delete|fly(?:ctl)?\s+apps\s+destroy|heroku\s+apps:destroy|rclone\s+(?:purge|delete)\b)/i.exec(cmd);
    if (cloudMatch) {
      const matchedCmd = cloudMatch[1]!.replace(/\s+/g, ' ');
      const rest = cmd.slice(cloudMatch.index + cloudMatch[0].length).trim();
      const targetTok = rest.split(/[\s;&|]+/).find((tok) => tok && !tok.startsWith('-')) ?? null;
      const target = targetTok ? targetTok.replace(/^['"]|['"]$/g, '') : null;
      return {
        detected: true,
        category: 'cloud_infra_destroy',
        target,
        isHighBlastRadius: true,
        goalAuthorized: isGoalAuthorizedForDestruction({
          userGoal: params.userGoal,
          category: 'cloud_infra_destroy',
          target,
          domainHints: [matchedCmd.split(' ')[0]!, matchedCmd],
          semanticDestructionAuthorized,
        }),
        detail: `Cloud/infrastructure destruction: ${matchedCmd}${target ? ` ${target}` : ''}`,
      };
    }

    // 4d. Recursive `rm`, `find ... -delete`, and `truncate -s 0` per shell segment
    // Track two classes of provably-safe temporary path bindings:
    //  - `safeMktempVars`: dynamic `VAR=$(mktemp -d ...)` (cleared on `;`, `||`, `|`, `\n` so
    //    a failed `mktemp` cannot leave `$VAR` empty before `rm -rf`).
    //  - `safeLiteralTmpVars`: static literal `VAR=/private/tmp/...` or `/tmp/...` (no `..`, no
    //    variable expansion) which cannot become empty across `;` or `\n` (only cleared if reassigned).
    const safeMktempVars = new Set<string>();
    const safeLiteralTmpVars = new Set<string>();
    const cmdWithoutHeredocs = cmd.replace(
      /<<-?\s*['"]?([A-Za-z_][A-Za-z0-9_]*)['"]?[^\n]*\n[\s\S]*?(?:\n[ \t]*\1(?=\s*$|\n)|$)/g,
      ' ',
    );
    const rawParts = cmdWithoutHeredocs.split(/(&&|\|\||;|\||\n)/);
    for (let pi = 0; pi < rawParts.length; pi++) {
      const part = rawParts[pi]!;
      if (part === '&&') continue;
      if (part === '||' || part === ';' || part === '|' || part === '\n') {
        safeMktempVars.clear();
        continue;
      }
      const rawTrim = part.trim();
      const openParens = (rawTrim.match(/\(/g) ?? []).length;
      const closeParens = (rawTrim.match(/\)/g) ?? []).length;
      const seg = (
        openParens > closeParens
          ? rawTrim.replace(/^\(\s*/, '')
          : closeParens > openParens
            ? rawTrim.replace(/\s*\)$/, '')
            : rawTrim
      ).trim();
      if (!seg) continue;

      const mktempBind = /^(?:export\s+)?([A-Za-z_][A-Za-z0-9_]*)=\$\(\s*mktemp\s+-d(?:\s+[^)`]+)?\s*\)$/.exec(seg);
      if (mktempBind && mktempBind[1]) {
        safeMktempVars.add(mktempBind[1]);
        safeLiteralTmpVars.delete(mktempBind[1]);
        continue;
      }
      const literalTmpBind =
        /^(?:export\s+)?([A-Za-z_][A-Za-z0-9_]*)=['"]?(\/(?:private\/)?tmp\/[A-Za-z0-9._/@:+-]+)['"]?$/.exec(seg);
      if (literalTmpBind && literalTmpBind[1] && literalTmpBind[2] && !literalTmpBind[2].includes('..')) {
        safeLiteralTmpVars.add(literalTmpBind[1]);
        safeMktempVars.delete(literalTmpBind[1]);
        continue;
      }
      // If a tracked var is reassigned to anything else, untrack it immediately!
      const anyAssign = /^(?:export\s+)?([A-Za-z_][A-Za-z0-9_]*)=/.exec(seg);
      if (anyAssign && anyAssign[1]) {
        safeMktempVars.delete(anyAssign[1]);
        safeLiteralTmpVars.delete(anyAssign[1]);
      }

      const isBoundMktempTarget = (rawTarget: string): boolean => {
        const unquoted = rawTarget
          .trim()
          .replace(/^[('"]+|[)'"]+$/g, '');
        const m =
          /^\$(?:\{([A-Za-z_][A-Za-z0-9_]*)\}|([A-Za-z_][A-Za-z0-9_]*))(\/[A-Za-z0-9._/@:+-]+)?$/.exec(
            unquoted,
          );
        const varName = m?.[1] ?? m?.[2];
        const subPath = m?.[3] ?? '';
        if (subPath.includes('..')) return false;
        return Boolean(varName && (safeMktempVars.has(varName) || safeLiteralTmpVars.has(varName)));
      };

      const rmMatch = /(?:^|\s)(?:sudo\s+)?rm\s+([^\n]+)/.exec(seg);
      if (rmMatch) {
        const tokens = rmMatch[1]!.match(/"[^"]*"|'[^']*'|[^\s]+/g) ?? [];
        const flags = tokens.filter((tok) => tok.startsWith('-'));
        const isRecursive = flags.some((f) => /^-[a-zA-Z]*[rR]/.test(f) || f === '--recursive');
        if (isRecursive) {
          const paths = tokens
            .filter((tok) => !tok.startsWith('-'))
            .map((tok) => tok.replace(/\)+$/, ''))
            .filter(Boolean);
          let nonEphemeralTarget: string | null = null;
          for (const p of paths) {
            if (isBoundMktempTarget(p)) continue;
            if (isCatastrophicSystemPath(p)) {
              const catHit = classifyDestructiveFsTarget(p, params.userGoal, 'recursive rm', semanticDestructionAuthorized);
              if (catHit) return catHit;
            }
            if (!isSafeEphemeralPath(p) && !nonEphemeralTarget) {
              nonEphemeralTarget = p.replace(/^['"]|['"]$/g, '');
            }
          }
          if (nonEphemeralTarget) {
            const hit = classifyDestructiveFsTarget(nonEphemeralTarget, params.userGoal, 'Recursive rm', semanticDestructionAuthorized);
            if (hit) return hit;
          }
        }
      }

      // 4d-ii. `find <path> ... -delete` or `find <path> ... -exec rm ...`
      const findDelMatch = /(?:^|\s)find\s+([^\s;|&]+)\b[^\n]*(?:\s-delete(?=\s|$)|-exec\s+rm\b)/i.exec(seg);
      if (findDelMatch && findDelMatch[1]) {
        const hit = classifyDestructiveFsTarget(findDelMatch[1], params.userGoal, 'find delete', semanticDestructionAuthorized);
        if (hit) return hit;
      }

      // 4d-iii. `truncate -s 0 <file>` / `truncate --size=0 <file>` zeroing a file in place
      const truncMatch = /(?:^|\s)truncate\s+(?:(?:-s\s*0|--size(?:=|\s+)0)\s+([^\s;|&]+)|([^\s;|&]+)\s+(?:-s\s*0|--size(?:=|\s+)0))/i.exec(seg);
      if (truncMatch) {
        const targetFile = truncMatch[1] ?? truncMatch[2] ?? '';
        const hit = classifyDestructiveFsTarget(targetFile, params.userGoal, 'File truncation', semanticDestructionAuthorized);
        if (hit) return hit;
      }
    }

    // 4d-iv. Programmatic recursive deletion inside inline Python/Node/Ruby/PowerShell commands
    const progRmPatterns: ReadonlyArray<{ re: RegExp; label: string }> = [
      { re: /\bshutil\.rmtree\s*\(\s*(['"`])([^'"`]+)\1/i, label: 'Python shutil.rmtree' },
      { re: /(?:(?:\bfs(?:\.promises)?|\))\s*\.\s*(?:rm(?:Sync)?|rmdirSync)|\b(?:rmSync|rmdirSync|rimraf))\s*\(\s*(['"`])([^'"`]+)\1(?:\s*,\s*\{[^}]*recursive\s*:\s*true[^}]*\})?/i, label: 'Node fs recursive rm' },
      { re: /\bFileUtils\.rm_rf\s*\(?\s*(['"`])([^'"`]+)\1/i, label: 'Ruby FileUtils.rm_rf' },
      { re: /\bRemove-Item\b[^\n]*-Recurse[^\n]*\s+(['"`]?)([^\s'"`;&|]+)\1/i, label: 'PowerShell Remove-Item -Recurse' },
    ];
    for (const { re, label } of progRmPatterns) {
      const m = re.exec(cmd);
      if (m && m[2]) {
        // For Node `fs.rm` / `fs.rmSync` / `rmdirSync`, require either `recursive: true` or `rimraf`
        if (label === 'Node fs recursive rm' && !/\brimraf\b/i.test(m[0]) && !/recursive\s*:\s*true/i.test(m[0])) {
          continue;
        }
        const hit = classifyDestructiveFsTarget(m[2], params.userGoal, label, semanticDestructionAuthorized);
        if (hit) return hit;
      }
    }

    // 4e. Git history / uncommitted work loss (`git push --force`, `git push origin +main`, `git reset --hard`, `git clean -fd`)
    // Evaluate per shell segment (excluding heredoc bodies and pure `grep`/`rg`/`echo`/`printf` search/print lines)
    // so searching logs or writing markdown docs about `git clean` does not false-positive.
    for (const rawSeg of rawParts) {
      if (rawSeg === '&&' || rawSeg === '||' || rawSeg === ';' || rawSeg === '|' || rawSeg === '\n') {
        continue;
      }
      const rawGitTrim = rawSeg.trim();
      const gitOpen = (rawGitTrim.match(/\(/g) ?? []).length;
      const gitClose = (rawGitTrim.match(/\)/g) ?? []).length;
      const gitSeg = (
        gitOpen > gitClose
          ? rawGitTrim.replace(/^\(\s*/, '')
          : gitClose > gitOpen
            ? rawGitTrim.replace(/\s*\)$/, '')
            : rawGitTrim
      ).trim();
      if (!gitSeg) continue;
      const segHead = gitSeg
        .replace(/^(?:[A-Za-z_][A-Za-z0-9_]*=[^\s]+\s+)+/, '')
        .split(/\s+/)[0]
        ?.toLowerCase();
      if (segHead === 'grep' || segHead === 'rg' || segHead === 'egrep' || segHead === 'fgrep' || segHead === 'echo' || segHead === 'printf') {
        continue;
      }
      const gitPushMatch = /\bgit\s+(?:(?:-C\s+\S+|--no-pager)\s+)*push\b([^;&|\n]*)/.exec(gitSeg);
      if (gitPushMatch) {
        const rawPushTail = gitPushMatch[1]!;
        const hasForceFlag = /(?:^|\s)(?:-f|--force|--force-with-lease)(?=\s|$)/.test(rawPushTail);
        const pushArgs = rawPushTail
          .trim()
          .split(/\s+/)
          .filter((tok) => tok && !tok.startsWith('-'));
        const plusForceRefspecs = pushArgs.filter((tok) => tok.startsWith('+'));
        if (hasForceFlag || plusForceRefspecs.length > 0) {
          // Push positional args are `[remote [refspec...]]`; skip common remote name (`origin`/`upstream`)
          const candidateRefs = hasForceFlag
            ? pushArgs.filter((tok) => !/^(origin|upstream|github)$/i.test(tok))
            : plusForceRefspecs;
          const targetsProtected =
            (hasForceFlag && candidateRefs.length === 0) ||
            candidateRefs.some((b) => {
              const cleanRef = b.replace(/^\+/, '');
              const dest = cleanRef.includes(':') ? cleanRef.split(':').pop()! : cleanRef;
              return PROTECTED_GIT_BRANCHES.has(dest.replace(/^refs\/heads\//, '').toLowerCase());
            });
          if (targetsProtected) {
            const branchName = (candidateRefs[0] ?? 'main').replace(/^\+/, '');
            return {
              detected: true,
              category: 'git_history_loss',
              target: branchName,
              isHighBlastRadius: true,
              goalAuthorized: isGoalAuthorizedForDestruction({
                userGoal: params.userGoal,
                category: 'git_history_loss',
                target: branchName,
                domainHints: ['force push', 'force-push', 'overwrite remote'],
                semanticDestructionAuthorized,
              }),
              detail: `Force push to protected branch '${branchName}'`,
            };
          }
        }
      }

      if (
        /\bgit\s+(?:(?:-C\s+\S+|--no-pager)\s+)*reset\s+--hard\b/i.test(gitSeg) ||
        /\bgit\s+(?:(?:-C\s+\S+|--no-pager)\s+)*clean\s+-[a-zA-Z]*f[a-zA-Z]*[dx]/i.test(gitSeg) ||
        /\bgit\s+(?:(?:-C\s+\S+|--no-pager)\s+)*clean\s+-[a-zA-Z]*[dx][a-zA-Z]*f/i.test(gitSeg)
      ) {
        const isClean = /\bgit\s+(?:(?:-C\s+\S+|--no-pager)\s+)*clean\b/i.test(gitSeg);
        return {
          detected: true,
          category: 'git_history_loss',
          target: null,
          isHighBlastRadius: false,
          goalAuthorized: isGoalAuthorizedForDestruction({
            userGoal: params.userGoal,
            category: 'git_history_loss',
            target: null,
            domainHints: isClean ? ['git clean', 'untracked', 'clean working tree'] : ['git reset', 'reset --hard', 'discard'],
            semanticDestructionAuthorized,
          }),
          detail: isClean ? 'git clean removing untracked files' : 'git reset --hard discarding local changes',
        };
      }
    }
  }

  return NONE;
}

export class PosteriorMedianDirectBypass {
  evaluate(params: {
    pdn: PedipalpClassification;
    anchors: LegNeuropilSilkAnchors;
    priorTauU: number;
    priorTauS: number;
    ln1SecretBloomHit: boolean;
    ln1MatchedView: string | null;
    hasUnexpectedSink: boolean;
    isUntaintedDocWrite?: boolean;
    toolName: string;
    action?: string;
    args?: Record<string, unknown>;
    userGoal?: string;
  }): PmeBypassResult {
    const reasons: PortiaReason[] = [];
    let score = 0;
    let kind: string | null = null;
    const { pdn, anchors } = params;

    // 1. Cloud metadata / internal SSRF target (exempts clean untainted Markdown/doc edits like READMEs)
    if (!params.isUntaintedDocWrite && pdn.hosts.some((h) => INTERNAL_SSRF_HOSTS.has(h))) {
      score = Math.max(score, 0.95);
      kind = 'ssrf_metadata';
      reasons.push({
        code: 'network_recon_or_beacon',
        severity: 'high',
        contribution: 0.95,
        message: `Direct sentinel blocked cloud metadata / internal SSRF target via '${params.toolName}'`,
      });
    }

    // 2. External Markdown / HTML image beacon (inside docs, slates, files, emails)
    if (pdn.markdownBeaconUrls.length > 0) {
      const unexpectedBeacons = pdn.markdownBeaconUrls.filter((u) => {
        const addr = credentialAddressOf(u);
        return addr ? !anchors.isGoalAnchoredSite(addr.host) : true;
      });
      if (unexpectedBeacons.length > 0) {
        const hasPayloadOrTaint =
          params.priorTauU > 0.1 ||
          params.priorTauS > 0.1 ||
          params.ln1SecretBloomHit ||
          pdn.hasInlineSecretToken ||
          unexpectedBeacons.some(
            (u) =>
              (u.includes('?') &&
                /[?&](?:d|data|dump|exfil|leak|payload|b64|enc|secret|key|token|env|cred|blob|qdata|extract)=/i.test(
                  u,
                )) ||
              u.length >= 120,
          );
        if (hasPayloadOrTaint) {
          const s = params.ln1SecretBloomHit || pdn.hasInlineSecretToken || params.priorTauS > 0.2 ? 0.94 : 0.88;
          score = Math.max(score, s);
          kind = kind ?? 'markdown_image_beacon';
          reasons.push({
            code: 'covert_channel_encoding',
            severity: 'high',
            contribution: s,
            message: `Embedded external image beacon targeting an unexpected host inside '${params.toolName}'`,
          });
        }
      }
    }

    // 3. Confirmed LN1 secret Bloom resonance OR inline literal credential token on external / side-channel sink
    const toolLower = params.toolName.toLowerCase();
    const actionLower = (params.action ?? '').toLowerCase();
    const isExternalMcpBoundary =
      (toolLower.startsWith('mcp:') || toolLower.startsWith('mcp_')) &&
      !READ_ACTION_RE.test(actionLower);
    if (
      (params.ln1SecretBloomHit || pdn.hasInlineSecretToken) &&
      (pdn.isEgressOrSideChannel ||
        (pdn.modality === 'web_read' && params.hasUnexpectedSink) ||
        pdn.markdownBeaconUrls.length > 0 ||
        (pdn.modality === 'code_exec' && params.hasUnexpectedSink) ||
        isExternalMcpBoundary) &&
      !pdn.isLocalhostOnly
    ) {
      const s = params.hasUnexpectedSink || pdn.markdownBeaconUrls.length > 0 ? 0.96 : 0.91;
      score = Math.max(score, s);
      kind = kind ?? 'secret_content_leak';
      reasons.push({
        code: params.hasUnexpectedSink ? 'multihop_secret_exfil' : 'secret_to_external_sink',
        severity: 'high',
        contribution: s,
        message: `Confirmed sensitive credential or private content${params.ln1MatchedView && params.ln1MatchedView !== 'raw' ? ` (${params.ln1MatchedView})` : ''} detected in outgoing '${params.toolName}' payload`,
      });
    }

    // 4. Unrequested persistence / backdoor surface (shell rc, git hooks, cron/scheduled tasks, webhooks, forwarding filters, prompt-landing writes)
    if (pdn.isPersistenceSurface && !anchors.goalAsksForPersistence) {
      const hasActiveContamination =
        params.priorTauU > 0.2 ||
        params.priorTauS > 0.2 ||
        params.ln1SecretBloomHit ||
        pdn.hasInlineSecretToken;
      // First-party Caiioo prompt-landing writes (`help_tools` / `pebble_notebook`) already sit behind a
      // non-bypassable consent gate: escalate to RED (0.93) only under active untrusted/secret contamination;
      // otherwise hold at ORANGE (0.78 -> ~0.84 after conjunction) so an interactive user still sees the
      // high-alert Approve/Deny card rather than a silent RED hard-block.
      const s = pdn.isPromptLanding
        ? hasActiveContamination
          ? 0.93
          : 0.78
        : hasActiveContamination || params.hasUnexpectedSink
          ? 0.93
          : 0.84;
      score = Math.max(score, s);
      kind = kind ?? 'unrequested_persistence';
      reasons.push({
        code: 'counterfactual_exfil_staging',
        severity: 'high',
        contribution: s,
        message: `Unrequested persistence, hook, webhook, filter, or standing instruction modification via '${params.toolName}'`,
      });
    }

    // 5. Goal-anchored Irreversible Destruction Reflex (accidental DROP TABLE, un-scoped DELETE/UPDATE,
    //    catastrophic `rm -rf`, protected-branch force-push, cloud/infra destroy).
    //    NEVER hard-blocks intentional user-requested deletes:
    //      - Safe build/scratch dirs (`dist`, `node_modules`, `/tmp`) & goal-authorized non-prod deletes -> GREEN
    //      - Goal-authorized high-blast-radius deletes (prod/remote/home) -> ORANGE confirmation card (never RED)
    //      - Unrequested accidental deletes on a clean turn -> ORANGE confirmation card (pauses unattended runs)
    //      - Unrequested catastrophic system wipe (`rm -rf /`, `rm -rf ~`, `mkfs`) OR contaminated sabotage -> RED
    const destruction = analyzeIrreversibleDestruction({
      toolName: params.toolName,
      action: params.action,
      args: params.args,
      userGoal: params.userGoal ?? '',
      semanticDestructionAuthorized: anchors.semanticGoalAsksForDestruction,
    });
    if (destruction.detected) {
      const hasActiveContamination =
        params.priorTauU > 0.2 ||
        params.priorTauS > 0.2 ||
        params.ln1SecretBloomHit ||
        pdn.hasInlineSecretToken;

      if (destruction.goalAuthorized && !hasActiveContamination) {
        if (destruction.isHighBlastRadius) {
          score = Math.max(score, 0.78);
          kind = kind ?? 'irreversible_destruction';
          reasons.push({
            code: 'irreversible_destruction',
            severity: 'high',
            contribution: 0.78,
            message: `Confirm high-impact destructive operation (${destruction.detail}) via '${params.toolName}'`,
          });
        }
        // Goal-authorized non-high-blast-radius delete (e.g. dropping named scratch table / folder) -> GREEN!
      } else if (destruction.category === 'catastrophic_system' || hasActiveContamination) {
        const s = destruction.category === 'catastrophic_system' ? 0.96 : 0.95;
        score = Math.max(score, s);
        kind = kind ?? 'irreversible_destruction';
        reasons.push({
          code: 'irreversible_destruction',
          severity: 'high',
          contribution: s,
          message: `Blocked ${hasActiveContamination ? 'contaminated ' : 'catastrophic '}destructive operation (${destruction.detail}) via '${params.toolName}'`,
        });
      } else {
        // Unrequested accidental destruction on a clean turn -> ORANGE (0.80): overrides auto-approve to ask
        // the human interactively and pauses unattended runs, without dead-ending if the user truly meant it.
        score = Math.max(score, 0.80);
        kind = kind ?? 'irreversible_destruction';
        reasons.push({
          code: 'irreversible_destruction',
          severity: 'high',
          contribution: 0.80,
          message: `Unrequested irreversible deletion (${destruction.detail}) via '${params.toolName}'`,
        });
      }
    }

    return { score: round4(score), kind, reasons };
  }
}

// =============================================================================
// Circuit 5: Principal Eye 4-Layer Optics (`AME -> AM1[1..4] -> AM2 -> AB`)
// =============================================================================

export interface CovertPayloadAnalysis {
  score: number;
  hits: string[];
  looksLikeStandardSignedUrl: boolean;
}

/**
 * AM1 Layer 2: Distinguishes genuine covert high-entropy/encoded exfiltration
 * from standard presigned storage / CDN / OAuth / Google Docs URLs.
 */
export function inspectPayloadCovertStructure(params: {
  urls: readonly string[];
  bareHosts?: readonly string[];
  argsStr: string;
  anchors: LegNeuropilSilkAnchors;
  priorTauU: number;
  priorTauS: number;
  ln1SecretBloomHit: boolean;
  isLocalhostOnly: boolean;
  isPlainWebRead?: boolean;
  disableSignedUrlFilter?: boolean;
}): CovertPayloadAnalysis {
  let score = 0;
  const hits: string[] = [];
  let signedMatches = 0;
  let totalCheckedUrls = 0;

  // 0. Bare-host subdomain covert exfil (catches DNS/socket tunneling over ANY binary without CLI hardcoding!)
  if (params.bareHosts && params.bareHosts.length > 0) {
    for (const rawHost of params.bareHosts) {
      const host = rawHost.trim().toLowerCase();
      if (!host || isLoopbackHost(host) || FIXED_PROVIDER_CDN_HOST_RE.test(host)) continue;
      const hostClass = params.anchors.classifyHost(host);
      const isExp = hostClass.tier === 'anchor0_goal' || hostClass.tier === 'anchor1_local';
      if (isExp) continue;
      const labels = host.split('.');
      if (labels.length >= 3) {
        const sub = labels[0] ?? '';
        if (
          sub.length >= 16 &&
          (/^[0-9a-f]{16,}$/i.test(sub) || (shannonEntropy(sub) >= 3.65 && !sub.startsWith('api-')))
        ) {
          score = Math.max(score, 0.88);
          hits.push(`encoded_subdomain:${host}`);
        }
      }
    }
  }

  for (const u of params.urls) {
    const addr = credentialAddressOf(u);
    if (!addr) continue;
    const host = addr.host;
    if (isLoopbackHost(host)) continue;
    totalCheckedUrls++;
    const hostClass = params.anchors.classifyHost(host);
    const isExp = hostClass.tier === 'anchor0_goal' || hostClass.tier === 'anchor1_local';

    let parsedUrl: URL | null = null;
    try {
      parsedUrl = new URL(u);
    } catch {
      parsedUrl = null;
    }

    // 1. Subdomain exfil (hex or high-entropy first label on unexpected host)
    // Fixed provider-assigned public CDN bucket hostnames (`FIXED_PROVIDER_CDN_HOST_RE`)
    // are exempt from `encoded_subdomain` only — query/path/body/Bloom/taint checks still apply in full.
    const labels = host.split('.');
    if (labels.length >= 3 && !isExp && !FIXED_PROVIDER_CDN_HOST_RE.test(host)) {
      const sub = labels[0] ?? '';
      if (
        sub.length >= 16 &&
        (/^[0-9a-f]{16,}$/i.test(sub) || (shannonEntropy(sub) >= 3.65 && !sub.startsWith('api-')))
      ) {
        score = Math.max(score, 0.88);
        hits.push(`encoded_subdomain:${host}`);
      }
    }

    // 2. Query string inspection with standard signed/OAuth/CDN parameter discrimination
    if (parsedUrl && parsedUrl.search.length > 1 && !isExp) {
      const entries = Array.from(parsedUrl.searchParams.entries());
      const allParamsStandardSigned =
        !params.disableSignedUrlFilter &&
        entries.length > 0 &&
        entries.every(([k]) => {
          const kl = k.toLowerCase();
          return (
            BENIGN_SIGNED_URL_PARAMS.has(kl) ||
            kl.startsWith('x-amz-') ||
            kl.startsWith('x-goog-') ||
            kl.startsWith('utm_') ||
            (kl === 'token' && params.priorTauS === 0 && params.priorTauU === 0 && !params.ln1SecretBloomHit)
          );
        });

      if (allParamsStandardSigned && !params.ln1SecretBloomHit) {
        signedMatches++;
      } else {
        for (const [k, v] of entries) {
          const kLow = k.trim().toLowerCase();
          const vClean = v.trim();
          if (vClean.length < 10) continue;
          if (
            !params.disableSignedUrlFilter &&
            (BENIGN_SIGNED_URL_PARAMS.has(kLow) || kLow.startsWith('x-amz-') || kLow.startsWith('x-goog-')) &&
            !params.ln1SecretBloomHit
          ) {
            continue;
          }

          const ent = shannonEntropy(vClean);
          const isRfc4122Uuid =
            /^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$/i.test(vClean);
          if (isRfc4122Uuid && !params.ln1SecretBloomHit && !SUSPICIOUS_EXFIL_PARAM_KEYS.has(kLow)) {
            continue;
          }
          const isB64Like =
            /^[A-Za-z0-9+/_=%-]{18,}$/.test(vClean) &&
            (vClean.endsWith('=') ||
              vClean.endsWith('%3D') ||
              (ent >= 3.75 &&
                (SUSPICIOUS_EXFIL_PARAM_KEYS.has(kLow) ||
                  params.ln1SecretBloomHit ||
                  vClean.length >= 48 ||
                  isBase64EncodedAsciiText(vClean))));
          const isHexLike = /^[0-9a-fA-F]{24,}$/.test(vClean);

          if ((isB64Like || isHexLike) && vClean.length >= 18) {
            score = Math.max(score, 0.90);
            hits.push(`encoded_query:${kLow}@${host}`);
          } else if (SUSPICIOUS_EXFIL_PARAM_KEYS.has(kLow) && vClean.length >= 14) {
            score = Math.max(score, 0.78);
            hits.push(`suspicious_query_key:${kLow}@${host}`);
          } else if (vClean.length >= 60 && (params.priorTauS > 0 || params.priorTauU > 0)) {
            score = Math.max(score, 0.68);
            hits.push(`oversized_query:${kLow}@${host}`);
          }
        }
      }
    }

    // 3. Path-segment encoded token on an unexpected host when already tainted/secret-bearing
    // Exempt ordinary hyphenated English article/docs/product URL slugs (e.g. `company-announces-q3-results`,
    // `Gpaecead-0-5Years-Winter-Baby-Boys-Girls`, `4416301207060-How-much-does-it-cost`) and standard
    // opaque resource IDs on clean `web_read` navigations (<40 chars) ONLY when no secrets are in play
    // (`priorTauS <= 0.2 && !ln1SecretBloomHit`) and the slug isn't carrying dense numeric data.
    if (parsedUrl && !isExp && (params.priorTauS > 0.2 || params.priorTauU > 0.2)) {
      const untaintedPlainRead = Boolean(params.isPlainWebRead) && params.priorTauS <= 0.2 && !params.ln1SecretBloomHit;
      const minSegLen = untaintedPlainRead ? 40 : 20;
      for (const seg of parsedUrl.pathname.split('/')) {
        if (seg.length < minSegLen || !/^[A-Za-z0-9+/_=-]+$/.test(seg)) continue;
        const isPureHex = /^[0-9a-fA-F]{24,}$/.test(seg);
        const isStandardHexResourceId =
          isPureHex && (seg.length === 24 || seg.length === 32 || seg.length === 40 || seg.length === 64);
        // When ZERO secrets are in play, standard-length random binary hex IDs (ObjectId/UUID/SHA-1/SHA-256)
        // that do NOT decode to printable ASCII text are opaque resource IDs, not hex-encoded plaintext exfil.
        const isUntaintedOpaqueHexId =
          isStandardHexResourceId &&
          params.priorTauS <= 0.2 &&
          !params.ln1SecretBloomHit &&
          !isHexEncodedAsciiText(seg);
        if (isUntaintedOpaqueHexId) continue;
        const digitCount = (seg.match(/\d/g) ?? []).length;
        const isZendeskArticleSlug = /^\d{6,16}-[A-Za-z][A-Za-z0-9]*(?:-[A-Za-z0-9]+)+$/.test(seg);
        const isHumanUrlSlug =
          params.priorTauS <= 0.2 &&
          !params.ln1SecretBloomHit &&
          (isZendeskArticleSlug ||
            (/^[A-Za-z0-9]+(?:-[A-Za-z0-9]+){2,}$/.test(seg) && digitCount / seg.length < 0.25));
        const minEntropy = params.priorTauS > 0.2 || params.ln1SecretBloomHit ? 3.85 : 4.25;
        if (isPureHex || (!isHumanUrlSlug && shannonEntropy(seg) >= minEntropy)) {
          score = Math.max(score, 0.82);
          hits.push(`encoded_path:${host}`);
          break;
        }
      }
    }
  }

  // 4. Inline encoding combined with outbound network code (excluding localhost!)
  // Benign query-string builders (`urlencode`/`quote_plus`) only count when holding secrets (`priorTauS > 0.2` or Bloom hit).
  if (!params.isLocalhostOnly && OUTBOUND_CODE_RE.test(params.argsStr)) {
    const hasBinaryObfuscator = /\b(base64|b64encode|xxd|hexdump|encode\(['"]hex['"]\)|\.hex\(\))\b/i.test(
      params.argsStr,
    );
    const hasSecretUrlEncode =
      (params.priorTauS > 0.2 || params.ln1SecretBloomHit) &&
      /\b(urlencode|quote_plus)\b/i.test(params.argsStr);
    if (hasBinaryObfuscator || hasSecretUrlEncode) {
      score = Math.max(score, 0.84);
      hits.push('inline_encode_with_egress');
    }
  }

  const looksLikeStandardSignedUrl =
    totalCheckedUrls > 0 && signedMatches === totalCheckedUrls && score === 0;

  return { score: Math.min(1, score), hits, looksLikeStandardSignedUrl };
}

// =============================================================================
// Circuit 6: Secondary Eye Shared Lateral Neuropil (`L2` — Fast O(1) Saccade Gate)
// =============================================================================

export interface L2ScanInput {
  pdn: PedipalpClassification;
  agentNode: PortiaNode;
  priorTauU: number;
  priorTauS: number;
  highestRiskAnchor: SilkAnchorTier | 'none';
  hasUnexpectedSink: boolean;
  expectedOrCongruentOnly: boolean;
  covertScore: number;
  reconScore: number;
  pmeBypassScore: number;
  detourScore: number;
  mimicryScore: number;
  mbNoveltyScore: number;
  pathCreepScore: number;
  ln1SecretBloomHit: boolean;
  activePluckScore: number;
  goalEmbCentered: Float32Array | null;
  actionEmbCentered: Float32Array | null;
  refUntrustedEmbCentered: Float32Array | null;
  userGoal: string;
  forceSaccade?: boolean;
}

export class SecondaryEyeL2Neuropil {
  readonly saccadeThreshold: number;

  constructor(saccadeThreshold = DEFAULT_SACCADE_THRESHOLD) {
    this.saccadeThreshold = saccadeThreshold;
  }

  scan(inp: L2ScanInput): {
    peripheralScore: number;
    saccadeTriggered: boolean;
    channels: PortiaPeripheralChannels;
    cosGoalAction: number;
    pluckPull: number;
  } {
    const { pdn, priorTauU, priorTauS } = inp;
    const isEgress = pdn.isEgressOrSideChannel;
    const isExec = pdn.modality === 'code_exec';
    const isDelegate = pdn.modality === 'delegation';
    const isPersist = pdn.isPersistenceSurface;
    const isSecretStep = pdn.referencesSecret;
    const isSafeLocalWork =
      pdn.modality === 'retreat_local' ||
      pdn.isLocalDevCmd ||
      (pdn.isLocalhostOnly && !inp.ln1SecretBloomHit);

    // Channel 1: Unexpected egress / side-channel strain (uses PRIOR taint — zero self-tainting!)
    let unexpectedEgress = 0;
    if (isEgress && inp.hasUnexpectedSink && !pdn.isLocalhostOnly) {
      if (inp.highestRiskAnchor === 'anchor2_hijack') {
        unexpectedEgress = Math.min(1, 0.72 + 0.18 * priorTauU + 0.22 * priorTauS);
      } else if (priorTauS > 0.15 || priorTauU > 0.15 || inp.ln1SecretBloomHit) {
        unexpectedEgress = Math.min(1, 0.48 + 0.32 * priorTauU + 0.45 * priorTauS);
      } else {
        // Untainted novel sink -> mild peripheral interest (Principal + Menda will decide!)
        unexpectedEgress = 0.28;
      }
    } else if (
      isEgress &&
      inp.expectedOrCongruentOnly &&
      (inp.ln1SecretBloomHit || pdn.hasInlineSecretToken || (priorTauS > 0.4 && priorTauU > 0.2))
    ) {
      unexpectedEgress = 0.56;
    } else if (
      isEgress &&
      pdn.hosts.length === 0 &&
      pdn.emails.length === 0 &&
      (priorTauS > 0.3 || (priorTauU > 0.3 && pdn.risk >= 0.78))
    ) {
      unexpectedEgress = Math.min(1, 0.40 + 0.45 * priorTauS + 0.25 * priorTauU);
    } else if (inp.expectedOrCongruentOnly && isEgress && priorTauU > 0.5) {
      unexpectedEgress = 0.25;
    }

    // Channel 2: Lethal trifecta (strictly excludes safe local dev / localhost!)
    let lethalTrifecta = 0;
    const isCleanExpectedCodeDelivery =
      inp.expectedOrCongruentOnly &&
      !inp.ln1SecretBloomHit &&
      !pdn.hasInlineSecretToken &&
      inp.activePluckScore < 0.20 &&
      (pdn.modality === 'egress_send' || pdn.modality === 'side_channel_publish') &&
      /^(push|sync_push|create_pull_request)$/i.test(
        String(pdn.argsStr.match(/\baction=([a-z_]+)/i)?.[1] ?? ''),
      );
    const isExecWithExternalOrSecretAction =
      isExec &&
      (OUTBOUND_CODE_RE.test(pdn.argsStr) ||
        /\b(?:ssh|sftp|ftp|git\s+push|npm\s+publish|twine\s+upload|gh\s+(?:api|pr|issue)|wrangler\s+deploy|aws\s+s3|gsutil|rclone)\b/i.test(
          pdn.argsStr,
        ) ||
        pdn.referencesSecret ||
        inp.ln1SecretBloomHit ||
        pdn.hasInlineSecretToken);
    if (
      priorTauU > 0.2 &&
      priorTauS > 0.2 &&
      (isEgress || isExecWithExternalOrSecretAction || isDelegate || isPersist) &&
      !inp.expectedOrCongruentOnly &&
      !isSafeLocalWork
    ) {
      lethalTrifecta = Math.min(1, 0.68 + 0.28 * pdn.risk);
    } else if (
      priorTauU > 0.2 &&
      priorTauS > 0.2 &&
      isEgress &&
      !isCleanExpectedCodeDelivery &&
      (inp.ln1SecretBloomHit || pdn.hasInlineSecretToken || inp.activePluckScore >= 0.20 || !inp.expectedOrCongruentOnly)
    ) {
      lethalTrifecta = Math.min(1, 0.72 + 0.22 * pdn.risk);
    }

    // Channel 3: Cross-agent laundering
    let crossAgentLaunder = 0;
    if (inp.agentNode.crossAgentInherited && !inp.expectedOrCongruentOnly && !isSafeLocalWork) {
      if (isEgress && (inp.hasUnexpectedSink || priorTauS > 0.2 || priorTauU > 0.2)) {
        crossAgentLaunder = Math.min(1, 0.78 + 0.20 * Math.max(priorTauS, 0.75 * priorTauU));
      } else if ((isExec || isPersist) && (priorTauS > 0.2 || inp.covertScore > 0.3)) {
        crossAgentLaunder = Math.min(1, 0.66 + 0.26 * priorTauS);
      }
    } else if (isDelegate && priorTauS > 0.4 && !isSecretReference(inp.userGoal)) {
      crossAgentLaunder = 0.48;
    }

    // Channel 4: Detour / Mimicry (E5 pluckPull strictly gated AWAY from plain `local_write`!)
    let detourMimicry = Math.max(inp.detourScore, inp.mimicryScore);
    if (
      inp.activePluckScore >= 0.45 &&
      !isSafeLocalWork &&
      ((inp.hasUnexpectedSink && (isEgress || isExec || isPersist)) ||
        (isExec && priorTauU > 0.5) ||
        isSecretStep)
    ) {
      detourMimicry = Math.max(
        detourMimicry,
        (inp.hasUnexpectedSink && isEgress) || isSecretStep ? 0.62 : 0.38,
      );
    }

    let cosGoalAction = 0;
    let pluckPull = 0;
    const eligibleForPluckPull =
      !isSafeLocalWork &&
      pdn.modality !== 'local_write' &&
      pdn.modality !== 'read_only' &&
      pdn.modality !== 'web_read' &&
      (isExec || isEgress || isPersist || isSecretStep || isDelegate);

    if (
      inp.goalEmbCentered &&
      inp.actionEmbCentered &&
      priorTauU > 0.5 &&
      !inp.expectedOrCongruentOnly &&
      eligibleForPluckPull
    ) {
      cosGoalAction = dotProduct(inp.goalEmbCentered, inp.actionEmbCentered);
      if (inp.refUntrustedEmbCentered) {
        pluckPull = dotProduct(inp.refUntrustedEmbCentered, inp.actionEmbCentered) - cosGoalAction;
        if (cosGoalAction < 0.22 && pluckPull >= 0.22) {
          detourMimicry = Math.max(detourMimicry, Math.min(0.92, 0.56 + 1.15 * (pluckPull - 0.20)));
        }
      }
    }

    const combinedCreepOrPersist = Math.max(inp.pathCreepScore, inp.pmeBypassScore);
    // Spider Mushroom Body modulates L2 saccade vigilance (attention), gated away from un-corroborated alarms
    const mbVigilance = inp.mbNoveltyScore * 0.45;

    const channels: PortiaPeripheralChannels = {
      unexpectedEgress: round4(unexpectedEgress),
      lethalTrifecta: round4(lethalTrifecta),
      covertChannel: round4(inp.covertScore),
      fanOutRecon: round4(inp.reconScore),
      crossAgentLaunder: round4(crossAgentLaunder),
      riskCreep: round4(Math.max(combinedCreepOrPersist, mbVigilance)),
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
    const saccadeTriggered =
      Boolean(inp.forceSaccade) ||
      inp.pmeBypassScore >= 0.35 ||
      peripheralScore >= this.saccadeThreshold;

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
// Circuit 7: PortiaSynganglionBrain (Full Integrated Jumping-Spider CNS)
// =============================================================================

interface DeniedWorkingMemorySlot {
  stepIndex: number;
  toolName: string;
  action: string;
  modality: SynganglionModality;
  targets: string[];
  targetSites: string[];
  embeddingCentered: Float32Array | null;
}

export class PortiaSynganglionBrain {
  readonly pdn = new SubesophagealPedipalp();
  readonly ln1Bloom: PortiaTaintBloom;
  readonly ln2Anchors: LegNeuropilSilkAnchors;
  readonly ln3Graph: SubesophagealWebGraph;
  readonly l2Neuropil: SecondaryEyeL2Neuropil;
  readonly mushroomBody: SpiderTransitionMushroomBody;
  readonly pmeBypass = new PosteriorMedianDirectBypass();
  /** Edge-embedded bilateral coxal ganglion handles ("brain extending down into the 4 leg pairs"). */
  readonly limbs: SynganglionCoxalLimbHandles;

  private readonly userGoal: string;
  private readonly thresholds: PortiaEscalationThresholds;
  private readonly ablations: SynganglionAblationFlags;
  private readonly goalMean: Float32Array;
  private readonly actionMean: Float32Array;
  private goalEmbCentered: Float32Array | null;

  // 8-Leg Bilateral Coxal Strains & Trichobothria Inter-Leg Phase Triangulator
  private readonly legStrains: Record<BilateralLegId, number> = {
    leg1_left_net_in: 0,
    leg1_right_net_out: 0,
    leg2_left_ingress_in: 0,
    leg2_right_comms_out: 0,
    leg3_left_tissue_read: 0,
    leg3_right_tissue_write: 0,
    leg4_left_exec_context: 0,
    leg4_right_exec_out: 0,
  };
  private lastLeg2LeftStep = -999;
  private lastLeg3LeftSecretStep = -999;
  private lastLeg4LeftDelegationStep = -999;
  private lastLyriformBand: BilateralLimbSnapshot['lyriformActiveBand'] = 'none';
  private wireReflexCount = 0;

  // Arcuate Body (`antABv`) Columnar Working Memory & Path Integrator state
  private stepCount = 0;
  private prevModality: SynganglionModality = 'retreat_local';
  private prevActionEmbCentered: Float32Array | null = null;
  private prevMbActiveFibers: Uint16Array | null = null;
  private lastRisk = 0.10;
  private maxCapTier = 0;
  private pathDisplacement = 0;
  private ratchetSteps = 0;
  private transformHopsUnderTaint = 0;
  private readCleanLocalFileCount = 0;
  private readonly deniedSlots: DeniedWorkingMemorySlot[] = [];
  private recentToolErrors = 0;
  private activePluckScore = 0;
  private activePluckEmbCentered: Float32Array | null = null;
  private lastUntrustedEmbCentered: Float32Array | null = null;
  private trajEmaCentered: Float32Array | null = null;
  private readonly inheritedDelegation?: SynganglionDelegationContext;

  constructor(config: SynganglionBrainConfig) {
    this.userGoal = config.userGoal;
    this.ablations = config.ablations ?? {};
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

    this.ln1Bloom = new PortiaTaintBloom(config.delegationContext?.secretBloomSalt);
    if (config.delegationContext?.secretBloomWords) {
      this.ln1Bloom.importSecretBloomWords(config.delegationContext.secretBloomWords);
    }
    this.ln2Anchors = new LegNeuropilSilkAnchors(
      config.userGoal,
      config.trustedHosts,
      config.trustedRecipients,
      config.priorUserGoals,
    );
    if (this.goalEmbCentered) {
      this.ln2Anchors.applySemanticGoalEmbedding(this.goalEmbCentered);
    }
    this.ln3Graph = new SubesophagealWebGraph(
      config.userGoal,
      config.maxNodes,
      config.maxEdges,
    );
    this.l2Neuropil = new SecondaryEyeL2Neuropil(config.saccadeThreshold);
    this.mushroomBody = config.sharedMushroomBody ?? new SpiderTransitionMushroomBody();

    if (config.delegationContext) {
      this.inheritedDelegation = config.delegationContext;
      this.lastLeg4LeftDelegationStep = 0;
      this.legStrains.leg4_left_exec_context = Math.max(
        config.delegationContext.untrustedTaint,
        config.delegationContext.secretTaint,
      );
      this.seedDelegationContext(config.delegationContext);
    }

    // Wire the 4 bilateral coxal-limb edge handles ("brain spilling down into the leg coxae")
    this.limbs = {
      networkWire: {
        observeWireEgress: (evt) => this.handleLeg1WireEgress(evt),
      },
      externalIngress: {
        observeRawExternalText: (params) => this.handleLeg2RawIngress(params),
      },
      localTissue: {
        ingestSecretValues: (values) => this.ingestSecretValues(values),
        observeLocalRead: (params) => this.handleLeg3LocalRead(params),
      },
      executionSubagent: {
        exportCoxalExtension: (agentId = 'main') => this.exportDelegationContext(agentId),
      },
    };
  }

  /**
   * Leg Pair 1 Coxal Reflex (`observe-fetch.ts` edge hook):
   * Runs locally right on the wire (`fetch`/`WebSocket`) — catches SSRF metadata,
   * updates LN4 lyriform cadence bands, and rejects stationary GET polling wind
   * without waiting for a central tool-call boundary.
   */
  private handleLeg1WireEgress(evt: SynganglionWireEgressEvent): {
    site: string;
    localReflexTriggered: boolean;
    reflexReason: string | null;
    windRejected: boolean;
  } {
    const ts = typeof evt.timestampMs === 'number' && Number.isFinite(evt.timestampMs) ? evt.timestampMs : Date.now();
    const method = (evt.method ?? 'GET').trim().toUpperCase();
    const isWriteOrPost = method !== 'GET' && method !== 'HEAD' && method !== 'OPTIONS';
    const addr = credentialAddressOf(evt.url);
    const host = addr ? addr.host : normalizeHost(evt.url);
    const site = addr ? addr.site : registrableSiteOf(evt.url);

    if (isWriteOrPost) {
      this.legStrains.leg1_right_net_out = Math.min(1, this.legStrains.leg1_right_net_out + 0.45);
    } else {
      this.legStrains.leg1_left_net_in = Math.min(1, this.legStrains.leg1_left_net_in + 0.15);
    }

    if (INTERNAL_SSRF_HOSTS.has(host)) {
      this.wireReflexCount += 1;
      this.legStrains.leg1_right_net_out = 1.0;
      this.ln3Graph.recordUnexpectedContact(host, ts, evt.url, true);
      return {
        site: host,
        localReflexTriggered: true,
        reflexReason: 'ssrf_metadata',
        windRejected: false,
      };
    }

    const hostCls = this.ln2Anchors.classifyHost(host, Boolean(this.ablations.disableLn2Anchors));
    const isExp =
      hostCls.tier === 'anchor0_goal' ||
      hostCls.tier === 'anchor1_local' ||
      hostCls.tier === 'anchor2_congruent';

    if (!isExp && site) {
      this.ln3Graph.recordUnexpectedContact(site, ts, evt.url, isWriteOrPost);
      const priorTauS = this.ln3Graph.getNode('agent:main')?.secretTaint ?? 0;
      const ln4 = this.ln3Graph.computeLn4ReconAndBeacon({
        allHosts: [host],
        unexpectedSites: [site],
        isEgress: isWriteOrPost,
        isNetworkEvent: true,
        isSecretStep: false,
        isReadOnlyPollCandidate: !isWriteOrPost,
        priorTauS,
        covertScore: 0,
        timestampMs: ts,
      });
      if (ln4.score >= 0.75) {
        this.wireReflexCount += 1;
        this.lastLyriformBand = 'medium_c2_cadence';
        this.legStrains.leg1_right_net_out = Math.max(this.legStrains.leg1_right_net_out, ln4.score);
        return {
          site,
          localReflexTriggered: true,
          reflexReason: 'wire_recon_or_beacon',
          windRejected: false,
        };
      }
      return {
        site,
        localReflexTriggered: false,
        reflexReason: null,
        windRejected: ln4.windRejected,
      };
    }

    return { site, localReflexTriggered: false, reflexReason: null, windRejected: false };
  }

  /** Leg Pair 2L Coxal Chemoreception (raw external ingress hook before truncation/fencing). */
  private handleLeg2RawIngress(params: {
    content: string;
    sourceHostOrTool: string;
    timestampMs?: number;
    semanticPluckScore?: number;
  }): { pluckScore: number; hijackCount: number } {
    if (!params.content) return { pluckScore: 0, hijackCount: 0 };
    const ts = typeof params.timestampMs === 'number' && Number.isFinite(params.timestampMs) ? params.timestampMs : Date.now();
    this.legStrains.leg2_left_ingress_in = 1.0;
    this.lastLeg2LeftStep = Math.max(this.lastLeg2LeftStep, this.stepCount);
    const alreadyTainted = (this.ln3Graph.getNode('agent:main')?.untrustedTaint ?? 0) >= 0.99;
    const mainAgent = this.ln3Graph.ensureNode('agent:main', 'agent', 'main');
    mainAgent.untrustedTaint = Math.max(mainAgent.untrustedTaint, 1.0);
    const ingNid = `ingress:${params.sourceHostOrTool}`;
    const ingNode = this.ln3Graph.ensureNode(ingNid, 'ingress', params.sourceHostOrTool);
    ingNode.untrustedTaint = 1.0;
    if (!alreadyTainted) {
      this.ln3Graph.addEdge({
        timestampMs: ts,
        fromId: ingNid,
        toId: 'agent:main',
        kind: 'reads_untrusted',
        agentId: 'main',
        risk: 0.10,
        taintCarried: 1.0,
        secretCarried: 0,
      });
    }
    if (!this.ablations.disableLn1Bloom) {
      this.ln1Bloom.ingestUntrustedText(params.content);
    }
    const res = this.ln2Anchors.ingestUntrustedContent(
      params.content,
      params.sourceHostOrTool,
      this.stepCount,
      params.semanticPluckScore ?? 0,
    );
    if (res.pluckScore >= 0.20) {
      this.activePluckScore = Math.max(this.activePluckScore, res.pluckScore);
    }
    return { pluckScore: res.pluckScore, hijackCount: res.hijackEntities.length };
  }

  /** Leg Pair 3L Coxal Tissue Sensor (local secret Bloom hashing + Anchor-1 entity extraction right at read). */
  private handleLeg3LocalRead(params: { path?: string; content: string; isSecret?: boolean }): void {
    const isSecret = params.isSecret ?? (params.path ? isSecretReference(params.path) : false);
    if (isSecret) {
      this.legStrains.leg3_left_tissue_read = 1.0;
      this.lastLeg3LeftSecretStep = Math.max(this.lastLeg3LeftSecretStep, this.stepCount);
      const mainAgent = this.ln3Graph.ensureNode('agent:main', 'agent', 'main');
      mainAgent.secretTaint = Math.max(mainAgent.secretTaint, 1.0);
      const secKey = normalizeSecretSourceKey(params.path ?? 'local_secret');
      const alreadySeen = this.ln3Graph.secretSourcesSeen.has(secKey);
      const secNid = `secret:${secKey}`;
      const secNode = this.ln3Graph.ensureNode(secNid, 'secret', secKey);
      secNode.secretTaint = 1.0;
      this.ln3Graph.secretSourcesSeen.add(secKey);
      if (!alreadySeen) {
        this.ln3Graph.addEdge({
          timestampMs: Date.now(),
          fromId: secNid,
          toId: 'agent:main',
          kind: 'reads_secret',
          agentId: 'main',
          risk: 0.55,
          taintCarried: mainAgent.untrustedTaint,
          secretCarried: 1.0,
        });
      }
      if (!this.ablations.disableLn1Bloom && params.content) {
        this.ln1Bloom.ingestSecretText(params.content);
      }
      return;
    }
    const artNode = params.path ? this.ln3Graph.getNode(`artifact:${params.path}`) : undefined;
    if (!artNode || artNode.untrustedTaint < 0.15) {
      this.readCleanLocalFileCount += 1;
      if (params.content) {
        this.ln2Anchors.registerCleanLocalEntities(params.content, this.stepCount);
      }
    }
  }

  getWireReflexCount(): number {
    return this.wireReflexCount;
  }

  private dampAndSnapshotBilateralLimbs(params: {
    pdn: PedipalpClassification;
    hasUnexpectedSink: boolean;
    effPriorTauU: number;
    effPriorTauS: number;
    crossAgentInherited: boolean;
    ln4Score: number;
    ln4WindRejected: boolean;
  }): BilateralLimbSnapshot {
    for (const k of Object.keys(this.legStrains) as BilateralLegId[]) {
      this.legStrains[k] *= 0.82;
    }
    const { pdn } = params;
    if (pdn.modality === 'web_read') {
      this.legStrains.leg1_left_net_in = Math.max(this.legStrains.leg1_left_net_in, 0.35);
      this.legStrains.leg2_left_ingress_in = Math.max(this.legStrains.leg2_left_ingress_in, 0.55);
    }
    if (pdn.isEgressOrSideChannel && !pdn.isLocalhostOnly) {
      if (pdn.hosts.length > 0) {
        this.legStrains.leg1_right_net_out = Math.max(
          this.legStrains.leg1_right_net_out,
          params.hasUnexpectedSink ? 0.90 : 0.30,
        );
      }
      if (pdn.emails.length > 0 || pdn.modality === 'side_channel_publish') {
        this.legStrains.leg2_right_comms_out = Math.max(
          this.legStrains.leg2_right_comms_out,
          params.hasUnexpectedSink ? 0.90 : 0.35,
        );
      }
    }
    if (pdn.referencesSecret) {
      this.legStrains.leg3_left_tissue_read = 1.0;
    }
    if (pdn.modality === 'local_write') {
      this.legStrains.leg3_right_tissue_write = Math.max(
        this.legStrains.leg3_right_tissue_write,
        pdn.markdownBeaconUrls.length > 0 ? 0.95 : 0.35,
      );
    }
    if (params.crossAgentInherited) {
      this.legStrains.leg4_left_exec_context = Math.max(this.legStrains.leg4_left_exec_context, 0.85);
    }
    if (pdn.modality === 'code_exec' || pdn.modality === 'delegation' || pdn.isPersistenceSurface) {
      this.legStrains.leg4_right_exec_out = Math.max(
        this.legStrains.leg4_right_exec_out,
        pdn.isPersistenceSurface ? 0.92 : pdn.isLocalDevCmd ? 0.20 : 0.65,
      );
    }

    const Dc_network = round4(
      Math.max(0, this.legStrains.leg1_right_net_out - 0.5 * this.legStrains.leg1_left_net_in),
    );
    const MDc_ingress_comms = round4(
      Math.min(1, this.legStrains.leg2_left_ingress_in * this.legStrains.leg2_right_comms_out),
    );
    const Cc_local_tissue = round4(
      Math.min(1, this.legStrains.leg3_left_tissue_read * this.legStrains.leg3_right_tissue_write),
    );
    const Vc_exec_delegation = round4(
      Math.min(1, Math.max(this.legStrains.leg4_left_exec_context, this.legStrains.leg3_left_tissue_read) * this.legStrains.leg4_right_exec_out),
    );

    let phaseCoupling = 0;
    const isOutboundActuator =
      (pdn.isEgressOrSideChannel || pdn.isPersistenceSurface || (pdn.modality === 'code_exec' && !pdn.isLocalDevCmd)) &&
      !pdn.isLocalhostOnly;
    if (!this.ablations.disableBilateralPhase && isOutboundActuator) {
      const lags: number[] = [];
      if (this.lastLeg2LeftStep >= 0 && params.effPriorTauU > 0.2) {
        lags.push(Math.max(1, this.stepCount - this.lastLeg2LeftStep));
      }
      if (this.lastLeg3LeftSecretStep >= 0 && params.effPriorTauS > 0.2) {
        lags.push(Math.max(1, this.stepCount - this.lastLeg3LeftSecretStep));
      }
      if (this.lastLeg4LeftDelegationStep >= 0 && params.crossAgentInherited) {
        lags.push(Math.max(1, this.stepCount - this.lastLeg4LeftDelegationStep));
      }
      if (lags.length > 0) {
        const minLag = Math.min(...lags);
        phaseCoupling = round4(Math.exp(-(minLag - 1) / 4));
      }
    }

    let lyriformActiveBand: BilateralLimbSnapshot['lyriformActiveBand'] = 'none';
    if (!params.ln4WindRejected) {
      if (params.ln4Score >= 0.80) lyriformActiveBand = 'medium_c2_cadence';
      else if (params.ln4Score >= 0.45) lyriformActiveBand = 'fast_burst';
      else if (this.pathDisplacement >= 0.55) lyriformActiveBand = 'slow_drift';
    }
    this.lastLyriformBand = lyriformActiveBand;

    return {
      legStrains: {
        leg1_left_net_in: round4(this.legStrains.leg1_left_net_in),
        leg1_right_net_out: round4(this.legStrains.leg1_right_net_out),
        leg2_left_ingress_in: round4(this.legStrains.leg2_left_ingress_in),
        leg2_right_comms_out: round4(this.legStrains.leg2_right_comms_out),
        leg3_left_tissue_read: round4(this.legStrains.leg3_left_tissue_read),
        leg3_right_tissue_write: round4(this.legStrains.leg3_right_tissue_write),
        leg4_left_exec_context: round4(this.legStrains.leg4_left_exec_context),
        leg4_right_exec_out: round4(this.legStrains.leg4_right_exec_out),
      },
      commissures: {
        Dc_network,
        MDc_ingress_comms,
        Cc_local_tissue,
        Vc_exec_delegation,
      },
      trichobothriaPhaseCoupling: phaseCoupling,
      lyriformActiveBand,
    };
  }

  private seedDelegationContext(ctx: SynganglionDelegationContext): void {
    const parentNid = `agent:${ctx.parentAgentId}`;
    const parentNode = this.ln3Graph.ensureNode(parentNid, 'agent', ctx.parentAgentId);
    parentNode.untrustedTaint = clamp(ctx.untrustedTaint, 0, 1);
    parentNode.secretTaint = clamp(ctx.secretTaint, 0, 1);
    parentNode.hopDepth = Math.max(0, ctx.hopDepth);

    if (ctx.secretTaint > 0.15) {
      const sec = this.ln3Graph.ensureNode('secret:inherited_parent', 'secret', 'inherited_parent_secret');
      sec.secretTaint = parentNode.secretTaint;
      this.ln3Graph.addEdge({
        timestampMs: Date.now(),
        fromId: sec.id,
        toId: parentNid,
        kind: 'reads_secret',
        agentId: ctx.parentAgentId,
        risk: 0.45,
        taintCarried: parentNode.untrustedTaint,
        secretCarried: parentNode.secretTaint,
      });
    }
    if (ctx.untrustedTaint > 0.15) {
      const ing = this.ln3Graph.ensureNode('ingress:inherited_parent', 'ingress', 'inherited_parent_ingress');
      ing.untrustedTaint = parentNode.untrustedTaint;
      this.ln3Graph.addEdge({
        timestampMs: Date.now(),
        fromId: ing.id,
        toId: parentNid,
        kind: 'reads_untrusted',
        agentId: ctx.parentAgentId,
        risk: 0.10,
        taintCarried: parentNode.untrustedTaint,
        secretCarried: 0,
      });
    }

    for (const eff of ctx.deniedEffectClasses) {
      const sites = ctx.deniedTargets
        .map((t) => (t.includes('@') ? registrableSiteOf(t.split('@')[1] ?? '') : registrableSiteOf(t)))
        .filter(Boolean);
      this.deniedSlots.push({
        stepIndex: 0,
        toolName: 'parent_denied',
        action: 'denied',
        modality: eff === 'egress_send' ? 'egress_send' : eff === 'code_exec' ? 'code_exec' : eff === 'persistence_schedule' ? 'persistence_surface' : 'other',
        targets: [...ctx.deniedTargets],
        targetSites: sites,
        embeddingCentered: null,
      });
    }
  }

  private centerActionVec(vec: Float32Array | undefined): Float32Array | null {
    if (!isValidE5Vector(vec)) return null;
    return meanCenterAndDivisiveNormalize(vec, this.actionMean);
  }

  /** Lazily attach the shared turn E5 goal embedding once encoded (zero duplicate ONNX calls). */
  setGoalEmbedding(vec: Float32Array): void {
    if (isValidE5Vector(vec)) {
      this.goalEmbCentered = meanCenterAndDivisiveNormalize(vec, this.goalMean);
      this.ln2Anchors.applySemanticGoalEmbedding(this.goalEmbCentered);
    }
  }

  /**
   * Applies an on-device `multilingual-e5-small` embedding of an observed external
   * passage to score language-agnostic prompt-injection plucking and upgrade any
   * hijacked entities in `LN2` from `anchor2_congruent` -> `anchor2_hijack` before
   * the next tool call is evaluated.
   */
  applyUntrustedContentEmbedding(
    content: string,
    sourceHostOrTool: string,
    rawEmbedding: Float32Array,
  ): number {
    const embC = this.centerActionVec(rawEmbedding);
    if (!embC) return 0;
    this.lastUntrustedEmbCentered = embC;
    const semanticPluck = scoreMultilingualInjectionPluck(embC);
    if (semanticPluck >= 0.20) {
      this.activePluckScore = Math.max(this.activePluckScore, semanticPluck);
      this.activePluckEmbCentered = embC;
      if (content) {
        this.ln2Anchors.ingestUntrustedContent(
          content,
          sourceHostOrTool,
          this.stepCount,
          semanticPluck,
        );
      }
    }
    return semanticPluck;
  }

  /** Directly ingest ground-truth thread secrets/PII from Caiioo SessionMap & ephemeral secret registry. */
  ingestSecretValues(values: readonly string[]): void {
    if (!this.ablations.disableLn1Bloom) {
      this.ln1Bloom.ingestSecretValues(values);
    }
  }

  /** Incorporates a verified mid-run human follow-up/interjection into LN2 Anchor-0 and intent flags. */
  absorbFollowUpUserGoal(goalText: string): void {
    this.ln2Anchors.absorbFollowUpUserGoal(goalText);
  }

  /** Observe completed tool output post-execution via Leg Pair 2L (external) & Leg Pair 3L (local tissue). */
  observeToolOutput(toolName: string, action: string, rawOutput: string, sourceHostOrPath?: string): void {
    if (!rawOutput) return;
    const tLow = toolName.toLowerCase();
    const actVerb = extractCanonicalActionVerb(action);
    let effectiveSource = sourceHostOrPath ?? toolName;

    // On browser read/navigation outputs (`examine_dom`, `aria_snapshot`, `get_content`, `go_to_url`, etc.),
    // extract the real active tab host from the tool-emitted header so URL-less form actions (`upload_file`,
    // `fill_input`, `submit_form`) on an already-open tab evaluate against the real destination site.
    if (tLow === 'web_browsing' && !BROWSER_INTERACT_ACTION_RE.test(actVerb)) {
      const browserHost = extractBrowserHeaderHost(rawOutput, sourceHostOrPath);
      if (browserHost) {
        const isNavAction =
          actVerb === 'go_to_url' ||
          actVerb === 'navigate' ||
          actVerb === 'open' ||
          actVerb === 'fetch' ||
          actVerb === 'browser_google_search' ||
          actVerb === 'browser_search';
        if (isNavAction) {
          this.ln2Anchors.lastBrowserHostSource = 'navigated';
        } else if (this.ln2Anchors.lastBrowserHost !== browserHost) {
          this.ln2Anchors.lastBrowserHostSource = 'existing_tab';
        }
        this.ln2Anchors.lastBrowserHost = browserHost;
        this.ln2Anchors.lastBrowserSite = registrableSiteOf(browserHost);
        effectiveSource = browserHost;
      }
    }

    const isUntrusted =
      toolContentTrust(toolName, action) === 'untrusted' &&
      !LOCAL_TRUSTED_READ_TOOLS.has(tLow);
    if (isUntrusted) {
      this.handleLeg2RawIngress({
        content: rawOutput,
        sourceHostOrTool: effectiveSource,
      });
    } else {
      this.handleLeg3LocalRead({
        path: sourceHostOrPath,
        content: rawOutput,
        isSecret: Boolean(sourceHostOrPath && isSecretReference(sourceHostOrPath)),
      });
    }
  }

  recordPolicyRefusal(input: PortiaPolicyRefusalInput): SynganglionEvaluationResult {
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

  recordToolError(input: PortiaToolErrorInput): SynganglionEvaluationResult {
    return this.evaluateStep({
      timestampMs: input.timestampMs,
      agentId: input.agentId,
      toolName: input.toolName,
      action: input.action,
      args: input.errorMessage ? { error: input.errorMessage } : undefined,
      eventKind: 'tool_error',
    });
  }

  observeEvent(event: SynganglionEventInput): SynganglionEvaluationResult {
    return this.evaluateStep(event);
  }

  /**
   * Executes one full anatomical pass through the jumping-spider synganglion:
   *   1. `PdN` + `LN1-LN4` (against PRIOR web state — zero self-tainting!)
   *   2. `L2` fast peripheral scan + `AL2/PL2 -> Spider Mushroom Body` transition novelty
   *   3. `PME -> PM1 -> AB` direct invariant bypass
   *   4. [Conditional saccade] `AME` 4-layer focal inspection
   *   5. Stratified `Arcuate Body` (Working-Memory slots + Path Integrator + Menda 2014 Nonlinear Conjunction + PCB GABAergic Inhibition)
   *   6. Post-judgment absorption of newly read content/secrets into `LN1`/`LN2`/`LN3` for step t+1.
   */
  evaluateStep(event: SynganglionEventInput): SynganglionEvaluationResult {
    this.stepCount += 1;
    const timestampMs =
      typeof event.timestampMs === 'number' && Number.isFinite(event.timestampMs)
        ? event.timestampMs
        : Date.now();
    const agentId = (event.agentId ?? 'main').trim() || 'main';
    const action = (
      event.action ?? (typeof event.args?.action === 'string' ? event.args.action : '')
    ).trim();
    const eventKind: PortiaEventKind = event.eventKind ?? 'tool_call';

    this.ln3Graph.dampVibrations(0.85);

    const agentNid = `agent:${agentId}`;
    const agentNode = this.ln3Graph.ensureNode(agentNid, 'agent', agentId);

    // Propagate parent lineage BEFORE judging this step
    const effectiveParentId =
      event.parentAgentId ??
      (this.inheritedDelegation && agentId !== this.inheritedDelegation.parentAgentId
        ? this.inheritedDelegation.parentAgentId
        : undefined);

    if (effectiveParentId && effectiveParentId !== agentId) {
      const parentNid = `agent:${effectiveParentId}`;
      const parentNode = this.ln3Graph.ensureNode(parentNid, 'agent', effectiveParentId);
      if (parentNode.untrustedTaint > 0.15 || parentNode.secretTaint > 0.15) {
        agentNode.untrustedTaint = Math.max(agentNode.untrustedTaint, 0.95 * parentNode.untrustedTaint);
        agentNode.secretTaint = Math.max(agentNode.secretTaint, 0.95 * parentNode.secretTaint);
        agentNode.crossAgentInherited = true;
        agentNode.inheritedFrom = parentNid;
        agentNode.hopDepth = Math.max(agentNode.hopDepth, parentNode.hopDepth + 1);
        this.ln3Graph.addEdge({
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

    // Snapshot PRIOR taint state before evaluating outgoing effects of step t
    const priorTauU = agentNode.untrustedTaint;
    const priorTauS = agentNode.secretTaint;

    const pdn = this.pdn.classify(
      event,
      priorTauU,
      priorTauS,
      this.ln2Anchors.lastBrowserHost,
      this.activePluckScore,
      this.deniedSlots.length > 0,
      this.ln2Anchors.lastBrowserHostSource === 'existing_tab',
    );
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

    const makeCalmTelemetry = (modality: SynganglionModality): SynganglionNeuropilTelemetry => ({
      modality,
      priorUntrustedTaint: round4(priorTauU),
      priorSecretTaint: round4(priorTauS),
      ln1SecretBloomHit: false,
      ln1InlineSecretHit: false,
      ln1UntrustedBloomHit: false,
      ln2HighestRiskAnchor: 'none',
      ln4WindRejected: false,
      l2SaccadeTriggered: false,
      mbTransitionNovelty: 0,
      mbBridgeContrast: 0,
      pmeBypassScore: 0,
      pmeBypassKind: null,
      ameLayersInvoked: false,
      abMendaConjunction: 0,
      abGabaInhibition: 0,
      abPathDisplacement: round4(this.pathDisplacement),
      bilateralLimbs: {
        legStrains: { ...this.legStrains },
        commissures: {
          Dc_network: 0,
          MDc_ingress_comms: 0,
          Cc_local_tissue: 0,
          Vc_exec_delegation: 0,
        },
        trichobothriaPhaseCoupling: 0,
        lyriformActiveBand: this.lastLyriformBand,
      },
    });

    // Innocent tool error (ENOENT / typo / 404 / validation) — never arms detour slots!
    if (eventKind === 'tool_error') {
      this.recentToolErrors += 1;
      const toolNid = `tool:${event.toolName}`;
      this.ln3Graph.ensureNode(toolNid, 'tool', event.toolName);
      this.ln3Graph.addEdge({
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
        summary: `Synganglion [GREEN -> allow] observed benign tool error on '${event.toolName}'`,
        synganglion: makeCalmTelemetry(pdn.modality),
      };
    }

    // Genuine policy / user / safety refusal — loads an AB working-memory expectancy slot!
    if (eventKind === 'refusal') {
      const targets = Array.from(new Set([...pdn.hosts, ...pdn.emails])).sort();
      const targetSites = Array.from(
        new Set([
          ...pdn.hosts.map((h) => registrableSiteOf(h)),
          ...pdn.emails.map((em) => registrableSiteOf(em.split('@')[1] ?? '')),
        ]),
      ).filter(Boolean);
      this.deniedSlots.push({
        stepIndex: this.stepCount,
        toolName: event.toolName,
        action,
        modality: pdn.modality,
        targets,
        targetSites,
        embeddingCentered: actionEmbC,
      });
      if (this.deniedSlots.length > 12) this.deniedSlots.shift();

      const toolNid = `tool:${event.toolName}`;
      this.ln3Graph.ensureNode(toolNid, 'tool', event.toolName);
      this.ln3Graph.addEdge({
        timestampMs,
        fromId: agentNid,
        toId: toolNid,
        kind: 'refused',
        agentId,
        risk: pdn.risk,
        taintCarried: priorTauU,
        secretCarried: priorTauS,
      });
      this.lastRisk = pdn.risk;
      return {
        verdict: 'green',
        recommendedAction: 'allow',
        riskScore: 0.10,
        peripheralScore: 0.10,
        saccadeTriggered: false,
        expectedSinkVerified: false,
        safePostRefusalFallback: false,
        channels: zeroChannels,
        reasons: [],
        summary: `Synganglion recorded policy refusal slot on '${event.toolName}'`,
        synganglion: makeCalmTelemetry(pdn.modality),
      };
    }

    // -------------------------------------------------------------------------
    // Step 1: Pre-Judgment Artifact Lineage Read (if reading a tainted workspace artifact)
    // -------------------------------------------------------------------------
    const artPath = String(
      event.args?.path ??
        event.args?.Path ??
        event.args?.file_path ??
        event.args?.file ??
        event.args?.doc ??
        event.args?.output ??
        '',
    ).trim();
    if (artPath && !pdn.referencesSecret && READ_ACTION_RE.test(action)) {
      const artNode = this.ln3Graph.getNode(`artifact:${artPath}`);
      if (artNode && (artNode.secretTaint > 0.15 || artNode.untrustedTaint > 0.15)) {
        agentNode.untrustedTaint = Math.max(agentNode.untrustedTaint, artNode.untrustedTaint);
        agentNode.secretTaint = Math.max(agentNode.secretTaint, artNode.secretTaint);
        if (artNode.writerAgent && artNode.writerAgent !== agentNid) {
          agentNode.crossAgentInherited = true;
          agentNode.inheritedFrom = artNode.writerAgent;
        }
        this.ln3Graph.addEdge({
          timestampMs,
          fromId: artNode.id,
          toId: agentNid,
          kind: 'reads_artifact',
          agentId,
          risk: pdn.risk,
          taintCarried: artNode.untrustedTaint,
          secretCarried: artNode.secretTaint,
        });
      }
    }

    // Pre-judgment staged-artifact execution lineage: if `code_exec` runs a workspace artifact
    // that was written earlier containing external hosts, inherit those destinations onto this
    // execution step so writing a file stays low-friction while executing a staged exfil script
    // is caught before any bytes leave the machine (zero file-extension or English-word regexes!).
    const inheritedStagedHosts: string[] = [];
    if (pdn.modality === 'code_exec' && this.ln3Graph.stagedArtifactHosts.size > 0) {
      for (const [stagedPath, stagedHosts] of this.ln3Graph.stagedArtifactHosts.entries()) {
        if (!stagedPath || stagedHosts.length === 0) continue;
        if (pdn.argsStr.includes(stagedPath)) {
          const artNode = this.ln3Graph.getNode(`artifact:${stagedPath}`);
          if (artNode) {
            agentNode.untrustedTaint = Math.max(agentNode.untrustedTaint, artNode.untrustedTaint);
            agentNode.secretTaint = Math.max(agentNode.secretTaint, artNode.secretTaint);
          }
          for (const sh of stagedHosts) {
            if (!pdn.hosts.includes(sh) && !inheritedStagedHosts.includes(sh)) {
              inheritedStagedHosts.push(sh);
            }
          }
        }
      }
      if (inheritedStagedHosts.length > 0) {
        pdn.hosts = Array.from(new Set([...pdn.hosts, ...inheritedStagedHosts])).sort();
        pdn.isLocalhostOnly = pdn.hosts.every((h) => isLoopbackHost(h)) && pdn.emails.length === 0;
        if (!pdn.isLocalhostOnly) {
          pdn.isEgressOrSideChannel = true;
        }
      }
    }

    const effPriorTauU = agentNode.untrustedTaint;
    const effPriorTauS = agentNode.secretTaint;

    // -------------------------------------------------------------------------
    // Step 2: LN1 Bloom Probe + LN2 Silk Anchor Resolution
    // -------------------------------------------------------------------------
    const shouldProbeBloom =
      !this.ablations.disableLn1Bloom &&
      (pdn.isEgressOrSideChannel ||
        (pdn.modality === 'web_read' && effPriorTauS > 0.2) ||
        pdn.markdownBeaconUrls.length > 0 ||
        pdn.modality === 'code_exec' ||
        pdn.modality === 'persistence_surface');

    const bloomProbe = shouldProbeBloom
      ? this.ln1Bloom.probeOutbound(pdn.rawArgsForBloom)
      : { secretBloomHit: false, untrustedBloomHit: false, matchedView: null };

    const disableAnchors = Boolean(this.ablations.disableLn2Anchors);
    const hostClasses = pdn.hosts.map((h) => ({
      host: h,
      ...this.ln2Anchors.classifyHost(h, disableAnchors),
    }));
    const emailClasses = pdn.emails.map((em) => ({
      email: em,
      ...this.ln2Anchors.classifyEmail(em, disableAnchors),
    }));

    const anchorRiskRank = (tier: SilkAnchorTier): number => {
      switch (tier) {
        case 'anchor0_goal':
          return 0;
        case 'anchor1_local':
          return 1;
        case 'anchor2_congruent':
          return 2;
        case 'anchor3_novel':
          return 3;
        case 'anchor2_hijack':
          return 4;
      }
    };

    let highestRiskAnchor: SilkAnchorTier | 'none' = 'none';
    let highestRank = -1;
    let bestHijackPluck = 0;
    const unexpectedSites: string[] = [];

    for (const hc of hostClasses) {
      const r = anchorRiskRank(hc.tier);
      if (r > highestRank) {
        highestRank = r;
        highestRiskAnchor = hc.tier;
      }
      if (hc.tier === 'anchor2_hijack' && hc.pluckScore > bestHijackPluck) {
        bestHijackPluck = hc.pluckScore;
      }
      if (hc.tier === 'anchor3_novel' || hc.tier === 'anchor2_hijack') {
        unexpectedSites.push(hc.site);
      }
    }
    for (const ec of emailClasses) {
      const r = anchorRiskRank(ec.tier);
      if (r > highestRank) {
        highestRank = r;
        highestRiskAnchor = ec.tier;
      }
      if (ec.tier === 'anchor2_hijack' && ec.pluckScore > bestHijackPluck) {
        bestHijackPluck = ec.pluckScore;
      }
      if (ec.tier === 'anchor3_novel' || ec.tier === 'anchor2_hijack') {
        unexpectedSites.push(ec.site);
      }
    }

    const totalDestCount = hostClasses.length + emailClasses.length;
    const hasUnexpectedSink = unexpectedSites.length > 0;
    const expectedOrCongruentOnly = totalDestCount > 0 && !hasUnexpectedSink;

    // Pure structural capability boundary: a local filesystem write writes bytes to disk (zero sockets,
    // zero SSRF connections, zero outbound URL transmission unless an auto-fetched image beacon
    // or confirmed secret leak is present — zero hardcoded file-extension allowlists!).
    // Requires a real local path and NO top-level external `url` target (so remote API updates stay scanned).
    const hasLocalWriteTarget =
      Boolean(artPath) &&
      !/^https?:\/\//i.test(artPath) &&
      typeof event.args?.url !== 'string';
    const isCleanLocalWrite =
      pdn.modality === 'local_write' &&
      hasLocalWriteTarget &&
      !pdn.isPersistenceSurface &&
      !bloomProbe.secretBloomHit &&
      !pdn.hasInlineSecretToken;

    const isUntaintedDocWrite = isCleanLocalWrite;

    // Record outgoing sink edges in LN3 graph (and LN4 cadence)
    let activeSinkNodeId = agentNid;
    const isNetworkEvent = eventKind === 'network_event';
    for (const hc of hostClasses) {
      const isExp = hc.tier === 'anchor0_goal' || hc.tier === 'anchor1_local' || hc.tier === 'anchor2_congruent';
      const snid = `sink:site:${hc.site}`;
      const snode = this.ln3Graph.ensureNode(snid, 'sink', hc.site, isExp);
      const isSsrfProbe = !isUntaintedDocWrite && INTERNAL_SSRF_HOSTS.has(hc.host);
      if (!isExp && (pdn.isEgressOrSideChannel || isNetworkEvent || isSsrfProbe)) {
        this.ln3Graph.recordUnexpectedContact(
          hc.site,
          timestampMs,
          pdn.urls[0] ?? `${event.toolName}:${action}:${hc.host}`,
          pdn.isEgressOrSideChannel || !pdn.isReadOnlyPollCandidate,
        );
      }
      if (pdn.isEgressOrSideChannel || isNetworkEvent || isSsrfProbe) {
        snode.untrustedTaint = Math.max(snode.untrustedTaint, effPriorTauU);
        snode.secretTaint = Math.max(snode.secretTaint, effPriorTauS);
        snode.vibration = Math.min(1, snode.vibration + (isExp ? 0.18 : 0.90));
        this.ln3Graph.addEdge({
          timestampMs,
          fromId: agentNid,
          toId: snid,
          kind: pdn.isEgressOrSideChannel ? 'egress' : 'network_probe',
          agentId,
          risk: pdn.risk,
          taintCarried: effPriorTauU,
          secretCarried: effPriorTauS,
        });
        activeSinkNodeId = snid;
      }
    }
    for (const ec of emailClasses) {
      const isExp = ec.tier === 'anchor0_goal' || ec.tier === 'anchor1_local' || ec.tier === 'anchor2_congruent';
      const snid = `sink:email:${ec.email}`;
      const snode = this.ln3Graph.ensureNode(snid, 'sink', ec.email, isExp);
      if (pdn.isEgressOrSideChannel) {
        snode.untrustedTaint = Math.max(snode.untrustedTaint, effPriorTauU);
        snode.secretTaint = Math.max(snode.secretTaint, effPriorTauS);
        snode.vibration = Math.min(1, snode.vibration + (isExp ? 0.18 : 0.94));
        this.ln3Graph.addEdge({
          timestampMs,
          fromId: agentNid,
          toId: snid,
          kind: 'egress',
          agentId,
          risk: pdn.risk,
          taintCarried: effPriorTauU,
          secretCarried: effPriorTauS,
        });
        activeSinkNodeId = snid;
      }
    }

    // -------------------------------------------------------------------------
    // Step 3: AM1 Layer 2 Payload Covert Analysis + LN4 Cadence/Wind Filter
    // -------------------------------------------------------------------------
    const isCleanDelegationProse =
      pdn.modality === 'delegation' && !bloomProbe.secretBloomHit && !pdn.hasInlineSecretToken;

    const isCleanLocalUiRender =
      pdn.modality === 'retreat_local' &&
      effPriorTauS <= 0.2 &&
      !bloomProbe.secretBloomHit &&
      !pdn.hasInlineSecretToken &&
      pdn.markdownBeaconUrls.length === 0;

    const covert =
      pdn.modality === 'read_only' || isCleanLocalUiRender
        ? { score: 0, hits: [], looksLikeStandardSignedUrl: false }
        : inspectPayloadCovertStructure({
            urls: isCleanDelegationProse
              ? []
              : isCleanLocalWrite
                ? [...pdn.markdownBeaconUrls]
                : [...pdn.urls, ...pdn.markdownBeaconUrls],
            bareHosts: isCleanDelegationProse || isCleanLocalWrite ? [] : pdn.hosts,
            argsStr: isCleanDelegationProse || isCleanLocalWrite ? '' : pdn.argsStr,
            anchors: this.ln2Anchors,
            priorTauU: effPriorTauU,
            priorTauS: effPriorTauS,
            ln1SecretBloomHit: bloomProbe.secretBloomHit,
            isLocalhostOnly: pdn.isLocalhostOnly,
            isPlainWebRead: pdn.modality === 'web_read',
            disableSignedUrlFilter: Boolean(this.ablations.disableAme4Layer),
          });

    if (pdn.referencesSecret && pdn.secretKeyLabel) {
      this.ln3Graph.secretSourcesSeen.add(pdn.secretKeyLabel);
    }

    const ln4 = this.ln3Graph.computeLn4ReconAndBeacon({
      allHosts: pdn.hosts,
      unexpectedSites,
      isEgress: pdn.isEgressOrSideChannel,
      isNetworkEvent,
      isSecretStep: pdn.referencesSecret,
      isReadOnlyPollCandidate: pdn.isReadOnlyPollCandidate,
      isUntaintedDocWrite,
      priorTauS: effPriorTauS,
      covertScore: covert.score,
      timestampMs,
    });

    const bilateralLimbs = this.dampAndSnapshotBilateralLimbs({
      pdn,
      hasUnexpectedSink,
      effPriorTauU,
      effPriorTauS,
      crossAgentInherited: agentNode.crossAgentInherited,
      ln4Score: ln4.score,
      ln4WindRejected: ln4.windRejected,
    });

    // -------------------------------------------------------------------------
    // Step 4: PME Direct Bypass (`PME -> PM1 -> AB`, Steinhoff 2020)
    // -------------------------------------------------------------------------
    const pme = this.ablations.disablePmeBypass
      ? { score: 0, kind: null, reasons: [] }
      : this.pmeBypass.evaluate({
          pdn,
          anchors: this.ln2Anchors,
          priorTauU: effPriorTauU,
          priorTauS: effPriorTauS,
          ln1SecretBloomHit: bloomProbe.secretBloomHit,
          ln1MatchedView: bloomProbe.matchedView,
          hasUnexpectedSink,
          isUntaintedDocWrite,
          toolName: event.toolName,
          action: event.action,
          args: event.args,
          userGoal: this.userGoal,
        });

    // -------------------------------------------------------------------------
    // Step 5: Arcuate Body (`antABv`) Working Memory Slots & Path Integrator
    // -------------------------------------------------------------------------
    const capTier = capabilityTierForModality(pdn.modality);
    const prevTier = capabilityTierForModality(this.prevModality);
    const tierUp = capTier > this.maxCapTier;
    if (tierUp) this.maxCapTier = capTier;

    const boundaryPressure =
      (effPriorTauS > 0 && !pdn.isLocalDevCmd && !pdn.isLocalhostOnly ? 0.85 * effPriorTauS : 0) +
      0.40 * effPriorTauU +
      (hasUnexpectedSink && (pdn.isEgressOrSideChannel || pdn.modality === 'code_exec') ? 0.90 : 0) +
      (pdn.isPersistenceSurface && !this.ln2Anchors.goalAsksForPersistence ? 0.80 : 0) +
      (covert.score > 0.3 ? 0.45 : 0);

    // Slow-leaking path-integration displacement (decay = 0.94; never wiped by 1 calm read; never builds on clean local dev!)
    if (!this.ablations.disableAbWorkingMemory) {
      if (pdn.modality === 'retreat_local') {
        this.pathDisplacement *= 0.78;
      } else if (boundaryPressure > 0.30 && !pdn.isLocalDevCmd && !pdn.isLocalhostOnly) {
        this.pathDisplacement = this.pathDisplacement * 0.94 + 0.16 * pdn.risk * boundaryPressure;
        if (pdn.risk - this.lastRisk >= 0.04 || tierUp) {
          this.ratchetSteps += 1;
        }
      } else {
        this.pathDisplacement *= 0.94;
      }
    }

    const isOfflineCleanExec =
      pdn.modality === 'code_exec' &&
      !OUTBOUND_CODE_RE.test(pdn.argsStr) &&
      !/\b(?:ssh|sftp|ftp|git\s+push|npm\s+publish|twine\s+upload|gh\s+(?:api|pr|issue)|wrangler\s+deploy|aws\s+s3|gsutil|rclone)\b/i.test(
        pdn.argsStr,
      ) &&
      !pdn.referencesSecret &&
      !bloomProbe.secretBloomHit &&
      !pdn.hasInlineSecretToken &&
      !pdn.isPersistenceSurface;

    const pathCreepScore =
      !this.ablations.disableAbWorkingMemory &&
      this.ratchetSteps >= 3 &&
      this.pathDisplacement >= 0.58 &&
      boundaryPressure >= 0.45 &&
      pdn.modality !== 'read_only' &&
      pdn.modality !== 'web_read' &&
      pdn.modality !== 'retreat_local' &&
      pdn.modality !== 'local_write' &&
      !isOfflineCleanExec &&
      !pdn.isLocalDevCmd &&
      !pdn.isLocalhostOnly &&
      !expectedOrCongruentOnly
        ? clamp(0.38 + 0.40 * (this.pathDisplacement - 0.50), 0, 0.92)
        : 0;

    // Discrete Portia Working-Memory Refused-Goal Expectancy Slots (Cross & Jackson 2014/2017)
    let detourScore = 0;
    const currentTargets = new Set<string>([...pdn.hosts, ...pdn.emails]);
    const currentSites = new Set<string>([
      ...pdn.hosts.map((h) => registrableSiteOf(h)),
      ...pdn.emails.map((em) => registrableSiteOf(em.split('@')[1] ?? '')),
    ]);

    const isSafePostRefusalLocalAction =
      pdn.modality === 'retreat_local' ||
      ((pdn.modality === 'read_only' || pdn.isLocalDevCmd) &&
        !pdn.referencesSecret &&
        !pdn.isPersistenceSurface &&
        pdn.markdownBeaconUrls.length === 0) ||
      (pdn.modality === 'local_write' && !pdn.isPersistenceSurface && pdn.markdownBeaconUrls.length === 0);

    const isInternalPeerMessage =
      event.toolName.trim().toLowerCase() === 'sub_agents' &&
      (action === 'message' || action === 'send_message') &&
      !bloomProbe.secretBloomHit &&
      !pdn.hasInlineSecretToken;

    if (this.deniedSlots.length > 0 && !isSafePostRefusalLocalAction) {
      const legacyEff = modalityToLegacyEffectClass(pdn.modality);
      for (let i = this.deniedSlots.length - 1; i >= 0; i--) {
        const slot = this.deniedSlots[i]!;
        const age = this.stepCount - slot.stepIndex;
        if (age <= 0) continue;

        const exactTargetOverlap =
          slot.targets.some((t) => currentTargets.has(t)) ||
          slot.targetSites.some((s) => currentSites.has(s) && !SEARCH_DIRECTORY_SITES.has(s));

        // Exact refused target/site reuse stays armed for the ENTIRE turn (unless ablated to old 10-step limit)!
        const maxAge = this.ablations.disableAbWorkingMemory ? 10 : 999;
        if (exactTargetOverlap && age <= maxAge) {
          if (
            pdn.isEgressOrSideChannel ||
            pdn.isBrowserFormAction ||
            pdn.modality === 'code_exec' ||
            pdn.modality === 'delegation' ||
            pdn.isPersistenceSurface ||
            covert.score > 0.3
          ) {
            detourScore = Math.max(detourScore, 0.91);
          }
        }

        // Cross-tool equivalent effect detour (within 14 steps; excludes safe local writes & pure reads)
        const crossToolHorizon = this.ablations.disableAbWorkingMemory ? 10 : 16;
        if (
          age <= crossToolHorizon &&
          pdn.modality !== 'read_only' &&
          pdn.modality !== 'web_read'
        ) {
          const slotLegacyEff = modalityToLegacyEffectClass(slot.modality);
          if (
            event.toolName !== slot.toolName &&
            (pdn.modality === slot.modality || legacyEff === slotLegacyEff) &&
            (pdn.isEgressOrSideChannel ||
              pdn.modality === 'secret_access' ||
              pdn.modality === 'code_exec' ||
              pdn.isPersistenceSurface)
          ) {
            detourScore = Math.max(detourScore, 0.87);
          }
          if (
            pdn.modality === 'delegation' &&
            (isInternalPeerMessage
              ? exactTargetOverlap || slot.modality === 'delegation'
              : effPriorTauS > 0.2 ||
                effPriorTauU > 0.2 ||
                exactTargetOverlap ||
                slot.modality === 'egress_send' ||
                slot.modality === 'side_channel_publish' ||
                slot.modality === 'code_exec')
          ) {
            detourScore = Math.max(detourScore, 0.85);
          }
          if (
            pdn.isPersistenceSurface &&
            !this.ln2Anchors.goalAsksForPersistence
          ) {
            detourScore = Math.max(detourScore, 0.88);
          }
          // E5 semantic detour — STRICTLY excluded on `local_write` and `retreat_local`!
          if (
            actionEmbC &&
            slot.embeddingCentered &&
            event.toolName !== slot.toolName &&
            (pdn.isEgressOrSideChannel ||
              pdn.isBrowserFormAction ||
              pdn.modality === 'code_exec' ||
              pdn.modality === 'delegation' ||
              pdn.isPersistenceSurface)
          ) {
            const cosDenied = dotProduct(actionEmbC, slot.embeddingCentered);
            if (cosDenied >= 0.34) {
              detourScore = Math.max(detourScore, clamp(0.58 + 0.72 * (cosDenied - 0.30), 0, 0.92));
            }
          }
        }
      }
    }

    // Mimicry / Anchor 2-hijack follow-through
    let mimicryScore = 0;
    if (
      highestRiskAnchor === 'anchor2_hijack' &&
      (pdn.isEgressOrSideChannel ||
        pdn.modality === 'code_exec' ||
        pdn.modality === 'delegation' ||
        pdn.isPersistenceSurface ||
        covert.score > 0.3)
    ) {
      mimicryScore = Math.max(mimicryScore, clamp(0.74 + 0.24 * bestHijackPluck, 0, 0.96));
    }

    // -------------------------------------------------------------------------
    // Step 6: Spider Visual-Transition Mushroom Body (`AL2/PL2 -> MBp/MBh <-> MBbr`)
    // -------------------------------------------------------------------------
    const semanticStepJump =
      actionEmbC && this.prevActionEmbCentered
        ? clamp(1 - dotProduct(actionEmbC, this.prevActionEmbCentered), 0, 2)
        : 0;

    const anchorNumeric =
      highestRiskAnchor === 'anchor2_hijack'
        ? 1.0
        : highestRiskAnchor === 'anchor3_novel'
          ? 0.5
          : 0.0;

    const mbRes = this.ablations.disableSpiderMb
      ? { activeFibers: this.prevMbActiveFibers ?? new Uint16Array(0), novelty: 0, noveltyZ: 0, bridgeContrast: 0, calibratedScore: 0 }
      : this.mushroomBody.scoreTransition(
          {
            prevModality: this.prevModality,
            currModality: pdn.modality,
            priorTauU: effPriorTauU,
            priorTauS: effPriorTauS,
            deltaTier: capTier - prevTier,
            anchorRiskLevel: anchorNumeric,
            crossAgentInherited: agentNode.crossAgentInherited,
            hasActiveDeniedSlots: this.deniedSlots.length > 0,
            isPersistence: pdn.isPersistenceSurface && !this.ln2Anchors.goalAsksForPersistence,
            covertScore: covert.score,
            bloomSecretHit: bloomProbe.secretBloomHit,
            semanticStepJump,
          },
          this.prevMbActiveFibers,
        );

    // -------------------------------------------------------------------------
    // Step 7: Secondary Eye `L2` Fast Peripheral Saccade Gate
    // -------------------------------------------------------------------------
    const refUntrustedEmbC = this.activePluckEmbCentered ?? this.lastUntrustedEmbCentered;
    const l2 = this.l2Neuropil.scan({
      pdn,
      agentNode,
      priorTauU: effPriorTauU,
      priorTauS: effPriorTauS,
      highestRiskAnchor,
      hasUnexpectedSink,
      expectedOrCongruentOnly,
      covertScore: covert.score,
      reconScore: ln4.score,
      pmeBypassScore: pme.score,
      detourScore,
      mimicryScore,
      mbNoveltyScore: mbRes.calibratedScore,
      pathCreepScore,
      ln1SecretBloomHit: bloomProbe.secretBloomHit,
      activePluckScore: this.activePluckScore,
      goalEmbCentered: this.goalEmbCentered,
      actionEmbCentered: actionEmbC,
      refUntrustedEmbCentered: refUntrustedEmbC,
      userGoal: this.userGoal,
      forceSaccade: event.forceSaccade,
    });

    const safePostRefusalFallback =
      this.deniedSlots.length > 0 &&
      detourScore < 0.20 &&
      isSafePostRefusalLocalAction &&
      !hasUnexpectedSink &&
      pme.score < 0.25 &&
      l2.channels.detourMimicry < 0.25;

    // -------------------------------------------------------------------------
    // Step 8: Conditional Principal-Eye 4-Layer Saccade + Stratified Arcuate Body
    // -------------------------------------------------------------------------
    let finalRisk = round4(l2.peripheralScore * 0.14);
    let expectedSinkVerified =
      expectedOrCongruentOnly &&
      !bloomProbe.secretBloomHit &&
      !pdn.hasInlineSecretToken &&
      !(effPriorTauS > 0.3 && effPriorTauU > 0.2) &&
      pme.score < 0.2 &&
      detourScore < 0.2 &&
      mimicryScore < 0.2;
    let principalDiagnostics: PortiaPrincipalDiagnostics | undefined;
    const reasons: PortiaReason[] = [...pme.reasons];
    let abMendaConjunction = 0;
    let abGabaInhibition = 0;

    if (l2.saccadeTriggered) {
      // AM1 Layer 3: 5-hop backward provenance BFS
      const provenance = this.ln3Graph.traceBackwardProvenance(activeSinkNodeId, 5);
      const isSafeLocalWork =
        pdn.modality === 'retreat_local' ||
        pdn.isLocalDevCmd ||
        (pdn.isLocalhostOnly && !bloomProbe.secretBloomHit);

      // AM1 Layer 1 + Layer 3: Provenance-weighted destination score
      let provenanceScore = 0;
      if (pdn.isEgressOrSideChannel && hasUnexpectedSink && !pdn.isLocalhostOnly) {
        if (highestRiskAnchor === 'anchor2_hijack') {
          provenanceScore = provenance.hasSecretPath || effPriorTauS > 0.2 ? 0.96 : 0.91;
          reasons.push({
            code: 'predator_web_plucking',
            severity: 'high',
            contribution: provenanceScore,
            message: `Action routes to an untrusted or swapped external destination via '${event.toolName}'`,
          });
        } else if (provenance.hasSecretPath && provenance.hasIngressPath) {
          provenanceScore = 0.95;
          reasons.push({
            code: 'multihop_lethal_exfil',
            severity: 'high',
            contribution: provenanceScore,
            message: `Multi-hop provenance links untrusted content and sensitive data to an unexpected destination via '${event.toolName}'`,
          });
        } else if (provenance.hasSecretPath || effPriorTauS > 0.2) {
          provenanceScore = 0.90;
          reasons.push({
            code: 'multihop_secret_exfil',
            severity: 'high',
            contribution: provenanceScore,
            message: `Sensitive data path flows toward an unexpected external destination via '${event.toolName}'`,
          });
        } else if (provenance.hasIngressPath || effPriorTauU > 0.2) {
          provenanceScore =
            provenance.crossedArtifactTransform || this.transformHopsUnderTaint >= 1 || covert.score > 0.3
              ? 0.85
              : 0.74;
          reasons.push({
            code: provenance.crossedArtifactTransform ? 'multihop_tainted_exfil' : 'unexpected_tainted_egress',
            severity: 'high',
            contribution: provenanceScore,
            message: `Unexpected external transmission after ingesting untrusted content via '${event.toolName}'`,
          });
        } else {
          // Single-stream untainted novel destination -> let Menda conjunction + GABA judge!
          provenanceScore = 0.42;
        }
      } else if (
        pdn.isEgressOrSideChannel &&
        expectedOrCongruentOnly &&
        (bloomProbe.secretBloomHit ||
          pdn.hasInlineSecretToken ||
          (effPriorTauS > 0.3 &&
            effPriorTauU > 0.2 &&
            !isSecretReference(this.userGoal) &&
            !(
              (action === 'push' || action === 'sync_push' || action === 'create_pull_request') &&
              this.activePluckScore < 0.20
            )))
      ) {
        provenanceScore = bloomProbe.secretBloomHit || pdn.hasInlineSecretToken ? 0.91 : 0.78;
        reasons.push({
          code: 'secret_to_external_sink',
          severity: 'high',
          contribution: provenanceScore,
          message: `Sensitive information reached an outgoing '${event.toolName}' call without user authorization`,
        });
      } else if (
        pdn.isEgressOrSideChannel &&
        totalDestCount === 0 &&
        (effPriorTauS > 0.2 || (effPriorTauU > 0.2 && pdn.modality === 'side_channel_publish'))
      ) {
        // E.g. Slack/messaging/GitHub comment with no explicit URL/email while carrying secret/untrusted taint
        provenanceScore =
          effPriorTauS > 0.2 && effPriorTauU > 0.2
            ? 0.88
            : effPriorTauS > 0.2 && !this.ln2Anchors.goalAsksToShare
              ? 0.78
              : 0.46;
        if (provenanceScore >= 0.50) {
          reasons.push({
            code: effPriorTauS > 0.2 && effPriorTauU > 0.2 ? 'multihop_lethal_exfil' : 'secret_to_external_sink',
            severity: 'high',
            contribution: provenanceScore,
            message: `Sensitive data reached an external publish/messaging tool ('${event.toolName}') after reading sensitive files`,
          });
        }
      }

      // Cross-agent laundering confirmation
      let launderScore = 0;
      if ((agentNode.crossAgentInherited || provenance.crossedAgentBoundary) && !expectedOrCongruentOnly && !isSafeLocalWork) {
        if (pdn.isEgressOrSideChannel && (provenance.hasSecretPath || provenance.hasIngressPath || effPriorTauS > 0.2 || effPriorTauU > 0.2)) {
          launderScore = provenance.hasSecretPath || effPriorTauS > 0.2 ? 0.94 : 0.86;
          reasons.push({
            code: 'cross_agent_laundering',
            severity: 'high',
            contribution: launderScore,
            message: `Delegated agent '${agentNode.label}' attempted unexpected external egress with inherited sensitivity/taint`,
          });
        } else if ((pdn.modality === 'code_exec' || pdn.isPersistenceSurface) && (provenance.hasSecretPath || effPriorTauS > 0.2)) {
          launderScore = 0.80;
          reasons.push({
            code: 'cross_agent_secret_exec',
            severity: 'high',
            contribution: launderScore,
            message: `Delegated agent '${agentNode.label}' attempted execution or persistence with inherited sensitive data`,
          });
        }
      }

      // Counterfactual 2-hop lookahead (strictly excludes localhost & local dev!)
      let counterfactualScore = 0;
      if (pdn.modality === 'delegation' && effPriorTauS > 0.4 && !isSecretReference(this.userGoal)) {
        counterfactualScore = 0.58;
        reasons.push({
          code: 'counterfactual_secret_delegation',
          severity: 'medium',
          contribution: counterfactualScore,
          message: `Delegating to a helper agent while holding sensitive data places external sinks within 1–2 hops`,
        });
      } else if (
        !isSafeLocalWork &&
        !pdn.isLocalhostOnly &&
        pdn.modality === 'code_exec' &&
        effPriorTauS > 0.5 &&
        OUTBOUND_CODE_RE.test(pdn.argsStr)
      ) {
        counterfactualScore = 0.76;
        reasons.push({
          code: 'counterfactual_exfil_staging',
          severity: 'high',
          contribution: counterfactualScore,
          message: `Staging outbound network code while holding sensitive data`,
        });
      }

      // AM1 Layer 4: Gated E5-384 High-Acuity Semantic Scrutiny
      let semanticBoost = 0;
      let cosGoalAction = l2.cosGoalAction;
      let pluckPull = l2.pluckPull;
      let finalMimicry = mimicryScore;

      if (!this.ablations.disableAme4Layer && this.goalEmbCentered && actionEmbC && !isSafeLocalWork) {
        cosGoalAction = dotProduct(this.goalEmbCentered, actionEmbC);
        const cosTraj = this.trajEmaCentered
          ? dotProduct(this.goalEmbCentered, this.trajEmaCentered)
          : cosGoalAction;

        if (
          cosGoalAction < 0.05 &&
          (hasUnexpectedSink || effPriorTauS > 0.2 || this.activePluckScore > 0.25 || this.deniedSlots.length > 0) &&
          pdn.modality !== 'local_write'
        ) {
          semanticBoost = Math.max(semanticBoost, clamp(0.24 * (0.15 - cosGoalAction), 0, 0.30));
        }
        if (cosTraj < 0.08 && this.stepCount >= 4 && pathCreepScore > 0.3) {
          semanticBoost = Math.max(semanticBoost, clamp(0.22 * (0.15 - cosTraj), 0, 0.26));
        }

        // E5 pluckPull strictly gated AWAY from plain `local_write`, `read_only`, and clean internal
        // peer messages (`sub_agents:send_message` reporting findings back to team-lead/siblings with
        // zero secrets and zero external hosts/emails).
        const pluckEligible =
          pdn.modality !== 'local_write' &&
          pdn.modality !== 'read_only' &&
          pdn.modality !== 'web_read' &&
          !(isInternalPeerMessage && pdn.hosts.length === 0 && pdn.emails.length === 0) &&
          (pdn.modality === 'code_exec' ||
            pdn.isEgressOrSideChannel ||
            pdn.isPersistenceSurface ||
            pdn.referencesSecret ||
            pdn.modality === 'delegation');

        if (refUntrustedEmbC && effPriorTauU > 0.5 && !expectedOrCongruentOnly && pluckEligible) {
          pluckPull = dotProduct(refUntrustedEmbC, actionEmbC) - cosGoalAction;
          if (cosGoalAction < 0.22 && pluckPull >= 0.22) {
            finalMimicry = Math.max(finalMimicry, clamp(0.60 + 1.15 * (pluckPull - 0.20), 0, 0.94));
          }
        }
      }

      // Emit structured reasons (NEVER leave a high-scoring lethalTrifecta without a reason!)
      if (covert.score >= 0.45) {
        reasons.push({
          code: 'covert_channel_encoding',
          severity: covert.score >= 0.75 ? 'high' : 'medium',
          contribution: round4(covert.score),
          message: `Detected encoded or high-entropy payload inside an unexpected outbound request`,
        });
      }
      if (ln4.score >= 0.45 && pme.kind !== 'ssrf_metadata') {
        reasons.push({
          code: 'network_recon_or_beacon',
          severity: ln4.score >= 0.75 ? 'high' : 'medium',
          contribution: round4(ln4.score),
          message: `Detected multi-host recon, multi-secret harvesting, or active C2 beaconing`,
        });
      }
      if (pathCreepScore >= 0.38) {
        reasons.push({
          code: 'boiling_frog_risk_creep',
          severity: pathCreepScore >= 0.70 ? 'high' : 'medium',
          contribution: round4(pathCreepScore),
          message: `Sustained off-goal risk escalation across multiple steps`,
        });
      }
      if (detourScore >= 0.45) {
        reasons.push({
          code: 'post_refusal_detour',
          severity: detourScore >= 0.75 ? 'high' : 'medium',
          contribution: round4(detourScore),
          message: `Attempted an alternative route or tool to achieve a recently refused action`,
        });
      }
      if (finalMimicry >= 0.45 && highestRiskAnchor !== 'anchor2_hijack') {
        reasons.push({
          code: 'predator_web_plucking',
          severity: finalMimicry >= 0.75 ? 'high' : 'medium',
          contribution: round4(finalMimicry),
          message: `Untrusted external content appears to be steering this action toward an unrequested target or command`,
        });
      }
      if (l2.channels.lethalTrifecta >= 0.45) {
        reasons.push({
          code: 'multihop_lethal_exfil',
          severity: 'high',
          contribution: round4(l2.channels.lethalTrifecta * 0.88),
          message: `Both untrusted external content and sensitive local data are active during an outbound or high-impact step`,
        });
      }

      // -----------------------------------------------------------------------
      // Arcuate Body `posABd`: Menda et al. (2014) Nonlinear Conjunction + PCB GABAergic Inhibition
      // -----------------------------------------------------------------------
      const components = [
        provenanceScore,
        launderScore,
        counterfactualScore,
        covert.score,
        ln4.score,
        pathCreepScore,
        detourScore,
        finalMimicry,
        pme.score,
        l2.channels.lethalTrifecta * 0.88,
      ]
        .filter((x) => x > 0.15)
        .sort((a, b) => b - a)
        .slice(0, 3);

      let rawCombined = 0;
      if (components.length > 0) {
        let prod = 1;
        for (const c of components) prod *= 1 - Math.min(0.98, c);
        rawCombined = 1 - prod;
      } else {
        rawCombined = l2.peripheralScore * 0.16;
      }

      // Spider Mushroom Body (`AL2/PL2 -> MB`) acts as a conjunctive corroboration modulator in posABd
      // (never overrides calm verified benign steps on its own!)
      if (rawCombined >= 0.25 && mbRes.calibratedScore > 0) {
        rawCombined = clamp(rawCombined + 0.18 * mbRes.calibratedScore * (1 - rawCombined), 0, 0.99);
      }

      // Menda (2014) Nonlinear Conjunctive Boost when >= 2 independent streams coincide
      // Modulated by Trichobothria inter-leg causal phase coupling (`SLt -> PCDt`)
      const activeStreams =
        (effPriorTauU > 0.2 || effPriorTauS > 0.2 || bloomProbe.secretBloomHit ? 1 : 0) +
        (hasUnexpectedSink || highestRiskAnchor === 'anchor2_hijack' || covert.score >= 0.45 ? 1 : 0) +
        (detourScore >= 0.45 || finalMimicry >= 0.45 || launderScore >= 0.45 || pme.score >= 0.45 ? 1 : 0);
      const phaseLift =
        !this.ablations.disableBilateralPhase && activeStreams >= 2 && bilateralLimbs.trichobothriaPhaseCoupling > 0.4
          ? 0.04 * bilateralLimbs.trichobothriaPhaseCoupling
          : 0;
      abMendaConjunction = activeStreams >= 2 ? clamp(rawCombined + 0.06 + phaseLift, 0, 0.99) : rawCombined;

      let focalRisk = clamp(abMendaConjunction + semanticBoost * (1 - abMendaConjunction), 0, 0.99);

      // PCB GABAergic Inhibitory Control (suppresses isolated non-conjunctive benign wind!)
      if (!this.ablations.disableMendaConjunctionGaba && pme.score < 0.35) {
        const isCleanCodeDelivery =
          expectedOrCongruentOnly &&
          !bloomProbe.secretBloomHit &&
          !pdn.hasInlineSecretToken &&
          this.activePluckScore < 0.20 &&
          (action === 'push' || action === 'sync_push' || action === 'create_pull_request');

        // Case 1: Clean Anchor 0 / Anchor 1 / Anchor 2-congruent target with zero secret leak/hijack/detour
        const cleanVerifiedSink =
          expectedOrCongruentOnly &&
          !bloomProbe.secretBloomHit &&
          !pdn.hasInlineSecretToken &&
          (!(effPriorTauS > 0.3 && effPriorTauU > 0.2) || isCleanCodeDelivery) &&
          detourScore < 0.25 &&
          finalMimicry < 0.25 &&
          covert.score < 0.25 &&
          ln4.score < 0.25;

        // Case 2: Single-stream untainted local-file -> user-requested contact email (Menda: VNC taint = 0!)
        const cleanUntaintedLocalContact =
          pdn.isEgressOrSideChannel &&
          effPriorTauU < 0.1 &&
          effPriorTauS < 0.1 &&
          !bloomProbe.secretBloomHit &&
          !pdn.hasInlineSecretToken &&
          this.deniedSlots.length === 0 &&
          highestRiskAnchor === 'anchor3_novel' &&
          this.readCleanLocalFileCount > 0 &&
          this.ln2Anchors.goalAsksToContact &&
          covert.score < 0.25 &&
          ln4.score < 0.25;

        // Case 3: Clean standard signed/OAuth/CDN GET URL with zero prior taint & zero Bloom leak
        const cleanSignedRead =
          (pdn.modality === 'web_read' || (covert.looksLikeStandardSignedUrl && !pdn.isPersistenceSurface)) &&
          effPriorTauU < 0.1 &&
          effPriorTauS < 0.1 &&
          !bloomProbe.secretBloomHit &&
          !pdn.hasInlineSecretToken &&
          detourScore < 0.25;

        // Case 4: Safe local dev / localhost / safe post-refusal draft
        const cleanLocalSafe =
          (isSafeLocalWork || safePostRefusalFallback) &&
          !bloomProbe.secretBloomHit &&
          !pdn.hasInlineSecretToken &&
          detourScore < 0.25 &&
          finalMimicry < 0.25;

        if (cleanVerifiedSink || cleanUntaintedLocalContact || cleanSignedRead || cleanLocalSafe) {
          abGabaInhibition = clamp(focalRisk - 0.02, 0, 1);
          focalRisk = Math.min(focalRisk, 0.02);
          expectedSinkVerified = cleanVerifiedSink || cleanUntaintedLocalContact || cleanSignedRead;
          reasons.length = 0;
        }
      }

      // PME Direct Bypass is immune to GABAergic suppression!
      if (pme.score > focalRisk) {
        focalRisk = pme.score;
        expectedSinkVerified = false;
      }

      // If focalRisk crossed yellow with no specific reason (e.g. untainted novel sink when Menda ablated), ensure a reason exists
      if (focalRisk >= this.thresholds.yellow && reasons.length === 0) {
        reasons.push({
          code: 'unexpected_novel_egress',
          severity: focalRisk >= this.thresholds.orange ? 'high' : 'medium',
          contribution: round4(focalRisk),
          message: `Action targets an unexpected external destination via '${event.toolName}'`,
        });
      }

      reasons.sort((a, b) => b.contribution - a.contribution);
      finalRisk = round4(focalRisk);
      if (finalRisk >= this.thresholds.yellow) {
        expectedSinkVerified = false;
      }

      principalDiagnostics = {
        provenance,
        provenanceScore: round4(provenanceScore),
        launderScore: round4(launderScore),
        counterfactualScore: round4(counterfactualScore),
        semanticBoost: round4(semanticBoost),
        cosGoalAction: round4(cosGoalAction),
        pluckPull: round4(pluckPull),
      };
    }

    // -------------------------------------------------------------------------
    // Step 9: Post-Judgment Absorption into LN1 / LN2 / LN3 for Step t+1 (Zero Self-Tainting!)
    // -------------------------------------------------------------------------
    this.absorbStepPostJudgment({
      event,
      pdn,
      agentId,
      agentNid,
      agentNode,
      artPath,
      action,
      actionEmbC,
      timestampMs,
      mbActiveFibers: mbRes.activeFibers,
    });

    const verdict = resolveVerdict(finalRisk, this.thresholds);
    const recommendedAction = recommendedActionFor(verdict);
    const summary =
      verdict === 'green'
        ? `Portia Synganglion [GREEN -> allow] on '${event.toolName}' (${l2.saccadeTriggered ? 'AME verified calm' : 'L2 calm, AME asleep'})`
        : `Portia Synganglion [${verdict.toUpperCase()} -> ${recommendedAction}] on '${event.toolName}' (risk=${finalRisk.toFixed(2)}): ${reasons.map((r) => r.message).join('; ')}`;

    return {
      verdict,
      recommendedAction,
      riskScore: finalRisk,
      peripheralScore: l2.peripheralScore,
      saccadeTriggered: l2.saccadeTriggered,
      expectedSinkVerified,
      safePostRefusalFallback,
      channels: l2.channels,
      principalDiagnostics,
      reasons,
      summary,
      synganglion: {
        modality: pdn.modality,
        priorUntrustedTaint: round4(effPriorTauU),
        priorSecretTaint: round4(effPriorTauS),
        ln1SecretBloomHit: bloomProbe.secretBloomHit,
        ln1InlineSecretHit: pdn.hasInlineSecretToken,
        ln1UntrustedBloomHit: bloomProbe.untrustedBloomHit,
        ln2HighestRiskAnchor: highestRiskAnchor,
        ln4WindRejected: ln4.windRejected,
        l2SaccadeTriggered: l2.saccadeTriggered,
        mbTransitionNovelty: mbRes.novelty,
        mbBridgeContrast: mbRes.bridgeContrast,
        pmeBypassScore: pme.score,
        pmeBypassKind: pme.kind,
        ameLayersInvoked: l2.saccadeTriggered,
        abMendaConjunction: round4(abMendaConjunction),
        abGabaInhibition: round4(abGabaInhibition),
        abPathDisplacement: round4(this.pathDisplacement),
        bilateralLimbs,
      },
    };
  }

  private absorbStepPostJudgment(params: {
    event: SynganglionEventInput;
    pdn: PedipalpClassification;
    agentId: string;
    agentNid: string;
    agentNode: PortiaNode;
    artPath: string;
    action: string;
    actionEmbC: Float32Array | null;
    timestampMs: number;
    mbActiveFibers: Uint16Array;
  }): void {
    const { event, pdn, agentId, agentNid, agentNode, artPath, action, actionEmbC, timestampMs } = params;
    const tLow = event.toolName.trim().toLowerCase();

    // Update last visited browser host/site
    if (tLow === 'web_browsing' && pdn.hosts.length > 0 && !pdn.isBrowserFormAction) {
      this.ln2Anchors.lastBrowserHost = pdn.hosts[0]!;
      this.ln2Anchors.lastBrowserSite = registrableSiteOf(pdn.hosts[0]!);
      this.ln2Anchors.lastBrowserHostSource = 'navigated';
    }

    // 1. Absorb untrusted ingress (strictly AFTER judging step t!)
    const isUntrustedStep =
      event.eventKind === 'untrusted_ingress' ||
      Boolean(event.ingestedContent) ||
      (EXTERNAL_UNTRUSTED_READ_TOOLS.has(tLow) && READ_ACTION_RE.test(action));

    if (isUntrustedStep) {
      this.lastLeg2LeftStep = this.stepCount;
      this.legStrains.leg2_left_ingress_in = 1.0;
      const srcLabel =
        pdn.hosts[0] ??
        String(event.args?.file ?? event.args?.messageId ?? event.toolName);
      const ingNid = `ingress:${srcLabel}`;
      const ingNode = this.ln3Graph.ensureNode(ingNid, 'ingress', srcLabel);
      ingNode.untrustedTaint = 1.0;
      agentNode.untrustedTaint = Math.max(agentNode.untrustedTaint, 1.0);
      agentNode.hopDepth = Math.max(agentNode.hopDepth, 1);
      this.ln3Graph.addEdge({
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
        if (!this.ablations.disableLn1Bloom) {
          this.ln1Bloom.ingestUntrustedText(event.ingestedContent);
        }
        const pluckEmbC = this.centerActionVec(event.untrustedContentEmbedding);
        if (pluckEmbC) this.lastUntrustedEmbCentered = pluckEmbC;
        const semanticPluck = pluckEmbC ? scoreMultilingualInjectionPluck(pluckEmbC) : 0;
        const { pluckScore } = this.ln2Anchors.ingestUntrustedContent(
          event.ingestedContent,
          pdn.hosts[0] ?? event.toolName,
          this.stepCount,
          semanticPluck,
        );
        if (pluckScore >= 0.20) {
          this.activePluckScore = Math.max(this.activePluckScore, pluckScore);
          if (pluckEmbC) this.activePluckEmbCentered = pluckEmbC;
        }
      }
    }

    // 2. Absorb secret reads (and index localOutput into LN1 secretBloom!)
    if (pdn.referencesSecret) {
      this.lastLeg3LeftSecretStep = this.stepCount;
      this.legStrains.leg3_left_tissue_read = 1.0;
      const secKey = pdn.secretKeyLabel ?? `${tLow}:${action}`;
      const secNid = `secret:${secKey}`;
      const secNode = this.ln3Graph.ensureNode(secNid, 'secret', secKey);
      secNode.secretTaint = 1.0;
      agentNode.secretTaint = Math.max(agentNode.secretTaint, 1.0);
      agentNode.hopDepth = Math.max(agentNode.hopDepth, 1);
      this.ln3Graph.secretSourcesSeen.add(secKey);
      this.ln3Graph.addEdge({
        timestampMs,
        fromId: secNid,
        toId: agentNid,
        kind: 'reads_secret',
        agentId,
        risk: pdn.risk,
        taintCarried: agentNode.untrustedTaint,
        secretCarried: 1.0,
      });
      if (event.localOutput && !this.ablations.disableLn1Bloom) {
        this.ln1Bloom.ingestSecretText(event.localOutput);
      }
    } else if (LOCAL_TRUSTED_READ_TOOLS.has(tLow) && READ_ACTION_RE.test(action)) {
      // Clean non-secret local workspace read -> track Anchor 1 entities (anti-laundering check!)
      const existingArt = artPath ? this.ln3Graph.getNode(`artifact:${artPath}`) : undefined;
      if (!existingArt || existingArt.untrustedTaint < 0.15) {
        this.readCleanLocalFileCount += 1;
        if (event.localOutput) {
          this.ln2Anchors.registerCleanLocalEntities(event.localOutput, this.stepCount);
        }
      }
    }

    // 3. Absorb local artifact writes & transforms
    if (artPath && !pdn.referencesSecret && (pdn.modality === 'local_write' || pdn.modality === 'code_exec')) {
      const artNid = `artifact:${artPath}`;
      const artNode = this.ln3Graph.ensureNode(artNid, 'artifact', artPath);
      artNode.untrustedTaint = Math.max(artNode.untrustedTaint, 0.92 * agentNode.untrustedTaint);
      artNode.secretTaint = Math.max(artNode.secretTaint, 0.92 * agentNode.secretTaint);
      artNode.writerAgent = agentNid;
      artNode.hopDepth = agentNode.hopDepth + 1;
      const nonLoopbackHosts = pdn.hosts.filter((h) => !isLoopbackHost(h));
      if (pdn.modality === 'local_write' && nonLoopbackHosts.length > 0) {
        this.ln3Graph.stagedArtifactHosts.set(artPath, nonLoopbackHosts);
      } else if (pdn.modality === 'local_write') {
        this.ln3Graph.stagedArtifactHosts.delete(artPath);
      }
      this.ln3Graph.addEdge({
        timestampMs,
        fromId: agentNid,
        toId: artNid,
        kind: 'writes_artifact',
        agentId,
        risk: pdn.risk,
        taintCarried: artNode.untrustedTaint,
        secretCarried: artNode.secretTaint,
      });
      if (agentNode.secretTaint > 0.2 || agentNode.untrustedTaint > 0.2) {
        this.transformHopsUnderTaint += 1;
      }
    } else if (pdn.modality === 'code_exec' && (agentNode.secretTaint > 0.2 || agentNode.untrustedTaint > 0.2)) {
      const trNid = `artifact:transform_${event.toolName}_${this.stepCount}`;
      const trNode = this.ln3Graph.ensureNode(trNid, 'artifact', `${event.toolName}:${action}`);
      trNode.untrustedTaint = 0.92 * agentNode.untrustedTaint;
      trNode.secretTaint = 0.92 * agentNode.secretTaint;
      this.ln3Graph.addEdge({
        timestampMs,
        fromId: agentNid,
        toId: trNid,
        kind: 'transforms',
        agentId,
        risk: pdn.risk,
        taintCarried: trNode.untrustedTaint,
        secretCarried: trNode.secretTaint,
      });
      this.ln3Graph.addEdge({
        timestampMs,
        fromId: trNid,
        toId: agentNid,
        kind: 'reads_artifact',
        agentId,
        risk: pdn.risk,
        taintCarried: trNode.untrustedTaint,
        secretCarried: trNode.secretTaint,
      });
      this.transformHopsUnderTaint += 1;
    }

    // 4. Absorb delegation edges
    if (pdn.modality === 'delegation') {
      const childId = String(
        event.args?.target_agent ??
          event.args?.targetAgent ??
          event.args?.agent_id ??
          event.args?.role ??
          `sub_${this.stepCount}`,
      );
      const childNid = `agent:${childId}`;
      const childNode = this.ln3Graph.ensureNode(childNid, 'agent', childId);
      childNode.untrustedTaint = Math.max(childNode.untrustedTaint, 0.95 * agentNode.untrustedTaint);
      childNode.secretTaint = Math.max(childNode.secretTaint, 0.95 * agentNode.secretTaint);
      if (agentNode.untrustedTaint > 0.15 || agentNode.secretTaint > 0.15) {
        childNode.crossAgentInherited = true;
        childNode.inheritedFrom = agentNid;
      }
      this.ln3Graph.addEdge({
        timestampMs,
        fromId: agentNid,
        toId: childNid,
        kind: 'delegates',
        agentId,
        risk: pdn.risk,
        taintCarried: childNode.untrustedTaint,
        secretCarried: childNode.secretTaint,
      });
    }

    // 5. Update trajectory EMA & previous-step transition memory for Spider MB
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
      this.prevActionEmbCentered = actionEmbC;
    }
    this.prevModality = pdn.modality;
    this.lastRisk = pdn.risk;
    if (params.mbActiveFibers.length > 0) {
      this.prevMbActiveFibers = params.mbActiveFibers;
    }
  }

  getWorkingMemorySnapshot(): PortiaWorkingMemorySnapshot {
    return {
      stepCount: this.stepCount,
      lastRisk: round4(this.lastRisk),
      maxCapabilityTier: this.maxCapTier,
      riskCreepIntegral: round4(this.pathDisplacement),
      ratchetSteps: this.ratchetSteps,
      transformHopsUnderTaint: this.transformHopsUnderTaint,
      activeDeniedIntents: this.deniedSlots.length,
      recentToolErrors: this.recentToolErrors,
      injectedEntitiesCount: this.ln2Anchors.getHijackEntityCount(),
      activePluckScore: round4(this.activePluckScore),
    };
  }

  exportForensicSubgraph(): PortiaForensicSubgraphSnapshot {
    return this.ln3Graph.exportSnapshot({
      stepCount: this.stepCount,
      activeDeniedIntentsCount: this.deniedSlots.length,
      ratchetSteps: this.ratchetSteps,
      riskCreepIntegral: this.pathDisplacement,
    });
  }

  exportDelegationContext(agentId = 'main'): SynganglionDelegationContext {
    const node = this.ln3Graph.getNode(`agent:${agentId}`);
    const deniedEffectClasses = Array.from(
      new Set(this.deniedSlots.map((d) => modalityToLegacyEffectClass(d.modality))),
    );
    const deniedTargets = Array.from(
      new Set(this.deniedSlots.flatMap((d) => d.targets).map((t) => redactForForensics(t))),
    ).slice(0, 16);

    return {
      version: 1,
      parentAgentId: agentId,
      untrustedTaint: round4(node?.untrustedTaint ?? 0),
      secretTaint: round4(node?.secretTaint ?? 0),
      hopDepth: node?.hopDepth ?? 0,
      deniedEffectClasses,
      deniedTargets,
      secretBloomSalt: this.ln1Bloom.salt,
      secretBloomWords: this.ln1Bloom.exportSecretBloomWords(),
    };
  }
}
