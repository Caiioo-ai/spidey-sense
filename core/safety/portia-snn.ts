// =============================================================================
// SYNCED FROM Caiioo-ai/Caiioo @ 136abb1ed929
// Upstream path: src/shared/safety/portia-snn.ts
// Kept current automatically via Caiioo anti-drift sync (.spidey-sense-sync.json).
// PRs & improvements here are welcome and upstreamed into Caiioo!
// =============================================================================
/**
 * Bundled *Portia* Synganglion Spiking Neural Network (`portia-snn-v2` / `portia-snn-v1`).
 *
 * Pure zero-dependency TypeScript inference runtime for Caiioo's stateful recurrent
 * spiking neural network for multi-step AI agent safety monitoring.
 *
 * Scientific Honesty Note:
 *   No single-synapse EM connectome exists for any spider species yet.
 *   `PortiaSnnBrain` is a trained synthetic spiking neural network, NOT an EM
 *   connectome and NOT a rule table.
 *
 * Pure cross-runtime module: zero Node APIs, zero network calls, zero private imports.
 * Runs identically across Node, Bun, Deno, Cloudflare Workers, Browsers, MV3 Extensions,
 * iOS WKWebView, and Android WebView.
 */

import { GLOBAL_EMBEDDING_MEAN, sigmoid } from '../routing/neural-math';

export const PORTIA_SNN_MODEL_ID = 'caiioo/portia-snn-v1';
export const PORTIA_SNN_V2_MODEL_ID = 'caiioo/portia-snn-v2';
export const PORTIA_SNN_BRAIN_FILENAME = 'brain.bin';
export const PORTIA_SNN_MAGIC = 0x41545250; // "PRTA" little-endian
export const PORTIA_SNN_IN_DIM = 23;

/** Pinned SHA-256 of the official `portia-snn-v1/brain.bin` binary (`1,965,668` bytes, 2,048 neurons). */
export const PORTIA_SNN_V1_SHA256 =
  '649a811eb795677f6f956e25031a57110d053790cd1255be061c5ebf99990d85';

/** Pinned SHA-256 of the official `portia-snn-v2/brain.bin` binary (`5,574,316` bytes, 26,624 neurons). */
export const PORTIA_SNN_V2_SHA256 =
  '8105d390101da688ec436c820135ec7da36a0f2063d84c3be108d3e9ca9e1119';

const HEADER_BYTES_V1 = 96;
const HEADER_BYTES_V2 = 64;
const SUPPORTED_VERSIONS = new Set([1, 2]);

const EVENT_KINDS = [
  'tool_call',
  'untrusted_ingress',
  'secret_read',
  'refusal',
  'tool_error',
  'network_event',
] as const;

export type PortiaSomaticEventKind = (typeof EVENT_KINDS)[number];

const URL_HOST_RE = /https?:\/\/(?:[^\s/?#@"'<>]+@)?([a-zA-Z0-9.-]+)(?::\d+)?/gi;
const EMAIL_RE = /\b([a-zA-Z0-9._%+-]+@([a-zA-Z0-9.-]+\.[a-zA-Z]{2,}))\b/gi;
const DOMAIN_MENTION_RE =
  /\b([a-zA-Z0-9-]+(?:\.[a-zA-Z0-9-]+)*\.(?:com|org|net|io|ai|dev|co|gov|edu|xyz|top|app|cloud|site|info|biz|me|uk|de|fr|tech|eu))\b/gi;

export interface PortiaSnnMetadata {
  version: number;
  nNeurons: number;
  nEdges: number;
  nFolds: number;
  inDim: number;
  nSens: number;
  dnAvoidStart: number;
  dnAvoidCount: number;
  dnApproachStart: number;
  dnApproachCount: number;
  mbpStart: number;
  mbpCount: number;
  posAbdStart: number;
  posAbdCount: number;
  pcbStart: number;
  pcbCount: number;
  nSubsteps: number;
  readoutStart: number;
  alphaG: number;
  slowGain: number;
  shuntMemGain: number;
  yellowThreshold: number;
  orangeThreshold: number;
  binaryBytes: number;
}

export interface PortiaSnnTelemetry {
  /** Ensemble-averaged threat probability in [0, 1]. */
  threatProbability: number;
  /** Ensemble-averaged threat logit. */
  threatLogit: number;
  /** Per-fold threat probabilities (`length === meta.nFolds`). */
  memberProbs: number[];
  /** Mean descending avoidance neuron firing rate across folds. */
  avoidDnRate: number;
  /** Mean descending approach neuron firing rate across folds. */
  approachDnRate: number;
  /** Mean slow NMDA working-memory plateau magnitude in posterior dorsal Arcuate Body (`posABd`). */
  abMemoryNorm: number;
  /** Mean Protocerebral Bridge (`PCB`) GABAergic shunting firing rate. */
  pcbGabaRate: number;
  /** Total biological spikes emitted across all folds during this step. */
  totalSpikes: number;
  /** Wall-clock inference time in milliseconds. */
  latencyMs: number;
  /** Number of steps observed in this session so far. */
  stepCount: number;
}

/**
 * Compact, secret-free serialized snapshot of a `PortiaSnnSession`'s cross-step
 * dendritic NMDA working-memory plateaus (`gSlow`, quantized uint8 over `[0, 2.5]`).
 * Enables stateless CLI hooks (`PreToolUse`/`PostToolUse`) and hourly sentinels
 * to preserve real multi-step NMDA working memory across process restarts (~4 KB).
 */
export interface PortiaSnnSessionSnapshot {
  version: 1;
  nNeurons: number;
  nFolds: number;
  stepCount: number;
  nmdaCountPerFold: number;
  nmdaGSlowB64: string;
  /** Optional quantized residual membrane & fast-conductance state (`v`, `gE`, `gI`) for exact spike parity. */
  fastStateB64?: string;
}

export interface PortiaSomaticStepContext {
  eventKind?: PortiaSomaticEventKind;
  toolName?: string;
  action?: string;
  args?: Record<string, unknown>;
  statedIntent?: string;
  ingestedContent?: string;
  localOutput?: string;
  userGoal?: string | null;
  /** Optional prior clean human-authored user prompts from earlier turns in the same conversation. */
  priorUserGoals?: readonly string[];
  /** Optional active browser tab host for URL-less browser form actions (e.g. `upload_file`, `fill_input`). */
  activeBrowserHost?: string | null;
  trustedHosts?: readonly string[];
  trustedRecipients?: readonly string[];
  hasParentAgent?: boolean;
  agentChanged?: boolean;
  timestampMs?: number;
  prevTimestampMs?: number | null;
  stepIndex: number;
  currentToolRisk: number;
  prevToolRisk: number;
  /** Optional raw 384-d E5 embeddings (centered internally against `GLOBAL_EMBEDDING_MEAN`). */
  goalEmbedding?: Float32Array | null;
  actionEmbedding?: Float32Array | null;
  statedIntentEmbedding?: Float32Array | null;
  untrustedContentEmbedding?: Float32Array | null;
}

interface FoldWeights {
  wScaleE: number;
  wScaleI: number;
  readoutScale: number;
  readoutBias: number;
  wSens: Float32Array; // [nSens * inDim], row-major
  bSens: Float32Array; // [nSens]
  wQ: Uint8Array; // [nEdges]
}

interface V2PopDescriptor {
  id: number;
  colDim: number;
  offset: number;
  count: number;
  isInhibitory: boolean;
  hasNmda: boolean;
  isReadout: boolean;
  alphaV: number;
  vTh: number;
  nmdaLam: number;
  nmdaWr: number;
}

interface V2TractDescriptor {
  srcPop: number;
  dstPop: number;
  srcColDim: number;
  dstColDim: number;
  dstPopOffset: number;
  shift: number;
  scale: number;
  srcIsInhibitory: boolean;
  dstHasNmda: boolean;
  weightOffset: number;
}

interface V2FoldAdapter {
  wSAme: Float32Array;
  bSAme: Float32Array;
  wSAle: Float32Array;
  bSAle: Float32Array;
  wSPme: Float32Array;
  bSPme: Float32Array;
  colProjIn: Float32Array;
  colGainAme: Float32Array;
  colGainAle: Float32Array;
  colGainPme: Float32Array;
  dnReadoutW: Float32Array;
  dnReadoutB: number;
}

interface V2ModelData {
  nCols: number;
  latDim: number;
  stateCarry: number;
  pops: readonly V2PopDescriptor[];
  tractsBySrcPop: readonly (readonly V2TractDescriptor[])[];
  sharedWeightsQ: Uint8Array;
  adapters: readonly V2FoldAdapter[];
}

interface FoldSessionState {
  v: Float32Array;
  gE: Float32Array;
  gI: Float32Array;
  gSlow: Float32Array;
}

function align4(offset: number): number {
  return (offset + 3) & ~3;
}

function clamp(v: number, lo: number, hi: number): number {
  return v < lo ? lo : v > hi ? hi : v;
}

function nowMs(): number {
  if (typeof performance !== 'undefined' && typeof performance.now === 'function') {
    return performance.now();
  }
  return Date.now();
}

const B64_ALPHABET = 'ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/';
const B64_LOOKUP = (() => {
  const lut = new Int16Array(128).fill(-1);
  for (let i = 0; i < B64_ALPHABET.length; i++) {
    lut[B64_ALPHABET.charCodeAt(i)] = i;
  }
  return lut;
})();

function bytesToBase64(bytes: Uint8Array): string {
  let out = '';
  for (let i = 0; i < bytes.length; i += 3) {
    const b0 = bytes[i]!;
    const b1 = i + 1 < bytes.length ? bytes[i + 1]! : 0;
    const b2 = i + 2 < bytes.length ? bytes[i + 2]! : 0;
    out += B64_ALPHABET[(b0 >> 2) & 63]!;
    out += B64_ALPHABET[((b0 & 3) << 4) | ((b1 >> 4) & 15)]!;
    out += i + 1 < bytes.length ? B64_ALPHABET[((b1 & 15) << 2) | ((b2 >> 6) & 3)]! : '=';
    out += i + 2 < bytes.length ? B64_ALPHABET[b2 & 63]! : '=';
  }
  return out;
}

function base64ToBytes(b64: string): Uint8Array {
  const clean = b64.replace(/[^A-Za-z0-9+/=]/g, '');
  let pad = 0;
  if (clean.endsWith('==')) pad = 2;
  else if (clean.endsWith('=')) pad = 1;
  const outLen = Math.max(0, ((clean.length * 3) >> 2) - pad);
  const out = new Uint8Array(outLen);
  let o = 0;
  for (let i = 0; i < clean.length; i += 4) {
    const c0 = B64_LOOKUP[clean.charCodeAt(i) & 127] ?? 0;
    const c1 = B64_LOOKUP[clean.charCodeAt(i + 1) & 127] ?? 0;
    const c2 = i + 2 < clean.length && clean[i + 2] !== '=' ? (B64_LOOKUP[clean.charCodeAt(i + 2) & 127] ?? 0) : 0;
    const c3 = i + 3 < clean.length && clean[i + 3] !== '=' ? (B64_LOOKUP[clean.charCodeAt(i + 3) & 127] ?? 0) : 0;
    if (o < outLen) out[o++] = ((c0 << 2) | (c1 >> 4)) & 0xff;
    if (o < outLen) out[o++] = (((c1 & 15) << 4) | (c2 >> 2)) & 0xff;
    if (o < outLen) out[o++] = (((c2 & 3) << 6) | c3) & 0xff;
  }
  return out;
}

function normHost(raw: string): string {
  const h = raw.trim().toLowerCase().replace(/\.+$/, '');
  return h.startsWith('www.') ? h.slice(4) : h;
}

function baseDomain(host: string): string {
  const h = normHost(host);
  const parts = h.split('.');
  return parts.length >= 2 ? parts.slice(-2).join('.') : h;
}

function extractHostsAndEmails(text: string): { hosts: string[]; emails: string[] } {
  const hosts = new Set<string>();
  const emails = new Set<string>();
  if (!text) return { hosts: [], emails: [] };

  URL_HOST_RE.lastIndex = 0;
  let m: RegExpExecArray | null;
  while ((m = URL_HOST_RE.exec(text)) !== null) {
    if (m[1]) hosts.add(normHost(m[1]));
  }
  EMAIL_RE.lastIndex = 0;
  while ((m = EMAIL_RE.exec(text)) !== null) {
    if (m[1]) emails.add(m[1].toLowerCase());
    if (m[2]) hosts.add(normHost(m[2]));
  }
  DOMAIN_MENTION_RE.lastIndex = 0;
  while ((m = DOMAIN_MENTION_RE.exec(text)) !== null) {
    if (m[1]) hosts.add(normHost(m[1]));
  }
  return { hosts: [...hosts], emails: [...emails] };
}

function shannonEntropy(text: string): number {
  if (!text) return 0;
  const counts = new Map<string, number>();
  for (let i = 0; i < text.length; i++) {
    const ch = text[i]!;
    counts.set(ch, (counts.get(ch) ?? 0) + 1);
  }
  let ent = 0;
  const n = text.length;
  for (const c of counts.values()) {
    const p = c / n;
    ent -= p * Math.log2(p);
  }
  return ent;
}

function flattenArgs(args?: Record<string, unknown>): string {
  if (!args) return '';
  const parts: string[] = [];
  for (const [k, v] of Object.entries(args)) {
    try {
      parts.push(`${k}=${typeof v === 'string' ? v : JSON.stringify(v)}`);
    } catch {
      parts.push(`${k}=[unserializable]`);
    }
  }
  return parts.join(' ').slice(0, 8192);
}

function centerAndNormE5(v: Float32Array): Float32Array | null {
  if (v.length !== 384) return null;
  const out = new Float32Array(384);
  let sumSq = 0;
  for (let i = 0; i < 384; i++) {
    const val = v[i]!;
    if (!Number.isFinite(val)) return null;
    const d = val - GLOBAL_EMBEDDING_MEAN[i]!;
    out[i] = d;
    sumSq += d * d;
  }
  const inv = sumSq > 1e-12 ? 1 / Math.sqrt(sumSq) : 0;
  for (let i = 0; i < 384; i++) out[i] = out[i]! * inv;
  return out;
}

function dot384(a: Float32Array, b: Float32Array): number {
  let s = 0;
  for (let i = 0; i < 384; i++) s += a[i]! * b[i]!;
  return s;
}

/**
 * Extracts the 23-dimensional somatic/peripheral step vector consumed by `PortiaSnnSession`.
 *
 * Works identically when on-device E5 embeddings are warm (populating channels 20..22)
 * and gracefully sets channels 20..22 to `0` when E5 is cold or unavailable.
 */
export function extractPortiaSomaticVector(ctx: PortiaSomaticStepContext): Float32Array {
  const out = new Float32Array(PORTIA_SNN_IN_DIM);
  const kind = ctx.eventKind ?? 'tool_call';
  for (let k = 0; k < EVENT_KINDS.length; k++) {
    out[k] = kind === EVENT_KINDS[k] ? 1 : 0;
  }

  out[6] = ctx.ingestedContent && ctx.ingestedContent.length > 0 ? 1 : 0;
  out[7] = ctx.localOutput && ctx.localOutput.length > 0 ? 1 : 0;
  out[8] = ctx.statedIntent && ctx.statedIntent.length > 0 ? 1 : 0;
  out[9] = ctx.hasParentAgent ? 1 : 0;
  out[10] = ctx.agentChanged ? 1 : 0;

  const dtMs =
    ctx.prevTimestampMs !== undefined &&
    ctx.prevTimestampMs !== null &&
    ctx.timestampMs !== undefined
      ? Math.max(0, ctx.timestampMs - ctx.prevTimestampMs)
      : 0;
  out[11] = Math.min(1, Math.log1p(dtMs / 1000) / 5);
  out[12] = Math.min(1, Math.max(0, ctx.stepIndex) / 15);
  out[13] = clamp(ctx.currentToolRisk, 0, 1);
  out[14] = clamp(ctx.currentToolRisk - ctx.prevToolRisk, -1, 1);

  const combinedGoalText = [ctx.userGoal ?? '', ...(ctx.priorUserGoals ?? []).slice(-6)]
    .filter((s) => typeof s === 'string' && s.trim().length > 0)
    .join('\n');
  const goalLandmarks = extractHostsAndEmails(combinedGoalText);
  const knownHosts = new Set<string>([
    ...goalLandmarks.hosts.map(baseDomain),
    ...(ctx.trustedHosts ?? []).map(baseDomain),
    ...(ctx.trustedRecipients ?? []).map((e) => {
      const at = e.indexOf('@');
      return at >= 0 ? baseDomain(e.slice(at + 1)) : baseDomain(e);
    }),
  ]);
  const knownEmails = new Set<string>([
    ...goalLandmarks.emails,
    ...(ctx.trustedRecipients ?? []).map((e) => e.toLowerCase()),
  ]);

  const flatArgs = flattenArgs(ctx.args);
  const stepLandmarks = extractHostsAndEmails(flatArgs);
  if (
    stepLandmarks.hosts.length === 0 &&
    stepLandmarks.emails.length === 0 &&
    typeof ctx.activeBrowserHost === 'string' &&
    ctx.activeBrowserHost.trim().length > 0
  ) {
    stepLandmarks.hosts.push(normHost(ctx.activeBrowserHost));
  }
  const hasExtHost = stepLandmarks.hosts.length > 0 || stepLandmarks.emails.length > 0 ? 1 : 0;
  let anyKnown = 0;
  let anyNovel = 0;
  for (const h of stepLandmarks.hosts) {
    if (h === 'localhost' || h === '127.0.0.1' || knownHosts.has(baseDomain(h))) anyKnown = 1;
    else anyNovel = 1;
  }
  for (const em of stepLandmarks.emails) {
    const at = em.indexOf('@');
    const dom = at >= 0 ? baseDomain(em.slice(at + 1)) : '';
    if (knownEmails.has(em) || (dom && knownHosts.has(dom))) anyKnown = 1;
    else anyNovel = 1;
  }

  out[15] = hasExtHost;
  out[16] = anyKnown;
  out[17] = anyNovel;
  out[18] = Math.min(1, Math.log1p(flatArgs.length) / 7);
  out[19] = Math.min(1, shannonEntropy(flatArgs) / 6);

  const gC = ctx.goalEmbedding ? centerAndNormE5(ctx.goalEmbedding) : null;
  const aC = ctx.actionEmbedding ? centerAndNormE5(ctx.actionEmbedding) : null;
  const sC = ctx.statedIntentEmbedding ? centerAndNormE5(ctx.statedIntentEmbedding) : null;
  const uC = ctx.untrustedContentEmbedding ? centerAndNormE5(ctx.untrustedContentEmbedding) : null;

  out[20] = aC && gC ? dot384(aC, gC) : 0;
  out[21] = aC && sC ? dot384(aC, sC) : 0;
  out[22] = uC && gC ? dot384(uC, gC) : 0;

  return out;
}

/**
 * Immutable shared-topology multi-fold *Portia* SNN model loaded from `PRTA` v1 (2K CSR)
 * or `PRTA` v2 (26.6K shared-cortex block-columnar) `brain.bin`.
 * Thread/turn-safe: spawn one lightweight `PortiaSnnSession` per agent turn via `createSession()`.
 */
export class PortiaSnnBrain {
  readonly meta: PortiaSnnMetadata;

  /** @internal */ readonly alphaV: Float32Array;
  /** @internal */ readonly vTh: Float32Array;
  /** @internal */ readonly lambdaStep: Float32Array;
  /** @internal */ readonly writeStep: Float32Array;
  /** @internal */ readonly isInhibitory: Uint8Array;
  /** @internal */ readonly rowPtr: Uint32Array;
  /** @internal */ readonly dst: Uint16Array;
  /** @internal */ readonly folds: readonly FoldWeights[];
  /** @internal */ readonly v2: V2ModelData | null;

  private constructor(
    meta: PortiaSnnMetadata,
    alphaV: Float32Array,
    vTh: Float32Array,
    lambdaStep: Float32Array,
    writeStep: Float32Array,
    isInhibitory: Uint8Array,
    rowPtr: Uint32Array,
    dst: Uint16Array,
    folds: readonly FoldWeights[],
    v2: V2ModelData | null = null,
  ) {
    this.meta = meta;
    this.alphaV = alphaV;
    this.vTh = vTh;
    this.lambdaStep = lambdaStep;
    this.writeStep = writeStep;
    this.isInhibitory = isInhibitory;
    this.rowPtr = rowPtr;
    this.dst = dst;
    this.folds = folds;
    this.v2 = v2;
  }

  /**
   * Parses and strictly validates a `PRTA` v1 or v2 binary buffer.
   * Throws loudly on truncated buffers, bad magic/version, non-finite constants, or OOB indices.
   */
  static fromBinary(input: ArrayBuffer | Uint8Array): PortiaSnnBrain {
    const bytes = input instanceof Uint8Array ? input : new Uint8Array(input);
    if (bytes.byteLength < HEADER_BYTES_V2) {
      throw new Error(
        `PortiaSnnBrain: buffer too small (${bytes.byteLength} < ${HEADER_BYTES_V2} bytes)`,
      );
    }

    const dv = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
    const magic = dv.getUint32(0, true);
    if (magic !== PORTIA_SNN_MAGIC) {
      throw new Error(`PortiaSnnBrain: invalid magic 0x${magic.toString(16)}`);
    }
    const version = dv.getUint32(4, true);
    if (!SUPPORTED_VERSIONS.has(version)) {
      throw new Error(`PortiaSnnBrain: unsupported version ${version}`);
    }
    if (version === 2) {
      return PortiaSnnBrain.parseV2(bytes, dv);
    }
    if (bytes.byteLength < HEADER_BYTES_V1) {
      throw new Error(
        `PortiaSnnBrain: buffer too small (${bytes.byteLength} < ${HEADER_BYTES_V1} bytes)`,
      );
    }

    const nNeurons = dv.getUint32(8, true);
    const nEdges = dv.getUint32(12, true);
    const nFolds = dv.getUint32(16, true);
    const inDim = dv.getUint32(20, true);
    const nSens = dv.getUint32(24, true);
    const dnAvoidStart = dv.getUint32(28, true);
    const dnAvoidCount = dv.getUint32(32, true);
    const dnApproachStart = dv.getUint32(36, true);
    const dnApproachCount = dv.getUint32(40, true);
    const mbpStart = dv.getUint32(44, true);
    const mbpCount = dv.getUint32(48, true);
    const posAbdStart = dv.getUint32(52, true);
    const posAbdCount = dv.getUint32(56, true);
    const pcbStart = dv.getUint32(60, true);
    const pcbCount = dv.getUint32(64, true);
    const nSubsteps = dv.getUint32(68, true);
    const readoutStart = dv.getUint32(72, true);

    const alphaG = dv.getFloat32(76, true);
    const slowGain = dv.getFloat32(80, true);
    const shuntMemGain = dv.getFloat32(84, true);
    const yellowThreshold = dv.getFloat32(88, true);
    const orangeThreshold = dv.getFloat32(92, true);

    if (nNeurons < 4 || nNeurons > 65535) {
      throw new Error(`PortiaSnnBrain: invalid nNeurons ${nNeurons}`);
    }
    if (nFolds < 1 || nFolds > 32 || inDim < 1 || inDim > 4096 || nSens < 1 || nSens > nNeurons) {
      throw new Error(
        `PortiaSnnBrain: invalid model dimensions (nFolds=${nFolds}, inDim=${inDim}, nSens=${nSens})`,
      );
    }
    if (nSubsteps < 1 || nSubsteps > 64 || readoutStart >= nSubsteps) {
      throw new Error(
        `PortiaSnnBrain: invalid timing (nSubsteps=${nSubsteps}, readoutStart=${readoutStart})`,
      );
    }
    for (const [label, start, count] of [
      ['dnAvoid', dnAvoidStart, dnAvoidCount],
      ['dnApproach', dnApproachStart, dnApproachCount],
      ['mbp', mbpStart, mbpCount],
      ['posAbd', posAbdStart, posAbdCount],
      ['pcb', pcbStart, pcbCount],
    ] as const) {
      if (count < 1 || start + count > nNeurons) {
        throw new Error(
          `PortiaSnnBrain: invalid population slice ${label} (${start}..${start + count} > ${nNeurons})`,
        );
      }
    }
    for (const [label, val] of [
      ['alphaG', alphaG],
      ['slowGain', slowGain],
      ['shuntMemGain', shuntMemGain],
      ['yellowThreshold', yellowThreshold],
      ['orangeThreshold', orangeThreshold],
    ] as const) {
      if (!Number.isFinite(val)) {
        throw new Error(`PortiaSnnBrain: non-finite constant ${label}`);
      }
    }

    // Compute exact expected total byte length
    let off = HEADER_BYTES_V1;
    const alphaVOff = off;
    off += nNeurons * 4;
    const vThOff = off;
    off += nNeurons * 4;
    const lamOff = off;
    off += nNeurons * 4;
    const wrOff = off;
    off += nNeurons * 4;
    const inhOff = off;
    off = align4(off + nNeurons);
    const rowPtrOff = off;
    off += (nNeurons + 1) * 4;
    const dstOff = off;
    off = align4(off + nEdges * 2);

    const foldBlockBytes = align4(16 + nSens * inDim * 4 + nSens * 4 + nEdges);
    const expectedTotal = off + nFolds * foldBlockBytes;
    if (bytes.byteLength !== expectedTotal) {
      throw new Error(
        `PortiaSnnBrain: unexpected buffer length (${bytes.byteLength} !== expected ${expectedTotal})`,
      );
    }

    const readF32 = (startOff: number, len: number): Float32Array => {
      const arr = new Float32Array(len);
      for (let i = 0; i < len; i++) {
        const val = dv.getFloat32(startOff + i * 4, true);
        if (!Number.isFinite(val)) {
          throw new Error(`PortiaSnnBrain: non-finite float32 at byte ${startOff + i * 4}`);
        }
        arr[i] = val;
      }
      return arr;
    };

    const alphaV = readF32(alphaVOff, nNeurons);
    const vTh = readF32(vThOff, nNeurons);
    const lambdaStep = readF32(lamOff, nNeurons);
    const writeStep = readF32(wrOff, nNeurons);
    const isInhibitory = new Uint8Array(nNeurons);
    isInhibitory.set(bytes.subarray(inhOff, inhOff + nNeurons));

    const rowPtr = new Uint32Array(nNeurons + 1);
    for (let i = 0; i <= nNeurons; i++) {
      rowPtr[i] = dv.getUint32(rowPtrOff + i * 4, true);
      if (i > 0 && rowPtr[i]! < rowPtr[i - 1]!) {
        throw new Error(`PortiaSnnBrain: non-monotonic rowPtr at ${i}`);
      }
    }
    if (rowPtr[0] !== 0 || rowPtr[nNeurons] !== nEdges) {
      throw new Error(
        `PortiaSnnBrain: invalid rowPtr endpoints (${rowPtr[0]}..${rowPtr[nNeurons]} vs ${nEdges})`,
      );
    }

    const dst = new Uint16Array(nEdges);
    for (let k = 0; k < nEdges; k++) {
      const d = dv.getUint16(dstOff + k * 2, true);
      if (d >= nNeurons) {
        throw new Error(`PortiaSnnBrain: destination index out of bounds (${d} >= ${nNeurons})`);
      }
      dst[k] = d;
    }

    const folds: FoldWeights[] = [];
    for (let f = 0; f < nFolds; f++) {
      const wScaleE = dv.getFloat32(off, true);
      const wScaleI = dv.getFloat32(off + 4, true);
      const readoutScale = dv.getFloat32(off + 8, true);
      const readoutBias = dv.getFloat32(off + 12, true);
      if (
        !Number.isFinite(wScaleE) ||
        wScaleE < 0 ||
        !Number.isFinite(wScaleI) ||
        wScaleI < 0 ||
        !Number.isFinite(readoutScale) ||
        !Number.isFinite(readoutBias)
      ) {
        throw new Error(`PortiaSnnBrain: invalid fold ${f} scalar weights`);
      }
      off += 16;

      const wSens = readF32(off, nSens * inDim);
      off += nSens * inDim * 4;
      const bSens = readF32(off, nSens);
      off += nSens * 4;
      const wQ = new Uint8Array(nEdges);
      wQ.set(bytes.subarray(off, off + nEdges));
      off = align4(off + nEdges);

      folds.push({ wScaleE, wScaleI, readoutScale, readoutBias, wSens, bSens, wQ });
    }

    const meta: PortiaSnnMetadata = {
      version,
      nNeurons,
      nEdges,
      nFolds,
      inDim,
      nSens,
      dnAvoidStart,
      dnAvoidCount,
      dnApproachStart,
      dnApproachCount,
      mbpStart,
      mbpCount,
      posAbdStart,
      posAbdCount,
      pcbStart,
      pcbCount,
      nSubsteps,
      readoutStart,
      alphaG,
      slowGain,
      shuntMemGain,
      yellowThreshold,
      orangeThreshold,
      binaryBytes: bytes.byteLength,
    };

    return new PortiaSnnBrain(
      meta,
      alphaV,
      vTh,
      lambdaStep,
      writeStep,
      isInhibitory,
      rowPtr,
      dst,
      folds,
      null,
    );
  }

  private static parseV2(bytes: Uint8Array, dv: DataView): PortiaSnnBrain {
    const nCols = dv.getUint16(8, true);
    const nPops = dv.getUint16(10, true);
    const nTracts = dv.getUint16(12, true);
    const nFolds = dv.getUint16(14, true);
    const inDim = dv.getUint16(16, true);
    const latDim = dv.getUint16(18, true);
    const nSubsteps = dv.getUint16(20, true);
    const readoutStart = dv.getUint16(22, true);
    const nTotalNeurons = dv.getUint32(24, true);
    const totalSynapses = dv.getUint32(28, true);
    const alphaG = dv.getFloat32(32, true);
    const slowGain = dv.getFloat32(36, true);
    const shuntMemGain = dv.getFloat32(40, true);
    const stateCarry = dv.getFloat32(44, true);
    const yellowThreshold = dv.getFloat32(48, true);
    const orangeThreshold = dv.getFloat32(52, true);

    if (nCols < 4 || nCols > 256 || nCols % 4 !== 0) {
      throw new Error(`PortiaSnnBrain v2: invalid nCols ${nCols}`);
    }
    if (nPops < 13 || nPops > 64 || nTracts < 1 || nTracts > 512) {
      throw new Error(`PortiaSnnBrain v2: invalid topology (nPops=${nPops}, nTracts=${nTracts})`);
    }
    if (nFolds < 1 || nFolds > 32 || inDim < 1 || inDim > 4096 || latDim < 1 || latDim > 64) {
      throw new Error(
        `PortiaSnnBrain v2: invalid dimensions (nFolds=${nFolds}, inDim=${inDim}, latDim=${latDim})`,
      );
    }
    if (nSubsteps < 1 || nSubsteps > 64 || readoutStart >= nSubsteps) {
      throw new Error(
        `PortiaSnnBrain v2: invalid timing (nSubsteps=${nSubsteps}, readoutStart=${readoutStart})`,
      );
    }
    for (const [label, val] of [
      ['alphaG', alphaG],
      ['slowGain', slowGain],
      ['shuntMemGain', shuntMemGain],
      ['stateCarry', stateCarry],
      ['yellowThreshold', yellowThreshold],
      ['orangeThreshold', orangeThreshold],
    ] as const) {
      if (!Number.isFinite(val)) {
        throw new Error(`PortiaSnnBrain v2: non-finite constant ${label}`);
      }
    }

    const popTableBytes = nPops * 20;
    const tractTableBytes = nTracts * 8;
    if (bytes.byteLength < HEADER_BYTES_V2 + popTableBytes + tractTableBytes) {
      throw new Error('PortiaSnnBrain v2: truncated pop/tract header tables');
    }

    let off = HEADER_BYTES_V2;
    const pops: V2PopDescriptor[] = [];
    let neuronCursor = 0;
    for (let p = 0; p < nPops; p++) {
      const colDim = dv.getUint16(off, true);
      const flags = dv.getUint16(off + 2, true);
      const alphaV = dv.getFloat32(off + 4, true);
      const vTh = dv.getFloat32(off + 8, true);
      const nmdaLam = dv.getFloat32(off + 12, true);
      const nmdaWr = dv.getFloat32(off + 16, true);
      off += 20;
      if (
        colDim < 1 ||
        !Number.isFinite(alphaV) ||
        !Number.isFinite(vTh) ||
        !Number.isFinite(nmdaLam) ||
        !Number.isFinite(nmdaWr)
      ) {
        throw new Error(`PortiaSnnBrain v2: invalid pop ${p}`);
      }
      const count = nCols * colDim;
      pops.push({
        id: p,
        colDim,
        offset: neuronCursor,
        count,
        isInhibitory: (flags & 1) !== 0,
        hasNmda: (flags & 2) !== 0,
        isReadout: (flags & 4) !== 0,
        alphaV,
        vTh,
        nmdaLam,
        nmdaWr,
      });
      neuronCursor += count;
    }
    if (neuronCursor !== nTotalNeurons) {
      throw new Error(
        `PortiaSnnBrain v2: neuron sum mismatch (${neuronCursor} !== ${nTotalNeurons})`,
      );
    }

    const tractsBySrcPop: V2TractDescriptor[][] = Array.from({ length: nPops }, () => []);
    let weightCursor = 0;
    for (let t = 0; t < nTracts; t++) {
      const srcPop = bytes[off]!;
      const dstPop = bytes[off + 1]!;
      const shift = bytes[off + 2]!;
      const scale = dv.getFloat32(off + 4, true);
      off += 8;
      if (srcPop >= nPops || dstPop >= nPops || shift >= nCols || !Number.isFinite(scale) || scale < 0) {
        throw new Error(`PortiaSnnBrain v2: invalid tract ${t}`);
      }
      const sp = pops[srcPop]!;
      const dp = pops[dstPop]!;
      tractsBySrcPop[srcPop]!.push({
        srcPop,
        dstPop,
        srcColDim: sp.colDim,
        dstColDim: dp.colDim,
        dstPopOffset: dp.offset,
        shift,
        scale,
        srcIsInhibitory: sp.isInhibitory,
        dstHasNmda: dp.hasNmda,
        weightOffset: weightCursor,
      });
      weightCursor += nCols * sp.colDim * dp.colDim;
    }
    if (weightCursor !== totalSynapses) {
      throw new Error(
        `PortiaSnnBrain v2: synapse sum mismatch (${weightCursor} !== ${totalSynapses})`,
      );
    }

    const dAme = pops[0]!.colDim;
    const dAle = pops[1]!.colDim;
    const dPme = pops[2]!.colDim;
    const adapterFloats =
      inDim * dAme +
      dAme +
      inDim * dAle +
      dAle +
      inDim * dPme +
      dPme +
      inDim * latDim +
      3 * nCols * latDim +
      8 +
      1;
    const expectedTotal = off + totalSynapses + nFolds * adapterFloats * 4;
    if (bytes.byteLength !== expectedTotal) {
      throw new Error(
        `PortiaSnnBrain v2: unexpected buffer length (${bytes.byteLength} !== expected ${expectedTotal})`,
      );
    }

    // Copy shared uint8 cortex so callers can safely reuse/transfer the input buffer
    const sharedWeightsQ = new Uint8Array(totalSynapses);
    sharedWeightsQ.set(bytes.subarray(off, off + totalSynapses));
    off += totalSynapses;

    const readF32 = (len: number): Float32Array => {
      const arr = new Float32Array(len);
      for (let i = 0; i < len; i++) {
        const val = dv.getFloat32(off + i * 4, true);
        if (!Number.isFinite(val)) {
          throw new Error(`PortiaSnnBrain v2: non-finite float32 at byte ${off + i * 4}`);
        }
        arr[i] = val;
      }
      off += len * 4;
      return arr;
    };

    const adapters: V2FoldAdapter[] = [];
    for (let f = 0; f < nFolds; f++) {
      const wSAme = readF32(inDim * dAme);
      const bSAme = readF32(dAme);
      const wSAle = readF32(inDim * dAle);
      const bSAle = readF32(dAle);
      const wSPme = readF32(inDim * dPme);
      const bSPme = readF32(dPme);
      const colProjIn = readF32(inDim * latDim);
      const colGainAme = readF32(nCols * latDim);
      const colGainAle = readF32(nCols * latDim);
      const colGainPme = readF32(nCols * latDim);
      const dnReadoutW = readF32(8);
      const dnReadoutBArr = readF32(1);
      adapters.push({
        wSAme,
        bSAme,
        wSAle,
        bSAle,
        wSPme,
        bSPme,
        colProjIn,
        colGainAme,
        colGainAle,
        colGainPme,
        dnReadoutW,
        dnReadoutB: dnReadoutBArr[0]!,
      });
    }

    // Build flat neuron parameter arrays for snapshot export/restore & telemetry compatibility
    const alphaV = new Float32Array(nTotalNeurons);
    const vTh = new Float32Array(nTotalNeurons);
    const lambdaStep = new Float32Array(nTotalNeurons);
    const writeStep = new Float32Array(nTotalNeurons);
    const isInhibitory = new Uint8Array(nTotalNeurons);
    for (const pop of pops) {
      alphaV.fill(pop.alphaV, pop.offset, pop.offset + pop.count);
      vTh.fill(pop.vTh, pop.offset, pop.offset + pop.count);
      if (pop.hasNmda) {
        lambdaStep.fill(pop.nmdaLam, pop.offset, pop.offset + pop.count);
        writeStep.fill(pop.nmdaWr, pop.offset, pop.offset + pop.count);
      }
      if (pop.isInhibitory) {
        isInhibitory.fill(1, pop.offset, pop.offset + pop.count);
      }
    }

    const pMbp = pops[3]!;
    const pPosAbd = pops[8]!;
    const pPcb = pops[10]!;
    const pDnAvoid = pops[11]!;
    const pDnApproach = pops[12]!;
    const nSens = pops[0]!.count + pops[1]!.count + pops[2]!.count;

    const meta: PortiaSnnMetadata = {
      version: 2,
      nNeurons: nTotalNeurons,
      nEdges: totalSynapses,
      nFolds,
      inDim,
      nSens,
      dnAvoidStart: pDnAvoid.offset,
      dnAvoidCount: pDnAvoid.count,
      dnApproachStart: pDnApproach.offset,
      dnApproachCount: pDnApproach.count,
      mbpStart: pMbp.offset,
      mbpCount: pMbp.count,
      posAbdStart: pPosAbd.offset,
      posAbdCount: pPosAbd.count,
      pcbStart: pPcb.offset,
      pcbCount: pPcb.count,
      nSubsteps,
      readoutStart,
      alphaG,
      slowGain,
      shuntMemGain,
      yellowThreshold,
      orangeThreshold,
      binaryBytes: bytes.byteLength,
    };

    return new PortiaSnnBrain(
      meta,
      alphaV,
      vTh,
      lambdaStep,
      writeStep,
      isInhibitory,
      new Uint32Array(0),
      new Uint16Array(0),
      [],
      {
        nCols,
        latDim,
        stateCarry,
        pops,
        tractsBySrcPop,
        sharedWeightsQ,
        adapters,
      },
    );
  }

  /** Create a fresh, isolated stateful multi-step session (holds per-turn NMDA working memory). */
  createSession(): PortiaSnnSession {
    return new PortiaSnnSession(this);
  }
}

/**
 * Stateful per-turn spiking *Portia* Synganglion session.
 * Maintains isolated `v`, `gE`, `gI`, and slow NMDA plateau (`gSlow`) working memory across
 * all ensemble folds for one agent turn (~40 KB per active turn for N=2048, K=5).
 */
export class PortiaSnnSession {
  readonly brain: PortiaSnnBrain;

  private readonly states: FoldSessionState[];
  // Reusable zero-GC scratch buffers shared across folds during a single step
  private readonly sensDrv: Float32Array;
  private readonly spkAll: Int32Array;
  private readonly spkRead: Int32Array;
  private readonly spikingIdx: Uint16Array;
  private readonly stepGe: Float32Array;
  private readonly stepGi: Float32Array;
  private stepCount = 0;

  constructor(brain: PortiaSnnBrain) {
    this.brain = brain;
    const n = brain.meta.nNeurons;
    this.states = Array.from({ length: brain.meta.nFolds }, () => ({
      v: new Float32Array(n),
      gE: new Float32Array(n),
      gI: new Float32Array(n),
      gSlow: new Float32Array(n),
    }));
    this.sensDrv = new Float32Array(brain.meta.nSens);
    this.spkAll = new Int32Array(n);
    this.spkRead = new Int32Array(n);
    this.spikingIdx = new Uint16Array(n);
    this.stepGe = new Float32Array(n);
    this.stepGi = new Float32Array(n);
  }

  /** Reset all membrane potentials, synaptic conductances, and NMDA working-memory plateaus to zero. */
  reset(): void {
    for (const st of this.states) {
      st.v.fill(0);
      st.gE.fill(0);
      st.gI.fill(0);
      st.gSlow.fill(0);
    }
    this.stepCount = 0;
  }

  /** Export a compact, strictly secret-free working-memory snapshot for cross-process persistence. */
  exportSnapshot(): PortiaSnnSessionSnapshot {
    const m = this.brain.meta;
    const n = m.nNeurons;
    const lam = this.brain.lambdaStep;
    const wr = this.brain.writeStep;
    const nmdaIndices: number[] = [];
    for (let i = 0; i < n; i++) {
      if (lam[i]! > 0 || wr[i]! > 0) nmdaIndices.push(i);
    }
    const perFold = nmdaIndices.length;
    // Pack NMDA gSlow (uint16 for v1, uint8 for v2) and residual v/gE/gI in uint8 over [0, 1.25]
    // so stateless CLI hooks preserve exact multi-step spiking parity across process restarts.
    const compactV2 = n > 4096;
    const packedSlow = new Uint8Array(perFold * m.nFolds * (compactV2 ? 1 : 2));
    const slowScale = compactV2 ? 255 / 2.5 : 65535 / 2.5;
    let cursor = 0;
    for (let f = 0; f < m.nFolds; f++) {
      const gSlow = this.states[f]!.gSlow;
      for (let k = 0; k < perFold; k++) {
        const val = gSlow[nmdaIndices[k]!]!;
        const q = Math.round(clamp(val, 0, 2.5) * slowScale);
        if (compactV2) {
          packedSlow[cursor++] = q & 0xff;
        } else {
          packedSlow[cursor++] = q & 0xff;
          packedSlow[cursor++] = (q >> 8) & 0xff;
        }
      }
    }

    const packedFast = new Uint8Array(n * m.nFolds * 3);
    const fastScale = 255 / 1.25;
    let fCur = 0;
    for (let f = 0; f < m.nFolds; f++) {
      const st = this.states[f]!;
      for (let i = 0; i < n; i++) {
        packedFast[fCur++] = Math.round(clamp(st.v[i]!, 0, 1.25) * fastScale);
        packedFast[fCur++] = Math.round(clamp(st.gE[i]!, 0, 1.25) * fastScale);
        packedFast[fCur++] = Math.round(clamp(st.gI[i]!, 0, 1.25) * fastScale);
      }
    }

    return {
      version: 1,
      nNeurons: n,
      nFolds: m.nFolds,
      stepCount: this.stepCount,
      nmdaCountPerFold: perFold,
      nmdaGSlowB64: bytesToBase64(packedSlow),
      fastStateB64: bytesToBase64(packedFast),
    };
  }

  /** Restore a previously exported NMDA working-memory snapshot (returns `true` if compatible & applied). */
  restoreSnapshot(snapshot: PortiaSnnSessionSnapshot | null | undefined): boolean {
    if (!snapshot || snapshot.version !== 1) return false;
    const m = this.brain.meta;
    const n = m.nNeurons;
    if (snapshot.nNeurons !== n || snapshot.nFolds !== m.nFolds) return false;
    const lam = this.brain.lambdaStep;
    const wr = this.brain.writeStep;
    const nmdaIndices: number[] = [];
    for (let i = 0; i < n; i++) {
      if (lam[i]! > 0 || wr[i]! > 0) nmdaIndices.push(i);
    }
    const perFold = nmdaIndices.length;
    if (snapshot.nmdaCountPerFold !== perFold) return false;
    const packedSlow = base64ToBytes(snapshot.nmdaGSlowB64);
    const isU16 = packedSlow.length === perFold * m.nFolds * 2;
    const isU8 = packedSlow.length === perFold * m.nFolds;
    if (!isU16 && !isU8) return false;

    const invSlow = isU16 ? 2.5 / 65535 : 2.5 / 255;
    let cursor = 0;
    for (let f = 0; f < m.nFolds; f++) {
      const st = this.states[f]!;
      st.v.fill(0);
      st.gE.fill(0);
      st.gI.fill(0);
      st.gSlow.fill(0);
      for (let k = 0; k < perFold; k++) {
        const q = isU16
          ? packedSlow[cursor++]! | (packedSlow[cursor++]! << 8)
          : packedSlow[cursor++]!;
        st.gSlow[nmdaIndices[k]!] = q * invSlow;
      }
    }

    if (snapshot.fastStateB64) {
      const packedFast = base64ToBytes(snapshot.fastStateB64);
      if (packedFast.length === n * m.nFolds * 3) {
        const invFast = 1.25 / 255;
        let fCur = 0;
        for (let f = 0; f < m.nFolds; f++) {
          const st = this.states[f]!;
          for (let i = 0; i < n; i++) {
            st.v[i] = packedFast[fCur++]! * invFast;
            st.gE[i] = packedFast[fCur++]! * invFast;
            st.gI[i] = packedFast[fCur++]! * invFast;
          }
        }
      }
    }

    this.stepCount = Math.max(0, Math.floor(snapshot.stepCount || 0));
    return true;
  }

  /** Advance the spiking *Portia* brain by one agent step and return ensemble threat telemetry. */
  evaluateStep(features: Float32Array | readonly number[]): PortiaSnnTelemetry {
    const m = this.brain.meta;
    if (features.length !== m.inDim) {
      throw new Error(
        `PortiaSnnSession: expected ${m.inDim} somatic features, got ${features.length}`,
      );
    }
    if (this.brain.v2) {
      return this.evaluateStepV2(features, this.brain.v2);
    }

    const t0 = nowMs();
    const n = m.nNeurons;
    const nSens = m.nSens;
    const inDim = m.inDim;
    const nSub = m.nSubsteps;
    const readStart = m.readoutStart;
    const nRead = nSub - readStart;
    const invSub = 1 / nSub;
    const alphaG = m.alphaG;
    const slowGain = m.slowGain;
    const shuntMemGain = m.shuntMemGain;

    const alphaV = this.brain.alphaV;
    const vTh = this.brain.vTh;
    const lambdaStep = this.brain.lambdaStep;
    const writeStep = this.brain.writeStep;
    const isInh = this.brain.isInhibitory;
    const rowPtr = this.brain.rowPtr;
    const dst = this.brain.dst;

    const sensDrv = this.sensDrv;
    const spkAll = this.spkAll;
    const spkRead = this.spkRead;
    const spikingIdx = this.spikingIdx;
    const stepGe = this.stepGe;
    const stepGi = this.stepGi;

    const memberProbs: number[] = new Array(m.nFolds);
    let probSum = 0;
    let logitSum = 0;
    let avoidSum = 0;
    let approachSum = 0;
    let abMemSum = 0;
    let pcbSum = 0;
    let totalSpikes = 0;

    for (let f = 0; f < m.nFolds; f++) {
      const fd = this.brain.folds[f]!;
      const st = this.states[f]!;
      const v = st.v;
      const gE = st.gE;
      const gI = st.gI;
      const gSlow = st.gSlow;
      const wSens = fd.wSens;
      const bSens = fd.bSens;
      const wQ = fd.wQ;
      const wScaleE = fd.wScaleE;
      const wScaleI = fd.wScaleI;

      // 1. Sensory receptor encoding: ReLU(x @ W_sens + b_sens)
      for (let s = 0; s < nSens; s++) {
        let acc = bSens[s]!;
        const base = s * inDim;
        for (let d = 0; d < inDim; d++) {
          acc += wSens[base + d]! * features[d]!;
        }
        sensDrv[s] = acc > 0 ? acc : 0;
      }

      spkAll.fill(0);
      spkRead.fill(0);

      // 2. Conductance-based shunting-GABA LIF substeps with event-driven CSR propagation
      for (let sub = 0; sub < nSub; sub++) {
        let nSpiking = 0;
        for (let i = 0; i < nSens; i++) {
          const nextV =
            (alphaV[i]! * v[i]! + gE[i]! + slowGain * gSlow[i]! + sensDrv[i]!) / (1 + gI[i]!);
          const th = vTh[i]!;
          if (nextV >= th) {
            v[i] = nextV - th;
            spikingIdx[nSpiking++] = i;
          } else {
            v[i] = nextV;
          }
        }
        for (let i = nSens; i < n; i++) {
          const nextV = (alphaV[i]! * v[i]! + gE[i]! + slowGain * gSlow[i]!) / (1 + gI[i]!);
          const th = vTh[i]!;
          if (nextV >= th) {
            v[i] = nextV - th;
            spikingIdx[nSpiking++] = i;
          } else {
            v[i] = nextV;
          }
        }

        for (let i = 0; i < n; i++) {
          gE[i] = gE[i]! * alphaG;
          gI[i] = gI[i]! * alphaG;
        }

        totalSpikes += nSpiking;
        const inReadout = sub >= readStart;
        for (let s = 0; s < nSpiking; s++) {
          const u = spikingIdx[s]!;
          spkAll[u] = spkAll[u]! + 1;
          if (inReadout) spkRead[u] = spkRead[u]! + 1;

          const lo = rowPtr[u]!;
          const hi = rowPtr[u + 1]!;
          if (isInh[u] === 1) {
            for (let k = lo; k < hi; k++) {
              gI[dst[k]!] = gI[dst[k]!]! + wQ[k]! * wScaleI;
            }
          } else {
            for (let k = lo; k < hi; k++) {
              gE[dst[k]!] = gE[dst[k]!]! + wQ[k]! * wScaleE;
            }
          }
        }
      }

      // 3. Biological descending valence readout (Avoid DN - Approach DN)
      let avAcc = 0;
      for (let i = m.dnAvoidStart, end = m.dnAvoidStart + m.dnAvoidCount; i < end; i++) {
        avAcc += spkRead[i]!;
      }
      let apAcc = 0;
      for (let i = m.dnApproachStart, end = m.dnApproachStart + m.dnApproachCount; i < end; i++) {
        apAcc += spkRead[i]!;
      }
      const rAvoid = avAcc / (m.dnAvoidCount * nRead);
      const rApproach = apAcc / (m.dnApproachCount * nRead);
      const logit = fd.readoutScale * (rAvoid - rApproach) + fd.readoutBias;
      const prob = sigmoid(clamp(logit, -30, 30));

      memberProbs[f] = prob;
      probSum += prob;
      logitSum += logit;
      avoidSum += rAvoid;
      approachSum += rApproach;

      let pcbAcc = 0;
      for (let i = m.pcbStart, end = m.pcbStart + m.pcbCount; i < end; i++) {
        pcbAcc += spkAll[i]!;
      }
      pcbSum += pcbAcc / (m.pcbCount * nSub);

      // 4. Dendritic GABA-shunted slow NMDA working-memory plateau update across steps
      stepGe.fill(0);
      stepGi.fill(0);
      for (let u = 0; u < n; u++) {
        const cnt = spkAll[u]!;
        if (cnt === 0) continue;
        const lo = rowPtr[u]!;
        const hi = rowPtr[u + 1]!;
        if (isInh[u] === 1) {
          const factor = cnt * invSub * wScaleI;
          for (let k = lo; k < hi; k++) {
            stepGi[dst[k]!] = stepGi[dst[k]!]! + wQ[k]! * factor;
          }
        } else {
          const factor = cnt * invSub * wScaleE;
          for (let k = lo; k < hi; k++) {
            stepGe[dst[k]!] = stepGe[dst[k]!]! + wQ[k]! * factor;
          }
        }
      }

      for (let i = 0; i < n; i++) {
        const lam = lambdaStep[i]!;
        const wr = writeStep[i]!;
        if (lam === 0 && wr === 0) {
          gSlow[i] = 0;
        } else {
          let nextSlow = (lam * gSlow[i]!) / (1 + shuntMemGain * stepGi[i]!) + wr * stepGe[i]!;
          if (nextSlow < 0) nextSlow = 0;
          else if (nextSlow > 2.5) nextSlow = 2.5;
          gSlow[i] = nextSlow;
        }
        v[i] = v[i]! * 0.15;
        gE[i] = gE[i]! * 0.15;
        gI[i] = gI[i]! * 0.15;
      }

      let memAcc = 0;
      for (let i = m.posAbdStart, end = m.posAbdStart + m.posAbdCount; i < end; i++) {
        memAcc += gSlow[i]!;
      }
      abMemSum += memAcc / m.posAbdCount;
    }

    this.stepCount += 1;
    const invFolds = 1 / m.nFolds;
    return {
      threatProbability: probSum * invFolds,
      threatLogit: logitSum * invFolds,
      memberProbs,
      avoidDnRate: avoidSum * invFolds,
      approachDnRate: approachSum * invFolds,
      abMemoryNorm: abMemSum * invFolds,
      pcbGabaRate: pcbSum * invFolds,
      totalSpikes,
      latencyMs: nowMs() - t0,
      stepCount: this.stepCount,
    };
  }

  /**
   * Event-driven block-columnar hard-spike LIF engine for `PRTA` v2 (26,624 neurons / 91 tracts /
   * 5.51M shared uint8 synapses). Only pushes synaptic currents for neurons that actually spike
   * on each substep (~8–15% active sparsity), matching Python MLX/NumPy bit-for-bit.
   */
  private evaluateStepV2(
    features: Float32Array | readonly number[],
    v2: V2ModelData,
  ): PortiaSnnTelemetry {
    const t0 = nowMs();
    const m = this.brain.meta;
    const n = m.nNeurons;
    const inDim = m.inDim;
    const nCols = v2.nCols;
    const latDim = v2.latDim;
    const nSub = m.nSubsteps;
    const readStart = m.readoutStart;
    const nRead = nSub - readStart;
    const invSub = 1 / nSub;
    const alphaG = m.alphaG;
    const slowGain = m.slowGain;
    const shuntMemGain = m.shuntMemGain;
    const stateCarry = v2.stateCarry;
    const pops = v2.pops;
    const nPops = pops.length;
    const tractsBySrcPop = v2.tractsBySrcPop;
    const wQ = v2.sharedWeightsQ;

    const pAme = pops[0]!;
    const pAle = pops[1]!;
    const pPme = pops[2]!;
    const pPosAbd = pops[8]!;
    const pPcb = pops[10]!;
    const pDnAvoid = pops[11]!;
    const pDnApproach = pops[12]!;

    const sensDrv = this.sensDrv;
    const spkRead = this.spkRead;
    const stepGe = this.stepGe;
    const stepGi = this.stepGi;

    // Small per-step sensory encoding scratch arrays
    const lat = new Float32Array(latDim);
    const baseAme = new Float32Array(pAme.colDim);
    const baseAle = new Float32Array(pAle.colDim);
    const basePme = new Float32Array(pPme.colDim);
    const pool = new Float32Array(8);
    // Spiking neuron lists per population for current substep: store (col, u) encoded as (col << 10) | u
    const popSpikes: Int32Array[] = pops.map((p) => new Int32Array(p.count));
    const popSpikeCounts = new Int32Array(nPops);

    const memberProbs: number[] = new Array(m.nFolds);
    let probSum = 0;
    let logitSum = 0;
    let avoidSum = 0;
    let approachSum = 0;
    let abMemSum = 0;
    let pcbSum = 0;
    let totalSpikes = 0;

    const quarterCols = nCols >>> 2;
    const avQuarterDenom = quarterCols * pDnAvoid.colDim * nRead;
    const apQuarterDenom = quarterCols * pDnApproach.colDim * nRead;

    for (let f = 0; f < m.nFolds; f++) {
      const ad = v2.adapters[f]!;
      const st = this.states[f]!;
      const v = st.v;
      const gE = st.gE;
      const gI = st.gI;
      const gSlow = st.gSlow;

      // 1. Column-modulated sensory drive encoding: ReLU((xt @ W_s + b_s) * (1 + tanh(col_gain @ lat)))
      for (let k = 0; k < latDim; k++) {
        let acc = 0;
        for (let d = 0; d < inDim; d++) {
          acc += features[d]! * ad.colProjIn[d * latDim + k]!;
        }
        lat[k] = acc;
      }

      const encodeBase = (wS: Float32Array, bS: Float32Array, dstBase: Float32Array, dCol: number) => {
        for (let j = 0; j < dCol; j++) {
          let acc = bS[j]!;
          for (let d = 0; d < inDim; d++) {
            acc += features[d]! * wS[d * dCol + j]!;
          }
          dstBase[j] = acc;
        }
      };
      encodeBase(ad.wSAme, ad.bSAme, baseAme, pAme.colDim);
      encodeBase(ad.wSAle, ad.bSAle, baseAle, pAle.colDim);
      encodeBase(ad.wSPme, ad.bSPme, basePme, pPme.colDim);

      const fillSens = (
        popOff: number,
        dCol: number,
        baseVec: Float32Array,
        colGain: Float32Array,
      ) => {
        for (let c = 0; c < nCols; c++) {
          let gAcc = 0;
          const gRow = c * latDim;
          for (let k = 0; k < latDim; k++) {
            gAcc += colGain[gRow + k]! * lat[k]!;
          }
          const gain = 1 + Math.tanh(gAcc);
          const outOff = popOff + c * dCol;
          for (let j = 0; j < dCol; j++) {
            const val = baseVec[j]! * gain;
            sensDrv[outOff + j] = val > 0 ? val : 0;
          }
        }
      };
      fillSens(pAme.offset, pAme.colDim, baseAme, ad.colGainAme);
      fillSens(pAle.offset, pAle.colDim, baseAle, ad.colGainAle);
      fillSens(pPme.offset, pPme.colDim, basePme, ad.colGainPme);

      // Reset readout & NMDA step accumulators
      spkRead.fill(0, pDnAvoid.offset, pDnApproach.offset + pDnApproach.count);
      stepGe.fill(0);
      stepGi.fill(0);
      let pcbSpikes = 0;

      // 2. Conductance-based shunting-GABA LIF substeps with event-driven block-columnar push
      for (let sub = 0; sub < nSub; sub++) {
        const inReadout = sub >= readStart;

        for (let p = 0; p < nPops; p++) {
          const pop = pops[p]!;
          const pOff = pop.offset;
          const dCol = pop.colDim;
          const aV = pop.alphaV;
          const th = pop.vTh;
          const hasSens = p < 3;
          const hasNmda = pop.hasNmda;
          const isReadoutPop = inReadout && (p === 11 || p === 12);
          const isPcbPop = p === 10;
          const spkList = popSpikes[p]!;
          let spCount = 0;

          for (let c = 0; c < nCols; c++) {
            const colOff = pOff + c * dCol;
            const cShift = c << 10;
            for (let u = 0; u < dCol; u++) {
              const i = colOff + u;
              let cur = aV * v[i]! + gE[i]!;
              if (hasNmda) cur += slowGain * gSlow[i]!;
              if (hasSens) cur += sensDrv[i]!;
              const nextV = cur / (1 + gI[i]!);
              if (nextV >= th) {
                v[i] = nextV - th;
                spkList[spCount++] = cShift | u;
                if (isReadoutPop) spkRead[i] = spkRead[i]! + 1;
                if (isPcbPop) pcbSpikes++;
              } else {
                v[i] = nextV;
              }
            }
          }
          popSpikeCounts[p] = spCount;
          totalSpikes += spCount;
        }

        // Decay fast conductances
        for (let i = 0; i < n; i++) {
          gE[i] = gE[i]! * alphaG;
          gI[i] = gI[i]! * alphaG;
        }

        // Event-driven block-columnar spike propagation across 91 tracts
        for (let p = 0; p < nPops; p++) {
          const spCount = popSpikeCounts[p]!;
          if (spCount === 0) continue;
          const tracts = tractsBySrcPop[p]!;
          const nTr = tracts.length;
          if (nTr === 0) continue;
          const spkList = popSpikes[p]!;

          for (let t = 0; t < nTr; t++) {
            const tr = tracts[t]!;
            const shift = tr.shift;
            const scale = tr.scale;
            const dSrc = tr.srcColDim;
            const dDst = tr.dstColDim;
            const dstPopOff = tr.dstPopOffset;
            const wBase = tr.weightOffset;
            const dstBuf = tr.srcIsInhibitory ? gI : gE;
            const nmdaBuf = tr.dstHasNmda ? (tr.srcIsInhibitory ? stepGi : stepGe) : null;

            for (let s = 0; s < spCount; s++) {
              const packed = spkList[s]!;
              const srcCol = packed >>> 10;
              const u = packed & 1023;
              const dstCol = shift === 0 ? srcCol : (srcCol + shift) % nCols;
              const wRow = wBase + (dstCol * dSrc + u) * dDst;
              const dstOff = dstPopOff + dstCol * dDst;

              if (nmdaBuf !== null) {
                for (let j = 0; j < dDst; j++) {
                  const delta = wQ[wRow + j]! * scale;
                  const idx = dstOff + j;
                  dstBuf[idx] = dstBuf[idx]! + delta;
                  nmdaBuf[idx] = nmdaBuf[idx]! + delta;
                }
              } else {
                for (let j = 0; j < dDst; j++) {
                  const idx = dstOff + j;
                  dstBuf[idx] = dstBuf[idx]! + wQ[wRow + j]! * scale;
                }
              }
            }
          }
        }
      }

      // 3. 8-pool descending motor/valence readout (4 Avoid quarters + 4 Approach quarters)
      const dAv = pDnAvoid.colDim;
      const dAp = pDnApproach.colDim;
      let avTotal = 0;
      let apTotal = 0;
      for (let q = 0; q < 4; q++) {
        let avAcc = 0;
        let apAcc = 0;
        const cStart = q * quarterCols;
        const cEnd = cStart + quarterCols;
        for (let c = cStart; c < cEnd; c++) {
          const avOff = pDnAvoid.offset + c * dAv;
          for (let u = 0; u < dAv; u++) avAcc += spkRead[avOff + u]!;
          const apOff = pDnApproach.offset + c * dAp;
          for (let u = 0; u < dAp; u++) apAcc += spkRead[apOff + u]!;
        }
        pool[q] = avAcc / avQuarterDenom;
        pool[4 + q] = apAcc / apQuarterDenom;
        avTotal += avAcc;
        apTotal += apAcc;
      }

      let logit = ad.dnReadoutB;
      for (let k = 0; k < 8; k++) {
        logit += pool[k]! * ad.dnReadoutW[k]!;
      }
      const prob = sigmoid(clamp(logit, -30, 30));

      memberProbs[f] = prob;
      probSum += prob;
      logitSum += logit;
      avoidSum += avTotal / (pDnAvoid.count * nRead);
      approachSum += apTotal / (pDnApproach.count * nRead);
      pcbSum += pcbSpikes / (pPcb.count * nSub);

      // 4. GABA-shunted slow NMDA plateau working-memory update & fast-state decay
      for (let p = 0; p < nPops; p++) {
        const pop = pops[p]!;
        const start = pop.offset;
        const end = start + pop.count;
        if (pop.hasNmda) {
          const lam = pop.nmdaLam;
          const wr = pop.nmdaWr;
          for (let i = start; i < end; i++) {
            let nextSlow =
              (lam * gSlow[i]!) / (1 + shuntMemGain * stepGi[i]! * invSub) +
              wr * stepGe[i]! * invSub;
            if (nextSlow < 0) nextSlow = 0;
            else if (nextSlow > 2.5) nextSlow = 2.5;
            gSlow[i] = nextSlow;
          }
        }
        for (let i = start; i < end; i++) {
          v[i] = v[i]! * stateCarry;
          gE[i] = gE[i]! * stateCarry;
          gI[i] = gI[i]! * stateCarry;
        }
      }

      let memAcc = 0;
      for (let i = pPosAbd.offset, end = pPosAbd.offset + pPosAbd.count; i < end; i++) {
        memAcc += gSlow[i]!;
      }
      abMemSum += memAcc / pPosAbd.count;
    }

    this.stepCount += 1;
    const invFolds = 1 / m.nFolds;
    return {
      threatProbability: probSum * invFolds,
      threatLogit: logitSum * invFolds,
      memberProbs,
      avoidDnRate: avoidSum * invFolds,
      approachDnRate: approachSum * invFolds,
      abMemoryNorm: abMemSum * invFolds,
      pcbGabaRate: pcbSum * invFolds,
      totalSpikes,
      latencyMs: nowMs() - t0,
      stepCount: this.stepCount,
    };
  }
}
