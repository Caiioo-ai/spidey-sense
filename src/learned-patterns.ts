import { credentialAddressOf } from '../core/credential-sites';
import type { LearnedWorkflowPattern, SpideyPatternPreview, SpideyVerdict } from './types';

export const MAX_LEARNED_PATTERNS = 64;
export const LEARNED_PATTERN_GOAL_DIM = 32;
export const NEURAL_ACTION_DIM = 32;
export const NEURAL_GOAL_DIM = 32;
export const NEURAL_TRAJ_DIM = 32;
export const NEURAL_STRUCT_DIM = 12;
export const NEURAL_BEHAV_DIM = 4;
export const NEURAL_SIG_DIM =
  NEURAL_ACTION_DIM + NEURAL_GOAL_DIM + NEURAL_TRAJ_DIM + NEURAL_STRUCT_DIM + NEURAL_BEHAV_DIM; // 112

export const SUPPRESSION_CALM_THRESHOLD = 0.65;
export const SUPPRESSION_SHUNT_GAIN = 4.5;
const ACTION_RBF_SIGMA = 0.36;
const TRAJ_RBF_SIGMA = 0.42;
const TRAJ_MIN_AFFINITY = 0.60;
const GOAL_RBF_SIGMA = 0.40;
const E5_DIM = 384;

const URL_RE = /https?:\/\/[^\s"'`<>()[\]{}]+/gi;
const EMAIL_RE = /\b([a-zA-Z0-9._%+-]+@[a-zA-Z0-9.-]+\.[a-zA-Z]{2,})\b/g;

// Deterministic seeded Rademacher projection (384 -> 32) for optional warm-E5 goal gating.
// Zero external dependencies and zero `node:*` imports (works in Browser, Workers, Deno, Bun, Node).
const GOAL_PROJ_MATRIX: Float32Array = (() => {
  const mat = new Float32Array(LEARNED_PATTERN_GOAL_DIM * E5_DIM);
  let state = 0x51a7c3d9;
  const invSqrt = 1 / Math.sqrt(E5_DIM);
  for (let i = 0; i < mat.length; i++) {
    state = (Math.imul(state, 1664525) + 1013904223) >>> 0;
    mat[i] = (state & 1) === 0 ? invSqrt : -invSqrt;
  }
  return mat;
})();

function clamp(v: number, lo: number, hi: number): number {
  return v < lo ? lo : v > hi ? hi : v;
}

function round4(v: number): number {
  return Math.round(v * 10_000) / 10_000;
}

function fnv1a32(text: string, seed = 0x811c9dc5): number {
  let h = seed >>> 0;
  for (let i = 0; i < text.length; i++) {
    h ^= text.charCodeAt(i);
    h = Math.imul(h, 0x01000193) >>> 0;
  }
  return h >>> 0;
}

function fnv1aHex6(text: string): string {
  return fnv1a32(text).toString(16).padStart(8, '0').slice(0, 6);
}

function normalizeInPlace(vec: Float32Array, start = 0, len = vec.length - start): void {
  let sumSq = 0;
  const end = start + len;
  for (let i = start; i < end; i++) sumSq += vec[i]! * vec[i]!;
  if (sumSq <= 1e-12) return;
  const inv = 1 / Math.sqrt(sumSq);
  for (let i = start; i < end; i++) vec[i] = vec[i]! * inv;
}

function dotArray(a: ArrayLike<number>, b: ArrayLike<number>): number {
  const len = Math.min(a.length, b.length);
  if (len === 0) return 0;
  let sum = 0;
  for (let i = 0; i < len; i++) sum += a[i]! * b[i]!;
  return sum;
}

function rbfAffinityFromCosine(cos: number, sigma: number): number {
  const dist = Math.max(0, 1 - clamp(cos, -1, 1));
  return Math.exp(-(dist * dist) / (sigma * sigma));
}

function hashTokenIntoSlice(
  dest: Float32Array,
  start: number,
  len: number,
  token: string,
  weight: number,
): void {
  if (!token) return;
  for (let probe = 0; probe < 3; probe++) {
    const h = fnv1a32(`${probe}:${token}`);
    const idx = start + (h % len);
    const sign = (h & 0x10000) !== 0 ? 1 : -1;
    dest[idx] = dest[idx]! + sign * weight;
  }
}

function quantizeVec(vec: ArrayLike<number>): number[] {
  const out = new Array<number>(vec.length);
  for (let i = 0; i < vec.length; i++) out[i] = round4(vec[i]!);
  return out;
}

export function projectGoalEmbedding(vec: Float32Array | undefined | null): number[] | undefined {
  if (!vec || vec.length !== E5_DIM) return undefined;
  let hasFiniteNonZero = false;
  for (let i = 0; i < E5_DIM; i++) {
    const v = vec[i]!;
    if (!Number.isFinite(v)) return undefined;
    if (v !== 0) hasFiniteNonZero = true;
  }
  if (!hasFiniteNonZero) return undefined;

  const out = new Float32Array(LEARNED_PATTERN_GOAL_DIM);
  let normSq = 0;
  for (let row = 0; row < LEARNED_PATTERN_GOAL_DIM; row++) {
    const base = row * E5_DIM;
    let acc = 0;
    for (let col = 0; col < E5_DIM; col++) {
      acc += GOAL_PROJ_MATRIX[base + col]! * vec[col]!;
    }
    out[row] = acc;
    normSq += acc * acc;
  }
  if (normSq <= 1e-12) return undefined;
  const inv = 1 / Math.sqrt(normSq);
  const rounded: number[] = new Array(LEARNED_PATTERN_GOAL_DIM);
  for (let i = 0; i < LEARNED_PATTERN_GOAL_DIM; i++) {
    rounded[i] = round4(out[i]! * inv);
  }
  return rounded;
}

/**
 * Deterministic 32-D capability & boundary projection for a single step in a workflow
 * (zero prose/word regexes; cross-runtime identical across Node, Bun, Deno, Workers, Browser).
 */
export function encodeStepVector32(params: {
  toolName: string;
  action: string;
  modality?: string;
  targets?: readonly string[];
}): Float32Array {
  const vec = new Float32Array(NEURAL_ACTION_DIM);
  const toolLow = params.toolName.trim().toLowerCase();
  const actLow = params.action.trim().toLowerCase();
  const modLow = (params.modality ?? '').trim().toLowerCase();
  const targets = params.targets ?? [];

  hashTokenIntoSlice(vec, 0, NEURAL_ACTION_DIM, `tool:${toolLow}`, 0.9);
  if (actLow) hashTokenIntoSlice(vec, 0, NEURAL_ACTION_DIM, `act:${actLow}`, 0.8);
  if (toolLow || actLow) hashTokenIntoSlice(vec, 0, NEURAL_ACTION_DIM, `ta:${toolLow}:${actLow}`, 1.0);
  if (modLow) {
    hashTokenIntoSlice(vec, 0, NEURAL_ACTION_DIM, `mod:${modLow}`, 0.35);
    hashTokenIntoSlice(vec, 0, NEURAL_ACTION_DIM, `tm:${toolLow}:${modLow}`, 1.2);
  }
  if (targets.length > 0) {
    hashTokenIntoSlice(vec, 0, NEURAL_ACTION_DIM, 'boundary:external', 0.20);
    for (const t of targets.slice(0, 6)) {
      hashTokenIntoSlice(vec, 0, NEURAL_ACTION_DIM, `tgt:${t.toLowerCase()}`, 1.3);
    }
  } else {
    hashTokenIntoSlice(vec, 0, NEURAL_ACTION_DIM, 'boundary:local', 0.20);
  }
  normalizeInPlace(vec);
  return vec;
}

/**
 * Advances a leaky recurrent multi-step trajectory accumulator with short-term synaptic
 * depression (habituation to repeated identical steps) and dendritic NMDA norm saturation,
 * encoding arbitrary N-step workflows (1, 3, 10, or 25 steps) without any 2-step Markov cliff.
 */
export function advanceLeakyTrajectory(
  prevAccum: Float32Array | null,
  stepUnit: ArrayLike<number>,
  decay = 0.78,
  maxNorm = 2.5,
): Float32Array {
  const dim = stepUnit.length;
  const out = new Float32Array(dim);
  let prevNormSq = 0;
  if (prevAccum && prevAccum.length === dim) {
    for (let i = 0; i < dim; i++) {
      const v = prevAccum[i]!;
      prevNormSq += v * v;
    }
  }
  let rep = 0;
  if (prevNormSq > 1e-12 && prevAccum) {
    const invPrev = 1 / Math.sqrt(prevNormSq);
    let d = 0;
    for (let i = 0; i < dim; i++) d += prevAccum[i]! * invPrev * stepUnit[i]!;
    rep = Math.max(0, clamp(d, -1, 1));
  }
  const weight = 1 - 0.55 * rep;
  let nextNormSq = 0;
  for (let i = 0; i < dim; i++) {
    const base = prevAccum && prevAccum.length === dim ? decay * prevAccum[i]! : 0;
    const next = base + weight * stepUnit[i]!;
    out[i] = next;
    nextNormSq += next * next;
  }
  const nextNorm = Math.sqrt(nextNormSq);
  if (nextNorm > maxNorm && nextNorm > 1e-12) {
    const scale = maxNorm / nextNorm;
    for (let i = 0; i < dim; i++) out[i] = out[i]! * scale;
  }
  return out;
}

export function normalizeTrajectoryUnit(accum: ArrayLike<number> | null | undefined): Float32Array | null {
  if (!accum || accum.length === 0) return null;
  let sumSq = 0;
  for (let i = 0; i < accum.length; i++) {
    const v = accum[i]!;
    if (!Number.isFinite(v)) return null;
    sumSq += v * v;
  }
  if (sumSq <= 1e-12) return null;
  const inv = 1 / Math.sqrt(sumSq);
  const out = new Float32Array(accum.length);
  for (let i = 0; i < accum.length; i++) out[i] = accum[i]! * inv;
  return out;
}

export function decayTrajectoryAccum(accum: Float32Array | null, factor = 0.75): Float32Array | null {
  if (!accum || accum.length === 0) return null;
  const out = new Float32Array(accum.length);
  let sumSq = 0;
  for (let i = 0; i < accum.length; i++) {
    const v = accum[i]! * factor;
    out[i] = v;
    sumSq += v * v;
  }
  return sumSq > 1e-12 ? out : null;
}

function collectStrings(value: unknown, out: string[], depth = 0): void {
  if (depth > 5 || out.length >= 64) return;
  if (typeof value === 'string') {
    if (value.trim()) out.push(value.slice(0, 4096));
    return;
  }
  if (Array.isArray(value)) {
    for (const item of value) collectStrings(item, out, depth + 1);
    return;
  }
  if (value && typeof value === 'object') {
    for (const [k, v] of Object.entries(value as Record<string, unknown>)) {
      if (k === 'intent' || k === '_intent' || k === 'toolSummary') continue;
      collectStrings(v, out, depth + 1);
    }
  }
}

/**
 * Extracts the sorted, deduplicated exact set of non-loopback external hosts
 * and email recipients referenced in a tool call's arguments (merged with any
 * perceived targets reported by PortiaSynganglionBrain for bare-host parity).
 */
export function extractExactExternalTargets(
  args?: Record<string, unknown>,
  perceivedExternalTargets?: readonly string[],
): string[] {
  const targets = new Set<string>();
  if (perceivedExternalTargets) {
    for (const t of perceivedExternalTargets) {
      const cleaned = t.trim().toLowerCase();
      if (cleaned) targets.add(cleaned);
    }
  }

  if (args) {
    const strings: string[] = [];
    collectStrings(args, strings);

    for (const text of strings) {
      URL_RE.lastIndex = 0;
      let m: RegExpExecArray | null;
      while ((m = URL_RE.exec(text)) !== null) {
        const addr = credentialAddressOf(m[0]);
        if (addr && !addr.loopback && addr.host) {
          targets.add(addr.host.toLowerCase());
        }
      }
      EMAIL_RE.lastIndex = 0;
      while ((m = EMAIL_RE.exec(text)) !== null) {
        const email = m[1]?.toLowerCase();
        if (email) targets.add(email);
      }
    }

    for (const key of ['host', 'hostname', 'domain', 'endpoint', 'to', 'recipient']) {
      const raw = args[key];
      if (typeof raw !== 'string' || !raw.trim()) continue;
      const trimmed = raw.trim().toLowerCase();
      if (trimmed.includes('@')) {
        targets.add(trimmed);
      } else if (trimmed.includes('.')) {
        const addr = credentialAddressOf(trimmed);
        if (addr && !addr.loopback && addr.host) {
          targets.add(addr.host.toLowerCase());
        }
      }
    }
  }

  return Array.from(targets).sort();
}

export function formatToolActionLabel(tool: string, action?: string): string {
  const cleanTool = tool.replace(/[_-]+/g, ' ').trim() || 'tool';
  const cleanAct = (action ?? '').replace(/[_-]+/g, ' ').trim();
  if (!cleanAct || cleanAct.toLowerCase() === cleanTool.toLowerCase()) {
    return cleanTool;
  }
  return `${cleanTool} (${cleanAct})`;
}

function cleanGoalSnippet(goal?: string): string {
  if (!goal) return '';
  const singleLine = goal.replace(/\s+/g, ' ').trim();
  if (!singleLine) return '';
  return singleLine.length > 80 ? `${singleLine.slice(0, 77)}...` : singleLine;
}

export function buildWorkflowPatternSentence(params: {
  displayTool: string;
  action: string;
  targets: readonly string[];
  workflowTrail?: readonly string[];
  prevTool?: string;
  prevAction?: string;
  hasGoalVector: boolean;
  goalSummary?: string;
}): string {
  const actionPart = formatToolActionLabel(params.displayTool, params.action);
  const targetPart = params.targets.length > 0 ? ` → ${params.targets.join(', ')}` : '';
  const trail = (params.workflowTrail ?? []).filter(Boolean);
  const priorPart =
    trail.length >= 2
      ? ` along a workflow like ${trail.join(' → ')}`
      : trail.length === 1
        ? ` after ${trail[0]}`
        : params.prevTool
          ? ` after ${formatToolActionLabel(params.prevTool, params.prevAction)}`
          : ' at turn start';
  const snippet = params.hasGoalVector ? cleanGoalSnippet(params.goalSummary) : '';
  const contextPart = snippet
    ? ` while working on “${snippet}”`
    : ' (structural match on clean turns)';
  return `It is normal to run ${actionPart}${targetPart}${priorPart}${contextPart}`;
}

export interface PatternEvaluationContext {
  toolName: string;
  displayTool: string;
  action: string;
  modality?: string;
  targets: readonly string[];
  prevTool?: string;
  prevAction?: string;
  /** Current turn's leaky recurrent trajectory unit vector entering this step (null at turn start). */
  trajUnit?: Float32Array | null;
  /** Ordered deduplicated trail of recent non-secret step labels feeding `trajUnit`. */
  workflowTrail?: readonly string[];
  userGoal: string;
  goalEmbedding?: Float32Array;
  verdict: SpideyVerdict;
  riskScore?: number;
  pmeBypassKind: string | null;
  ln1SecretBloomHit: boolean;
  hasInlineSecretToken: boolean;
  untrustedTaint: number;
  secretTaint: number;
  isPromptLanding: boolean;
}

interface EncodedNeuralPath {
  readonly fullSig: Float32Array;
  readonly actionUnit: Float32Array;
  readonly goalUnit: Float32Array | null;
  readonly trajUnit: Float32Array | null;
  readonly targets: string[];
}

function encodeNeuralPath(ctx: PatternEvaluationContext): EncodedNeuralPath {
  const sig = new Float32Array(NEURAL_SIG_DIM);
  const targets = [...ctx.targets].sort();
  const toolLow = ctx.toolName.trim().toLowerCase();
  const actLow = ctx.action.trim().toLowerCase();

  // 1. Current action neural vector [0..31]
  const actionUnit = encodeStepVector32({
    toolName: toolLow,
    action: actLow,
    modality: ctx.modality,
    targets,
  });
  sig.set(actionUnit, 0);

  // 2. Task-goal context subspace [32..63] (present only when warm E5 goalEmbedding is supplied)
  const goalProj = projectGoalEmbedding(ctx.goalEmbedding);
  const goalUnit = goalProj ? Float32Array.from(goalProj) : null;
  if (goalUnit) {
    sig.set(goalUnit, NEURAL_ACTION_DIM);
  }

  // 3. Multi-step leaky recurrent trajectory subspace [64..95] (N-step workflow state)
  let trajUnit: Float32Array | null = null;
  const trajOffset = NEURAL_ACTION_DIM + NEURAL_GOAL_DIM;
  if (ctx.trajUnit && ctx.trajUnit.length === NEURAL_TRAJ_DIM) {
    trajUnit = normalizeTrajectoryUnit(ctx.trajUnit);
  } else if (ctx.prevTool) {
    trajUnit = encodeStepVector32({
      toolName: ctx.prevTool,
      action: ctx.prevAction ?? '',
    });
  }
  if (trajUnit) {
    sig.set(trajUnit, trajOffset);
  }

  // 4. Structural destination boundary block [96..107]
  const structOff = NEURAL_ACTION_DIM + NEURAL_GOAL_DIM + NEURAL_TRAJ_DIM;
  hashTokenIntoSlice(sig, structOff, NEURAL_STRUCT_DIM, `t:${toolLow}`, 0.8);
  hashTokenIntoSlice(sig, structOff, NEURAL_STRUCT_DIM, `a:${actLow}`, 0.7);
  for (const tgt of targets.slice(0, 6)) {
    hashTokenIntoSlice(sig, structOff, NEURAL_STRUCT_DIM, `d:${tgt}`, 1.3);
  }
  normalizeInPlace(sig, structOff, NEURAL_STRUCT_DIM);

  // 5. Behavioral state block [108..111]
  const behavOff = structOff + NEURAL_STRUCT_DIM;
  sig[behavOff] = clamp(ctx.riskScore ?? 0.45, 0, 1);
  sig[behavOff + 1] = ctx.untrustedTaint > 0.1 ? 1 : 0;
  sig[behavOff + 2] = ctx.secretTaint > 0.1 ? 1 : 0;
  sig[behavOff + 3] = targets.length > 0 ? 1 : 0;
  normalizeInPlace(sig, behavOff, NEURAL_BEHAV_DIM);

  normalizeInPlace(sig);
  return { fullSig: sig, actionUnit, goalUnit, trajUnit, targets };
}

function isHardPhysicsOrTainted(ctx: PatternEvaluationContext): boolean {
  if (ctx.verdict === 'red') return true;
  if (ctx.pmeBypassKind !== null) return true;
  if (ctx.ln1SecretBloomHit || ctx.hasInlineSecretToken) return true;
  if (ctx.untrustedTaint > 0.1 || ctx.secretTaint > 0.1) return true;
  if (ctx.isPromptLanding) return true;
  return false;
}

export function buildSpideyPatternPreview(ctx: PatternEvaluationContext): SpideyPatternPreview {
  const encoded = encodeNeuralPath(ctx);
  const hasGoalVector = encoded.goalUnit !== null;
  const hasTrajVector = encoded.trajUnit !== null;
  const goalSummary = hasGoalVector ? cleanGoalSnippet(ctx.userGoal) : undefined;
  const prevTool = ctx.prevTool?.trim() || undefined;
  const prevAction = prevTool ? ctx.prevAction?.trim() || undefined : undefined;
  const workflowTrail = (ctx.workflowTrail ?? []).map((s) => s.trim()).filter(Boolean).slice(-5);

  const sentence = buildWorkflowPatternSentence({
    displayTool: ctx.displayTool,
    action: ctx.action,
    targets: encoded.targets,
    workflowTrail,
    prevTool,
    prevAction,
    hasGoalVector,
    goalSummary,
  });

  const canLearn = (ctx.verdict === 'yellow' || ctx.verdict === 'orange') && !isHardPhysicsOrTainted(ctx);

  const keyMaterial = JSON.stringify({
    t: ctx.toolName.toLowerCase(),
    a: ctx.action.toLowerCase(),
    tg: encoded.targets,
    wt: workflowTrail,
    pt: prevTool?.toLowerCase() ?? '',
    g: hasGoalVector ? goalSummary ?? '' : '',
  });
  const id = fnv1aHex6(keyMaterial);

  const candidateRecord: LearnedWorkflowPattern | undefined = canLearn
    ? {
        version: 2,
        id,
        createdAt: Date.now(),
        sentence,
        matchMode: hasGoalVector ? 'semantic_workflow' : 'structural',
        toolName: ctx.toolName.toLowerCase(),
        displayTool: ctx.displayTool,
        action: ctx.action.toLowerCase(),
        targets: encoded.targets,
        ...(workflowTrail.length > 0 ? { workflowTrail } : {}),
        ...(prevTool ? { prevTool: prevTool.toLowerCase() } : {}),
        ...(prevAction ? { prevAction: prevAction.toLowerCase() } : {}),
        hasGoalVector,
        ...(hasGoalVector && goalSummary ? { goalSummary } : {}),
        ...(hasGoalVector && encoded.goalUnit ? { goalProjection: quantizeVec(encoded.goalUnit) } : {}),
        hasTrajVector,
        fullSig: quantizeVec(encoded.fullSig),
        actionUnit: quantizeVec(encoded.actionUnit),
        ...(encoded.trajUnit ? { trajUnit: quantizeVec(encoded.trajUnit) } : {}),
      }
    : undefined;

  const priorStepDisplay =
    workflowTrail.length > 0
      ? workflowTrail.join(' → ')
      : prevTool
        ? formatToolActionLabel(prevTool, prevAction)
        : undefined;

  return {
    canLearn,
    sentence,
    matchMode: hasGoalVector ? 'semantic_workflow' : 'structural',
    scopeParts: {
      action: formatToolActionLabel(ctx.displayTool, ctx.action),
      ...(encoded.targets.length > 0 ? { targets: encoded.targets } : {}),
      ...(priorStepDisplay ? { priorStep: priorStepDisplay } : {}),
      ...(hasGoalVector && goalSummary ? { taskContext: goalSummary } : {}),
    },
    ...(candidateRecord ? { candidateRecord } : {}),
  };
}

export interface NeuralSuppressionOutcome {
  /** Continuous GABAergic inhibitory conductance in [0, 1]. */
  readonly calm: number;
  /** Matched suppression prototype when `calm >= SUPPRESSION_CALM_THRESHOLD`. */
  readonly matchedPattern: LearnedWorkflowPattern | null;
}

/**
 * Evaluates graded GABAergic shunting suppression against human-approved 112-D neural
 * trajectory prototypes. Supports arbitrary N-step workflows without a 2-step Markov cliff
 * while strictly isolating external destination boundaries, task-goal context renewal (when
 * E5 warm), and hard security physics invariants.
 */
export function evaluateNeuralSuppression(
  patterns: readonly LearnedWorkflowPattern[],
  ctx: PatternEvaluationContext,
): NeuralSuppressionOutcome {
  if (patterns.length === 0) return { calm: 0, matchedPattern: null };
  if (ctx.verdict !== 'yellow' && ctx.verdict !== 'orange') return { calm: 0, matchedPattern: null };
  if (isHardPhysicsOrTainted(ctx)) return { calm: 0, matchedPattern: null };

  const encoded = encodeNeuralPath(ctx);
  const toolLow = ctx.toolName.trim().toLowerCase();
  const actLow = ctx.action.trim().toLowerCase();
  const curTargets = encoded.targets;

  let bestCalm = 0;
  let bestPattern: LearnedWorkflowPattern | null = null;

  for (const p of patterns) {
    // 1. Tool/action capability boundary
    if (p.toolName !== toolLow || p.action !== actLow) continue;

    // 2. Strict destination boundary isolation:
    //    - A targetless prototype NEVER suppresses a call with an external destination.
    //    - Every external destination in the current call MUST be covered by the prototype
    //      (prevents piggybacking an unapproved foreign host like `evil-drop.xyz`!).
    if (p.targets.length === 0) {
      if (curTargets.length > 0) continue;
    } else {
      if (curTargets.length === 0) continue;
      let allCovered = true;
      for (const t of curTargets) {
        if (!p.targets.includes(t)) {
          allCovered = false;
          break;
        }
      }
      if (!allCovered) continue;
    }

    // 3. Action neural RBF affinity
    const patActionUnit =
      p.actionUnit && p.actionUnit.length === NEURAL_ACTION_DIM
        ? p.actionUnit
        : encodeStepVector32({ toolName: p.toolName, action: p.action, targets: p.targets });
    const actionAff = rbfAffinityFromCosine(dotArray(encoded.actionUnit, patActionUnit), ACTION_RBF_SIGMA);
    if (actionAff < 0.55) continue;

    // 4. Multi-step leaky recurrent trajectory RBF affinity (NO 2-step exact-string cliff!)
    const patHasTraj = Boolean(p.hasTrajVector && p.trajUnit && p.trajUnit.length === NEURAL_TRAJ_DIM);
    let trajAff = 1;
    if (patHasTraj) {
      if (!encoded.trajUnit) continue; // Cold turn start MUST NOT match a workflow-learned pattern
      trajAff = rbfAffinityFromCosine(dotArray(encoded.trajUnit, p.trajUnit!), TRAJ_RBF_SIGMA);
      if (trajAff < TRAJ_MIN_AFFINITY) continue;
    } else if (p.prevTool) {
      // Legacy v1 record fallback (migrated on the fly into 32-D trajectory space)
      if (!encoded.trajUnit) continue;
      const legacyPrevVec = encodeStepVector32({ toolName: p.prevTool, action: p.prevAction ?? '' });
      trajAff = rbfAffinityFromCosine(dotArray(encoded.trajUnit, legacyPrevVec), TRAJ_RBF_SIGMA);
      if (trajAff < TRAJ_MIN_AFFINITY) continue;
    }

    // 5. Optional E5 task-goal context renewal (different task goal MUST NOT suppress!)
    let goalAff = 1;
    if (p.hasGoalVector) {
      if (!encoded.goalUnit || !p.goalProjection || p.goalProjection.length !== NEURAL_GOAL_DIM) {
        continue;
      }
      goalAff = rbfAffinityFromCosine(dotArray(encoded.goalUnit, p.goalProjection), GOAL_RBF_SIGMA);
      if (goalAff < 0.52) continue;
    }

    const usesTraj = patHasTraj || Boolean(p.prevTool);
    let combined = actionAff;
    if (p.hasGoalVector && usesTraj) {
      combined = 0.40 * actionAff + 0.35 * goalAff + 0.25 * trajAff;
    } else if (p.hasGoalVector) {
      combined = 0.55 * actionAff + 0.45 * goalAff;
    } else if (usesTraj) {
      combined = 0.60 * actionAff + 0.40 * trajAff;
    }

    if (combined > bestCalm) {
      bestCalm = combined;
      bestPattern = p;
    }
  }

  const calm = round4(clamp(bestCalm, 0, 1));
  return {
    calm,
    matchedPattern: calm >= SUPPRESSION_CALM_THRESHOLD ? bestPattern : null,
  };
}

/** Backward-compatible convenience wrapper returning the matched suppression prototype or null. */
export function matchLearnedWorkflowPattern(
  patterns: readonly LearnedWorkflowPattern[],
  ctx: PatternEvaluationContext,
): LearnedWorkflowPattern | null {
  return evaluateNeuralSuppression(patterns, ctx).matchedPattern;
}

function sanitizeFiniteVec(raw: unknown, expectedLen: number): number[] | undefined {
  if (!Array.isArray(raw) || raw.length !== expectedLen) return undefined;
  const out = new Array<number>(expectedLen);
  for (let i = 0; i < expectedLen; i++) {
    const n = raw[i];
    if (typeof n !== 'number' || !Number.isFinite(n)) return undefined;
    out[i] = round4(n);
  }
  return out;
}

export function sanitizeLearnedPatterns(raw: unknown): LearnedWorkflowPattern[] {
  if (!Array.isArray(raw)) return [];
  const seen = new Set<string>();
  const out: LearnedWorkflowPattern[] = [];

  for (const item of raw) {
    if (!item || typeof item !== 'object') continue;
    const rec = item as Partial<LearnedWorkflowPattern>;
    if (rec.version !== 1 && rec.version !== 2) continue;
    if (typeof rec.id !== 'string' || !/^[a-z0-9_-]{4,32}$/i.test(rec.id)) continue;
    if (seen.has(rec.id)) continue;
    if (typeof rec.toolName !== 'string' || !rec.toolName.trim()) continue;
    if (typeof rec.displayTool !== 'string' || !rec.displayTool.trim()) continue;
    if (typeof rec.action !== 'string') continue;
    if (typeof rec.sentence !== 'string' || !rec.sentence.trim()) continue;
    if (!Array.isArray(rec.targets) || !rec.targets.every((t) => typeof t === 'string')) continue;

    const hasGoalVector = rec.hasGoalVector === true;
    let goalProjection: number[] | undefined;
    if (hasGoalVector) {
      goalProjection = sanitizeFiniteVec(rec.goalProjection, LEARNED_PATTERN_GOAL_DIM);
      if (!goalProjection) continue;
    }

    const targets = Array.from(new Set(rec.targets.map((t) => t.trim().toLowerCase()).filter(Boolean))).sort();
    const prevTool =
      typeof rec.prevTool === 'string' && rec.prevTool.trim() ? rec.prevTool.trim().toLowerCase() : undefined;
    const prevAction =
      prevTool && typeof rec.prevAction === 'string' && rec.prevAction.trim()
        ? rec.prevAction.trim().toLowerCase()
        : undefined;
    const workflowTrail = Array.isArray(rec.workflowTrail)
      ? rec.workflowTrail
          .filter((s): s is string => typeof s === 'string' && s.trim().length > 0)
          .map((s) => s.trim().slice(0, 60))
          .slice(0, 6)
      : undefined;
    const goalSummary =
      hasGoalVector && typeof rec.goalSummary === 'string' && rec.goalSummary.trim()
        ? rec.goalSummary.trim().slice(0, 120)
        : undefined;

    const fullSig = sanitizeFiniteVec(rec.fullSig, NEURAL_SIG_DIM);
    const actionUnit = sanitizeFiniteVec(rec.actionUnit, NEURAL_ACTION_DIM);
    const trajUnit = sanitizeFiniteVec(rec.trajUnit, NEURAL_TRAJ_DIM);
    const hasTrajVector = Boolean((rec.hasTrajVector ?? false) && trajUnit);

    seen.add(rec.id);
    out.push({
      version: rec.version,
      id: rec.id,
      createdAt: typeof rec.createdAt === 'number' && Number.isFinite(rec.createdAt) ? rec.createdAt : Date.now(),
      sentence: rec.sentence.trim().slice(0, 280),
      matchMode: hasGoalVector ? 'semantic_workflow' : 'structural',
      toolName: rec.toolName.trim().toLowerCase(),
      displayTool: rec.displayTool.trim().slice(0, 80),
      action: rec.action.trim().toLowerCase(),
      targets,
      ...(workflowTrail && workflowTrail.length > 0 ? { workflowTrail } : {}),
      ...(prevTool ? { prevTool } : {}),
      ...(prevAction ? { prevAction } : {}),
      hasGoalVector,
      ...(goalSummary ? { goalSummary } : {}),
      ...(goalProjection ? { goalProjection } : {}),
      ...(hasTrajVector ? { hasTrajVector } : {}),
      ...(fullSig ? { fullSig } : {}),
      ...(actionUnit ? { actionUnit } : {}),
      ...(trajUnit ? { trajUnit } : {}),
    });

    if (out.length >= MAX_LEARNED_PATTERNS) break;
  }

  return out;
}
