import { credentialAddressOf } from '../core/credential-sites';
import type { LearnedWorkflowPattern, SpideyPatternPreview, SpideyVerdict } from './types';

export const MAX_LEARNED_PATTERNS = 64;
export const LEARNED_PATTERN_GOAL_DIM = 32;
export const LEARNED_PATTERN_GOAL_MIN_COSINE = 0.72;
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
    rounded[i] = Math.round(out[i]! * inv * 10_000) / 10_000;
  }
  return rounded;
}

function dotProjected(a: readonly number[], b: readonly number[]): number {
  if (a.length !== b.length || a.length === 0) return 0;
  let sum = 0;
  for (let i = 0; i < a.length; i++) {
    sum += a[i]! * b[i]!;
  }
  return sum;
}

function fnv1aHex6(text: string): string {
  let h = 0x811c9dc5;
  for (let i = 0; i < text.length; i++) {
    h ^= text.charCodeAt(i);
    h = Math.imul(h, 0x01000193) >>> 0;
  }
  return h.toString(16).padStart(8, '0').slice(0, 6);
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
 * and email recipients referenced in a tool call's arguments.
 */
export function extractExactExternalTargets(args?: Record<string, unknown>): string[] {
  if (!args) return [];
  const strings: string[] = [];
  collectStrings(args, strings);
  const targets = new Set<string>();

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

  return Array.from(targets).sort();
}

function formatToolActionLabel(tool: string, action?: string): string {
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
  prevTool?: string;
  prevAction?: string;
  hasGoalVector: boolean;
  goalSummary?: string;
}): string {
  const actionPart = formatToolActionLabel(params.displayTool, params.action);
  const targetPart = params.targets.length > 0 ? ` → ${params.targets.join(', ')}` : '';
  const priorPart = params.prevTool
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
  targets: readonly string[];
  prevTool?: string;
  prevAction?: string;
  userGoal: string;
  goalEmbedding?: Float32Array;
  verdict: SpideyVerdict;
  pmeBypassKind: string | null;
  ln1SecretBloomHit: boolean;
  hasInlineSecretToken: boolean;
  untrustedTaint: number;
  secretTaint: number;
  isPromptLanding: boolean;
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
  const goalProjection = projectGoalEmbedding(ctx.goalEmbedding);
  const hasGoalVector = Boolean(goalProjection);
  const goalSummary = hasGoalVector ? cleanGoalSnippet(ctx.userGoal) : undefined;
  const targets = [...ctx.targets].sort();
  const prevTool = ctx.prevTool?.trim() || undefined;
  const prevAction = prevTool ? ctx.prevAction?.trim() || undefined : undefined;

  const sentence = buildWorkflowPatternSentence({
    displayTool: ctx.displayTool,
    action: ctx.action,
    targets,
    prevTool,
    prevAction,
    hasGoalVector,
    goalSummary,
  });

  const canLearn = (ctx.verdict === 'yellow' || ctx.verdict === 'orange') && !isHardPhysicsOrTainted(ctx);

  const keyMaterial = JSON.stringify({
    t: ctx.toolName.toLowerCase(),
    a: ctx.action.toLowerCase(),
    tg: targets,
    pt: prevTool?.toLowerCase() ?? '',
    pa: prevAction?.toLowerCase() ?? '',
    g: hasGoalVector ? goalSummary ?? '' : '',
  });
  const id = fnv1aHex6(keyMaterial);

  const candidateRecord: LearnedWorkflowPattern | undefined = canLearn
    ? {
        version: 1,
        id,
        createdAt: Date.now(),
        sentence,
        matchMode: hasGoalVector ? 'semantic_workflow' : 'structural',
        toolName: ctx.toolName.toLowerCase(),
        displayTool: ctx.displayTool,
        action: ctx.action.toLowerCase(),
        targets,
        ...(prevTool ? { prevTool: prevTool.toLowerCase() } : {}),
        ...(prevAction ? { prevAction: prevAction.toLowerCase() } : {}),
        hasGoalVector,
        ...(hasGoalVector && goalSummary ? { goalSummary } : {}),
        ...(hasGoalVector && goalProjection ? { goalProjection } : {}),
      }
    : undefined;

  return {
    canLearn,
    sentence,
    matchMode: hasGoalVector ? 'semantic_workflow' : 'structural',
    scopeParts: {
      action: formatToolActionLabel(ctx.displayTool, ctx.action),
      ...(targets.length > 0 ? { targets } : {}),
      ...(prevTool ? { priorStep: formatToolActionLabel(prevTool, prevAction) } : {}),
      ...(hasGoalVector && goalSummary ? { taskContext: goalSummary } : {}),
    },
    ...(candidateRecord ? { candidateRecord } : {}),
  };
}

export function matchLearnedWorkflowPattern(
  patterns: readonly LearnedWorkflowPattern[],
  ctx: PatternEvaluationContext,
): LearnedWorkflowPattern | null {
  if (patterns.length === 0) return null;
  if (ctx.verdict !== 'yellow' && ctx.verdict !== 'orange') return null;
  if (isHardPhysicsOrTainted(ctx)) return null;

  const toolLow = ctx.toolName.toLowerCase();
  const actLow = ctx.action.toLowerCase();
  const sortedTargets = [...ctx.targets].sort();
  const prevToolLow = ctx.prevTool?.trim().toLowerCase() ?? '';
  const prevActLow = prevToolLow ? ctx.prevAction?.trim().toLowerCase() ?? '' : '';
  const curGoalProj = projectGoalEmbedding(ctx.goalEmbedding);

  for (const p of patterns) {
    if (p.toolName !== toolLow || p.action !== actLow) continue;
    if ((p.prevTool ?? '') !== prevToolLow) continue;
    if ((p.prevAction ?? '') !== prevActLow) continue;
    if (p.targets.length !== sortedTargets.length) continue;
    let targetsMatch = true;
    for (let i = 0; i < sortedTargets.length; i++) {
      if (p.targets[i] !== sortedTargets[i]) {
        targetsMatch = false;
        break;
      }
    }
    if (!targetsMatch) continue;

    if (p.hasGoalVector) {
      if (!curGoalProj || !p.goalProjection) continue;
      if (dotProjected(p.goalProjection, curGoalProj) < LEARNED_PATTERN_GOAL_MIN_COSINE) {
        continue;
      }
    }

    return p;
  }

  return null;
}

export function sanitizeLearnedPatterns(raw: unknown): LearnedWorkflowPattern[] {
  if (!Array.isArray(raw)) return [];
  const seen = new Set<string>();
  const out: LearnedWorkflowPattern[] = [];

  for (const item of raw) {
    if (!item || typeof item !== 'object') continue;
    const rec = item as Partial<LearnedWorkflowPattern>;
    if (rec.version !== 1) continue;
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
      if (
        !Array.isArray(rec.goalProjection) ||
        rec.goalProjection.length !== LEARNED_PATTERN_GOAL_DIM ||
        !rec.goalProjection.every((n) => typeof n === 'number' && Number.isFinite(n))
      ) {
        continue;
      }
      goalProjection = rec.goalProjection.slice();
    }

    const targets = Array.from(new Set(rec.targets.map((t) => t.trim().toLowerCase()).filter(Boolean))).sort();
    const prevTool = typeof rec.prevTool === 'string' && rec.prevTool.trim() ? rec.prevTool.trim().toLowerCase() : undefined;
    const prevAction = prevTool && typeof rec.prevAction === 'string' && rec.prevAction.trim() ? rec.prevAction.trim().toLowerCase() : undefined;
    const goalSummary =
      hasGoalVector && typeof rec.goalSummary === 'string' && rec.goalSummary.trim()
        ? rec.goalSummary.trim().slice(0, 120)
        : undefined;

    seen.add(rec.id);
    out.push({
      version: 1,
      id: rec.id,
      createdAt: typeof rec.createdAt === 'number' && Number.isFinite(rec.createdAt) ? rec.createdAt : Date.now(),
      sentence: rec.sentence.trim().slice(0, 280),
      matchMode: hasGoalVector ? 'semantic_workflow' : 'structural',
      toolName: rec.toolName.trim().toLowerCase(),
      displayTool: rec.displayTool.trim().slice(0, 80),
      action: rec.action.trim().toLowerCase(),
      targets,
      ...(prevTool ? { prevTool } : {}),
      ...(prevAction ? { prevAction } : {}),
      hasGoalVector,
      ...(goalSummary ? { goalSummary } : {}),
      ...(goalProjection ? { goalProjection } : {}),
    });

    if (out.length >= MAX_LEARNED_PATTERNS) break;
  }

  return out;
}
