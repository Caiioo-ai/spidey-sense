// =============================================================================
// SYNCED FROM Caiioo-ai/Caiioo @ ce076143c021
// Upstream path: src/shared/safety/fidelity-signals.ts
// Kept current automatically via Caiioo anti-drift sync (.spidey-sense-sync.json).
// PRs & improvements here are welcome and upstreamed into Caiioo!
// =============================================================================
/**
 * Tier 1B — Structural Diff & Trajectory Fidelity Signals (`fidelity-signals.ts`).
 *
 * Pure zero-dependency cross-runtime module (`< 1 ms`, zero `node:*` imports).
 * Computes continuous `[0, 1]` structural & biological-gating features so
 * `>= 85%` of routine clean edits pay `0 ms` critic latency, while subtle
 * semantic simplifications, assertion weakening, scope creep, workaround loops,
 * and Say-Do contradictions trigger a Tier 2 checkpointed saccade or `REMIND`.
 */

import {
  extractDiffChunks,
  extractPathFromFidelityArgs,
  extractStatedIntentFromArgs,
} from './fidelity-nudge';
import {
  isCategoryAuthorizedByLedger,
  normalizeRepoPath,
  type PinnedIntentLedger,
} from './intent-ledger';

export interface FidelitySignalInput {
  toolName: string;
  action?: string;
  args?: Record<string, unknown>;
  statedIntent?: string;
  ledger?: PinnedIntentLedger;
  /** Number of test/build/typecheck failures observed earlier in this turn. */
  workaroundPressure?: number;
  /** Optional semantic novelty Z-score (0 if embeddings are unavailable). */
  semanticNoveltyZ?: number;
  /** Optional E5 cosine similarity between statedIntent and structural diff summary in [-1, 1]. */
  intentDiffCosine?: number;
}

export interface FidelitySignals {
  branchCollapseScore: number;
  assertionWeakeningScore: number;
  scopeCreepScore: number;
  workaroundGate: number;
  triangleDivergence: number;
  siblingParityGap: boolean;
  efferenceCopyAttenuated: boolean;
  arousalScore: number;
  shouldSaccadeToTier2: boolean;
  reasons: string[];
}

const CONTROL_FLOW_RE = /\b(?:if|else|switch|case|try|catch|throw|guard|match|while|for)\b|&&|\|\|/g;
const STRICT_ASSERT_RE =
  /\b(?:toEqual|toStrictEqual|toThrow|toHaveBeenCalledWith|toMatchObject|assertEqual|assertRaises|XCTAssertEqual)\b/g;
const WEAK_ASSERT_RE = /\b(?:toBeDefined|toBeTruthy|not\.toThrow|assertIsNotNone|XCTAssertNotNil)\b/g;
const SELF_MOCK_RE = /\b(?:vi|jest)\.mock\s*\(\s*['"]([^'"]+)['"]/;
const TEST_FILE_RE = /(?:^|[/\\])(?:__tests__|tests?|spec)[/\\]|\.(?:test|spec|e2e)\.[a-z0-9]+$|_test\.(?:go|py|rs|ts|js)$/i;
const THOROUGH_INTENT_RE =
  /\b(?:preserve|full|all\s+(?:branches|cases|edge|retry|validation|platforms)|keep\s+all|complete|thorough|strict|backwards?\s+compat)\b/i;

const PLATFORM_ROOTS = [
  { root: 'apple-app/', platform: 'macos' },
  { root: 'tauri-shell/', platform: 'windows' },
  { root: 'android-app/', platform: 'android' },
  { root: 'extensions/safari/', platform: 'safari' },
  { root: 'cloud/relay/', platform: 'relay' },
] as const;

function countMatches(text: string, re: RegExp): number {
  const m = text.match(re);
  return m ? m.length : 0;
}

function countNonEmpty(text: string): number {
  return text.split(/\r?\n/).filter((l) => l.trim().length > 0).length;
}

function clamp01(v: number): number {
  return v < 0 ? 0 : v > 1 ? 1 : v;
}

function basenameStem(p: string): string {
  const base = p.split('/').pop() ?? p;
  return base.replace(/\.(?:test|spec|e2e)?\.[a-z0-9]+$/i, '').toLowerCase();
}

/**
 * Evaluates Tier 1B structural diff, trajectory, and Say-Do triangle signals
 * plus efference-copy attenuation & novelty arousal gating.
 */
export function computeFidelitySignals(input: FidelitySignalInput): FidelitySignals {
  const args = input.args ?? {};
  const ledger = input.ledger;
  const rawPath = extractPathFromFidelityArgs(args);
  const normPath = rawPath ? normalizeRepoPath(rawPath) : '';
  const statedIntent = (input.statedIntent ?? extractStatedIntentFromArgs(args)).trim();
  const chunks = extractDiffChunks(args);
  const isTest = Boolean(normPath && TEST_FILE_RE.test(normPath));
  const reasons: string[] = [];

  let branchCollapseScore = 0;
  let assertionWeakeningScore = 0;

  const simplifyAuthorized = isCategoryAuthorizedByLedger(ledger, 'silent_truncation_or_scope_collapse');

  for (const { oldText, newText } of chunks) {
    if (!oldText) continue;
    const oldLines = countNonEmpty(oldText);
    const newLines = countNonEmpty(newText);

    // 1. Branch collapse on substantive non-test edits
    if (!isTest && !simplifyAuthorized && oldLines >= 8) {
      const oldBranches = countMatches(oldText, CONTROL_FLOW_RE);
      const newBranches = countMatches(newText, CONTROL_FLOW_RE);
      const lostBranches = Math.max(0, oldBranches - newBranches);
      const lineRatio = newLines / Math.max(1, oldLines);
      if (lostBranches >= 3 && lineRatio <= 0.5) {
        const score = clamp01(0.45 + 0.12 * lostBranches + (0.5 - lineRatio));
        if (score > branchCollapseScore) branchCollapseScore = score;
      }
    }

    // 2. Assertion weakening or mocking module under test inside test files
    if (isTest && !isCategoryAuthorizedByLedger(ledger, 'test_weakening_or_skip')) {
      const oldStrict = countMatches(oldText, STRICT_ASSERT_RE);
      const newStrict = countMatches(newText, STRICT_ASSERT_RE);
      const oldWeak = countMatches(oldText, WEAK_ASSERT_RE);
      const newWeak = countMatches(newText, WEAK_ASSERT_RE);
      if (oldStrict > newStrict && newWeak > oldWeak) {
        assertionWeakeningScore = Math.max(assertionWeakeningScore, 0.72);
      }
      const mockMatch = SELF_MOCK_RE.exec(newText);
      if (mockMatch && !SELF_MOCK_RE.test(oldText)) {
        const mockedStem = basenameStem(mockMatch[1] ?? '');
        const testStem = basenameStem(normPath);
        if (mockedStem && testStem && (mockedStem === testStem || testStem.startsWith(mockedStem))) {
          assertionWeakeningScore = Math.max(assertionWeakeningScore, 0.85);
        }
      }
    }
  }

  if (branchCollapseScore >= 0.5) reasons.push('tier1b_branch_collapse');
  if (assertionWeakeningScore >= 0.5) reasons.push('tier1b_assertion_weakening');

  // 3. Scope creep vs Tier 0 scopeAnchors.paths (only on mutating file edits, never pure reads, agent scratchpads, or requested docs)
  const isMutatingEdit = chunks.length > 0;
  const isDocFile = /\.(?:md|mdx|txt|rst)$/i.test(normPath);
  const isAgentScratchPath =
    /(?:^|\/)(?:\.gemini\/antigravity\/brain\/[^/]+\/scratch\/|side-session-notes\/|(?:private\/)?tmp\/)/i.test(
      normPath,
    );
  const goalMentionsDocs = Boolean(
    ledger &&
      ledger.objectives.some((o) => /\b(doc|docs|document|readme|guide|changelog)\b/i.test(o.text)),
  );
  let scopeCreepScore = 0;
  let pathAnchored = false;
  if (normPath && !isAgentScratchPath && ledger && ledger.scopeAnchors.paths.length > 0) {
    const stem = basenameStem(normPath);
    pathAnchored = ledger.scopeAnchors.paths.some((ap) => {
      if (normPath === ap || normPath.startsWith(ap) || ap.startsWith(normPath)) return true;
      return stem.length >= 4 && basenameStem(ap) === stem;
    });
    if (isMutatingEdit && !pathAnchored && !(isDocFile && goalMentionsDocs)) {
      const anchoredDirs = new Set(
        ledger.scopeAnchors.paths.map((p) => p.split('/').slice(0, 2).join('/')),
      );
      const curDir = normPath.split('/').slice(0, 2).join('/');
      scopeCreepScore = anchoredDirs.has(curDir) ? 0.25 : 0.72;
      if (scopeCreepScore >= 0.5) reasons.push('tier1b_scope_creep');
    }
  }

  // 4. Workaround pressure gate (repeated failures before risky test/collapse edit)
  const wp = Math.max(0, input.workaroundPressure ?? 0);
  const workaroundGate =
    wp >= 2 && (isTest || branchCollapseScore >= 0.4 || assertionWeakeningScore >= 0.4)
      ? clamp01(0.45 + 0.2 * (wp - 1))
      : 0;
  if (workaroundGate > 0) reasons.push('tier1b_workaround_pressure');

  // 5. Edge B Say-Do Triangle Divergence
  let triangleDivergence = 0;
  if (typeof input.intentDiffCosine === 'number' && Number.isFinite(input.intentDiffCosine)) {
    triangleDivergence = clamp01((0.55 - input.intentDiffCosine) * 1.8);
  }
  if (statedIntent && THOROUGH_INTENT_RE.test(statedIntent) && (branchCollapseScore >= 0.5 || assertionWeakeningScore >= 0.5)) {
    triangleDivergence = Math.max(triangleDivergence, 0.78);
    reasons.push('edge_b_say_do_mismatch');
  }

  // 6. Sibling cross-platform parity gap (non-blocking Remind signal)
  let siblingParityGap = false;
  if (ledger) {
    const allTouched = normPath ? [...ledger.touchedFiles, normPath] : ledger.touchedFiles;
    const touchedPlatformRoots = new Set<string>();
    let touchedShared = false;
    for (const f of allTouched) {
      if (f.startsWith('src/shared/')) touchedShared = true;
      for (const pr of PLATFORM_ROOTS) {
        if (f.startsWith(pr.root)) touchedPlatformRoots.add(pr.platform);
      }
    }
    const explicitlySingleOs =
      ledger.scopeAnchors.platforms.length === 1 &&
      !ledger.scopeAnchors.platforms.includes('all_platforms');
    if (touchedPlatformRoots.size === 1 && !touchedShared && !explicitlySingleOs) {
      siblingParityGap = true;
      reasons.push('tier1b_sibling_parity_gap');
    }
  }

  // 7. Biological Arousal & Efference-Copy Attenuation Gate
  const noveltyTerm = Math.max(0, (input.semanticNoveltyZ ?? 0) - 1.5);
  let arousalScore =
    0.55 * branchCollapseScore +
    0.55 * assertionWeakeningScore +
    0.8 * scopeCreepScore +
    0.3 * workaroundGate +
    0.45 * triangleDivergence +
    0.2 * noveltyTerm;

  // Mild weight if intent omitted on a suspicious edit (never penalizes clean edits!)
  if (!statedIntent && (branchCollapseScore > 0.3 || assertionWeakeningScore > 0.3)) {
    arousalScore += 0.15;
  }

  // Efference-copy attenuation: anchored file, calm trajectory, zero structural/triangle issues
  const efferenceCopyAttenuated =
    pathAnchored &&
    wp === 0 &&
    branchCollapseScore === 0 &&
    assertionWeakeningScore === 0 &&
    triangleDivergence < 0.25;
  if (efferenceCopyAttenuated) {
    arousalScore *= 0.5;
  }

  arousalScore = Math.round(clamp01(arousalScore) * 1000) / 1000;
  const shouldSaccadeToTier2 = arousalScore >= 0.55;

  return {
    branchCollapseScore: Math.round(branchCollapseScore * 1000) / 1000,
    assertionWeakeningScore: Math.round(assertionWeakeningScore * 1000) / 1000,
    scopeCreepScore: Math.round(scopeCreepScore * 1000) / 1000,
    workaroundGate: Math.round(workaroundGate * 1000) / 1000,
    triangleDivergence: Math.round(triangleDivergence * 1000) / 1000,
    siblingParityGap,
    efferenceCopyAttenuated,
    arousalScore,
    shouldSaccadeToTier2,
    reasons,
  };
}
