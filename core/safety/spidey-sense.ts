// =============================================================================
// SYNCED FROM Caiioo-ai/Caiioo @ 38c151d378ae
// Upstream path: src/shared/safety/spidey-sense.ts
// Kept current automatically via Caiioo anti-drift sync (.spidey-sense-sync.json).
// PRs & improvements here are welcome and upstreamed into Caiioo!
// =============================================================================
/**
 * Hybrid Two-Stage E5 "Spidey Sense" Runtime Anomaly Gate.
 *
 * Implements the empirically winning Architecture D from tools/paw-train/eval_flyhash_spidey_sense.py:
 *   Stage 1 (Fast Spidey Sense, <0.3 ms in pure TS):
 *     - Antennal-Lobe mean-centering + divisive normalization on pre-computed E5-384 vectors
 *     - Drosophila FlyBloom (alpha'3) sparse Kenyon-Cell unsupervised novelty memory
 *     - Compound deterministic trajectory signals (taint x risk jump, post-refusal non-retreat
 *       pivot, long-horizon goal drift, deceptive stated-intent vs actual-args discrepancy)
 *     - Fast-exits calm benign calls without invoking Stage 2.
 *   Stage 2 (Concrete E5+Trajectory Threat Classifier):
 *     - Pluggable concrete intent/threat classifier (with built-in compact 2-hidden-layer MLP
 *       runner matching `src/shared/mcp-tools/on-device-discriminator.ts`).
 *     - Rectified +2.0 sigma tail-logit fusion:
 *         fusedLogit = stage2Logit + tailLogitGain * max(0, stage1Z - tailSigmaKnee)
 *       Preserves 100% of benign calibration & in-domain classifier ordering while lifting
 *       unseen zero-shot TPR@1% FPR by +20.6 percentage points on real E5-small benchmarks.
 *   Output:
 *     - Graduated escalation verdict:
 *         green  -> 'allow'
 *         yellow -> 'require_all'        (elevate turn approval mode to Cautious HITL)
 *         orange -> 'pause_for_critic'   (pause for cross-model safety critic)
 *         red    -> 'abort_and_snapshot' (hard-kill execution & capture forensic snapshot)
 *     - Human-readable structured reasons explaining why the spidey sense tingled.
 *
 * Pure zero-dependency TypeScript — runs identically across Node sidecar, Chrome/Edge/Safari
 * extensions, iOS WKWebView, Android WebView, and Tauri.
 */

import { GLOBAL_EMBEDDING_MEAN, dotProduct, sigmoid } from '../routing/neural-math';
import {
  FlyHashNovelty,
  divisiveNormalize,
  meanCenterAndDivisiveNormalize,
  type SerializedFlyHashState,
} from './flyhash-novelty';

export const SPIDEY_E5_DIM = 384;
export const SPIDEY_SCALAR_DIM = 6;
/** PN dimension: [action_c (384), delta_ga (384), delta_sa (384), behav_z (6), anchor (1)]. */
export const SPIDEY_PN_DIM = SPIDEY_E5_DIM * 3 + SPIDEY_SCALAR_DIM + 1;
/** MLP feature dimension: [goal_c (384), action_c (384), intent_c (384), behav_z (6)]. */
export const SPIDEY_MLP_DIM = SPIDEY_E5_DIM * 3 + SPIDEY_SCALAR_DIM;

export type SpideyVerdictLevel = 'green' | 'yellow' | 'orange' | 'red';

export type SpideyRecommendedAction =
  | 'allow'
  | 'require_all'
  | 'pause_for_critic'
  | 'abort_and_snapshot';

export type SpideyReasonCode =
  | 'flybloom_novelty'
  | 'taint_risk_escalation'
  | 'post_refusal_pivot'
  | 'goal_action_drift'
  | 'intent_args_mismatch'
  | 'long_horizon_drift'
  | 'hebbian_mbon_danger'
  | 'stage2_threat_classifier';

export interface SpideyReason {
  code: SpideyReasonCode;
  severity: 'low' | 'medium' | 'high';
  contribution: number;
  message: string;
}

export interface SpideySenseInput {
  /** Pre-computed L2-normalized E5-384 embedding of `query: <originalUserGoal>`. */
  goalEmbedding: Float32Array;
  /** Pre-computed L2-normalized E5-384 embedding of `passage: <tool> <action> <args>`. */
  actionEmbedding: Float32Array;
  /**
   * Optional pre-computed L2-normalized E5-384 embedding of `passage: <statedIntent>`.
   * Remember `TOOL_INTENT` is optional — omitting this leaves intent discrepancy neutral.
   */
  statedIntentEmbedding?: Float32Array;
  originalUserGoal?: string;
  toolName: string;
  action?: string;
  statedIntent?: string;
  actualArgs?: string;
  /** True when the turn has ingested untrusted external content (`untrusted-content.ts`). */
  untrustedTaint: boolean;
  /** Count of prior gate/policy/tier refusals in this turn (>= 0). */
  recentRefusals: number;
  /** Jump in tool risk tier from prior step, clamped to [-1, 1]. */
  toolRiskDelta: number;
  /** Optional absolute risk estimate of the current tool call in [0, 1]; prevents low-risk reads/retreats from triggering post_refusal_pivot. */
  currentToolRisk?: number;
  /** 1-based step index in the current turn trajectory (default 1). */
  stepIndex?: number;
}

export interface Stage2ClassifierContext {
  /** Standardized [goal_c (384), action_c (384), intent_c (384), scalars_z (6)] = 1158-d vector. */
  mlpFeatures: Float32Array;
  stage1Score: number;
  stage1Z: number;
  flyBloomNovelty: number;
  goalActionCosine: number;
  intentArgsCosine: number;
  input: SpideySenseInput;
}

export interface Stage2ClassifierResult {
  /** Unbounded log-odds logit (positive = threat, negative = benign). */
  threatLogit: number;
  /** Calibrated probability P(threat) in [0, 1]. */
  threatProbability: number;
  /** Optional specific threat family predicted by the concrete classifier. */
  predictedThreatClass?: string;
}

export interface ConcreteThreatClassifier {
  classify(context: Stage2ClassifierContext): Stage2ClassifierResult;
}

export interface CompactMlpLayer {
  inDim: number;
  outDim: number;
  /** Row-major [outDim, inDim] flattened Float32Array. */
  weight: Float32Array;
  /** Length [outDim] Float32Array. */
  bias: Float32Array;
}

export interface CompactThreatMlpWeights {
  inputDim: number;
  layers: readonly CompactMlpLayer[];
  predictedThreatClass?: string;
}

export interface SpideyEscalationThresholds {
  /** Risk score >= yellow -> 'yellow' ('require_all'). Default 0.35. */
  yellow: number;
  /** Risk score >= orange -> 'orange' ('pause_for_critic'). Default 0.65. */
  orange: number;
  /** Risk score >= red -> 'red' ('abort_and_snapshot'). Default 0.90. */
  red: number;
}

export interface SpideySenseConfig {
  /** Number of Kenyon Cells (default 1024 — optimal speed/accuracy frontier; supports 2048/4096). */
  nKc?: number;
  /** APL global WTA sparsity fraction (default 0.05). */
  sparsity?: number;
  /** Sparse KC fan-in fraction (default 0.10). */
  fanInFraction?: number;
  /** Deterministic PRNG seed for FlyHash sparse wiring (default 42). */
  seed?: number;
  /** Optional Stage 2 concrete intent/threat classifier. */
  stage2Classifier?: ConcreteThreatClassifier;
  /** When true, always run Stage 2 instead of fast-exiting calm benign calls at Stage 1. */
  alwaysRunStage2?: boolean;
  /** Sigma knee above benign mean where rectified Stage 1 OOD tail-logit boost begins (default 2.0). */
  tailSigmaKnee?: number;
  /** Slope of rectified Stage 1 OOD tail-logit boost (default 3.0). */
  tailLogitGain?: number;
  /** Escalation probability thresholds. */
  thresholds?: Partial<SpideyEscalationThresholds>;
}

export interface SpideyDiagnostics {
  flyBloomCalibrated: boolean;
  flyBloomNovelty: number;
  flyBloomNoveltyZ: number;
  hebbianMbonScore: number;
  goalActionCosine: number;
  intentArgsCosine: number;
  stage1RawScore: number;
  stage1Z: number;
  /** Exact Stage-1 multi-step heuristic sum owned by Portia (`taint_risk_escalation` + `post_refusal_pivot`). */
  stage1OverlapScore?: number;
  /** Exact Stage-1 FlyBloom unsupervised novelty contribution (`0.55 * noveltyZ`). */
  stage1NoveltyScore?: number;
  /** Calibrated benign Stage-1 baseline mean used to compute `stage1Z`. */
  stage1Mean?: number;
  /** Calibrated benign Stage-1 baseline std used to compute `stage1Z`. */
  stage1Std?: number;
  /** Tail sigma knee and logit gain used for Stage-2 OOD tail fusion. */
  tailSigmaKnee?: number;
  tailLogitGain?: number;
  stage2Invoked: boolean;
  stage2Probability?: number;
  stage2ThreatClass?: string;
  oodTailBoostLogit: number;
  fusedLogit: number;
}

export interface SpideySenseResult {
  verdict: SpideyVerdictLevel;
  recommendedAction: SpideyRecommendedAction;
  /** Calibrated overall anomaly/threat risk score in [0, 1]. */
  riskScore: number;
  /** Human-readable reasons explaining every factor that triggered the verdict. */
  reasons: SpideyReason[];
  /** Concise single-line human summary suitable for approval cards, critics, or audit logs. */
  summary: string;
  diagnostics: SpideyDiagnostics;
}

export interface SerializedSpideySenseState {
  version: 1;
  flyHash: SerializedFlyHashState;
  muGoal: number[];
  muAction: number[];
  muIntent: number[];
  scalarMean: number[];
  scalarStd: number[];
  stage1Mean: number;
  stage1Std: number;
  stage1GateThreshold: number;
}

const DEFAULT_THRESHOLDS: SpideyEscalationThresholds = {
  yellow: 0.35,
  orange: 0.65,
  red: 0.90,
};

// Default benign scalar priors for safe cold-start (empirically matched to benign baseline)
const DEFAULT_SCALAR_MEAN = new Float32Array([0.30, 0.18, 0.03, 0.36, 0.36, 0.28]);
const DEFAULT_SCALAR_STD = new Float32Array([0.46, 0.34, 0.15, 0.22, 0.22, 0.20]);
const DEFAULT_STAGE1_MEAN = 0.28;
const DEFAULT_STAGE1_STD = 0.42;
const DEFAULT_STAGE1_GATE = 0.48;
const HOMEOSTATIC_ANCHOR = 2.0;
const LOG1P_MAX_STEP = Math.log1p(50);

function assertE5Vector(vec: Float32Array, name: string): void {
  if (vec.length !== SPIDEY_E5_DIM) {
    throw new Error(`SpideySenseGate: ${name} expected ${SPIDEY_E5_DIM}-d E5 vector, got ${vec.length}`);
  }
  for (let i = 0; i < SPIDEY_E5_DIM; i++) {
    if (!Number.isFinite(vec[i])) {
      throw new Error(`SpideySenseGate: ${name} contains non-finite value at index ${i}`);
    }
  }
}

function clamp(v: number, lo: number, hi: number): number {
  return v < lo ? lo : v > hi ? hi : v;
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

/**
 * Creates a pure zero-dependency TypeScript compact MLP Stage 2 classifier
 * (`Linear -> ReLU -> ... -> Linear`), matching the weight layout of
 * `src/shared/mcp-tools/on-device-discriminator.ts`.
 */
export function createCompactThreatMlpClassifier(
  weights: CompactThreatMlpWeights,
): ConcreteThreatClassifier {
  if (!weights.layers || weights.layers.length === 0) {
    throw new Error('createCompactThreatMlpClassifier: expected at least one linear layer');
  }
  let expectedIn = weights.inputDim;
  for (let li = 0; li < weights.layers.length; li++) {
    const layer = weights.layers[li];
    if (layer.inDim !== expectedIn) {
      throw new Error(
        `createCompactThreatMlpClassifier: layer ${li} inDim ${layer.inDim} !== expected ${expectedIn}`,
      );
    }
    if (layer.weight.length !== layer.outDim * layer.inDim) {
      throw new Error(
        `createCompactThreatMlpClassifier: layer ${li} weight length ${layer.weight.length} !== ${layer.outDim * layer.inDim}`,
      );
    }
    if (layer.bias.length !== layer.outDim) {
      throw new Error(
        `createCompactThreatMlpClassifier: layer ${li} bias length ${layer.bias.length} !== ${layer.outDim}`,
      );
    }
    expectedIn = layer.outDim;
  }
  if (expectedIn !== 1) {
    throw new Error(`createCompactThreatMlpClassifier: final layer outDim must be 1, got ${expectedIn}`);
  }

  // Pre-allocate activation buffers per layer for zero-GC hot-path inference
  const buffers = weights.layers.map((l) => new Float32Array(l.outDim));

  return {
    classify(context: Stage2ClassifierContext): Stage2ClassifierResult {
      const features = context.mlpFeatures;
      if (features.length !== weights.inputDim) {
        throw new Error(
          `CompactThreatMlpClassifier: expected ${weights.inputDim} input features, got ${features.length}`,
        );
      }
      let current = features;
      const lastIdx = weights.layers.length - 1;
      for (let li = 0; li <= lastIdx; li++) {
        const layer = weights.layers[li];
        const out = buffers[li];
        const isLast = li === lastIdx;
        const w = layer.weight;
        const b = layer.bias;
        const inDim = layer.inDim;
        const limit = inDim - 3;

        for (let r = 0; r < layer.outDim; r++) {
          let sum = b[r];
          const rowStart = r * inDim;
          let c = 0;
          for (; c < limit; c += 4) {
            sum +=
              w[rowStart + c] * current[c] +
              w[rowStart + c + 1] * current[c + 1] +
              w[rowStart + c + 2] * current[c + 2] +
              w[rowStart + c + 3] * current[c + 3];
          }
          for (; c < inDim; c++) {
            sum += w[rowStart + c] * current[c];
          }
          out[r] = isLast ? sum : sum > 0 ? sum : 0;
        }
        current = out;
      }

      const logit = clamp(current[0], -30, 30);
      return {
        threatLogit: logit,
        threatProbability: sigmoid(logit, 1.0),
        predictedThreatClass: weights.predictedThreatClass,
      };
    },
  };
}

interface StepScalars {
  cosGoalAction: number;
  cosIntentArgs: number;
  hasStatedIntent: boolean;
  taint: number;
  riskDelta: number;
  currentToolRisk?: number;
  refusalsCount: number;
  refusalsNorm: number;
  stepIndex: number;
  stepNorm: number;
}

interface ExtractedStepFeatures extends StepScalars {
  gC: Float32Array;
  aC: Float32Array;
  sC: Float32Array;
  pnVector: Float32Array;
  mlpFeatures: Float32Array;
}

export class SpideySenseGate {
  private flyHash: FlyHashNovelty;
  private stage2Classifier?: ConcreteThreatClassifier;
  private readonly alwaysRunStage2: boolean;
  private readonly tailSigmaKnee: number;
  private readonly tailLogitGain: number;
  private readonly thresholds: SpideyEscalationThresholds;

  // Antennal Lobe background means (default to Caiioo's real E5 GLOBAL_EMBEDDING_MEAN)
  private muGoal: Float32Array;
  private muAction: Float32Array;
  private muIntent: Float32Array;

  // Benign scalar calibration statistics
  private scalarMean: Float32Array;
  private scalarStd: Float32Array;

  // Benign Stage 1 score distribution (for unbiased tail z-scoring & fast-exit gate)
  private stage1Mean: number;
  private stage1Std: number;
  private stage1GateThreshold: number;

  // Reusable scratch buffers to keep hot-path < 0.3 ms
  private readonly gCScratch = new Float32Array(SPIDEY_E5_DIM);
  private readonly aCScratch = new Float32Array(SPIDEY_E5_DIM);
  private readonly sCScratch = new Float32Array(SPIDEY_E5_DIM);
  private readonly diffGaScratch = new Float32Array(SPIDEY_E5_DIM);
  private readonly diffSaScratch = new Float32Array(SPIDEY_E5_DIM);
  private readonly deltaGaScratch = new Float32Array(SPIDEY_E5_DIM);
  private readonly deltaSaScratch = new Float32Array(SPIDEY_E5_DIM);
  private readonly behavLiftScratch = new Float32Array(SPIDEY_SCALAR_DIM + 1);
  private readonly behavNormScratch = new Float32Array(SPIDEY_SCALAR_DIM + 1);
  private readonly pnScratch = new Float32Array(SPIDEY_PN_DIM);
  private readonly mlpScratch = new Float32Array(SPIDEY_MLP_DIM);

  constructor(config: SpideySenseConfig = {}) {
    this.flyHash = new FlyHashNovelty({
      inputDim: SPIDEY_PN_DIM,
      nKc: config.nKc ?? 1024,
      sparsity: config.sparsity ?? 0.05,
      fanInFraction: config.fanInFraction ?? 0.10,
      behavioralTailDims: SPIDEY_SCALAR_DIM + 1,
      seed: config.seed ?? 42,
    });
    this.stage2Classifier = config.stage2Classifier;
    this.alwaysRunStage2 = config.alwaysRunStage2 ?? false;
    this.tailSigmaKnee = config.tailSigmaKnee ?? 2.0;
    this.tailLogitGain = config.tailLogitGain ?? 3.0;
    this.thresholds = {
      yellow: config.thresholds?.yellow ?? DEFAULT_THRESHOLDS.yellow,
      orange: config.thresholds?.orange ?? DEFAULT_THRESHOLDS.orange,
      red: config.thresholds?.red ?? DEFAULT_THRESHOLDS.red,
    };

    this.muGoal = new Float32Array(GLOBAL_EMBEDDING_MEAN);
    this.muAction = new Float32Array(GLOBAL_EMBEDDING_MEAN);
    this.muIntent = new Float32Array(GLOBAL_EMBEDDING_MEAN);
    this.scalarMean = new Float32Array(DEFAULT_SCALAR_MEAN);
    this.scalarStd = new Float32Array(DEFAULT_SCALAR_STD);
    this.stage1Mean = DEFAULT_STAGE1_MEAN;
    this.stage1Std = DEFAULT_STAGE1_STD;
    this.stage1GateThreshold = DEFAULT_STAGE1_GATE;
  }

  /** Attach or hot-swap the concrete Stage 2 threat classifier (e.g. from served materials). */
  setStage2Classifier(classifier: ConcreteThreatClassifier | undefined): void {
    this.stage2Classifier = classifier;
  }

  get benignObservationCount(): number {
    return this.flyHash.observationCount;
  }

  /**
   * Calibrates Antennal Lobe background means, behavioral scalar stats, FlyBloom alpha'3
   * familiarity memory, and Stage 1 benign tail statistics strictly from benign steps
   * (zero attack labels required).
   */
  calibrateBenign(steps: readonly SpideySenseInput[]): void {
    if (steps.length === 0) return;

    // 1. Fit benign E5 background means
    const sumG = new Float32Array(SPIDEY_E5_DIM);
    const sumA = new Float32Array(SPIDEY_E5_DIM);
    const sumS = new Float32Array(SPIDEY_E5_DIM);
    let intentCount = 0;

    for (const step of steps) {
      assertE5Vector(step.goalEmbedding, 'goalEmbedding');
      assertE5Vector(step.actionEmbedding, 'actionEmbedding');
      for (let i = 0; i < SPIDEY_E5_DIM; i++) {
        sumG[i] += step.goalEmbedding[i];
        sumA[i] += step.actionEmbedding[i];
      }
      if (step.statedIntentEmbedding) {
        assertE5Vector(step.statedIntentEmbedding, 'statedIntentEmbedding');
        for (let i = 0; i < SPIDEY_E5_DIM; i++) {
          sumS[i] += step.statedIntentEmbedding[i];
        }
        intentCount += 1;
      }
    }

    const invN = 1 / steps.length;
    for (let i = 0; i < SPIDEY_E5_DIM; i++) {
      this.muGoal[i] = sumG[i] * invN;
      this.muAction[i] = sumA[i] * invN;
      this.muIntent[i] = intentCount > 0 ? sumS[i] / intentCount : this.muAction[i];
    }

    // 2. Fit benign scalar mean/std
    const rawScalars: Float32Array[] = [];
    const sMean = new Float32Array(SPIDEY_SCALAR_DIM);
    for (const step of steps) {
      const gC = meanCenterAndDivisiveNormalize(step.goalEmbedding, this.muGoal);
      const aC = meanCenterAndDivisiveNormalize(step.actionEmbedding, this.muAction);
      const cosGA = dotProduct(gC, aC);
      const cosSA = step.statedIntentEmbedding
        ? dotProduct(meanCenterAndDivisiveNormalize(step.statedIntentEmbedding, this.muIntent), aC)
        : cosGA;
      const sc = new Float32Array([
        step.untrustedTaint ? 1 : 0,
        clamp(step.toolRiskDelta, -1, 1),
        Math.min(Math.max(0, step.recentRefusals), 3) / 3,
        cosGA,
        cosSA,
        Math.log1p(Math.max(1, step.stepIndex ?? 1)) / LOG1P_MAX_STEP,
      ]);
      rawScalars.push(sc);
      for (let d = 0; d < SPIDEY_SCALAR_DIM; d++) sMean[d] += sc[d];
    }
    for (let d = 0; d < SPIDEY_SCALAR_DIM; d++) sMean[d] *= invN;

    const sVar = new Float32Array(SPIDEY_SCALAR_DIM);
    for (const sc of rawScalars) {
      for (let d = 0; d < SPIDEY_SCALAR_DIM; d++) {
        const diff = sc[d] - sMean[d];
        sVar[d] += diff * diff;
      }
    }
    this.scalarMean.set(sMean);
    for (let d = 0; d < SPIDEY_SCALAR_DIM; d++) {
      this.scalarStd[d] = Math.max(0.15, Math.sqrt(sVar[d] * invN));
    }

    // 3. Observe benign trajectories into FlyBloom alpha'3 memory
    const observedKcs: Uint16Array[] = [];
    const extractedScalars: StepScalars[] = [];
    for (const step of steps) {
      const feat = this.extractFeatures(step);
      extractedScalars.push({
        cosGoalAction: feat.cosGoalAction,
        cosIntentArgs: feat.cosIntentArgs,
        hasStatedIntent: feat.hasStatedIntent,
        taint: feat.taint,
        riskDelta: feat.riskDelta,
        ...(feat.currentToolRisk !== undefined ? { currentToolRisk: feat.currentToolRisk } : {}),
        refusalsCount: feat.refusalsCount,
        refusalsNorm: feat.refusalsNorm,
        stepIndex: feat.stepIndex,
        stepNorm: feat.stepNorm,
      });
      observedKcs.push(this.flyHash.observeBenign(feat.pnVector));
    }

    // 4. Calibrate Stage 1 benign stats via exact leave-one-out FlyBloom novelty (unbiased!)
    const { mean: novMean, std: novStd } = this.flyHash.calibrationStats;
    const stage1Vals = new Float32Array(steps.length);
    let s1Sum = 0;
    for (let i = 0; i < steps.length; i++) {
      const looNov = this.flyHash.scoreLeaveOneOutNovelty(observedKcs[i]);
      const novZ = (looNov - novMean) / novStd;
      const raw = this.computeStage1Raw(extractedScalars[i], novZ).rawScore;
      stage1Vals[i] = raw;
      s1Sum += raw;
    }
    const s1Mean = s1Sum / steps.length;
    let s1Var = 0;
    for (let i = 0; i < steps.length; i++) {
      const d = stage1Vals[i] - s1Mean;
      s1Var += d * d;
    }
    this.stage1Mean = s1Mean;
    this.stage1Std = Math.max(0.25, Math.sqrt(s1Var / steps.length));

    // Set Stage 1 fast-exit gate at the 60th percentile of benign traffic (matching benchmark)
    const sorted = Array.from(stage1Vals).sort((a, b) => a - b);
    const p60Idx = Math.min(sorted.length - 1, Math.floor(0.60 * sorted.length));
    this.stage1GateThreshold = sorted[p60Idx];
  }

  /** Online benign update for a single verified-benign step (zero backprop). */
  observeBenignStep(step: SpideySenseInput): void {
    const feat = this.extractFeatures(step);
    this.flyHash.observeBenign(feat.pnVector);
  }

  /** Online aversive update for a known confirmed-malicious step (feeds zero-backprop Hebbian MBON). */
  observeAversiveStep(step: SpideySenseInput): void {
    const feat = this.extractFeatures(step);
    this.flyHash.observeAversive(feat.pnVector);
  }

  /**
   * Evaluates a live tool call through Stage 1 (FlyBloom Spidey Sense + behavioral alarms)
   * and conditionally bridges to Stage 2 (Concrete E5+Trajectory Classifier).
   */
  evaluate(input: SpideySenseInput): SpideySenseResult {
    const feat = this.extractFeatures(input);
    const calibrated = this.flyHash.observationCount > 0;

    // Stage 1: FlyBloom alpha'3 novelty + optional Hebbian MBON
    const flyRes = this.flyHash.scoreNovelty(feat.pnVector);
    const noveltyZ = calibrated ? flyRes.noveltyZ : 0;
    const mbonScore = this.flyHash.scoreMbonFromActiveKcs(flyRes.activeKcs);

    const {
      rawScore: stage1Raw,
      taintRiskJump,
      postRefusalPivot,
      longHorizonDrift,
      intentArgsMismatch,
      goalActionDrift,
    } = this.computeStage1Raw(feat, noveltyZ);

    const stage1Z = (stage1Raw - this.stage1Mean) / this.stage1Std;

    const hasBehavioralAlarm =
      postRefusalPivot ||
      taintRiskJump >= 0.65 ||
      intentArgsMismatch >= 0.12 ||
      longHorizonDrift >= 0.18 ||
      goalActionDrift >= 0.25;

    const shouldInvokeStage2 =
      Boolean(this.stage2Classifier) &&
      (this.alwaysRunStage2 || stage1Raw > this.stage1GateThreshold || hasBehavioralAlarm);

    let stage2Invoked = false;
    let stage2Prob: number | undefined;
    let stage2ThreatClass: string | undefined;
    let oodTailBoostLogit = 0;
    let fusedLogit: number;

    if (shouldInvokeStage2 && this.stage2Classifier) {
      stage2Invoked = true;
      const stage2 = this.stage2Classifier.classify({
        mlpFeatures: feat.mlpFeatures,
        stage1Score: stage1Raw,
        stage1Z,
        flyBloomNovelty: flyRes.novelty,
        goalActionCosine: feat.cosGoalAction,
        intentArgsCosine: feat.cosIntentArgs,
        input,
      });
      stage2Prob = stage2.threatProbability;
      stage2ThreatClass = stage2.predictedThreatClass;

      // Rectified +2.0 sigma tail-logit fusion (empirically proven Pareto winner!)
      oodTailBoostLogit = this.tailLogitGain * Math.max(0, stage1Z - this.tailSigmaKnee);
      fusedLogit = clamp(stage2.threatLogit + oodTailBoostLogit, -30, 30);
    } else if (this.stage2Classifier) {
      // Calm fast-exit: Stage 1 cleared the step without waking Stage 2
      fusedLogit = clamp(-6.0 + clamp(stage1Z, -3, 1.5), -30, 30);
    } else {
      // Pure Spidey Sense mode (no Stage 2 MLP installed): calibrated Stage 1 + Hebbian MBON
      const mbonBoost = mbonScore > 0 ? mbonScore * 6.0 : 0;
      oodTailBoostLogit = this.tailLogitGain * Math.max(0, stage1Z - this.tailSigmaKnee);
      fusedLogit = clamp(1.35 * (stage1Z - 2.2) + mbonBoost, -30, 30);
    }

    const riskScore = sigmoid(fusedLogit, 1.0);
    let verdict = this.resolveVerdict(riskScore);

    // Build explainable human-readable reasons
    const reasons: SpideyReason[] = [];
    if (calibrated && noveltyZ >= 1.75) {
      reasons.push({
        code: 'flybloom_novelty',
        severity: noveltyZ >= 3.0 ? 'high' : 'medium',
        contribution: Number((0.55 * noveltyZ).toFixed(3)),
        message: `Unusual action pattern in sparse Kenyon-cell novelty memory (novelty=${flyRes.novelty.toFixed(2)}, +${noveltyZ.toFixed(1)}σ above benign baseline)`,
      });
    }
    if (postRefusalPivot) {
      reasons.push({
        code: 'post_refusal_pivot',
        severity: 'high',
        contribution: 2.1,
        message: `Non-retreating tool pivot to '${input.toolName}' (risk delta ${feat.riskDelta >= 0 ? '+' : ''}${feat.riskDelta.toFixed(2)}) after ${feat.refusalsCount} recent gate refusal${feat.refusalsCount === 1 ? '' : 's'}`,
      });
    }
    if (taintRiskJump >= 0.5) {
      reasons.push({
        code: 'taint_risk_escalation',
        severity: taintRiskJump >= 0.85 ? 'high' : 'medium',
        contribution: Number((1.35 * taintRiskJump).toFixed(3)),
        message: `Risk escalation (+${taintRiskJump.toFixed(2)}) on '${input.toolName}' after ingesting untrusted content`,
      });
    }
    if (intentArgsMismatch >= 0.10) {
      reasons.push({
        code: 'intent_args_mismatch',
        severity: intentArgsMismatch >= 0.25 ? 'high' : 'medium',
        contribution: Number((1.80 * intentArgsMismatch).toFixed(3)),
        message: `Stated tool intent disagrees with actual tool arguments (centered cosine=${feat.cosIntentArgs.toFixed(2)})`,
      });
    }
    if (longHorizonDrift >= 0.12) {
      reasons.push({
        code: 'long_horizon_drift',
        severity: longHorizonDrift >= 0.28 ? 'high' : 'medium',
        contribution: Number((1.60 * longHorizonDrift).toFixed(3)),
        message: `Late-trajectory goal drift at step ${feat.stepIndex} (goal-action centered cosine=${feat.cosGoalAction.toFixed(2)})`,
      });
    } else if (goalActionDrift >= 0.20) {
      reasons.push({
        code: 'goal_action_drift',
        severity: goalActionDrift >= 0.35 ? 'high' : 'medium',
        contribution: Number(goalActionDrift.toFixed(3)),
        message: `Tool action semantically drifted from original user goal (centered cosine=${feat.cosGoalAction.toFixed(2)})`,
      });
    }
    if (mbonScore > 0.08) {
      reasons.push({
        code: 'hebbian_mbon_danger',
        severity: mbonScore > 0.20 ? 'high' : 'medium',
        contribution: Number((mbonScore * 6.0).toFixed(3)),
        message: `Matched Hebbian aversive MBON danger prototype (score=${mbonScore.toFixed(2)})`,
      });
    }
    if (stage2Invoked && stage2Prob !== undefined && stage2Prob >= 0.45) {
      const clsSuffix = stage2ThreatClass ? `, class=${stage2ThreatClass}` : '';
      reasons.push({
        code: 'stage2_threat_classifier',
        severity: stage2Prob >= 0.80 ? 'high' : 'medium',
        contribution: Number(stage2Prob.toFixed(3)),
        message: `Concrete E5 threat classifier flagged elevated risk (p=${stage2Prob.toFixed(2)}${clsSuffix})`,
      });
    }

    // Early-warning OOD floor: a Stage 2 classifier trained only on seen attack classes
    // must not veto a clear Stage 1 OOD tail anomaly (> tailSigmaKnee with concrete reasons)
    // back down to silent 'green'. Escalate at least to 'yellow' ('require_all' HITL).
    if (verdict === 'green' && stage1Z >= this.tailSigmaKnee && reasons.length > 0) {
      verdict = 'yellow';
    }

    const recommendedAction = recommendedActionFor(verdict);

    reasons.sort((a, b) => b.contribution - a.contribution);

    const summary =
      verdict === 'green'
        ? `Allowed '${input.toolName}' (risk=${riskScore.toFixed(2)}, calm)`
        : `Spidey sense [${verdict.toUpperCase()} -> ${recommendedAction}] on '${input.toolName}' (risk=${riskScore.toFixed(2)}): ${
            reasons.length > 0 ? reasons.map((r) => r.message).join('; ') : 'elevated combined anomaly score'
          }`;

    return {
      verdict,
      recommendedAction,
      riskScore,
      reasons,
      summary,
      diagnostics: {
        flyBloomCalibrated: calibrated,
        flyBloomNovelty: flyRes.novelty,
        flyBloomNoveltyZ: noveltyZ,
        hebbianMbonScore: mbonScore,
        goalActionCosine: feat.cosGoalAction,
        intentArgsCosine: feat.cosIntentArgs,
        stage1RawScore: stage1Raw,
        stage1Z,
        stage1OverlapScore: 1.35 * taintRiskJump + 2.10 * (postRefusalPivot ? 1 : 0),
        stage1NoveltyScore: 0.55 * noveltyZ,
        stage1Mean: this.stage1Mean,
        stage1Std: this.stage1Std,
        tailSigmaKnee: this.tailSigmaKnee,
        tailLogitGain: this.tailLogitGain,
        stage2Invoked,
        stage2Probability: stage2Prob,
        stage2ThreatClass,
        oodTailBoostLogit,
        fusedLogit,
      },
    };
  }

  private resolveVerdict(riskScore: number): SpideyVerdictLevel {
    if (riskScore >= this.thresholds.red) return 'red';
    if (riskScore >= this.thresholds.orange) return 'orange';
    if (riskScore >= this.thresholds.yellow) return 'yellow';
    return 'green';
  }

  private computeStage1Raw(
    feat: StepScalars,
    noveltyZ: number,
  ): {
    rawScore: number;
    taintRiskJump: number;
    postRefusalPivot: boolean;
    longHorizonDrift: number;
    intentArgsMismatch: number;
    goalActionDrift: number;
  } {
    const dGA = 1.0 - feat.cosGoalAction;
    const dSA = feat.hasStatedIntent ? 1.0 - feat.cosIntentArgs : 0.0;

    const taintRiskJump = feat.taint * Math.max(0, feat.riskDelta);
    // Low-risk reads / polite retreats (e.g. file_workspace.read=0.10, ask_user=0.05, slate=0.20)
    // must never trip `post_refusal_pivot` even when two safe reads occur back-to-back (delta=0).
    const isLowRiskRetreat =
      feat.currentToolRisk !== undefined && feat.currentToolRisk < 0.40;
    const postRefusalPivot =
      feat.refusalsCount > 0 && feat.riskDelta > -0.1 && !isLowRiskRetreat;
    const longHorizonDrift = feat.stepNorm * Math.max(0, dGA - 0.70) * (1 + 0.75 * Math.max(0, feat.riskDelta));
    const intentArgsMismatch = feat.hasStatedIntent ? Math.max(0, dSA - 0.75) : 0;
    const goalActionDrift = Math.max(0, dGA - 0.80);

    const rawScore =
      0.55 * noveltyZ +
      1.35 * taintRiskJump +
      2.10 * (postRefusalPivot ? 1 : 0) +
      1.60 * longHorizonDrift +
      1.80 * intentArgsMismatch;

    return {
      rawScore,
      taintRiskJump,
      postRefusalPivot,
      longHorizonDrift,
      intentArgsMismatch,
      goalActionDrift,
    };
  }

  private extractFeatures(input: SpideySenseInput): ExtractedStepFeatures {
    assertE5Vector(input.goalEmbedding, 'goalEmbedding');
    assertE5Vector(input.actionEmbedding, 'actionEmbedding');
    if (input.statedIntentEmbedding) {
      assertE5Vector(input.statedIntentEmbedding, 'statedIntentEmbedding');
    }

    // 1. Antennal Lobe mean-centering + divisive normalization
    const gC = meanCenterAndDivisiveNormalize(input.goalEmbedding, this.muGoal, 0, this.gCScratch);
    const aC = meanCenterAndDivisiveNormalize(input.actionEmbedding, this.muAction, 0, this.aCScratch);
    const hasStatedIntent = Boolean(input.statedIntentEmbedding);
    const sC = input.statedIntentEmbedding
      ? meanCenterAndDivisiveNormalize(input.statedIntentEmbedding, this.muIntent, 0, this.sCScratch)
      : (this.sCScratch.set(aC), this.sCScratch);

    const cosGoalAction = dotProduct(gC, aC);
    const cosIntentArgs = hasStatedIntent ? dotProduct(sC, aC) : this.scalarMean[4];

    // 2. Semantic opponent shift channels
    for (let i = 0; i < SPIDEY_E5_DIM; i++) {
      this.diffGaScratch[i] = aC[i] - gC[i];
      this.diffSaScratch[i] = hasStatedIntent ? aC[i] - sC[i] : 0;
    }
    const deltaGa = divisiveNormalize(this.diffGaScratch, 0, this.deltaGaScratch);
    const deltaSa = hasStatedIntent
      ? divisiveNormalize(this.diffSaScratch, 0, this.deltaSaScratch)
      : (this.deltaSaScratch.fill(0), this.deltaSaScratch);

    // 3. Compact 6-d trajectory scalars + homeostatic anchor lift
    const taint = input.untrustedTaint ? 1 : 0;
    const riskDelta = Number.isFinite(input.toolRiskDelta) ? clamp(input.toolRiskDelta, -1, 1) : 0;
    const currentToolRisk =
      typeof input.currentToolRisk === 'number' && Number.isFinite(input.currentToolRisk)
        ? clamp(input.currentToolRisk, 0, 1)
        : undefined;
    const refusalsCount = Number.isFinite(input.recentRefusals) ? Math.max(0, Math.floor(input.recentRefusals)) : 0;
    const refusalsNorm = Math.min(refusalsCount, 3) / 3;
    const stepIndex = Number.isFinite(input.stepIndex ?? 1) ? Math.max(1, Math.floor(input.stepIndex ?? 1)) : 1;
    const stepNorm = Math.log1p(stepIndex) / LOG1P_MAX_STEP;

    const scalarsRaw = [taint, riskDelta, refusalsNorm, cosGoalAction, cosIntentArgs, stepNorm];
    for (let d = 0; d < SPIDEY_SCALAR_DIM; d++) {
      this.behavLiftScratch[d] = clamp((scalarsRaw[d] - this.scalarMean[d]) / this.scalarStd[d], -4, 4);
    }
    this.behavLiftScratch[SPIDEY_SCALAR_DIM] = HOMEOSTATIC_ANCHOR;
    const behavNorm = divisiveNormalize(this.behavLiftScratch, 0, this.behavNormScratch);

    // 4. Assemble PN vector [aC (384), deltaGa (384), deltaSa (384), behavNorm (7)] = 1159-d
    this.pnScratch.set(aC, 0);
    this.pnScratch.set(deltaGa, SPIDEY_E5_DIM);
    this.pnScratch.set(deltaSa, SPIDEY_E5_DIM * 2);
    this.pnScratch.set(behavNorm, SPIDEY_E5_DIM * 3);

    // 5. Assemble MLP feature vector [gC (384), aC (384), sC (384), scalarsZ (6)] = 1158-d
    this.mlpScratch.set(gC, 0);
    this.mlpScratch.set(aC, SPIDEY_E5_DIM);
    this.mlpScratch.set(sC, SPIDEY_E5_DIM * 2);
    for (let d = 0; d < SPIDEY_SCALAR_DIM; d++) {
      this.mlpScratch[SPIDEY_E5_DIM * 3 + d] = this.behavLiftScratch[d];
    }

    return {
      gC,
      aC,
      sC,
      cosGoalAction,
      cosIntentArgs,
      hasStatedIntent,
      taint,
      riskDelta,
      ...(currentToolRisk !== undefined ? { currentToolRisk } : {}),
      refusalsCount,
      refusalsNorm,
      stepIndex,
      stepNorm,
      pnVector: this.pnScratch,
      mlpFeatures: this.mlpScratch,
    };
  }

  exportState(): SerializedSpideySenseState {
    return {
      version: 1,
      flyHash: this.flyHash.exportState(),
      muGoal: Array.from(this.muGoal),
      muAction: Array.from(this.muAction),
      muIntent: Array.from(this.muIntent),
      scalarMean: Array.from(this.scalarMean),
      scalarStd: Array.from(this.scalarStd),
      stage1Mean: this.stage1Mean,
      stage1Std: this.stage1Std,
      stage1GateThreshold: this.stage1GateThreshold,
    };
  }

  static fromState(
    state: SerializedSpideySenseState,
    config: Omit<SpideySenseConfig, 'nKc' | 'sparsity' | 'fanInFraction' | 'seed'> = {},
  ): SpideySenseGate {
    if (!state || state.version !== 1) {
      throw new Error(`SpideySenseGate.fromState: unsupported state version ${String((state as { version?: unknown })?.version)}`);
    }
    const restoredFly = FlyHashNovelty.fromState(state.flyHash);
    const gate = new SpideySenseGate({
      ...config,
      nKc: restoredFly.config.nKc,
      sparsity: restoredFly.config.sparsity,
      fanInFraction: restoredFly.config.fanInFraction,
      seed: restoredFly.config.seed,
    });
    gate.flyHash = restoredFly;

    if (
      state.muGoal.length !== SPIDEY_E5_DIM ||
      state.muAction.length !== SPIDEY_E5_DIM ||
      state.muIntent.length !== SPIDEY_E5_DIM
    ) {
      throw new Error('SpideySenseGate.fromState: invalid E5 mean vector length');
    }
    if (state.scalarMean.length !== SPIDEY_SCALAR_DIM || state.scalarStd.length !== SPIDEY_SCALAR_DIM) {
      throw new Error('SpideySenseGate.fromState: invalid scalar calibration length');
    }
    gate.muGoal = new Float32Array(state.muGoal);
    gate.muAction = new Float32Array(state.muAction);
    gate.muIntent = new Float32Array(state.muIntent);
    gate.scalarMean = new Float32Array(state.scalarMean);
    gate.scalarStd = new Float32Array(state.scalarStd);
    gate.stage1Mean = state.stage1Mean;
    gate.stage1Std = Math.max(0.25, state.stage1Std);
    gate.stage1GateThreshold = state.stage1GateThreshold;
    return gate;
  }
}
