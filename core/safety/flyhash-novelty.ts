// =============================================================================
// SYNCED FROM Caiioo-ai/Caiioo @ a30391a209e3
// Upstream path: src/shared/safety/flyhash-novelty.ts
// Kept current automatically via Caiioo anti-drift sync (.spidey-sense-sync.json).
// PRs & improvements here are welcome and upstreamed into Caiioo!
// =============================================================================
/**
 * Drosophila Antennal-Lobe -> Kenyon-Cell -> MBON (FlyHash / FlyBloom)
 * Pure zero-dependency TypeScript implementation (Dasgupta et al., Science 2017 & PNAS 2018).
 *
 * Works identically across every Caiioo runtime (Node sidecar, Chrome/Edge/Safari MV3
 * service worker, iOS WKWebView, Android WebView, Tauri) with bit-for-bit deterministic
 * sparse projection wiring derived from a 32-bit seed.
 *
 * Circuit architecture:
 *   1. Antennal Lobe (PN layer): mean-centering + divisive L2 normalization removes the
 *      E5 embedding anisotropy cone and balances multi-sensory channels.
 *   2. Kenyon Cells (KC layer): sparse random binary projection W in {0, 1}^{M x D}
 *      (~10% fan-in, pure additions — zero multiplications) followed by APL global
 *      Winner-Take-All (WTA) inhibition retaining the top-k active Kenyon cells.
 *   3. Mushroom Body Output Neurons (MBONs):
 *      - alpha'3 Novelty MBON (FlyBloom): unsupervised continuous anti-Hebbian LTD
 *        trained strictly on benign observations (w[j] = exp(-eta * count[j])) with
 *        adaptive decay rate eta so memory never saturates at scale.
 *      - Optional Hebbian Aversive MBON: zero-backprop contrastive prototype over sparse
 *        KC tags (freq_aversive - freq_benign).
 */

export interface FlyHashConfig {
  /** Dimensionality of the Projection Neuron (PN) input vector. */
  inputDim: number;
  /** Number of Kenyon Cells M (typically 1024, 2048, or 4096). */
  nKc?: number;
  /** Fraction of Kenyon Cells kept active by APL global WTA (typically 0.02..0.10). */
  sparsity?: number;
  /** Fraction of PN inputs wired to each KC (default 0.10). */
  fanInFraction?: number;
  /**
   * Optional count of trailing PN coordinates belonging to a low-dimensional
   * behavioral glomerulus. When > 0, every KC deterministically wires synapses to
   * both the embedding block and the behavioral tail so trajectory spikes are never
   * drowned out by high-dimensional embedding coordinates.
   */
  behavioralTailDims?: number;
  /** Deterministic 32-bit PRNG seed for sparse KC wiring W. */
  seed?: number;
}

export interface KcEncodingResult {
  /** Sorted indices of the top-k active Kenyon Cells (length === topK). */
  activeKcs: Uint16Array;
  /** Raw pre-inhibition KC activations h = W * pn (length === nKc). */
  preActivations: Float32Array;
}

export interface FlyBloomNoveltyScore {
  /** Continuous FlyBloom alpha'3 novelty score in [0, 1]. Higher = more novel/anomalous. */
  novelty: number;
  /** Novelty z-score relative to leave-one-out benign calibration (0 when uncalibrated). */
  noveltyZ: number;
  /** Active Kenyon Cell indices for this input (length === topK). */
  activeKcs: Uint16Array;
}

export interface SerializedFlyHashState {
  version: 1;
  config: Required<FlyHashConfig>;
  benignObservations: number;
  benignCounts: number[];
  benignNovMean: number;
  benignNovStd: number;
  aversiveObservations: number;
  aversiveCounts: number[];
}

const DEFAULT_N_KC = 1024;
const DEFAULT_SPARSITY = 0.05;
const DEFAULT_FAN_IN_FRACTION = 0.10;
const DEFAULT_SEED = 42;
const LOO_WINDOW_LIMIT = 256;
const MIN_NOVELTY_STD = 0.03;

/** Deterministic Mulberry32 PRNG — identical bit-level sequence across all JS engines. */
function createSeededRng(seed: number): () => number {
  let state = seed >>> 0;
  return () => {
    state = (state + 0x6d2b79f5) | 0;
    let t = Math.imul(state ^ (state >>> 15), 1 | state);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

function assertFiniteVector(vec: Float32Array, expectedDim?: number, label = 'vector'): void {
  if (expectedDim !== undefined && vec.length !== expectedDim) {
    throw new Error(
      `FlyHashNovelty: ${label} dimension mismatch — expected ${expectedDim}, got ${vec.length}`,
    );
  }
  for (let i = 0; i < vec.length; i++) {
    if (!Number.isFinite(vec[i])) {
      throw new Error(`FlyHashNovelty: ${label} contains non-finite value at index ${i}`);
    }
  }
}

/**
 * Antennal Lobe divisive normalization: x / (||x||_2 + semiSaturation).
 * Preserves zero vectors cleanly without NaN and throws loudly on non-finite input.
 */
export function divisiveNormalize(
  x: Float32Array,
  semiSaturation: number = 0,
  out: Float32Array = new Float32Array(x.length),
): Float32Array {
  assertFiniteVector(x, undefined, 'divisiveNormalize input');
  if (out.length !== x.length) {
    throw new Error(`divisiveNormalize output length ${out.length} !== input length ${x.length}`);
  }
  let sumSq = 0;
  for (let i = 0; i < x.length; i++) {
    sumSq += x[i] * x[i];
  }
  const norm = Math.sqrt(sumSq);
  const denom = norm + Math.max(0, semiSaturation);
  if (norm <= 1e-12 || denom <= 1e-12) {
    out.fill(0);
    return out;
  }
  const inv = 1 / denom;
  for (let i = 0; i < x.length; i++) {
    out[i] = x[i] * inv;
  }
  return out;
}

/**
 * Subtracts background mean vector (removing embedding anisotropy cone) then applies
 * Antennal Lobe divisive normalization.
 */
export function meanCenterAndDivisiveNormalize(
  x: Float32Array,
  mean: Float32Array,
  semiSaturation: number = 0,
  out: Float32Array = new Float32Array(x.length),
): Float32Array {
  assertFiniteVector(x, mean.length, 'meanCenterAndDivisiveNormalize input');
  assertFiniteVector(mean, undefined, 'meanCenterAndDivisiveNormalize mean');
  if (out.length !== x.length) {
    throw new Error(
      `meanCenterAndDivisiveNormalize output length ${out.length} !== input length ${x.length}`,
    );
  }
  let sumSq = 0;
  for (let i = 0; i < x.length; i++) {
    const d = x[i] - mean[i];
    out[i] = d;
    sumSq += d * d;
  }
  const norm = Math.sqrt(sumSq);
  const denom = norm + Math.max(0, semiSaturation);
  if (norm <= 1e-12 || denom <= 1e-12) {
    out.fill(0);
    return out;
  }
  const inv = 1 / denom;
  for (let i = 0; i < x.length; i++) {
    out[i] *= inv;
  }
  return out;
}

/** Sample `count` unique indices from `[offset, offset + range)` using partial Fisher-Yates. */
function sampleWithoutReplacement(
  pool: Uint16Array,
  range: number,
  offset: number,
  count: number,
  rng: () => number,
  dest: Uint16Array,
  destOffset: number,
): void {
  for (let i = 0; i < range; i++) {
    pool[i] = offset + i;
  }
  for (let i = 0; i < count; i++) {
    const j = i + Math.floor(rng() * (range - i));
    const tmp = pool[i];
    pool[i] = pool[j];
    pool[j] = tmp;
    dest[destOffset + i] = pool[i];
  }
}

export class FlyHashNovelty {
  readonly config: Required<FlyHashConfig>;
  readonly topK: number;
  readonly fanIn: number;

  /** Contiguous sparse binary wiring [nKc * fanIn] of PN column indices (zero multiplications). */
  private readonly wiring: Uint16Array;
  private readonly benignCounts: Float32Array;
  private readonly aversiveCounts: Float32Array;
  private benignObservations = 0;
  private aversiveObservations = 0;

  /** Cached alpha'3 novelty weights w[j] = exp(-eta * benignCounts[j]). */
  private readonly alpha3Weights: Float32Array;
  private alpha3Dirty = true;
  private adaptiveEta = 0;

  /** Cached zero-backprop Hebbian aversive MBON weights. */
  private readonly mbonWeights: Float32Array;
  private mbonDirty = true;

  /** Leave-one-out benign novelty stats for unbiased z-scoring. */
  private benignNovMean = 0.5;
  private benignNovStd = 0.15;
  private calibrationDirty = false;
  private readonly looWindow: Uint16Array[] = [];
  private looCursor = 0;

  /** Reusable scratch buffers for zero-allocation hot-path inference. */
  private readonly preActScratch: Float32Array;
  private readonly heapIdxScratch: Uint16Array;
  private readonly heapValScratch: Float32Array;

  constructor(config: FlyHashConfig) {
    if (!Number.isInteger(config.inputDim) || config.inputDim < 2 || config.inputDim > 65535) {
      throw new Error(`FlyHashNovelty: inputDim must be an integer in [2, 65535], got ${config.inputDim}`);
    }
    const nKc = config.nKc ?? DEFAULT_N_KC;
    if (!Number.isInteger(nKc) || nKc < 16 || nKc > 65535) {
      throw new Error(`FlyHashNovelty: nKc must be an integer in [16, 65535], got ${nKc}`);
    }
    const sparsity = config.sparsity ?? DEFAULT_SPARSITY;
    if (!Number.isFinite(sparsity) || sparsity <= 0 || sparsity >= 1) {
      throw new Error(`FlyHashNovelty: sparsity must be in (0, 1), got ${sparsity}`);
    }
    const fanInFraction = config.fanInFraction ?? DEFAULT_FAN_IN_FRACTION;
    if (!Number.isFinite(fanInFraction) || fanInFraction <= 0 || fanInFraction > 1) {
      throw new Error(`FlyHashNovelty: fanInFraction must be in (0, 1], got ${fanInFraction}`);
    }
    const behavioralTailDims = config.behavioralTailDims ?? 0;
    if (
      !Number.isInteger(behavioralTailDims) ||
      behavioralTailDims < 0 ||
      behavioralTailDims >= config.inputDim
    ) {
      throw new Error(
        `FlyHashNovelty: behavioralTailDims must be in [0, inputDim), got ${behavioralTailDims}`,
      );
    }
    const seed = (config.seed ?? DEFAULT_SEED) >>> 0;

    this.config = {
      inputDim: config.inputDim,
      nKc,
      sparsity,
      fanInFraction,
      behavioralTailDims,
      seed,
    };

    this.topK = Math.max(4, Math.min(nKc - 1, Math.round(nKc * sparsity)));

    const targetFanIn = Math.min(config.inputDim, Math.max(4, Math.round(config.inputDim * fanInFraction)));
    const embDim = config.inputDim - behavioralTailDims;
    let embFanIn = targetFanIn;
    let behavFanIn = 0;
    if (behavioralTailDims > 0) {
      behavFanIn = Math.min(behavioralTailDims, Math.max(2, Math.floor(behavioralTailDims / 2)));
      embFanIn = Math.min(embDim, Math.max(4, targetFanIn - behavFanIn));
    }
    this.fanIn = embFanIn + behavFanIn;

    // Deterministically construct sparse binary Kenyon-Cell wiring from 32-bit seed
    this.wiring = new Uint16Array(nKc * this.fanIn);
    const rng = createSeededRng(seed);
    const embPool = new Uint16Array(embDim);
    const behavPool = new Uint16Array(Math.max(1, behavioralTailDims));

    for (let j = 0; j < nKc; j++) {
      const rowOffset = j * this.fanIn;
      sampleWithoutReplacement(embPool, embDim, 0, embFanIn, rng, this.wiring, rowOffset);
      if (behavFanIn > 0) {
        sampleWithoutReplacement(
          behavPool,
          behavioralTailDims,
          embDim,
          behavFanIn,
          rng,
          this.wiring,
          rowOffset + embFanIn,
        );
      }
    }

    this.benignCounts = new Float32Array(nKc);
    this.aversiveCounts = new Float32Array(nKc);
    this.alpha3Weights = new Float32Array(nKc).fill(1.0);
    this.mbonWeights = new Float32Array(nKc);

    this.preActScratch = new Float32Array(nKc);
    this.heapIdxScratch = new Uint16Array(this.topK);
    this.heapValScratch = new Float32Array(this.topK);
  }

  get observationCount(): number {
    return this.benignObservations;
  }

  get aversiveObservationCount(): number {
    return this.aversiveObservations;
  }

  get calibrationStats(): { mean: number; std: number } {
    this.ensureAlpha3UpToDate();
    return { mean: this.benignNovMean, std: this.benignNovStd };
  }

  /**
   * Sparse binary PN -> KC projection followed by APL global Winner-Take-All inhibition.
   * Uses a fixed-size binary min-heap of size k in O(M * fanIn + M * log(k)) with zero
   * multiplications and minimal allocation.
   */
  encodeKenyonCells(pnVector: Float32Array): KcEncodingResult {
    assertFiniteVector(pnVector, this.config.inputDim, 'PN vector');

    const nKc = this.config.nKc;
    const fanIn = this.fanIn;
    const wiring = this.wiring;
    const pre = this.preActScratch;
    const k = this.topK;
    const heapIdx = this.heapIdxScratch;
    const heapVal = this.heapValScratch;

    // 1. Sparse binary projection: h[j] = sum_{p=0..fanIn-1} pn[wiring[j*fanIn + p]]
    let ptr = 0;
    const unrollLimit = fanIn - 3;
    for (let j = 0; j < nKc; j++) {
      let sum = 0;
      let p = 0;
      for (; p < unrollLimit; p += 4) {
        sum +=
          pnVector[wiring[ptr + p]] +
          pnVector[wiring[ptr + p + 1]] +
          pnVector[wiring[ptr + p + 2]] +
          pnVector[wiring[ptr + p + 3]];
      }
      for (; p < fanIn; p++) {
        sum += pnVector[wiring[ptr + p]];
      }
      pre[j] = sum;
      ptr += fanIn;
    }

    // 2. APL global Winner-Take-All: maintain min-heap of the k largest pre-activations
    for (let i = 0; i < k; i++) {
      heapIdx[i] = i;
      heapVal[i] = pre[i];
    }
    // Floyd heapify in O(k)
    for (let i = (k >>> 1) - 1; i >= 0; i--) {
      this.siftDownMinHeap(i, k);
    }

    for (let j = k; j < nKc; j++) {
      const val = pre[j];
      if (val > heapVal[0]) {
        heapVal[0] = val;
        heapIdx[0] = j;
        this.siftDownMinHeap(0, k);
      }
    }

    const activeKcs = new Uint16Array(k);
    activeKcs.set(heapIdx);
    activeKcs.sort();

    // Return a fresh copy of pre-activations so callers cannot mutate internal scratch
    const preCopy = new Float32Array(nKc);
    preCopy.set(pre);
    return { activeKcs, preActivations: preCopy };
  }

  /** Fast internal path avoiding preAct copy on scoring hot path. */
  private encodeActiveKcsFast(pnVector: Float32Array): Uint16Array {
    assertFiniteVector(pnVector, this.config.inputDim, 'PN vector');

    const nKc = this.config.nKc;
    const fanIn = this.fanIn;
    const wiring = this.wiring;
    const pre = this.preActScratch;
    const k = this.topK;
    const heapIdx = this.heapIdxScratch;
    const heapVal = this.heapValScratch;

    let ptr = 0;
    const unrollLimit = fanIn - 3;
    for (let j = 0; j < nKc; j++) {
      let sum = 0;
      let p = 0;
      for (; p < unrollLimit; p += 4) {
        sum +=
          pnVector[wiring[ptr + p]] +
          pnVector[wiring[ptr + p + 1]] +
          pnVector[wiring[ptr + p + 2]] +
          pnVector[wiring[ptr + p + 3]];
      }
      for (; p < fanIn; p++) {
        sum += pnVector[wiring[ptr + p]];
      }
      pre[j] = sum;
      ptr += fanIn;
    }

    for (let i = 0; i < k; i++) {
      heapIdx[i] = i;
      heapVal[i] = pre[i];
    }
    for (let i = (k >>> 1) - 1; i >= 0; i--) {
      this.siftDownMinHeap(i, k);
    }
    for (let j = k; j < nKc; j++) {
      const val = pre[j];
      if (val > heapVal[0]) {
        heapVal[0] = val;
        heapIdx[0] = j;
        this.siftDownMinHeap(0, k);
      }
    }

    const activeKcs = new Uint16Array(k);
    activeKcs.set(heapIdx);
    activeKcs.sort();
    return activeKcs;
  }

  private siftDownMinHeap(start: number, size: number): void {
    const heapIdx = this.heapIdxScratch;
    const heapVal = this.heapValScratch;
    let i = start;
    const half = size >>> 1;
    const rootIdx = heapIdx[i];
    const rootVal = heapVal[i];

    while (i < half) {
      let child = (i << 1) + 1;
      const right = child + 1;
      if (
        right < size &&
        (heapVal[right] < heapVal[child] ||
          (heapVal[right] === heapVal[child] && heapIdx[right] > heapIdx[child]))
      ) {
        child = right;
      }
      if (
        rootVal < heapVal[child] ||
        (rootVal === heapVal[child] && rootIdx > heapIdx[child])
      ) {
        break;
      }
      heapVal[i] = heapVal[child];
      heapIdx[i] = heapIdx[child];
      i = child;
    }
    heapVal[i] = rootVal;
    heapIdx[i] = rootIdx;
  }

  /**
   * Online unsupervised anti-Hebbian plasticity on a benign trajectory step.
   * Updates KC familiarity counts in O(k) without backpropagation.
   */
  observeBenign(pnVector: Float32Array): Uint16Array {
    const activeKcs = this.encodeActiveKcsFast(pnVector);
    for (let i = 0; i < activeKcs.length; i++) {
      this.benignCounts[activeKcs[i]] += 1;
    }
    this.benignObservations += 1;
    this.alpha3Dirty = true;
    this.mbonDirty = true;
    this.calibrationDirty = true;

    if (this.looWindow.length < LOO_WINDOW_LIMIT) {
      this.looWindow.push(activeKcs);
    } else {
      this.looWindow[this.looCursor] = activeKcs;
      this.looCursor = (this.looCursor + 1) % LOO_WINDOW_LIMIT;
    }
    return activeKcs;
  }

  /**
   * Online zero-backprop Hebbian plasticity for a known aversive/dangerous pattern.
   * Feeds the optional contrastive MBON danger readout without altering alpha'3 familiarity.
   */
  observeAversive(pnVector: Float32Array): Uint16Array {
    const activeKcs = this.encodeActiveKcsFast(pnVector);
    for (let i = 0; i < activeKcs.length; i++) {
      this.aversiveCounts[activeKcs[i]] += 1;
    }
    this.aversiveObservations += 1;
    this.mbonDirty = true;
    return activeKcs;
  }

  /** Computes FlyBloom alpha'3 novelty score in [0, 1] and benign-calibrated z-score. */
  scoreNovelty(pnVector: Float32Array): FlyBloomNoveltyScore {
    const activeKcs = this.encodeActiveKcsFast(pnVector);
    if (this.benignObservations === 0) {
      return { novelty: 1.0, noveltyZ: 0.0, activeKcs };
    }
    this.ensureAlpha3UpToDate();
    let sum = 0;
    for (let i = 0; i < activeKcs.length; i++) {
      sum += this.alpha3Weights[activeKcs[i]];
    }
    const novelty = sum / activeKcs.length;
    const noveltyZ = (novelty - this.benignNovMean) / this.benignNovStd;
    return { novelty, noveltyZ, activeKcs };
  }

  /** Computes leave-one-out novelty for an already-observed benign KC set (used for unbiased Stage-1 calibration). */
  scoreLeaveOneOutNovelty(activeKcs: Uint16Array): number {
    if (this.benignObservations <= 1) return 1.0;
    this.ensureAlpha3UpToDate();
    const eta = this.adaptiveEta;
    let sum = 0;
    for (let i = 0; i < activeKcs.length; i++) {
      const c = Math.max(0, this.benignCounts[activeKcs[i]] - 1);
      sum += Math.exp(-eta * c);
    }
    return sum / activeKcs.length;
  }

  /** Zero-backprop Hebbian aversive MBON readout over sparse KC tags. Returns 0 when untrained. */
  scoreMbon(pnVector: Float32Array): number {
    if (this.aversiveObservations === 0 || this.benignObservations === 0) {
      return 0;
    }
    const activeKcs = this.encodeActiveKcsFast(pnVector);
    return this.scoreMbonFromActiveKcs(activeKcs);
  }

  scoreMbonFromActiveKcs(activeKcs: Uint16Array): number {
    if (this.aversiveObservations === 0 || this.benignObservations === 0) {
      return 0;
    }
    this.ensureMbonUpToDate();
    let sum = 0;
    for (let i = 0; i < activeKcs.length; i++) {
      sum += this.mbonWeights[activeKcs[i]];
    }
    return sum / activeKcs.length;
  }

  private ensureAlpha3UpToDate(): void {
    if (!this.alpha3Dirty && !this.calibrationDirty) return;

    const nKc = this.config.nKc;
    if (this.alpha3Dirty) {
      // Adaptive continuous LTD rate: average benign KC depresses to 0.25 regardless of corpus size
      const meanHits = Math.max(1.0, (this.benignObservations * this.topK) / nKc);
      const eta = Math.LN2 * 2 / meanHits; // ln(4) / meanHits
      this.adaptiveEta = eta;
      for (let j = 0; j < nKc; j++) {
        this.alpha3Weights[j] = Math.exp(-eta * this.benignCounts[j]);
      }
      this.alpha3Dirty = false;
    }

    if (this.calibrationDirty && this.looWindow.length >= 2) {
      const n = this.looWindow.length;
      const eta = this.adaptiveEta;
      let mean = 0;
      const vals = new Float32Array(n);
      for (let i = 0; i < n; i++) {
        const kcs = this.looWindow[i];
        let s = 0;
        for (let t = 0; t < kcs.length; t++) {
          const c = Math.max(0, this.benignCounts[kcs[t]] - 1);
          s += Math.exp(-eta * c);
        }
        const v = s / kcs.length;
        vals[i] = v;
        mean += v;
      }
      mean /= n;
      let variance = 0;
      for (let i = 0; i < n; i++) {
        const d = vals[i] - mean;
        variance += d * d;
      }
      this.benignNovMean = mean;
      this.benignNovStd = Math.max(MIN_NOVELTY_STD, Math.sqrt(variance / n));
      this.calibrationDirty = false;
    }
  }

  private ensureMbonUpToDate(): void {
    if (!this.mbonDirty) return;
    const nKc = this.config.nKc;
    const invBen = 1 / Math.max(1, this.benignObservations);
    const invAtt = 1 / Math.max(1, this.aversiveObservations);
    let normSq = 0;
    for (let j = 0; j < nKc; j++) {
      const diff = this.aversiveCounts[j] * invAtt - this.benignCounts[j] * invBen;
      this.mbonWeights[j] = diff;
      normSq += diff * diff;
    }
    const norm = Math.sqrt(normSq);
    if (norm > 1e-8) {
      const invNorm = 1 / norm;
      for (let j = 0; j < nKc; j++) {
        this.mbonWeights[j] *= invNorm;
      }
    }
    this.mbonDirty = false;
  }

  /**
   * Exports compact JSON-serializable familiarity & MBON state (~4-8 KB for M=1024..2048).
   * Does NOT serialize the sparse wiring W, which is deterministically regenerated from `seed`.
   */
  exportState(): SerializedFlyHashState {
    this.ensureAlpha3UpToDate();
    return {
      version: 1,
      config: { ...this.config },
      benignObservations: this.benignObservations,
      benignCounts: Array.from(this.benignCounts),
      benignNovMean: this.benignNovMean,
      benignNovStd: this.benignNovStd,
      aversiveObservations: this.aversiveObservations,
      aversiveCounts: Array.from(this.aversiveCounts),
    };
  }

  static fromState(state: SerializedFlyHashState): FlyHashNovelty {
    if (!state || state.version !== 1) {
      throw new Error(`FlyHashNovelty.fromState: unsupported state version ${String((state as { version?: unknown })?.version)}`);
    }
    const instance = new FlyHashNovelty(state.config);
    const nKc = instance.config.nKc;
    if (!Array.isArray(state.benignCounts) || state.benignCounts.length !== nKc) {
      throw new Error(
        `FlyHashNovelty.fromState: benignCounts length ${state.benignCounts?.length} !== nKc ${nKc}`,
      );
    }
    if (!Array.isArray(state.aversiveCounts) || state.aversiveCounts.length !== nKc) {
      throw new Error(
        `FlyHashNovelty.fromState: aversiveCounts length ${state.aversiveCounts?.length} !== nKc ${nKc}`,
      );
    }
    if (!Number.isFinite(state.benignObservations) || state.benignObservations < 0) {
      throw new Error(`FlyHashNovelty.fromState: invalid benignObservations ${state.benignObservations}`);
    }
    if (!Number.isFinite(state.aversiveObservations) || state.aversiveObservations < 0) {
      throw new Error(`FlyHashNovelty.fromState: invalid aversiveObservations ${state.aversiveObservations}`);
    }
    for (let j = 0; j < nKc; j++) {
      const bc = state.benignCounts[j];
      const ac = state.aversiveCounts[j];
      if (!Number.isFinite(bc) || bc < 0 || !Number.isFinite(ac) || ac < 0) {
        throw new Error(`FlyHashNovelty.fromState: invalid non-finite or negative count at KC ${j}`);
      }
      instance.benignCounts[j] = bc;
      instance.aversiveCounts[j] = ac;
    }
    instance.benignObservations = state.benignObservations;
    instance.aversiveObservations = state.aversiveObservations;
    instance.benignNovMean = Number.isFinite(state.benignNovMean) ? state.benignNovMean : 0.5;
    instance.benignNovStd =
      Number.isFinite(state.benignNovStd) && state.benignNovStd >= MIN_NOVELTY_STD
        ? state.benignNovStd
        : MIN_NOVELTY_STD;
    instance.alpha3Dirty = true;
    instance.mbonDirty = true;
    instance.calibrationDirty = false;
    return instance;
  }
}
