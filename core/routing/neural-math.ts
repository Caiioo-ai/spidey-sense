// =============================================================================
// SYNCED FROM Caiioo-ai/Caiioo @ 55a502c323d5
// Upstream path: src/shared/routing/neural-math.ts
// Kept current automatically via Caiioo anti-drift sync (.spidey-sense-sync.json).
// PRs & improvements here are welcome and upstreamed into Caiioo!
// =============================================================================
/**
 * High-performance pure TypeScript neural math operations with strict memory alignment.
 * Zero external ML framework dependencies; compiles to tight V8 / JSC loops.
 */

/**
 * Safely decodes a base64 string into a Float32Array, strictly guaranteeing
 * 4-byte memory alignment across V8, JavaScriptCore (WKWebView), and Node.js.
 *
 * Prevents RangeError exceptions caused by Node.js Buffer pool slices starting at
 * odd or unaligned byte offsets.
 */
export function safeDecodeFloat32Base64(b64: string): Float32Array {
  let binary: string;
  if (typeof atob === 'function') {
    binary = atob(b64);
  } else if (typeof Buffer !== 'undefined') {
    binary = Buffer.from(b64, 'base64').toString('binary');
  } else {
    throw new Error('No base64 decoding mechanism available in current runtime');
  }

  if (binary.length % 4 !== 0) {
    throw new Error(
      `Invalid Float32 binary payload length: ${binary.length} (must be multiple of 4)`
    );
  }

  const count = binary.length / 4;
  // Allocate a dedicated ArrayBuffer to guarantee byteOffset % 4 === 0
  const f32 = new Float32Array(count);
  const u8 = new Uint8Array(f32.buffer);
  for (let i = 0; i < binary.length; i++) {
    u8[i] = binary.charCodeAt(i);
  }
  return f32;
}

/**
 * Encodes a Float32Array to a standard base64 string.
 */
export function encodeFloat32Base64(f32: Float32Array): string {
  const u8 = new Uint8Array(f32.buffer, f32.byteOffset, f32.byteLength);
  let binary = '';
  const len = u8.byteLength;
  const CHUNK_SIZE = 8192;
  for (let i = 0; i < len; i += CHUNK_SIZE) {
    const chunk = u8.subarray(i, Math.min(i + CHUNK_SIZE, len));
    binary += String.fromCharCode.apply(null, chunk as unknown as number[]);
  }
  if (typeof btoa === 'function') {
    return btoa(binary);
  } else if (typeof Buffer !== 'undefined') {
    return Buffer.from(binary, 'binary').toString('base64');
  }
  throw new Error('No base64 encoding mechanism available in current runtime');
}

/**
 * General Matrix-Vector Multiplication: out = W * x + b
 * Assumes W is in row-major order: shape [rows, cols].
 * Uses 4x loop unrolling for optimal JIT auto-vectorization.
 */
export function gemv(
  out: Float32Array,
  W: Float32Array,
  x: Float32Array,
  b: Float32Array | null,
  rows: number,
  cols: number
): void {
  for (let r = 0; r < rows; r++) {
    let sum = b ? b[r] : 0;
    const rowOffset = r * cols;
    let c = 0;
    const limit = cols - 3;
    for (; c < limit; c += 4) {
      sum +=
        W[rowOffset + c] * x[c] +
        W[rowOffset + c + 1] * x[c + 1] +
        W[rowOffset + c + 2] * x[c + 2] +
        W[rowOffset + c + 3] * x[c + 3];
    }
    for (; c < cols; c++) {
      sum += W[rowOffset + c] * x[c];
    }
    out[r] = sum;
  }
}

/**
 * Fast polynomial approximation of the Gaussian Error Linear Unit (GELU).
 * GELU(x) ≈ 0.5 * x * (1 + tanh(sqrt(2/π) * (x + 0.044715 * x^3)))
 */
export function fastGelu(x: number): number {
  return 0.5 * x * (1.0 + Math.tanh(0.7978845608 * (x + 0.044715 * x * x * x)));
}

/**
 * In-place or copy Fast GELU evaluation across an array.
 */
export function fastGeluArray(out: Float32Array, inArr: Float32Array): void {
  const len = inArr.length;
  for (let i = 0; i < len; i++) {
    const x = inArr[i];
    out[i] = 0.5 * x * (1.0 + Math.tanh(0.7978845608 * (x + 0.044715 * x * x * x)));
  }
}

/**
 * Rectified Linear Unit (ReLU): max(0, x)
 */
export function relu(x: number): number {
  return x > 0 ? x : 0;
}

/**
 * Numerically stable Sigmoid with optional temperature scaling.
 */
export function sigmoid(x: number, temperature: number = 1.0): number {
  const t = temperature > 0 ? temperature : 1.0;
  const z = x / t;
  if (z >= 0) {
    return 1 / (1 + Math.exp(-z));
  } else {
    const ez = Math.exp(z);
    return ez / (1 + ez);
  }
}

/**
 * Numerically stable Softmax with temperature scaling and max subtraction.
 */
export function softmax(out: Float32Array, logits: Float32Array, temperature: number = 1.0): void {
  const t = temperature > 0 ? temperature : 1.0;
  const len = logits.length;

  let maxLogit = -Infinity;
  for (let i = 0; i < len; i++) {
    if (logits[i] > maxLogit) {
      maxLogit = logits[i];
    }
  }

  let sumExp = 0;
  for (let i = 0; i < len; i++) {
    const e = Math.exp((logits[i] - maxLogit) / t);
    out[i] = e;
    sumExp += e;
  }

  const invSum = sumExp > 0 ? 1 / sumExp : 0;
  for (let i = 0; i < len; i++) {
    out[i] *= invSum;
  }
}

/**
 * Vector dot product with 4x loop unrolling.
 */
export function dotProduct(a: Float32Array, b: Float32Array): number {
  let sum = 0;
  let i = 0;
  const len = Math.min(a.length, b.length);
  const limit = len - 3;
  for (; i < limit; i += 4) {
    sum += a[i] * b[i] + a[i + 1] * b[i + 1] + a[i + 2] * b[i + 2] + a[i + 3] * b[i + 3];
  }
  for (; i < len; i++) {
    sum += a[i] * b[i];
  }
  return sum;
}

/**
 * Global background embedding mean across real user queries in Caiioo.
 * Subtracting this universal background vector eliminates the shared syntax "cone effect"
 * (anisotropy) that causes raw BERT/E5 embeddings to clump at ~0.80 cosine.
 */
export const GLOBAL_EMBEDDING_MEAN = new Float32Array([
  0.040365, -0.011211, -0.043234, -0.065029, 0.062583, -0.03431, 0.024398, 0.034978, 0.052746, 0.000982,
  0.041296, 0.018868, 0.064292, -0.04022, -0.044936, 0.038749, 0.065802, -0.033656, -0.044399, -0.056066,
  0.023993, -0.005649, -0.041011, 0.040068, 0.0466, 0.042397, -0.031399, 0.024506, 0.044881, -0.064713,
  -0.046298, -0.028641, 0.053722, -0.054304, 0.044833, 0.044544, -0.048049, -0.045083, 0.055731, -0.050028,
  -0.028344, 0.035937, 0.043956, 0.063486, 0.059415, 0.049474, -0.040649, 0.043998, -0.044005, -0.028472,
  -0.052772, 0.056088, 0.02235, 0.060581, 0.04363, -0.05538, -0.061334, -0.061344, -0.054601, 0.047363,
  0.050403, -0.024579, -0.002005, 0.019715, 0.071301, 0.059536, 0.025368, 0.034958, -0.061598, -0.018665,
  -0.051543, 0.046258, 0.003023, -0.036715, 0.017904, 0.025981, 0.017819, -0.049102, 0.037081, -0.042807,
  -0.054104, -0.045539, -0.041968, 0.043326, -0.047127, 0.06196, 0.045161, -0.065085, 0.058628, -0.03132,
  0.04618, 0.049483, -0.065588, -0.056116, -0.074939, -0.05969, -0.051194, 0.062799, 0.054733, -0.038475,
  0.058854, -0.031007, 0.038163, -0.054054, -0.043268, 0.038084, 0.032698, -0.059341, 0.042416, -0.05049,
  -0.03391, 0.030976, 0.060574, 0.049809, -0.065725, -0.032639, -0.034262, -0.049837, 0.035931, -0.058224,
  0.063387, -0.019149, -0.062092, -0.061253, -0.055021, -0.027408, 0.020617, 0.047591, 0.043235, 0.017017,
  0.045923, 0.034301, 0.038362, 0.045234, 0.046815, 0.068151, -0.046657, 0.002394, -0.014918, -0.03704,
  -0.042967, 0.065909, -0.030143, 0.043535, 0.056841, 0.039581, 0.064025, -0.016464, 0.078791, -0.031378,
  0.048076, -0.039364, 0.054198, 0.029124, 0.04657, -0.043567, -0.071588, -0.055258, 0.028208, 0.046312,
  -0.055409, -0.062691, -0.072067, -0.013686, -0.05464, -0.028584, 0.026541, 0.059847, -0.027096, -0.036355,
  -0.054468, 0.036031, -0.055297, 0.042836, -0.0089, 0.054414, -0.048117, 0.043789, 0.066481, 0.038275,
  -0.026983, -0.017809, -0.062224, -0.047769, -0.042198, -0.053777, -0.053509, 0.024745, 0.027609, -0.025229,
  -0.011789, 0.041235, -0.040818, -0.066502, -0.053287, 0.031492, -0.046786, 0.043367, 0.056093, 0.043338,
  -0.00957, -0.031072, 0.041771, 0.034462, 0.045425, 0.026311, -0.058003, 0.024387, -0.045613, 0.036242,
  0.045528, -0.065795, -0.081814, 0.051824, -0.042508, -0.028489, 0.009526, 0.060458, -0.031961, 0.02091,
  0.060289, -0.020845, 0.035696, -0.073449, -0.052073, 0.031262, 0.054721, -0.070977, -0.037274, 0.047463,
  -0.041559, -0.042702, -0.055881, -0.074843, -0.043842, -0.050616, -0.009409, 0.029865, 0.046345, -0.03919,
  -0.032143, -0.040081, 0.036438, -0.06167, 0.062693, -0.038927, -0.034906, 0.027427, -0.023803, 0.033858,
  0.032345, -0.061052, -0.048391, -0.038487, -0.029655, 0.048053, 0.053444, 0.061061, -0.055631, 0.037076,
  0.026634, -0.034449, 0.081146, 0.064261, 0.046222, 0.035422, -0.048881, -0.023469, -0.061109, -0.046287,
  -0.058481, 0.022273, 0.042102, -0.051101, -0.044159, -0.040992, 0.032247, 0.076247, -0.036188, -0.03579,
  0.055589, 0.024807, 0.054462, 0.068129, 0.049553, -0.011502, -0.019666, 0.06128, -0.031764, -0.035733,
  -0.018202, -0.046953, 0.044079, -0.040989, 0.063994, 0.03387, 0.00606, 0.054112, -0.044168, 0.060964,
  -0.026516, -0.03956, 0.039741, 0.046079, -0.060985, 0.033516, 0.014484, 0.032931, 0.020465, 0.044225,
  0.056267, 0.051175, -0.051873, -0.038782, 0.038778, 0.048265, -0.01946, 0.014502, -0.044108, -0.047284,
  -0.040922, -0.055963, -0.022323, -0.057608, 0.031226, 0.033751, -0.055161, -0.041336, 0.037401, -0.0029,
  0.030352, -0.043345, -0.042933, 0.046517, -0.053705, -0.009284, -0.028057, 0.047231, -0.033215, -0.056661,
  0.02321, 0.032445, -0.053058, 0.055433, -0.026875, -0.047814, 0.049828, -0.032262, -0.046738, 0.048539,
  0.064427, -0.091629, 0.015152, 0.064095, -0.031351, 0.043666, -0.055591, -0.03749, 0.02811, 0.047974,
  -0.065083, -0.033344, 0.040792, 0.046, 0.055815, 0.060067, -0.014843, 0.00223, 0.033713, -0.046976,
  0.060553, 0.046254, -0.046724, -0.000903, -0.030144, -0.054796, -0.04876, 0.040199, -0.04665, -0.036581,
  0.037968, 0.059465, 0.024649, 0.051639,
]);

/**
 * Subtracts the global background mean vector to eliminate embedding anisotropy,
 * then L2-normalizes the resulting vector.
 */
export function meanCenterAndNormalize(
  out: Float32Array,
  x: Float32Array,
  mean: Float32Array = GLOBAL_EMBEDDING_MEAN
): void {
  const len = Math.min(x.length, mean.length);
  let sumSq = 0;
  for (let i = 0; i < len; i++) {
    const diff = x[i] - mean[i];
    out[i] = diff;
    sumSq += diff * diff;
  }
  const norm = Math.sqrt(sumSq);
  const invNorm = norm > 1e-8 ? 1.0 / norm : 0;
  for (let i = 0; i < len; i++) {
    out[i] *= invNorm;
  }
}

/**
 * Subtracts background mean vector (removing embedding anisotropy cone) and applies
 * divisive L2 normalization with optional semi-saturation, returning `out`.
 */
export function meanCenterAndDivisiveNormalize(
  x: Float32Array,
  mean: Float32Array,
  semiSaturation: number = 0,
  out: Float32Array = new Float32Array(x.length),
): Float32Array {
  if (x.length !== mean.length) {
    throw new Error(`meanCenterAndDivisiveNormalize: dimension mismatch ${x.length} !== ${mean.length}`);
  }
  if (out.length !== x.length) {
    throw new Error(
      `meanCenterAndDivisiveNormalize output length ${out.length} !== input length ${x.length}`,
    );
  }
  let sumSq = 0;
  for (let i = 0; i < x.length; i++) {
    const xi = x[i]!;
    const mi = mean[i]!;
    if (!Number.isFinite(xi) || !Number.isFinite(mi)) {
      throw new Error(`meanCenterAndDivisiveNormalize: non-finite value at index ${i}`);
    }
    const d = xi - mi;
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
    out[i]! *= inv;
  }
  return out;
}
