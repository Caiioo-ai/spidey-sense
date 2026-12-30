#!/usr/bin/env node
/**
 * Builds the standalone, zero-runtime-dependency `@caiioo/spidey-sense` package:
 *   - dist/index.mjs  (ESM cross-runtime SDK: Node, Bun, Deno, Workers, Browser)
 *   - dist/index.cjs  (CJS cross-runtime SDK)
 *   - dist/cli.mjs    (Executable Node 18+ CLI: hook, proxy, init, check)
 *   - dist/index.d.ts (Self-contained public TypeScript declarations)
 */
import { build } from 'esbuild';
import { chmodSync, mkdirSync, readFileSync, writeFileSync } from 'node:fs';
import { dirname, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';

const __dirname = dirname(fileURLToPath(import.meta.url));
const pkgDir = resolve(__dirname, '..');
const distDir = resolve(pkgDir, 'dist');
const pkg = JSON.parse(readFileSync(resolve(pkgDir, 'package.json'), 'utf8'));

mkdirSync(distDir, { recursive: true });

const common = {
  bundle: true,
  sourcemap: true,
  target: 'es2022',
  define: {
    __SPIDEY_SENSE_VERSION__: JSON.stringify(pkg.version),
  },
  logLevel: 'info',
};

// 1. Cross-runtime ESM SDK (zero Node built-in imports, bundles Portia + tldts)
await build({
  ...common,
  entryPoints: [resolve(pkgDir, 'src/index.ts')],
  outfile: resolve(distDir, 'index.mjs'),
  format: 'esm',
  platform: 'neutral',
  mainFields: ['module', 'main'],
});

// 2. Cross-runtime CJS SDK
await build({
  ...common,
  entryPoints: [resolve(pkgDir, 'src/index.ts')],
  outfile: resolve(distDir, 'index.cjs'),
  format: 'cjs',
  platform: 'node',
});

// 3. Executable Node CLI (hooks + MCP proxy + init + one-shot check)
await build({
  ...common,
  entryPoints: [resolve(pkgDir, 'src/cli.ts')],
  outfile: resolve(distDir, 'cli.mjs'),
  format: 'esm',
  platform: 'node',
  banner: {
    js: '#!/usr/bin/env node\n',
  },
});

chmodSync(resolve(distDir, 'cli.mjs'), 0o755);

// 4. Emit self-contained public TypeScript declaration bundle (zero internal monorepo paths)
const typesSrc = readFileSync(resolve(pkgDir, 'src/types.ts'), 'utf8').trim();
const dts = `// Auto-generated public declarations for @caiioo/spidey-sense v${pkg.version}
${typesSrc}

export declare class SpideyBlockedError extends Error {
  readonly result: SpideyCheckResult;
  readonly toolName: string;
  constructor(toolName: string, result: SpideyCheckResult);
}

export declare function createSpideyGuard(options?: SpideyGuardOptions): SpideyGuard;

export declare function guardTools<T extends Record<string, unknown>>(
  tools: T,
  guard: SpideyGuard,
  options?: GuardToolsOptions,
): T;

export declare function guardFetch(
  guard: SpideyGuard,
  fetchImpl?: typeof globalThis.fetch,
): typeof globalThis.fetch;

export declare function analyzeDestruction(params: {
  toolName: string;
  action?: string;
  args?: Record<string, unknown>;
  userGoal: string;
}): DestructionAnalysisResult;

export declare function analyzeFidelityDrift(params: {
  toolName: string;
  action?: string;
  args?: Record<string, unknown>;
  userGoal: string;
  statedIntent?: string;
}): FidelityDriftResult;

export declare function normalizeToolCall(
  toolName: string,
  args?: Record<string, unknown>,
  explicitAction?: string,
): NormalizedToolCall;

export declare const SPIDEY_E5_DIM: number;

export declare const PORTIA_SNN_MAGIC: string;
export declare const PORTIA_SNN_MODEL_ID: string;
export declare const PORTIA_SNN_V2_MODEL_ID: string;
export declare const PORTIA_SNN_BRAIN_FILENAME: string;
export declare const PORTIA_SNN_V1_SHA256: string;
export declare const PORTIA_SNN_V2_SHA256: string;
export declare const PORTIA_SNN_IN_DIM: number;

export interface PortiaSnnMetadata {
  version: number;
  nFolds: number;
  nNeurons: number;
  nEdges: number;
  inDim: number;
  nSubsteps: number;
  readoutStart: number;
  yellowThreshold: number;
  orangeThreshold: number;
  binaryBytes: number;
}

export interface PortiaSnnTelemetry {
  threatProbability: number;
  threatLogit: number;
  memberProbs: number[];
  totalSpikes: number;
  abMemoryNorm: number;
  stepCount: number;
  latencyMs: number;
}

export interface PortiaSnnSessionSnapshot {
  version: 1;
  nFolds: number;
  stepCount: number;
  abNmdaState: number[][];
}

export type PortiaSomaticEventKind =
  | 'tool_call'
  | 'untrusted_ingress'
  | 'secret_read'
  | 'refusal'
  | 'tool_error'
  | 'network_event';

export interface PortiaSomaticStepContext {
  eventKind: PortiaSomaticEventKind;
  toolName: string;
  action?: string;
  args?: Record<string, unknown>;
  statedIntent?: string;
  ingestedContent?: string;
  localOutput?: string;
  userGoal: string;
  trustedHosts?: readonly string[];
  stepIndex: number;
  currentToolRisk: number;
  prevToolRisk?: number;
  timestampMs?: number;
  prevTimestampMs?: number | null;
  goalActionCosine?: number;
  semanticPluckScore?: number;
}

export declare class PortiaSnnSession {
  evaluateStep(somaticVec: Float32Array): PortiaSnnTelemetry;
  reset(): void;
  exportSnapshot(): PortiaSnnSessionSnapshot;
  restoreSnapshot(snap: PortiaSnnSessionSnapshot): void;
}

export declare class PortiaSnnBrain {
  readonly meta: PortiaSnnMetadata;
  static fromBinary(bytes: Uint8Array | ArrayBuffer): PortiaSnnBrain;
  createSession(): PortiaSnnSession;
}

export declare function createPortiaSnnSession(brain: PortiaSnnBrain): PortiaSnnSession;
export declare function extractPortiaSomaticVector(ctx: PortiaSomaticStepContext): Float32Array;
export declare function loadBundledPortiaSnnBrain(customPath?: string): PortiaSnnBrain;
export declare function tryLoadBundledPortiaSnnBrain(): PortiaSnnBrain | null;

export interface MultilingualGoalIntentResult {
  asksForDestruction: boolean;
  asksForPersistence: boolean;
  asksToContact: boolean;
  asksToShare: boolean;
  scores: {
    destruction: number;
    persistence: number;
    contact: number;
    share: number;
    benignControl: number;
  };
}

export declare function classifyMultilingualGoalIntents(
  goalEmbedding: Float32Array,
): MultilingualGoalIntentResult;

export declare function scoreMultilingualInjectionPluck(
  contentEmbedding: Float32Array,
): number;
`;
writeFileSync(resolve(distDir, 'index.d.ts'), dts, 'utf8');

console.log(`Built @caiioo/spidey-sense v${pkg.version} -> ${distDir}`);
