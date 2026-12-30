/**
 * Cross-runtime entry point for the bundled *Portia* Synganglion SNN:
 *   - Default (`portia-snn-v2`): 26,624-neuron recurrent spiking neural network.
 *   - Fallback (`portia-snn-v1`): 2,048-neuron × 5-fold ensemble.
 *
 * Scientific Honesty Note:
 *   No single-synapse spider EM connectome exists yet. `PortiaSnnBrain` is a
 *   trained synthetic spiking neural network for multi-step agent watching —
 *   distinct from the algorithmic structural guard (`PortiaSynganglionBrain`).
 */

import {
  PORTIA_SNN_BRAIN_FILENAME,
  PORTIA_SNN_IN_DIM,
  PORTIA_SNN_MAGIC,
  PORTIA_SNN_MODEL_ID,
  PORTIA_SNN_V1_SHA256,
  PORTIA_SNN_V2_MODEL_ID,
  PORTIA_SNN_V2_SHA256,
  PortiaSnnBrain,
  PortiaSnnSession,
  extractPortiaSomaticVector,
  type PortiaSnnMetadata,
  type PortiaSnnSessionSnapshot,
  type PortiaSnnTelemetry,
  type PortiaSomaticEventKind,
  type PortiaSomaticStepContext,
} from '../core/safety/portia-snn';

export {
  PORTIA_SNN_BRAIN_FILENAME,
  PORTIA_SNN_IN_DIM,
  PORTIA_SNN_MAGIC,
  PORTIA_SNN_MODEL_ID,
  PORTIA_SNN_V1_SHA256,
  PORTIA_SNN_V2_MODEL_ID,
  PORTIA_SNN_V2_SHA256,
  PortiaSnnBrain,
  PortiaSnnSession,
  extractPortiaSomaticVector,
  type PortiaSnnMetadata,
  type PortiaSnnSessionSnapshot,
  type PortiaSnnTelemetry,
  type PortiaSomaticEventKind,
  type PortiaSomaticStepContext,
};

/**
 * Convenience helper to create a fresh stateful per-turn spiking *Portia* session.
 */
export function createPortiaSnnSession(brain: PortiaSnnBrain): PortiaSnnSession {
  return brain.createSession();
}

function getNodeBuiltin<T>(id: string): T | null {
  if (typeof process === 'undefined' || !process.versions?.node) return null;
  const fn = (process as unknown as { getBuiltinModule?: (m: string) => unknown }).getBuiltinModule;
  if (typeof fn !== 'function') return null;
  try {
    return (fn(id) as T | undefined) ?? null;
  } catch {
    return null;
  }
}

/**
 * Loads the bundled `models/portia-snn-v2/brain.bin` (Portia-26.6K, ~5.57 MB,
 * 100% offline, falling back to `models/portia-snn-v1/brain.bin`) on Node/Bun
 * runtimes, verifying its SHA-256 checksum when loading the default bundled binary.
 *
 * In browsers, Cloudflare Workers, or Deno without Node `fs`, fetch or import
 * `brain.bin` as an `ArrayBuffer`/`Uint8Array` and pass it directly to
 * `PortiaSnnBrain.fromBinary(bytes)`.
 */
export function loadBundledPortiaSnnBrain(customPath?: string): PortiaSnnBrain {
  const fs = getNodeBuiltin<typeof import('node:fs')>('node:fs');
  const path = getNodeBuiltin<typeof import('node:path')>('node:path');
  const url = getNodeBuiltin<typeof import('node:url')>('node:url');
  const crypto = getNodeBuiltin<typeof import('node:crypto')>('node:crypto');
  if (!fs || !path) {
    throw new Error(
      'loadBundledPortiaSnnBrain() requires a Node-compatible filesystem. In browser/Worker runtimes, pass brain.bin bytes directly to PortiaSnnBrain.fromBinary(bytes).',
    );
  }

  let resolvedPath = customPath;
  let expectedSha: string | null = null;
  if (!resolvedPath) {
    const variants: Array<{ subpath: string; sha256: string }> = [
      { subpath: 'models/portia-snn-v2/brain.bin', sha256: PORTIA_SNN_V2_SHA256 },
      { subpath: 'models/portia-snn-v1/brain.bin', sha256: PORTIA_SNN_V1_SHA256 },
    ];
    for (const variant of variants) {
      const candidates: string[] = [];
      try {
        if (typeof __dirname === 'string' && __dirname.length > 0) {
          candidates.push(path.resolve(__dirname, `../${variant.subpath}`));
        }
      } catch {
        // ESM mode without __dirname
      }
      try {
        if (url && typeof import.meta !== 'undefined' && typeof import.meta.url === 'string') {
          const here = path.dirname(url.fileURLToPath(import.meta.url));
          candidates.push(path.resolve(here, `../${variant.subpath}`));
        }
      } catch {
        // CJS mode without import.meta.url
      }
      candidates.push(path.resolve(process.cwd(), variant.subpath));
      candidates.push(path.resolve(process.cwd(), `packages/spidey-sense/${variant.subpath}`));
      const hit = candidates.find((p) => fs.existsSync(p));
      if (hit) {
        resolvedPath = hit;
        expectedSha = variant.sha256;
        break;
      }
    }
  }

  if (!resolvedPath || !fs.existsSync(resolvedPath)) {
    throw new Error(
      'Bundled Portia SNN binary (models/portia-snn-v2/brain.bin or models/portia-snn-v1/brain.bin) not found. Pass an explicit path or use PortiaSnnBrain.fromBinary(bytes).',
    );
  }

  const raw = fs.readFileSync(resolvedPath);
  const bytes = new Uint8Array(raw.buffer, raw.byteOffset, raw.byteLength);
  if (!customPath && expectedSha && crypto) {
    const digest = crypto.createHash('sha256').update(bytes).digest('hex');
    if (digest !== expectedSha) {
      throw new Error(
        `Bundled Portia SNN SHA-256 mismatch (expected ${expectedSha}, got ${digest})`,
      );
    }
  }
  return PortiaSnnBrain.fromBinary(bytes);
}

let cachedBundledBrain: PortiaSnnBrain | null | undefined;

/**
 * Best-effort cached loader for CLI hooks and background sentinels.
 * Returns `null` cleanly on runtimes without bundled `brain.bin` (never throws).
 */
export function tryLoadBundledPortiaSnnBrain(): PortiaSnnBrain | null {
  if (cachedBundledBrain !== undefined) return cachedBundledBrain;
  try {
    cachedBundledBrain = loadBundledPortiaSnnBrain();
  } catch {
    cachedBundledBrain = null;
  }
  return cachedBundledBrain;
}
