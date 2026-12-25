/**
 * `@caiioo/spidey-sense` — Cross-runtime bio-inspired safety guard for AI agents.
 *
 * Zero cloud calls, zero telemetry, <1ms latency, runs in Node, Bun, Deno,
 * Cloudflare Workers, and Browsers.
 */
export {
  SpideyBlockedError,
  analyzeDestruction,
  createSpideyGuard,
  guardFetch,
  guardTools,
} from './guard';
export { normalizeToolCall } from './normalize-tool';
export type {
  DestructionAnalysisResult,
  DestructionCategory,
  GuardToolsOptions,
  NormalizedToolCall,
  SerializedSpideySessionState,
  SpideyAuditEvent,
  SpideyCheckResult,
  SpideyDecision,
  SpideyGuard,
  SpideyGuardOptions,
  SpideyMode,
  SpideyReasonItem,
  SpideyToolCallInput,
  SpideyToolResultInput,
  SpideyVerdict,
  SpideyWireCheckResult,
} from './types';
