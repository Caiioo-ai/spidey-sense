/**
 * `@caiioo/spidey-sense` — Cross-runtime bio-inspired safety guard for AI agents.
 *
 * Zero cloud calls, zero telemetry, <1ms latency, runs in Node, Bun, Deno,
 * Cloudflare Workers, and Browsers.
 */
export {
  SpideyBlockedError,
  analyzeDestruction,
  analyzeFidelityDrift,
  createSpideyGuard,
  guardFetch,
  guardTools,
} from './guard';
export { SPIDEY_E5_DIM } from '../core/safety/portia-types';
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
  createPortiaSnnSession,
  extractPortiaSomaticVector,
  loadBundledPortiaSnnBrain,
  tryLoadBundledPortiaSnnBrain,
  type PortiaSnnMetadata,
  type PortiaSnnSessionSnapshot,
  type PortiaSnnTelemetry,
  type PortiaSomaticEventKind,
  type PortiaSomaticStepContext,
} from './spider-brain';
export {
  classifyMultilingualGoalIntents,
  scoreMultilingualInjectionPluck,
  type MultilingualGoalIntentResult,
} from '../core/safety/multilingual-safety-prototypes';
export { normalizeToolCall } from './normalize-tool';
export type {
  DestructionAnalysisResult,
  DestructionCategory,
  FidelityDriftCategory,
  FidelityDriftResult,
  GuardToolsOptions,
  NormalizedToolCall,
  SerializedSpideySessionState,
  SpideyAuditEvent,
  SpideyCheckResult,
  SpideyDecision,
  SpideyGuard,
  SpideyGuardOptions,
  SpideyHarness,
  SpideyMode,
  SpideyReasonItem,
  SpideyToolCallInput,
  SpideyToolResultInput,
  SpideyVerdict,
  SpideyWireCheckResult,
} from './types';
