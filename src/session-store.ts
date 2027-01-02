import { createHash } from 'node:crypto';
import {
  chmodSync,
  existsSync,
  mkdirSync,
  readdirSync,
  readFileSync,
  renameSync,
  statSync,
  unlinkSync,
  writeFileSync,
} from 'node:fs';
import { homedir, tmpdir } from 'node:os';
import { basename, dirname, join, resolve } from 'node:path';
import { MAX_LEARNED_PATTERNS, sanitizeLearnedPatterns } from './learned-patterns';
import type { LearnedWorkflowPattern, SerializedSpideySessionState } from './types';

const SESSION_TTL_MS = 24 * 60 * 60 * 1000;
const MAX_PENDING_PATTERNS = 20;

export const LEARNED_PATTERNS_FILENAME = 'learned-patterns.json';
export const PENDING_PATTERNS_FILENAME = 'pending-patterns.json';

export function getPatternStoreDir(sessionDir = getDefaultSessionDir()): string {
  const resolved = resolve(sessionDir);
  return basename(resolved) === 'sessions' ? dirname(resolved) : resolved;
}

export function getDefaultSessionDir(): string {
  const fromEnv = process.env.SPIDEY_SENSE_SESSION_DIR?.trim();
  if (fromEnv) return resolve(fromEnv);
  const home = homedir();
  if (home) {
    return join(home, '.cache', 'spidey-sense', 'sessions');
  }
  return join(tmpdir(), 'spidey-sense-sessions');
}

function sessionFilePath(sessionDir: string, sessionId: string): string {
  const safeId = createHash('sha256').update(sessionId || 'default').digest('hex').slice(0, 32);
  return join(sessionDir, `${safeId}.json`);
}

export function loadSessionState(
  sessionId: string,
  sessionDir = getDefaultSessionDir(),
): SerializedSpideySessionState | undefined {
  try {
    const file = sessionFilePath(sessionDir, sessionId);
    if (!existsSync(file)) return undefined;
    const raw = readFileSync(file, 'utf8');
    const parsed = JSON.parse(raw) as Partial<SerializedSpideySessionState>;
    if (!parsed || parsed.version !== 1) return undefined;
    if (typeof parsed.updatedAt === 'number' && Date.now() - parsed.updatedAt > SESSION_TTL_MS) {
      return undefined;
    }
    return parsed as SerializedSpideySessionState;
  } catch {
    return undefined;
  }
}

export function saveSessionState(
  sessionId: string,
  state: SerializedSpideySessionState,
  sessionDir = getDefaultSessionDir(),
): string {
  mkdirSync(sessionDir, { recursive: true, mode: 0o700 });
  const file = sessionFilePath(sessionDir, sessionId);
  const tmpFile = `${file}.${process.pid}.${Math.random().toString(36).slice(2, 8)}.tmp`;
  writeFileSync(tmpFile, JSON.stringify(state), { encoding: 'utf8', mode: 0o600 });
  try {
    chmodSync(tmpFile, 0o600);
  } catch {
    // Best-effort permission tightening on non-POSIX filesystems
  }
  renameSync(tmpFile, file);
  pruneStaleSessionsBestEffort(sessionDir);
  return file;
}

function atomicWriteJson0600(file: string, data: unknown): void {
  mkdirSync(dirname(file), { recursive: true, mode: 0o700 });
  const tmpFile = `${file}.${process.pid}.${Math.random().toString(36).slice(2, 8)}.tmp`;
  writeFileSync(tmpFile, `${JSON.stringify(data, null, 2)}\n`, { encoding: 'utf8', mode: 0o600 });
  try {
    chmodSync(tmpFile, 0o600);
  } catch {
    // Best-effort permission tightening on non-POSIX filesystems
  }
  renameSync(tmpFile, file);
}

export function loadLearnedPatternsFromDisk(storeDir = getPatternStoreDir()): LearnedWorkflowPattern[] {
  try {
    const file = join(storeDir, LEARNED_PATTERNS_FILENAME);
    if (!existsSync(file)) return [];
    const parsed = JSON.parse(readFileSync(file, 'utf8')) as { patterns?: unknown } | unknown[];
    const list = Array.isArray(parsed) ? parsed : parsed?.patterns;
    return sanitizeLearnedPatterns(list);
  } catch {
    return [];
  }
}

export function saveLearnedPatternsToDisk(
  patterns: readonly LearnedWorkflowPattern[],
  storeDir = getPatternStoreDir(),
): string {
  const sanitized = sanitizeLearnedPatterns(patterns);
  const file = join(storeDir, LEARNED_PATTERNS_FILENAME);
  atomicWriteJson0600(file, { version: 1, updatedAt: Date.now(), patterns: sanitized });
  return file;
}

export function loadPendingPatternsFromDisk(storeDir = getPatternStoreDir()): LearnedWorkflowPattern[] {
  try {
    const file = join(storeDir, PENDING_PATTERNS_FILENAME);
    if (!existsSync(file)) return [];
    const parsed = JSON.parse(readFileSync(file, 'utf8')) as { patterns?: unknown } | unknown[];
    const list = Array.isArray(parsed) ? parsed : parsed?.patterns;
    const cutoff = Date.now() - SESSION_TTL_MS;
    return sanitizeLearnedPatterns(list).filter((p) => p.createdAt >= cutoff);
  } catch {
    return [];
  }
}

export function recordPendingPatternOnDisk(
  pattern: LearnedWorkflowPattern,
  storeDir = getPatternStoreDir(),
): void {
  try {
    const existing = loadPendingPatternsFromDisk(storeDir).filter((p) => p.id !== pattern.id);
    const next = [pattern, ...existing].slice(0, MAX_PENDING_PATTERNS);
    const file = join(storeDir, PENDING_PATTERNS_FILENAME);
    atomicWriteJson0600(file, { version: 1, updatedAt: Date.now(), patterns: next });
  } catch {
    // Best-effort pending persistence must never disrupt tool evaluation
  }
}

export function promotePendingPatternById(
  rawId: string,
  storeDir = getPatternStoreDir(),
): { learned: LearnedWorkflowPattern; alreadyLearned: boolean } | { error: string } {
  const id = rawId.trim().replace(/^#/, '').toLowerCase();
  if (!id) return { error: 'Please specify a pattern ID (run `spidey-sense patterns` to see pending IDs).' };

  const learned = loadLearnedPatternsFromDisk(storeDir);
  const already = learned.find((p) => p.id.toLowerCase() === id);
  if (already) {
    return { learned: already, alreadyLearned: true };
  }

  const pending = loadPendingPatternsFromDisk(storeDir);
  const match = pending.find((p) => p.id.toLowerCase() === id);
  if (!match) {
    return {
      error: `No pending pattern with ID '${id}' found in ${storeDir}. Run \`spidey-sense patterns\` to list active pending patterns.`,
    };
  }

  const nextLearned = [match, ...learned].slice(0, MAX_LEARNED_PATTERNS);
  saveLearnedPatternsToDisk(nextLearned, storeDir);

  const remainingPending = pending.filter((p) => p.id.toLowerCase() !== id);
  atomicWriteJson0600(join(storeDir, PENDING_PATTERNS_FILENAME), {
    version: 1,
    updatedAt: Date.now(),
    patterns: remainingPending,
  });

  return { learned: match, alreadyLearned: false };
}

export function forgetLearnedPatternOnDisk(rawId: string, storeDir = getPatternStoreDir()): boolean {
  const id = rawId.trim().replace(/^#/, '').toLowerCase();
  const learned = loadLearnedPatternsFromDisk(storeDir);
  const next = learned.filter((p) => p.id.toLowerCase() !== id);
  if (next.length === learned.length) return false;
  saveLearnedPatternsToDisk(next, storeDir);
  return true;
}

export function clearLearnedPatternsOnDisk(storeDir = getPatternStoreDir()): number {
  const learned = loadLearnedPatternsFromDisk(storeDir);
  saveLearnedPatternsToDisk([], storeDir);
  return learned.length;
}

export function dismissPendingPatternOnDisk(rawId: string, storeDir = getPatternStoreDir()): boolean {
  const id = rawId.trim().replace(/^#/, '').toLowerCase();
  if (!id) return false;
  const pending = loadPendingPatternsFromDisk(storeDir);
  const next = pending.filter((p) => p.id.toLowerCase() !== id);
  if (next.length === pending.length) return false;
  atomicWriteJson0600(join(storeDir, PENDING_PATTERNS_FILENAME), {
    version: 1,
    updatedAt: Date.now(),
    patterns: next,
  });
  return true;
}

export function clearPendingPatternsOnDisk(storeDir = getPatternStoreDir()): number {
  const pending = loadPendingPatternsFromDisk(storeDir);
  if (pending.length === 0) return 0;
  atomicWriteJson0600(join(storeDir, PENDING_PATTERNS_FILENAME), {
    version: 1,
    updatedAt: Date.now(),
    patterns: [],
  });
  return pending.length;
}

function pruneStaleSessionsBestEffort(sessionDir: string): void {
  try {
    const files = readdirSync(sessionDir);
    if (files.length < 32) return;
    const cutoff = Date.now() - SESSION_TTL_MS;
    for (const f of files) {
      if (!f.endsWith('.json')) continue;
      const full = join(sessionDir, f);
      try {
        const st = statSync(full);
        if (st.mtimeMs < cutoff) unlinkSync(full);
      } catch {
        // Ignore race conditions during cleanup
      }
    }
  } catch {
    // Ignore cleanup errors
  }
}
