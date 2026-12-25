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
import { join, resolve } from 'node:path';
import type { SerializedSpideySessionState } from './types';

const SESSION_TTL_MS = 24 * 60 * 60 * 1000;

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
