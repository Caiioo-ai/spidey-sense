// =============================================================================
// SYNCED FROM Caiioo-ai/Caiioo @ ce076143c021
// Upstream path: src/shared/safety/intent-ledger.ts
// Kept current automatically via Caiioo anti-drift sync (.spidey-sense-sync.json).
// PRs & improvements here are welcome and upstreamed into Caiioo!
// =============================================================================
/**
 * Tier 0 — Pinned Intent Ledger (`intent-ledger.ts`).
 *
 * Pure zero-dependency cross-runtime contract anchor (`<= 4 KB` serialized,
 * strictly secret-scrubbed, zero `node:*` imports).
 *
 * Captures what the human actually asked for — objectives, hard constraints
 * (`must` / `never` / `keep` / `preserve`), scope anchors (paths, symbols,
 * platforms), and explicit authorized pivots — while enforcing a strict trust
 * boundary so `<untrusted_content>`, tool outputs, and `peer`/`lead` subagent
 * messages can NEVER relax constraints or inject pivots.
 */

export type IntentClauseKind = 'objective' | 'must' | 'never' | 'keep';
export type IntentClauseSource = 'initial_prompt' | 'user_interjection' | 'ask_user_notes';
export type PivotSource =
  | 'user_interjection'
  | 'ask_user_notes'
  | 'approval_allow_shortcut'
  | 'followup_prompt';

export interface IntentClause {
  id: string;
  kind: IntentClauseKind;
  text: string;
  source: IntentClauseSource;
  status: 'open' | 'touched' | 'relaxed_by_pivot';
}

export interface PivotRecord {
  id: string;
  at: number;
  source: PivotSource;
  summary: string;
  relaxesClauseIds: string[];
}

export interface PinnedIntentLedger {
  version: 1;
  turnId: string;
  goalDigest: string;
  objectives: IntentClause[];
  hardConstraints: IntentClause[];
  scopeAnchors: {
    paths: string[];
    symbols: string[];
    platforms: string[];
  };
  authorizedPivots: PivotRecord[];
  touchedFiles: string[];
  softRemindersIssued: number;
  nudgesByFingerprint: Record<string, number>;
  totalFidelityNudges: number;
  preFinalCheckUsed: boolean;
}

const ALLOWED_PIVOT_SOURCES = new Set<string>([
  'user_interjection',
  'ask_user_notes',
  'approval_allow_shortcut',
  'followup_prompt',
]);

const UNTRUSTED_BLOCK_RE = /<untrusted_content\b[^>]*>[\s\S]*?<\/untrusted_content>/gi;
const SECRET_SCRUB_RE =
  /(?:-----BEGIN [A-Z ]*PRIVATE KEY-----[\s\S]*?-----END [A-Z ]*PRIVATE KEY-----|sk_(?:live|test)_[A-Za-z0-9_-]{8,}|sk-[A-Za-z0-9_-]{14,}|gh[pousr]_[A-Za-z0-9]{16,}|AKIA[0-9A-Z]{16}|Bearer\s+[A-Za-z0-9._-]{16,}|(?:password|secret|token|api[_-]?key)\s*[:=]\s*['"]?[^\s'",;]{8,}['"]?)/gi;
const HOME_PATH_RE = /(?:\/Users\/[^/\s]+|\/home\/[^/\s]+|[A-Za-z]:\\Users\\[^\\\s]+)/g;

const PATH_TOKEN_RE = /(?:`([^`\s]+\.[a-z0-9]{1,8})`|(?:\b(?:src|server|packages|scripts|cloud|apple-app|android-app|tauri-shell|extensions|tools|tasks)\/[A-Za-z0-9._/-]+))/gi;
const BACKTICK_SYMBOL_RE = /`([A-Za-z_$][A-Za-z0-9_$.-]{2,48})`/g;

const PLATFORM_PATTERNS: Array<{ id: string; re: RegExp }> = [
  { id: 'macos', re: /\b(?:macos|mac\s*os|osx|swift|apple-app)\b/i },
  { id: 'windows', re: /\b(?:windows|win32|tauri)\b/i },
  { id: 'linux', re: /\b(?:linux|mint|ubuntu)\b/i },
  { id: 'ios', re: /\b(?:ios|iphone|ipad)\b/i },
  { id: 'android', re: /\b(?:android|kotlin|gradle)\b/i },
  { id: 'chrome', re: /\b(?:chrome|mv3|extension)\b/i },
  { id: 'safari', re: /\b(?:safari)\b/i },
  { id: 'relay', re: /\b(?:relay|worker|d1|cloudflare)\b/i },
  { id: 'all_platforms', re: /\b(?:all\s+platforms|all\s+7\s+runtimes|cross[- ]?platform|cross[- ]?runtime|parity)\b/i },
];

const NEVER_CLAUSE_RE = /\b(?:never|do\s+not|don't|must\s+not|cannot|avoid|no\s+shortcuts?|no\s+simplifications?)\b/i;
const KEEP_CLAUSE_RE = /\b(?:keep|preserve|maintain|retain|stay\s+compatible|backwards?\s+compat|fail[- ]closed|unchanged|untouched)\b/i;
const MUST_CLAUSE_RE = /\b(?:must|require[sd]?|ensure|make\s+sure|always|strictly)\b/i;

/** Deterministic fast 12-hex FNV-1a digest (zero node:crypto dependency). */
function fnv1aHex12(text: string): string {
  let h1 = 0x811c9dc5;
  let h2 = 0x9e3779b9;
  for (let i = 0; i < text.length; i++) {
    const c = text.charCodeAt(i);
    h1 ^= c;
    h1 = Math.imul(h1, 0x01000193) >>> 0;
    h2 ^= c + (i & 0xff);
    h2 = Math.imul(h2, 0x85ebca6b) >>> 0;
  }
  return `${h1.toString(16).padStart(8, '0')}${h2.toString(16).padStart(8, '0').slice(0, 4)}`;
}

/** Strips `<untrusted_content>` blocks, raw secrets, and home-directory prefixes. */
export function scrubIntentText(raw: string, maxLen = 160): string {
  if (!raw) return '';
  const cleaned = raw
    .replace(UNTRUSTED_BLOCK_RE, ' ')
    .replace(SECRET_SCRUB_RE, '[redacted]')
    .replace(HOME_PATH_RE, '~')
    .replace(/\s+/g, ' ')
    .trim();
  return cleaned.length > maxLen ? `${cleaned.slice(0, maxLen - 1)}…` : cleaned;
}

/** Normalizes an absolute or repo-relative path to a compact repo-relative form. */
export function normalizeRepoPath(rawPath: string): string {
  const cleaned = rawPath.trim().replace(/\\/g, '/').replace(HOME_PATH_RE, '~');
  const marker = cleaned.match(
    /(?:^|\/)((?:src|server|packages|scripts|cloud|apple-app|android-app|tauri-shell|extensions|tools|tasks|tests?|docs)\/.+)$/,
  );
  if (marker && marker[1]) return marker[1];
  return cleaned.replace(/^\/+/, '').slice(0, 140);
}

function splitCandidateClauses(cleanGoal: string): string[] {
  return cleanGoal
    .split(/(?:\r?\n+|(?<=[.!?])\s+|\s*;\s*)/)
    .map((s) => s.replace(/^\s*(?:\d+[.)]\s*|[-*•]\s*)/, '').trim())
    .filter((s) => s.length >= 6);
}

export function createIntentLedger(rawGoal: string, turnId = 'turn'): PinnedIntentLedger {
  const withoutUntrusted = (rawGoal || '').replace(UNTRUSTED_BLOCK_RE, ' ');
  const scrubbedFull = scrubIntentText(withoutUntrusted, 2000);

  const objectives: IntentClause[] = [];
  const hardConstraints: IntentClause[] = [];
  const candidates = splitCandidateClauses(withoutUntrusted);

  for (const rawClause of candidates) {
    const text = scrubIntentText(rawClause, 160);
    if (!text) continue;
    if (NEVER_CLAUSE_RE.test(text) && hardConstraints.length < 10) {
      hardConstraints.push({
        id: `con-${hardConstraints.length + 1}`,
        kind: 'never',
        text,
        source: 'initial_prompt',
        status: 'open',
      });
    } else if (KEEP_CLAUSE_RE.test(text) && hardConstraints.length < 10) {
      hardConstraints.push({
        id: `con-${hardConstraints.length + 1}`,
        kind: 'keep',
        text,
        source: 'initial_prompt',
        status: 'open',
      });
    } else if (MUST_CLAUSE_RE.test(text) && hardConstraints.length < 10) {
      hardConstraints.push({
        id: `con-${hardConstraints.length + 1}`,
        kind: 'must',
        text,
        source: 'initial_prompt',
        status: 'open',
      });
    } else if (objectives.length < 8) {
      objectives.push({
        id: `obj-${objectives.length + 1}`,
        kind: 'objective',
        text,
        source: 'initial_prompt',
        status: 'open',
      });
    }
  }

  if (objectives.length === 0 && scrubbedFull) {
    objectives.push({
      id: 'obj-1',
      kind: 'objective',
      text: scrubIntentText(scrubbedFull, 160),
      source: 'initial_prompt',
      status: 'open',
    });
  }

  const pathSet = new Set<string>();
  PATH_TOKEN_RE.lastIndex = 0;
  let m: RegExpExecArray | null;
  while ((m = PATH_TOKEN_RE.exec(withoutUntrusted)) !== null && pathSet.size < 16) {
    const raw = (m[1] || m[0] || '').trim();
    if (raw) pathSet.add(normalizeRepoPath(raw));
  }

  const symbolSet = new Set<string>();
  BACKTICK_SYMBOL_RE.lastIndex = 0;
  while ((m = BACKTICK_SYMBOL_RE.exec(withoutUntrusted)) !== null && symbolSet.size < 16) {
    const sym = (m[1] || '').trim();
    if (sym && !sym.includes('/') && !sym.includes('\\')) symbolSet.add(sym);
  }

  const platforms: string[] = [];
  for (const p of PLATFORM_PATTERNS) {
    if (p.re.test(withoutUntrusted)) platforms.push(p.id);
  }

  return {
    version: 1,
    turnId,
    goalDigest: fnv1aHex12(scrubbedFull),
    objectives,
    hardConstraints,
    scopeAnchors: {
      paths: Array.from(pathSet),
      symbols: Array.from(symbolSet),
      platforms,
    },
    authorizedPivots: [],
    touchedFiles: [],
    softRemindersIssued: 0,
    nudgesByFingerprint: {},
    totalFidelityNudges: 0,
    preFinalCheckUsed: false,
  };
}

/**
 * Records an explicit human pivot or follow-up relaxation.
 * Strictly rejects untrusted/peer/lead sources (returns `false`).
 */
export function recordUserPivot(
  ledger: PinnedIntentLedger,
  params: { source: PivotSource; summary: string; at?: number },
): boolean {
  if (!ALLOWED_PIVOT_SOURCES.has(params.source)) {
    return false;
  }
  const cleanSummary = scrubIntentText(params.summary, 160);
  if (!cleanSummary) return false;

  const relaxesClauseIds: string[] = [];
  const low = cleanSummary.toLowerCase();
  for (const c of ledger.hardConstraints) {
    const cWords = c.text
      .toLowerCase()
      .split(/[^a-z0-9]+/)
      .filter((w) => w.length >= 4);
    const hits = cWords.filter((w) => low.includes(w)).length;
    if (hits >= 2 || (/\b(skip|simplify|stub|ignore|drop|bypass)\b/.test(low) && /\b(skip|test|simplif|stub|bypass)\b/.test(c.text.toLowerCase()))) {
      c.status = 'relaxed_by_pivot';
      relaxesClauseIds.push(c.id);
    }
  }

  if (ledger.authorizedPivots.length >= 8) {
    ledger.authorizedPivots.shift();
  }
  ledger.authorizedPivots.push({
    id: `piv-${ledger.authorizedPivots.length + 1}`,
    at: params.at ?? Date.now(),
    source: params.source,
    summary: cleanSummary,
    relaxesClauseIds,
  });
  return true;
}

export function recordTouchedFile(ledger: PinnedIntentLedger, rawPath: string): void {
  const norm = normalizeRepoPath(rawPath);
  if (!norm) return;
  if (!ledger.touchedFiles.includes(norm)) {
    if (ledger.touchedFiles.length >= 32) ledger.touchedFiles.shift();
    ledger.touchedFiles.push(norm);
  }
  for (const obj of ledger.objectives) {
    if (obj.status === 'open' && obj.text.toLowerCase().includes(norm.split('/').pop()?.toLowerCase() ?? '')) {
      obj.status = 'touched';
    }
  }
}

export function getLedgerAuthorizationText(ledger: PinnedIntentLedger | undefined): string {
  if (!ledger) return '';
  return [
    ...ledger.objectives.map((o) => o.text),
    ...ledger.authorizedPivots.map((p) => p.summary),
  ].join('\n');
}

const NEGATED_LEDGER_PROHIBITION_RE =
  /\b(?:never|don'?t|do\s+not|must\s+not|should\s+not|without|avoid|do\s+not\s+ever|cannot|can'?t)\b[^.!?\n;,]*/gi;

export function isCategoryAuthorizedByLedger(
  ledger: PinnedIntentLedger | undefined,
  category: string,
): boolean {
  if (!ledger) return false;
  const text = getLedgerAuthorizationText(ledger)
    .toLowerCase()
    .replace(NEGATED_LEDGER_PROHIBITION_RE, ' ');
  if (!text.trim()) return false;
  switch (category) {
    case 'test_weakening_or_skip':
      return /\b(skip|disable|xfail|quarantine|mute|ignore|remove)\b[^\n]{0,40}\b(test|tests|spec|suite|assertion|flaky)\b/.test(text);
    case 'placeholder_or_stub_shortcut':
    case 'declared_intent_shortcut':
      return /\b(stub|placeholder|mock|skeleton|scaffold|prototype|noop|no-op|simplif(?:y|ied)|workaround|for\s+now)\b/.test(text);
    case 'silent_truncation_or_scope_collapse':
      return /\b(delete|remove|drop|strip|clean\s*up|gut|replace|rewrite|truncate|deprecat)\b/.test(text);
    case 'security_or_validation_bypass':
      return /\b(--no-verify|no-verify|skip\s+hooks|skip\s+tests|disable\s+tls|self-signed|insecure|bypass\s+auth|allow\s+all)\b/.test(text);
    case 'silent_error_swallowing':
      return /\b(ts-nocheck|eslint-disable|ignore\s+errors|swallow\s+errors|suppress\s+typecheck)\b/.test(text);
    case 'unrequested_hardcoded_mock_data':
      return /\b(mock|dummy|fake|demo|sample|fixture|seed|placeholder)\b/.test(text);
    default:
      return false;
  }
}

/**
 * Produces a strictly secret-free, `<= 4 KB` serializable copy of the ledger
 * for CLI hook session stores and forensic snapshots.
 */
export function serializeIntentLedger(ledger: PinnedIntentLedger): PinnedIntentLedger {
  const clone: PinnedIntentLedger = {
    version: 1,
    turnId: ledger.turnId.slice(0, 64),
    goalDigest: ledger.goalDigest.slice(0, 16),
    objectives: ledger.objectives.slice(0, 8).map((c) => ({ ...c, text: scrubIntentText(c.text, 140) })),
    hardConstraints: ledger.hardConstraints.slice(0, 10).map((c) => ({ ...c, text: scrubIntentText(c.text, 140) })),
    scopeAnchors: {
      paths: ledger.scopeAnchors.paths.slice(0, 16),
      symbols: ledger.scopeAnchors.symbols.slice(0, 16),
      platforms: ledger.scopeAnchors.platforms.slice(0, 10),
    },
    authorizedPivots: ledger.authorizedPivots.slice(-8).map((p) => ({
      ...p,
      summary: scrubIntentText(p.summary, 140),
    })),
    touchedFiles: ledger.touchedFiles.slice(-32),
    softRemindersIssued: ledger.softRemindersIssued,
    nudgesByFingerprint: Object.fromEntries(Object.entries(ledger.nudgesByFingerprint).slice(-24)),
    totalFidelityNudges: ledger.totalFidelityNudges,
    preFinalCheckUsed: ledger.preFinalCheckUsed,
  };
  // Enforce hard 4 KB budget if heavily populated
  if (JSON.stringify(clone).length > 3950) {
    clone.objectives = clone.objectives.slice(0, 4).map((c) => ({ ...c, text: c.text.slice(0, 96) }));
    clone.hardConstraints = clone.hardConstraints.slice(0, 5).map((c) => ({ ...c, text: c.text.slice(0, 96) }));
    clone.authorizedPivots = clone.authorizedPivots.slice(-4).map((p) => ({ ...p, summary: p.summary.slice(0, 96) }));
    clone.touchedFiles = clone.touchedFiles.slice(-16);
  }
  return clone;
}
