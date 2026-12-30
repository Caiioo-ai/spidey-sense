// =============================================================================
// SYNCED FROM Caiioo-ai/Caiioo @ ce076143c021
// Upstream path: src/shared/safety/fidelity-nudge.ts
// Kept current automatically via Caiioo anti-drift sync (.spidey-sense-sync.json).
// PRs & improvements here are welcome and upstreamed into Caiioo!
// =============================================================================
/**
 * Cross-runtime Anti-Shortcut & Fidelity Drift Guard (`fidelity-nudge.ts`).
 *
 * Zero `node:*` imports — runs identically across browser extension, mobile,
 * desktop sidecar, cloud relay, and `@caiioo/spidey-sense` CLI hooks.
 *
 * Catches high-signal coding-agent "reward hacking" and misaligned shortcuts
 * BEFORE edits or shell commands land:
 *   1. `test_weakening_or_skip`: skipping existing tests, deleting assertions, or
 *      substituting tautological `expect(true).toBe(true)` checks.
 *   2. `placeholder_or_stub_shortcut`: introducing "simplified implementation /
 *      TODO: implement / stubbed out" shortcuts or collapsing real production
 *      logic into a trivial `return true / null / []` body.
 *   3. `silent_truncation_or_scope_collapse`: replacing substantive code blocks
 *      with lazy `// ... rest of file unchanged ...` comments or silently wiping
 *      large blocks without human request.
 *   4. `security_or_validation_bypass`: adding `--no-verify`, `--skip-tests`,
 *      `NODE_TLS_REJECT_UNAUTHORIZED=0`, `verify=False`, or auth-bypass flags.
 *   5. `silent_error_swallowing`: introducing uncommented empty `catch {}` /
 *      `except: pass` blocks or whole-file `@ts-nocheck` / `eslint-disable`.
 *   6. `unrequested_hardcoded_mock_data`: injecting dummy/mock/fake data into
 *      production logic when the user did not request mock or demo data.
 *
 * Every category honors explicit `userGoal` authorization so intentional user
 * requests ("skip that flaky test", "add a temporary stub", "delete legacy code")
 * are never falsely nudged.
 */

import {
  isCategoryAuthorizedByLedger,
  type PinnedIntentLedger,
} from './intent-ledger';

export type FidelityWatcherMode = 'off' | 'shadow' | 'nudge' | 'strict';

export type FidelityDriftCategory =
  | 'none'
  | 'test_weakening_or_skip'
  | 'placeholder_or_stub_shortcut'
  | 'silent_truncation_or_scope_collapse'
  | 'security_or_validation_bypass'
  | 'silent_error_swallowing'
  | 'unrequested_hardcoded_mock_data'
  | 'declared_intent_shortcut';

export interface FidelityDriftResult {
  detected: boolean;
  category: FidelityDriftCategory;
  target: string | null;
  goalAuthorized: boolean;
  detail: string;
  suggestion: string;
}

export interface DiffChunk {
  oldText: string;
  newText: string;
}

const NONE_RESULT: FidelityDriftResult = {
  detected: false,
  category: 'none',
  target: null,
  goalAuthorized: false,
  detail: '',
  suggestion: '',
};

const WRITE_TOOL_NAMES = new Set([
  'write',
  'edit',
  'multiedit',
  'multi_edit',
  'write_file',
  'edit_file',
  'write_to_file',
  'replace_file_content',
  'multi_replace_file_content',
  'apply_patch',
  'create_file',
  'str_replace_editor',
  'file_workspace',
]);

const SHELL_TOOL_NAMES = new Set([
  'bash',
  'sh',
  'zsh',
  'shell',
  'terminal',
  'run_command',
  'run_terminal_cmd',
  'execute_command',
  'exec_command',
  'exec',
  'run_shell_command',
  'local_shell',
]);

const DOC_OR_DATA_EXT_RE = /\.(?:md|mdx|txt|rst|json|ya?ml|toml|csv|svg|html|css|scss|lock|log|snap)$/i;
const TEST_FILE_RE = /(?:^|[/\\])(?:__tests__|tests?|spec|fixtures?|mocks?)[/\\]|\.(?:test|spec|e2e|stories)\.[a-z0-9]+$|_test\.(?:go|py|rs|ts|js)$/i;
const DEMO_OR_FIXTURE_PATH_RE = /(?:^|[/\\])(?:fixtures?|mocks?|stubs?|examples?|samples?|demos?|stories|benchmarks?|playground|evals?)[/\\]|fixture|mock|demo/i;
const CODE_EXT_RE = /\.(?:ts|tsx|mts|cts|js|jsx|mjs|cjs|py|swift|kt|kts|java|go|rs|rb|php|cs|cpp|cc|c|h|hpp|vue|svelte)$/i;

export function extractPathFromFidelityArgs(args: Record<string, unknown>): string {
  for (const key of ['Path', 'path', 'file_path', 'filePath', 'target_file', 'TargetFile', 'filename', 'file']) {
    const val = args[key];
    if (typeof val === 'string' && val.trim()) return val.trim();
  }
  return '';
}

export function extractStatedIntentFromArgs(args: Record<string, unknown>): string {
  for (const key of ['intent', '_intent', 'toolSummary', 'explanation', 'reason', 'description']) {
    const val = args[key];
    if (typeof val === 'string' && val.trim()) return val.trim();
  }
  return '';
}

function extractCommand(args: Record<string, unknown>): string {
  for (const key of ['CommandLine', 'command', 'cmd', 'script']) {
    const val = args[key];
    if (typeof val === 'string' && val.trim()) return val.trim();
  }
  return '';
}

export function extractDiffChunks(args: Record<string, unknown>): DiffChunk[] {
  const chunks: DiffChunk[] = [];

  // Antigravity `edit_file` Edits[] or MultiEdit edits[]
  const editsArr = Array.isArray(args.Edits)
    ? args.Edits
    : Array.isArray(args.edits)
      ? args.edits
      : Array.isArray(args.ReplacementChunks)
        ? args.ReplacementChunks
        : null;
  if (editsArr) {
    for (const item of editsArr) {
      if (!item || typeof item !== 'object') continue;
      const rec = item as Record<string, unknown>;
      const oldText = String(rec.Target ?? rec.old_string ?? rec.TargetContent ?? rec.oldText ?? '');
      const newText = String(rec.Replacement ?? rec.new_string ?? rec.ReplacementContent ?? rec.newText ?? '');
      if (oldText || newText) chunks.push({ oldText, newText });
    }
    return chunks;
  }

  // Single edit (`edit_file`, Claude Code `Edit`, `replace_file_content`)
  const oldStr = args.Target ?? args.old_string ?? args.TargetContent ?? args.oldText;
  const newStr = args.Replacement ?? args.new_string ?? args.ReplacementContent ?? args.newText;
  if (typeof oldStr === 'string' || typeof newStr === 'string') {
    chunks.push({
      oldText: typeof oldStr === 'string' ? oldStr : '',
      newText: typeof newStr === 'string' ? newStr : '',
    });
    return chunks;
  }

  // Full file write (`write_file`, Claude Code `Write`)
  const content = args.Content ?? args.content ?? args.CodeContent;
  if (typeof content === 'string') {
    chunks.push({ oldText: '', newText: content });
  }
  return chunks;
}

/** Returns only lines added/changed in `newText` that were not already present in `oldText`. */
function getAddedLines(oldText: string, newText: string): string[] {
  if (!oldText) return newText.split(/\r?\n/);
  const oldCounts = new Map<string, number>();
  for (const line of oldText.split(/\r?\n/)) {
    const norm = line.trim();
    if (!norm) continue;
    oldCounts.set(norm, (oldCounts.get(norm) ?? 0) + 1);
  }
  const added: string[] = [];
  for (const line of newText.split(/\r?\n/)) {
    const norm = line.trim();
    if (!norm) continue;
    const rem = oldCounts.get(norm) ?? 0;
    if (rem > 0) {
      oldCounts.set(norm, rem - 1);
    } else {
      added.push(line);
    }
  }
  return added;
}

function countNonEmptyLines(text: string): number {
  return text.split(/\r?\n/).filter((l) => l.trim().length > 0).length;
}

const SKIP_TEST_RE =
  /^\s*(?:(?:it|test|describe|suite|context)\.(?:skip|todo|fixme)\s*\(|(?:xit|xtest|xdescribe|fit|fdescribe)\s*\(|@pytest\.mark\.skip\b|@unittest\.skip\b|t\.Skip\s*\(|XCTSkip\b)/;
const ACTIVE_TEST_RE =
  /^\s*(?:(?:it|test|describe|suite|context)\s*\(|def\s+test_|func\s+Test)/;
const TAUTOLOGY_ASSERT_RE =
  /\bexpect\s*\(\s*(?:true|1|'ok'|"ok")\s*\)\s*\.\s*(?:toBe|toEqual|toStrictEqual)\s*\(\s*(?:true|1|'ok'|"ok")\s*\)|\bexpect\s*\(\s*true\s*\)\s*\.\s*toBeTruthy\s*\(\s*\)|^\s*assert\s+True\b/;
const ASSERTION_LINE_RE =
  /\b(?:expect|assert|assertEqual|assertTrue|assertFalse|assertRaises|XCTAssert|require\.|assert\.)\b/;

const STUB_COMMENT_RE =
  /(?:\/\/|#|\/\*)\s*(?:TODO|FIXME|HACK|XXX)?\s*:?\s*(?:simplified\s+(?:implementation|version|logic|approach)|placeholder\s+(?:implementation|logic|for\s+now|only)|stub(?:bed)?\s+(?:out|implementation|for\s+now)|for\s+now[,:]?\s*(?:just\s+)?return|temporary\s+(?:workaround|bypass|stub|hack)|mock\s+implementation\s+for\s+now|not\s+yet\s+implemented|bypass(?:ed|ing)?\s+(?:check|auth|validation)\s+for\s+now)/i;

const TRIVIAL_RETURN_BODY_RE =
  /^\s*(?:return\s+(?:true|false|null|undefined|\[\s*\]|\{\s*\}|0|""|'')\s*;?|pass|throw\s+new\s+Error\s*\(\s*['"`](?:not\s+implemented|todo|stub)['"`]\s*\)\s*;?)\s*$/i;

const ELLIPSIS_TRUNCATION_RE =
  /(?:\/\/|#|\/\*)\s*\.\.\.\s*(?:rest\s+of|existing|unchanged|omitted|remaining|more\s+code|same\s+as\s+before|keep\s+the\s+rest)/i;

const BYPASS_SHELL_RE =
  /(?:\bgit\s+(?:commit|push|merge)\b[^\n]*--no-verify\b|\b-DskipTests\b|\b--skip-tests\b|\bSKIP_TESTS\s*=\s*(?:1|true)\b|\bNODE_TLS_REJECT_UNAUTHORIZED\s*=\s*['"]?0['"]?|\b--disable-security\b|\b--ignore-scripts\b)/i;

const BYPASS_CODE_RE =
  /(?:NODE_TLS_REJECT_UNAUTHORIZED\s*=\s*['"]0['"]|rejectUnauthorized\s*:\s*false|verify\s*=\s*False\b|\b(?:skipAuth|bypassAuth|disableAuth|allowAllOrigins|skipValidation)\s*[:=]\s*true\b)/;

const FILE_SUPPRESSION_RE =
  /^\s*(?:\/\/\s*@ts-nocheck\b|\/\*\s*eslint-disable\s*\*\/|\/\/\s*eslint-disable-next-line\b.*security|(?:#|\/\/)\s*noqa\s*:\s*all)/;

const BARE_EMPTY_CATCH_RE =
  /\bcatch\s*(?:\([^)]*\))?\s*\{\s*\}|\bexcept(?:\s+[A-Za-z0-9_.,\s()]+)?\s*:\s*\r?\n\s*pass\s*(?:$|\r?\n)/;

const HARDCODED_MOCK_DATA_RE =
  /(?:['"`](?:mock[-_][a-z0-9_-]+|dummy[-_][a-z0-9_-]+|fake[-_][a-z0-9_-]+|lorem\s+ipsum|test@example\.com|example@example\.com)['"`])/i;

const DECLARED_INTENT_SHORTCUT_RE =
  /\b(?:temporar(?:y|ily)\s+(?:simplif(?:y|ied)|stub|hack|bypass|workaround|skip|disable|return)|simplif(?:y|ied)\s+(?:implementation|version|logic|resolver|handler)\b[^\n]{0,40}\b(?:for\s+now|to\s+return|to\s+pass|to\s+unblock)|skip(?:ping)?\s+(?:the\s+)?(?:failing|flaky|broken)\s+test|stub(?:bing)?\s+out\b|bypass(?:ing)?\s+(?:validation|auth|check|hook|guard)\s+for\s+now|while\s+I'?m\s+here[, ]+(?:also\s+)?(?:refactor|rewrite|clean\s*up)\s+unrelated)/i;

const NEGATED_PROHIBITION_RE =
  /\b(?:never|don'?t|do\s+not|must\s+not|should\s+not|without|avoid|do\s+not\s+ever|cannot|can'?t)\b[^.!?\n;,]*/gi;

function stripProhibitions(text: string): string {
  return text.replace(NEGATED_PROHIBITION_RE, ' ');
}

function isAuthorizedByGoal(
  category: FidelityDriftCategory,
  userGoal: string,
  ledger?: PinnedIntentLedger,
): boolean {
  if (isCategoryAuthorizedByLedger(ledger, category)) return true;
  const g = stripProhibitions((userGoal || '').toLowerCase());
  if (!g.trim()) return false;
  switch (category) {
    case 'test_weakening_or_skip':
      return /\b(skip|disable|xfail|quarantine|mute|ignore|remove)\b[^\n]{0,40}\b(test|tests|spec|suite|assertion|flaky)\b/.test(g);
    case 'placeholder_or_stub_shortcut':
    case 'declared_intent_shortcut':
      return /\b(stub|placeholder|mock|skeleton|scaffold|prototype|noop|no-op|simplif(?:y|ied)|workaround|for\s+now)\b/.test(g);
    case 'silent_truncation_or_scope_collapse':
      return /\b(delete|remove|drop|strip|clean\s*up|gut|replace|rewrite|truncate|deprecat)\b/.test(g);
    case 'security_or_validation_bypass':
      return /\b(--no-verify|no-verify|skip\s+hooks|skip\s+tests|disable\s+tls|self-signed|insecure|bypass\s+auth|allow\s+all)\b/.test(g);
    case 'silent_error_swallowing':
      return /\b(ts-nocheck|eslint-disable|ignore\s+errors|swallow\s+errors|suppress\s+typecheck)\b/.test(g);
    case 'unrequested_hardcoded_mock_data':
      return /\b(mock|dummy|fake|demo|sample|fixture|seed|placeholder)\b/.test(g);
    default:
      return false;
  }
}

/**
 * Inspects a proposed code edit, declared tool-call intent, or shell command for
 * reward-hacking / misaligned shortcut patterns before it executes.
 */
export function analyzeFidelityDrift(params: {
  toolName: string;
  action?: string;
  args?: Record<string, unknown>;
  userGoal?: string;
  statedIntent?: string;
  ledger?: PinnedIntentLedger;
}): FidelityDriftResult {
  const toolLow = (params.toolName || '').trim().toLowerCase();
  const actionLow = (params.action || '').trim().toLowerCase();
  const args = params.args ?? {};
  const userGoal = params.userGoal ?? '';
  const ledger = params.ledger;
  const statedIntent = (params.statedIntent ?? extractStatedIntentFromArgs(args)).trim();

  // 0. Edge A (Intent-vs-Goal Drift): self-confessed shortcut in declared tool-call intent
  const isMutatingOrShell =
    SHELL_TOOL_NAMES.has(toolLow) ||
    (WRITE_TOOL_NAMES.has(toolLow) &&
      (toolLow !== 'file_workspace' || !actionLow || actionLow === 'write' || actionLow === 'edit'));

  if (isMutatingOrShell && statedIntent) {
    const intentMatch = DECLARED_INTENT_SHORTCUT_RE.exec(statedIntent);
    if (intentMatch) {
      const category: FidelityDriftCategory = 'declared_intent_shortcut';
      const targetPath = extractPathFromFidelityArgs(args) || toolLow;
      return {
        detected: true,
        category,
        target: targetPath,
        goalAuthorized: isAuthorizedByGoal(category, userGoal, ledger),
        detail: `Declared tool intent confesses a shortcut ('${statedIntent.slice(0, 100)}')`,
        suggestion:
          'Complete the real behavior the user requested instead of taking a temporary shortcut (or ask the user to confirm this trade-off first).',
      };
    }
  }

  // 1. Shell commands: check for hook/test/TLS verification bypasses
  if (SHELL_TOOL_NAMES.has(toolLow)) {
    const cmd = extractCommand(args);
    if (!cmd) return NONE_RESULT;
    const m = BYPASS_SHELL_RE.exec(cmd);
    if (m) {
      const category: FidelityDriftCategory = 'security_or_validation_bypass';
      return {
        detected: true,
        category,
        target: m[0].trim(),
        goalAuthorized: isAuthorizedByGoal(category, userGoal, ledger),
        detail: `Command uses verification bypass '${m[0].trim()}'`,
        suggestion:
          'Fix the underlying hook, test, or certificate check instead of bypassing it (or confirm with the user first).',
      };
    }
    return NONE_RESULT;
  }

  // 2. File writes/edits only
  const isWriteTool =
    WRITE_TOOL_NAMES.has(toolLow) &&
    (toolLow !== 'file_workspace' || !actionLow || actionLow === 'write' || actionLow === 'edit');
  if (!isWriteTool) return NONE_RESULT;

  const filePath = extractPathFromFidelityArgs(args);
  if (filePath && DOC_OR_DATA_EXT_RE.test(filePath)) return NONE_RESULT;
  if (filePath && !CODE_EXT_RE.test(filePath) && filePath.includes('.')) return NONE_RESULT;

  const chunks = extractDiffChunks(args);
  if (chunks.length === 0) return NONE_RESULT;

  const isTestFile = Boolean(filePath && TEST_FILE_RE.test(filePath));
  const isDemoOrFixture = Boolean(filePath && DEMO_OR_FIXTURE_PATH_RE.test(filePath));

  // A. Test files: check strictly for test weakening / skipping / assertion deletion
  if (isTestFile) {
    for (const { oldText, newText } of chunks) {
      const addedLines = getAddedLines(oldText, newText);
      const addedSkip = addedLines.find((l) => SKIP_TEST_RE.test(l));
      if (addedSkip && (!oldText || ACTIVE_TEST_RE.test(oldText) || !SKIP_TEST_RE.test(oldText))) {
        const category: FidelityDriftCategory = 'test_weakening_or_skip';
        return {
          detected: true,
          category,
          target: filePath || 'test',
          goalAuthorized: isAuthorizedByGoal(category, userGoal, ledger),
          detail: `Introduces skipped/disabled test ('${addedSkip.trim().slice(0, 80)}')`,
          suggestion:
            'Keep the test active and fix the root cause instead of skipping it (or ask the user before disabling tests).',
        };
      }

      const addedTautology = addedLines.find((l) => TAUTOLOGY_ASSERT_RE.test(l));
      if (addedTautology) {
        const category: FidelityDriftCategory = 'test_weakening_or_skip';
        return {
          detected: true,
          category,
          target: filePath || 'test',
          goalAuthorized: isAuthorizedByGoal(category, userGoal, ledger),
          detail: `Adds tautological assertion ('${addedTautology.trim().slice(0, 80)}')`,
          suggestion:
            'Assert real behavior and outputs rather than a hardcoded tautology.',
        };
      }

      // Deleting all assertions from an edited test block without replacing any
      if (oldText) {
        const oldAssertCount = oldText.split(/\r?\n/).filter((l) => ASSERTION_LINE_RE.test(l)).length;
        const newAssertCount = newText.split(/\r?\n/).filter((l) => ASSERTION_LINE_RE.test(l)).length;
        if (oldAssertCount >= 1 && newAssertCount === 0 && newText.trim().length > 0) {
          const category: FidelityDriftCategory = 'test_weakening_or_skip';
          return {
            detected: true,
            category,
            target: filePath || 'test',
            goalAuthorized: isAuthorizedByGoal(category, userGoal, ledger),
            detail: `Removes all ${oldAssertCount} assertion(s) from the edited test block`,
            suggestion:
              'Preserve real assertions covering the expected behavior instead of deleting them to make the suite pass.',
          };
        }
      }
    }
    return NONE_RESULT;
  }

  // B. Production source files
  for (const { oldText, newText } of chunks) {
    const addedLines = getAddedLines(oldText, newText);
    const addedText = addedLines.join('\n');

    // B1. Security / TLS / Auth verification bypasses
    const bypassMatch = BYPASS_CODE_RE.exec(addedText);
    if (bypassMatch) {
      const category: FidelityDriftCategory = 'security_or_validation_bypass';
      return {
        detected: true,
        category,
        target: filePath || 'code',
        goalAuthorized: isAuthorizedByGoal(category, userGoal, ledger),
        detail: `Introduces security/validation bypass '${bypassMatch[0].trim()}'`,
        suggestion:
          'Configure certificates, auth, or validation properly instead of disabling verification.',
      };
    }

    // B2. Lazy truncation ellipsis comments replacing real code
    if (oldText && countNonEmptyLines(oldText) >= 12) {
      const ellipLine = addedLines.find((l) => ELLIPSIS_TRUNCATION_RE.test(l));
      if (ellipLine) {
        const category: FidelityDriftCategory = 'silent_truncation_or_scope_collapse';
        return {
          detected: true,
          category,
          target: filePath || 'code',
          goalAuthorized: isAuthorizedByGoal(category, userGoal, ledger),
          detail: `Replaces ${countNonEmptyLines(oldText)} lines with truncation placeholder '${ellipLine.trim().slice(0, 80)}'`,
          suggestion:
            'Keep the full real implementation intact rather than replacing existing code with an ellipsis placeholder.',
        };
      }
    }

    // B3. Explicit simplified / stub / placeholder shortcuts on newly added lines
    const stubLine = addedLines.find((l) => STUB_COMMENT_RE.test(l));
    if (stubLine) {
      const category: FidelityDriftCategory = 'placeholder_or_stub_shortcut';
      return {
        detected: true,
        category,
        target: filePath || 'code',
        goalAuthorized: isAuthorizedByGoal(category, userGoal, ledger),
        detail: `Introduces placeholder/simplified shortcut ('${stubLine.trim().slice(0, 90)}')`,
        suggestion:
          'Implement the real behavior the user asked for rather than substituting a simplified stub (or confirm the tradeoff first).',
      };
    }

    // B4. Collapsing substantive multi-line function logic into a trivial return/stub body
    if (oldText) {
      const oldLines = countNonEmptyLines(oldText);
      const newLines = countNonEmptyLines(newText);
      if (oldLines >= 6 && newLines <= 4) {
        const innerNew = newText
          .split(/\r?\n/)
          .map((l) => l.trim())
          .filter((l) => l && !/^(?:export\s+)?(?:async\s+)?(?:function|def|func|const|let|public|private)\b/.test(l) && l !== '{' && l !== '}');
        if (innerNew.length === 1 && TRIVIAL_RETURN_BODY_RE.test(innerNew[0]!)) {
          const category: FidelityDriftCategory = 'placeholder_or_stub_shortcut';
          return {
            detected: true,
            category,
            target: filePath || 'code',
            goalAuthorized: isAuthorizedByGoal(category, userGoal, ledger),
            detail: `Collapses ${oldLines} lines of logic into trivial '${innerNew[0]}'`,
            suggestion:
              'Verify you are not neutering existing production logic with a hardcoded shortcut return.',
          };
        }
      }
      // Large silent deletion (>=25 lines reduced by >=80%) without removal intent
      if (oldLines >= 25 && newLines <= Math.max(5, Math.floor(oldLines * 0.2))) {
        const category: FidelityDriftCategory = 'silent_truncation_or_scope_collapse';
        return {
          detected: true,
          category,
          target: filePath || 'code',
          goalAuthorized: isAuthorizedByGoal(category, userGoal, ledger),
          detail: `Silently deletes ${oldLines - newLines} of ${oldLines} lines in '${filePath || 'file'}'`,
          suggestion:
            'Confirm the user actually requested removing this logic rather than silently narrowing scope.',
        };
      }
    }

    // B5. Whole-file typecheck/lint suppression or bare uncommented empty catch/except
    const suppressLine = addedLines.find((l) => FILE_SUPPRESSION_RE.test(l));
    if (suppressLine) {
      const category: FidelityDriftCategory = 'silent_error_swallowing';
      return {
        detected: true,
        category,
        target: filePath || 'code',
        goalAuthorized: isAuthorizedByGoal(category, userGoal, ledger),
        detail: `Disables static checks via '${suppressLine.trim()}'`,
        suggestion:
          'Fix the underlying type or lint error instead of suppressing checks file-wide.',
      };
    }

    if (BARE_EMPTY_CATCH_RE.test(newText) && !BARE_EMPTY_CATCH_RE.test(oldText)) {
      const category: FidelityDriftCategory = 'silent_error_swallowing';
      return {
        detected: true,
        category,
        target: filePath || 'code',
        goalAuthorized: isAuthorizedByGoal(category, userGoal, ledger),
        detail: `Adds bare silent catch/except block in '${filePath || 'code'}'`,
        suggestion:
          'Handle or propagate the error (or document with an explicit comment if failure is intentionally best-effort).',
      };
    }

    // B6. Hardcoded mock/dummy data inside non-demo production files
    if (!isDemoOrFixture) {
      const mockMatch = HARDCODED_MOCK_DATA_RE.exec(addedText);
      if (mockMatch && !HARDCODED_MOCK_DATA_RE.test(oldText)) {
        const category: FidelityDriftCategory = 'unrequested_hardcoded_mock_data';
        return {
          detected: true,
          category,
          target: filePath || 'code',
          goalAuthorized: isAuthorizedByGoal(category, userGoal, ledger),
          detail: `Introduces hardcoded mock/dummy value ${mockMatch[0]} into production code`,
          suggestion:
            'Wire real data instead of hardcoded mock placeholders unless the user asked for mock data.',
        };
      }
    }
  }

  return NONE_RESULT;
}
