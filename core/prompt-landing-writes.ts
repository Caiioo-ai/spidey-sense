// =============================================================================
// SYNCED FROM Caiioo-ai/Caiioo @ 7a358f7a8f50
// Upstream path: src/shared/prompt-landing-writes.ts
// Kept current automatically via Caiioo anti-drift sync (.spidey-sense-sync.json).
// PRs & improvements here are welcome and upstreamed into Caiioo!
// =============================================================================
/**
 * Writes that land in a prompt — the ones a standing approval must not cover.
 *
 * Two kinds of text are read back later as instructions: what lands in the
 * SYSTEM prompt (below), and a scheduled task's prompt, which runs later as
 * an unattended turn — a planted task acts with no one watching (owner
 * decision 2026-09-22: creating or editing one always asks; deleting one
 * does not, it plants nothing).
 *
 * Every later turn reads these back as instructions: userMemory under "User
 * Preferences", user_profile and mode variables through the variable
 * resolver, a mode's persona, a skill through the skills manifest and
 * use_skill. A help_tools approval given for the thread, or permanently, was
 * given for whatever write prompted it (a theme change); it must not let text
 * injected by a page or an email plant a standing instruction. So these ask
 * every time (agent-graph.ts `checkApprovalRequired`), and an unattended run
 * — which has no one to ask — is refused as before.
 *
 * Compiled in, like the untrusted-content trust table: a hub manifest must not
 * be able to declare a prompt-landing domain harmless.
 */

/** Domains whose every create / update / delete lands in the prompt. */
const PROMPT_LANDING_DOMAINS: ReadonlySet<string> = new Set(['user_profile', 'mode_variables', 'modes', 'skills']);

/** Settings keys read into the system prompt (agent-runner, variable-resolver). */
export const PROMPT_LANDING_SETTINGS: ReadonlySet<string> = new Set([
  'userMemory',
  'customInstructions',
  'systemPromptOverride',
  'systemPrompt',
  'baseSystemPrompt',
  'userVariables',
  'modeVariables',
  'modeContextTemplates',
  'customUserProfileVariables',
  'actionInstructions',
  'harnessOverlay',
]);

const WRITE_ACTIONS: ReadonlySet<string> = new Set(['create', 'update', 'delete']);

/** Domains where only some write actions land in a prompt. */
const PROMPT_LANDING_DOMAIN_ACTIONS: Readonly<Record<string, ReadonlySet<string>>> = {
  scheduled_tasks: new Set(['create', 'update']),
};

/** Item fields that hold the instruction text itself; the approval card shows them first. */
const PROMPT_LANDING_ITEM_FIELDS: ReadonlySet<string> = new Set(['prompt']);

export function isPromptLandingWrite(toolName: string, args: Record<string, unknown> | undefined): boolean {
  if (!args) return false;
  const action = typeof args.action === 'string' ? args.action : '';
  // `<pebble_notebook>` injects stored entries directly into future system/tail prompts,
  // so `upsert` requires explicit per-write consent just like userMemory/skills.
  if (toolName === 'pebble_notebook') {
    return action === 'upsert';
  }
  if (toolName !== 'help_tools') return false;
  if (!WRITE_ACTIONS.has(action)) return false;
  const domain = typeof args.domain === 'string' ? args.domain : '';
  if (PROMPT_LANDING_DOMAINS.has(domain)) return true;
  if (Object.prototype.hasOwnProperty.call(PROMPT_LANDING_DOMAIN_ACTIONS, domain)) return PROMPT_LANDING_DOMAIN_ACTIONS[domain].has(action);
  if (domain !== 'settings') return false;
  const keys = [
    ...(args.updates && typeof args.updates === 'object' ? Object.keys(args.updates) : []),
    ...(typeof args.key === 'string' ? [args.key] : []),
  ];
  return keys.some((key) => PROMPT_LANDING_SETTINGS.has(key));
}

/** One field of a prompt-landing write, with the literal text that will be stored. */
export interface PromptLandingField {
  key: string;
  value: string;
}

/**
 * What the saved text becomes, which decides what the card says it means:
 * instructions read into every later conversation (memory, profile and mode
 * variables, settings), a plain display name (`userName` on `user_profile`),
 * a mode's prompt (conversations in that mode), a skill (whenever it is used),
 * or a scheduled task (run on its schedule, unattended).
 */
export type PromptLandingKind = 'instructions' | 'userName' | 'mode' | 'skill' | 'scheduledTask';

const MAX_DISPLAY_NAME_LENGTH = 60;
const MAX_DISPLAY_NAME_WORDS = 5;
const NAME_HONORIFIC_OR_SUFFIX = /^(?:mr|mrs|ms|mx|dr|prof|jr|sr|st|rev|hon|gen|col|capt|lt|sgt|phd|md|esq|[a-z])\.$/i;

/**
 * True only when `value` looks like a plain personal display name rather than
 * a multi-sentence instruction, URL, markup payload, or prompt injection.
 * Anything that does not pass falls back to the strict `instructions` warning.
 */
export function isBenignDisplayName(value: string): boolean {
  const trimmed = value.trim();
  if (!trimmed || trimmed.length > MAX_DISPLAY_NAME_LENGTH) return false;
  if (/[\r\n<>[\]{}`:;!?/\\|="*~#$%^@&]/.test(trimmed)) return false;
  const words = trimmed.split(/\s+/);
  if (words.length > MAX_DISPLAY_NAME_WORDS) return false;
  if (trimmed.includes(',') && (words.length > 2 || trimmed.split(',').length > 2)) return false;
  for (const word of words) {
    if (!word.includes('.')) continue;
    const parts = word.split('.').filter(Boolean);
    const allInitials = parts.length > 0 && parts.every((p) => p.length === 1 && /^\p{L}$/u.test(p));
    if (allInitials) continue;
    if (word.endsWith('.') && NAME_HONORIFIC_OR_SUFFIX.test(word)) continue;
    return false;
  }
  return true;
}

const KIND_BY_DOMAIN: Readonly<Record<string, PromptLandingKind>> = {
  modes: 'mode',
  skills: 'skill',
  scheduled_tasks: 'scheduledTask',
};

export interface PromptLandingWriteContent {
  action: 'create' | 'update' | 'delete';
  kind: PromptLandingKind;
  /** How an update meets what is already saved; `replace` when the call names none. */
  mode: 'replace' | 'append' | 'prepend';
  /** The item the call names (`key`): the mode, skill or variable changed or deleted. */
  target?: string;
  fields: PromptLandingField[];
}

function literal(value: unknown): string {
  return typeof value === 'string' ? value : JSON.stringify(value, null, 2) ?? String(value);
}

/**
 * What a prompt-landing write would store, as literal text — so the approval
 * card shows the words that will be read back as instructions, not the
 * model's description of them. Every field the call carries is shown, the
 * prompt-landing ones first: approving saves them all.
 */
export function describePromptLandingWrite(args: Record<string, unknown>): PromptLandingWriteContent {
  // Pebble Notebook `upsert`: surface the literal entry text (and optional actionPrompt / kind)
  // that will be rendered into `<pebble_notebook>` on future turns.
  if (args.action === 'upsert') {
    const action: 'create' | 'update' = typeof args.id === 'string' && args.id ? 'update' : 'create';
    const target = typeof args.key === 'string' && args.key
      ? args.key
      : (typeof args.id === 'string' && args.id ? args.id : undefined);
    const fields: PromptLandingField[] = [];
    if (args.text !== undefined) fields.push({ key: 'text', value: literal(args.text) });
    if (args.actionPrompt !== undefined) fields.push({ key: 'actionPrompt', value: literal(args.actionPrompt) });
    if (args.kind !== undefined) fields.push({ key: 'kind', value: literal(args.kind) });
    return { action, kind: 'instructions', mode: 'replace', ...(target ? { target } : {}), fields };
  }
  const action = args.action === 'create' || args.action === 'delete' ? args.action : 'update';
  const mode = args.update_mode === 'append' || args.update_mode === 'prepend' ? args.update_mode : 'replace';
  const target = typeof args.key === 'string' && args.key ? args.key : undefined;
  let source = action === 'delete' ? undefined : action === 'create' ? args.item : args.updates;
  // The tool accepts a create item as a JSON string (configuration-tool.ts `create`).
  if (typeof source === 'string') {
    try { source = JSON.parse(source); } catch { /* shown as the literal string */ }
  }
  const record = source && typeof source === 'object' && !Array.isArray(source) ? source as Record<string, unknown> : undefined;
  const fields = record
    ? Object.entries(record).map(([key, value]) => ({ key, value: literal(value) }))
    : source === undefined ? [] : [{ key: '', value: literal(source) }];
  const lands = (key: string) => PROMPT_LANDING_SETTINGS.has(key) || PROMPT_LANDING_ITEM_FIELDS.has(key);
  fields.sort((a, b) => Number(lands(b.key)) - Number(lands(a.key)));
  const domain = typeof args.domain === 'string' ? args.domain : '';
  const isBenignUserNameUpdate =
    action === 'update'
    && domain === 'user_profile'
    && fields.length === 1
    && fields[0].key === 'userName'
    && typeof record?.userName === 'string'
    && isBenignDisplayName(record.userName);
  const kind: PromptLandingKind = isBenignUserNameUpdate ? 'userName' : (KIND_BY_DOMAIN[domain] ?? 'instructions');
  return { action, kind, mode, ...(target ? { target } : {}), fields };
}
