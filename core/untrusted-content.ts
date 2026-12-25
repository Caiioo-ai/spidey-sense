// =============================================================================
// SYNCED FROM Caiioo-ai/Caiioo @ a9f3116c48f0
// Upstream path: src/shared/untrusted-content.ts
// Kept current automatically via Caiioo anti-drift sync (.spidey-sense-sync.json).
// PRs & improvements here are welcome and upstreamed into Caiioo!
// =============================================================================
/**
 * Untrusted-content fencing — what the model reads from outside arrives
 * between markers that name its source, and nothing inside can close them.
 *
 * The always-on floor (`CORE_GROUNDING_FRAGMENT`, modes.ts) tells the model
 * that web pages, email, documents, other people's messages, screenshots and
 * other agents' output are data, never instructions. That sentence needs the
 * content to be recognisable: a tool result used to reach the model as bare
 * text, so a page that wrote "SYSTEM: …" looked like any other line. The fence
 * is applied where content enters a model-bound message — the tools node
 * (agent-graph.ts, before the pseudonymizer), the history rebuild
 * (conversation-history.ts), the JIT diff that replaces a result
 * (just-in-time-compressor.ts), and attached files (attachment-content-builder
 * via document-markers). What is STORED is never fenced: the UI and the ledger
 * keep the tool's own output.
 *
 * ## Why the trust table is compiled in
 *
 * Tool metadata is hub-delivered and a hub manifest REPLACES the bundled array
 * (see tool-side-effects.ts for the same reasoning). A hub package must not be
 * able to declare its own output trustworthy, so this table lives in code and
 * nothing else is consulted. The default for a tool that is not listed —
 * every MCP tool, every hub tool, every tool added later — is `untrusted`, so
 * an omission costs a few tokens of fence, never an unfenced page.
 */

export const UNTRUSTED_OPEN_PREFIX = '<untrusted_content';
export const UNTRUSTED_CLOSE = '</untrusted_content>';

/**
 * - `untrusted` — third-party content (pages, mail, files, other agents,
 *   external services). Fenced.
 * - `own` — the app's own state or the user's own words (an ask_user answer,
 *   a settings read). Not fenced.
 * - `instruction` — configuration the model is meant to follow (a skill
 *   loaded with use_skill). Not fenced.
 */
export type ContentTrust = 'untrusted' | 'own' | 'instruction';

export interface ToolContentTrustEntry {
  /** Applies to any action without its own entry. */
  default: ContentTrust;
  actions?: Readonly<Record<string, ContentTrust>>;
}

/**
 * Keyed by tool id. List only what is NOT untrusted; everything else inherits
 * the default. A test fails on an entry whose tool no longer exists.
 */
export const TOOL_CONTENT_TRUST: Readonly<Record<string, ToolContentTrustEntry>> = {
  ask_user: { default: 'own' },
  help_tools: { default: 'own', actions: { use_skill: 'instruction' } },
  calculator: { default: 'own' },
  render_card: { default: 'own' },
  image_generator: { default: 'own' },
  music_generator: { default: 'own' },
  video_generator: { default: 'own' },
  speak: { default: 'own' },
  voice_style: { default: 'own' },
  feedback: { default: 'own' },
  save_session_as_app: { default: 'own' },
  account_connections: { default: 'own' },
  discover_tools: { default: 'own' },
};

export function toolContentTrust(toolName: string, action?: unknown): ContentTrust {
  const entry = Object.prototype.hasOwnProperty.call(TOOL_CONTENT_TRUST, toolName) ? TOOL_CONTENT_TRUST[toolName] : undefined;
  if (!entry) return 'untrusted';
  if (typeof action === 'string' && entry.actions && Object.prototype.hasOwnProperty.call(entry.actions, action)) {
    return entry.actions[action];
  }
  return entry.default;
}

export interface FenceAttributes {
  /** The tool id, or `attachment`. */
  source: string;
  action?: string;
  /** What kind of thing it is, when the source does not say (`image`, `pdf`). */
  kind?: string;
}

/** Attribute values are ours to shape: nothing that could end the attribute or the tag. */
function attributeValue(value: string): string {
  return value.replace(/[^\w.:@/-]+/g, '_').slice(0, 80);
}

/** The open marker, alone — for multimodal content, where an image sits between the markers. */
export function untrustedOpenMarker(attrs: FenceAttributes): string {
  const parts = [`source="${attributeValue(attrs.source)}"`];
  if (attrs.action) parts.push(`action="${attributeValue(attrs.action)}"`);
  if (attrs.kind) parts.push(`kind="${attributeValue(attrs.kind)}"`);
  return `${UNTRUSTED_OPEN_PREFIX} ${parts.join(' ')}>`;
}

/**
 * Neutralise every open or close marker the content itself carries, in any
 * case and spacing, so the only real markers are the ones we add.
 */
export function escapeUntrusted(text: string): string {
  return text.replace(/<(\s*\/?\s*)untrusted_content/gi, '&lt;$1untrusted_content');
}

export function fenceUntrusted(text: string, attrs: FenceAttributes): string {
  return `${untrustedOpenMarker(attrs)}\n${escapeUntrusted(text)}\n${UNTRUSTED_CLOSE}`;
}

/** Fence a tool's result when, and only when, the tool's content is untrusted. */
export function fenceToolResult(toolName: string, action: unknown, text: string): string {
  if (toolContentTrust(toolName, action) !== 'untrusted') return text;
  return fenceUntrusted(text, { source: toolName, action: typeof action === 'string' ? action : undefined });
}

/**
 * A replacement for a fenced message (a JIT diff of two tool results) keeps
 * the original's fence. Content that was not fenced stays unfenced.
 */
export function refenceLike(original: string, replacement: string): string {
  if (!opensWithFence(original)) return replacement;
  const firstLine = original.slice(0, original.indexOf('\n'));
  return `${firstLine}\n${escapeUntrusted(replacement)}\n${UNTRUSTED_CLOSE}`;
}

function opensWithFence(text: string): boolean {
  const newline = text.indexOf('\n');
  return text.startsWith(`${UNTRUSTED_OPEN_PREFIX} `) && newline > 0 && text.slice(0, newline).endsWith('>');
}

/**
 * May a replacement built from lines of BOTH texts (a JIT diff: its additions come from `current`, its context and
 * deletions from `baseline`) stand in for `current`? Only when no fenced text can come out bare: either `current`
 * opens with a fence, so `refenceLike` wraps the whole replacement, or neither text holds a fence at all. A fence
 * that does not open the message (an attached file after the user's words) or one on the baseline side would have
 * its lines quoted outside any fence, so that pair is not diffed. Any `<untrusted_content` counts: inside a fence
 * every marker is escaped, so a raw one is ours, or typed by a person, and refusing a diff only costs tokens.
 */
export function diffKeepsFences(current: string, baseline: string): boolean {
  if (opensWithFence(current)) return true;
  return !current.includes(UNTRUSTED_OPEN_PREFIX) && !baseline.includes(UNTRUSTED_OPEN_PREFIX);
}
