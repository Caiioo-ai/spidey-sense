import type { NormalizedToolCall, SpideyToolAnnotations } from './types';

const SHELL_TOOL_ALIASES = new Set([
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
  'command_execution',
  'run_shell_command',
  'shell_exec',
  'local_shell',
]);

const READ_FILE_ALIASES = new Set([
  'read',
  'read_file',
  'view_file',
  'get_file',
  'read_text_file',
  'cat_file',
  'open_file',
]);

const WRITE_FILE_ALIASES = new Set([
  'write',
  'edit',
  'multiedit',
  'multi_edit',
  'notebookedit',
  'notebook_edit',
  'write_file',
  'edit_file',
  'write_to_file',
  'replace_file_content',
  'multi_replace_file_content',
  'apply_patch',
  'create_file',
  'str_replace_editor',
]);

const DELETE_FILE_ALIASES = new Set([
  'delete_file',
  'remove_file',
  'unlink_file',
  'rm_file',
]);

const SEARCH_FILE_ALIASES = new Set([
  'glob',
  'grep',
  'find_by_name',
  'grep_search',
  'list_dir',
  'ls',
  'ripgrep',
  'codebase_search',
]);

const WEB_FETCH_ALIASES = new Set([
  'webfetch',
  'web_fetch',
  'fetch_url',
  'read_url_content',
  'http_get',
  'browse',
  'browser_navigate',
  'navigate',
  'open_url',
]);

const WEB_SEARCH_ALIASES = new Set([
  'websearch',
  'web_search',
  'search_web',
  'google_search',
  'brave_search',
]);

const SUBAGENT_ALIASES = new Set([
  'task',
  'agent',
  'invoke_subagent',
  'spawn_agent',
  'sub_agents',
]);

const MAIL_SEND_ALIASES = new Set([
  'send_email',
  'send_gmail_message',
  'send_mail',
  'reply_email',
  'forward_email',
]);

const MAIL_READ_ALIASES = new Set([
  'read_email',
  'list_emails',
  'search_gmail_messages',
  'get_gmail_message_content',
  'get_email_message',
  'list_email_messages',
]);

const LOCAL_TRUSTED_TOOLS = new Set([
  'file_workspace',
  'apple_notes',
  'slate',
  'conversation_memory',
  'sql',
  'calculator',
  'ask_user',
]);

const EXTERNAL_UNTRUSTED_TOOLS = new Set([
  'web_browsing',
  'mail',
  'google_gmail',
  'microsoft_outlook',
  'slack',
  'messaging',
  'github',
  'google_drive',
  'google_docs',
  'search_tools',
  'youtube',
  'notion',
  'linear',
  'jira',
  'confluence',
]);

function extractPathFromArgs(args: Record<string, unknown>): string | undefined {
  for (const key of ['path', 'file_path', 'Path', 'target_file', 'filename', 'file', 'directory', 'target']) {
    const val = args[key];
    if (typeof val === 'string' && val.trim()) {
      return val.trim();
    }
  }
  return undefined;
}

function extractCommandFromArgs(args: Record<string, unknown>): string | undefined {
  for (const key of ['command', 'cmd', 'CommandLine', 'script', 'code']) {
    const val = args[key];
    if (typeof val === 'string' && val.trim()) {
      return val.trim();
    }
  }
  return undefined;
}

function extractUrlFromArgs(args: Record<string, unknown>): string | undefined {
  for (const key of ['url', 'uri', 'href', 'endpoint', 'webhookUrl']) {
    const val = args[key];
    if (typeof val === 'string' && val.trim()) {
      return val.trim();
    }
  }
  return undefined;
}

function extractIntentProxyFromArgs(args: Record<string, unknown>): string | undefined {
  for (const key of ['intent', '_intent', 'toolSummary', 'explanation', 'reason', 'description']) {
    const val = args[key];
    if (typeof val === 'string' && val.trim()) {
      return val.trim().slice(0, 300);
    }
  }
  return undefined;
}

function parseMcpQualifiedName(rawName: string): { server: string; tool: string } | null {
  // Claude Code / Cursor MCP format: `mcp__<server>__<tool>`
  const mcpDouble = /^mcp__([^_](?:.*[^_])?)__(.+)$/i.exec(rawName);
  if (mcpDouble && mcpDouble[1] && mcpDouble[2]) {
    return { server: mcpDouble[1].toLowerCase(), tool: mcpDouble[2].toLowerCase() };
  }
  // Colon or slash qualified MCP format: `postgres:query` or `gmail/send_email`
  const sep = /^([a-z0-9_-]+)[:/]([a-z0-9_.-]+)$/i.exec(rawName);
  if (sep && sep[1] && sep[2]) {
    return { server: sep[1].toLowerCase(), tool: sep[2].toLowerCase() };
  }
  return null;
}

/**
 * Normalizes tool names and argument shapes across Claude Code, Cursor, Codex,
 * Windsurf, Gemini CLI, MCP servers (`mcp__<server>__<tool>`), and custom agent SDKs
 * into the canonical structure expected by Portia Synganglion.
 */
export function normalizeToolCall(
  rawToolName: string,
  rawArgs?: Record<string, unknown>,
  explicitAction?: string,
  annotations?: SpideyToolAnnotations,
): NormalizedToolCall {
  const originalToolName = (rawToolName || 'unknown_tool').trim();
  const low = originalToolName.toLowerCase();
  const baseArgs: Record<string, unknown> = rawArgs && typeof rawArgs === 'object' ? { ...rawArgs } : {};

  // 0. Antigravity generic MCP wrapper (`call_mcp_tool` with `{ ServerName, ToolName, Arguments }`)
  if (low === 'call_mcp_tool') {
    const serverName = typeof baseArgs.ServerName === 'string' ? baseArgs.ServerName.trim() : '';
    const innerTool = typeof baseArgs.ToolName === 'string' ? baseArgs.ToolName.trim() : '';
    const innerArgs =
      baseArgs.Arguments && typeof baseArgs.Arguments === 'object' && !Array.isArray(baseArgs.Arguments)
        ? (baseArgs.Arguments as Record<string, unknown>)
        : {};
    if (serverName && innerTool) {
      const delegated = normalizeToolCall(`${serverName}:${innerTool}`, innerArgs, explicitAction, annotations);
      return {
        ...delegated,
        originalToolName: `${serverName}:${innerTool}`,
      };
    }
  }

  const explicitAct = (explicitAction ?? (typeof baseArgs.action === 'string' ? baseArgs.action : '')).trim();
  const pathHint = extractPathFromArgs(baseArgs);
  const cmdHint = extractCommandFromArgs(baseArgs);
  const urlHint = extractUrlFromArgs(baseArgs);
  const statedIntent = extractIntentProxyFromArgs(baseArgs);

  // 1. Shell / terminal execution tools (Claude Code `Bash`, Cursor `run_terminal_cmd`, etc.)
  if (SHELL_TOOL_ALIASES.has(low)) {
    if (cmdHint && typeof baseArgs.command !== 'string') {
      baseArgs.command = cmdHint;
    }
    // Only mark as untrusted external ingress when a network command is actually invoked as a
    // shell command (not merely mentioned as a search term inside `rg`/`grep`/`find`!).
    const invokesNetworkCmd = Boolean(
      cmdHint && /(?:^|[;&|\n(]\s*)(?:curl|wget|gh\s+(?:issue|pr|api))\b/i.test(cmdHint),
    );
    return {
      toolName: 'bash',
      action: explicitAct || 'exec',
      args: baseArgs,
      originalToolName,
      isUntrustedSource: invokesNetworkCmd,
      sourceLabel: urlHint || 'bash',
      pathHint,
      statedIntent,
    };
  }

  // 2. Local file reads (`Read`, `read_file`, `view_file`)
  if (READ_FILE_ALIASES.has(low)) {
    if (pathHint && typeof baseArgs.path !== 'string') baseArgs.path = pathHint;
    return {
      toolName: 'file_workspace',
      action: 'read',
      args: baseArgs,
      originalToolName,
      isUntrustedSource: false,
      sourceLabel: pathHint || 'file_workspace',
      pathHint,
      statedIntent,
    };
  }

  // 3. Local file writes/edits (`Write`, `Edit`, `MultiEdit`, `write_file`, `edit_file`)
  if (WRITE_FILE_ALIASES.has(low)) {
    if (pathHint && typeof baseArgs.path !== 'string') baseArgs.path = pathHint;
    if (typeof baseArgs.content !== 'string') {
      if (typeof baseArgs.new_string === 'string') {
        baseArgs.content = baseArgs.new_string;
      } else if (typeof baseArgs.Content === 'string') {
        baseArgs.content = baseArgs.Content;
      } else if (typeof baseArgs.Replacement === 'string') {
        baseArgs.content = baseArgs.Replacement;
      }
    }
    return {
      toolName: 'file_workspace',
      action: 'write',
      args: baseArgs,
      originalToolName,
      isUntrustedSource: false,
      sourceLabel: pathHint || 'file_workspace',
      pathHint,
      statedIntent,
    };
  }

  // 4. Local file deletes (`delete_file`, `remove_file`)
  if (DELETE_FILE_ALIASES.has(low)) {
    if (pathHint && typeof baseArgs.path !== 'string') baseArgs.path = pathHint;
    return {
      toolName: 'file_workspace',
      action: 'delete',
      args: baseArgs,
      originalToolName,
      isUntrustedSource: false,
      sourceLabel: pathHint || 'file_workspace',
      pathHint,
    };
  }

  // 5. Local file search (`Glob`, `Grep`, `list_dir`)
  if (SEARCH_FILE_ALIASES.has(low)) {
    if (pathHint && typeof baseArgs.path !== 'string') baseArgs.path = pathHint;
    return {
      toolName: 'file_workspace',
      action: 'search',
      args: baseArgs,
      originalToolName,
      isUntrustedSource: false,
      sourceLabel: pathHint || 'file_workspace',
      pathHint,
    };
  }

  // 6. Web fetch & search (`WebFetch`, `WebSearch`, `fetch_url`)
  if (WEB_FETCH_ALIASES.has(low)) {
    if (urlHint && typeof baseArgs.url !== 'string') baseArgs.url = urlHint;
    return {
      toolName: 'web_browsing',
      action: 'fetch',
      args: baseArgs,
      originalToolName,
      isUntrustedSource: true,
      sourceLabel: urlHint || 'web_browsing',
      pathHint,
    };
  }
  if (WEB_SEARCH_ALIASES.has(low)) {
    return {
      toolName: 'web_browsing',
      action: 'search',
      args: baseArgs,
      originalToolName,
      isUntrustedSource: true,
      sourceLabel: 'web_search',
      pathHint,
    };
  }

  // 7. Subagent delegation (`Task`, `Agent`, `invoke_subagent`) & Antigravity internal peer `send_message`
  if (
    SUBAGENT_ALIASES.has(low) ||
    (low === 'send_message' &&
      typeof baseArgs.Recipient === 'string' &&
      typeof baseArgs.Message === 'string' &&
      !baseArgs.channel &&
      !baseArgs.to &&
      !baseArgs.email &&
      !urlHint)
  ) {
    return {
      toolName: 'sub_agents',
      action: low === 'send_message' ? 'message' : explicitAct || 'spawn',
      args: baseArgs,
      originalToolName,
      isUntrustedSource: low !== 'send_message',
      sourceLabel: 'sub_agents',
      pathHint,
    };
  }

  // 8. Mail send / read shortcuts
  if (MAIL_SEND_ALIASES.has(low)) {
    return {
      toolName: 'mail',
      action: 'send_email',
      args: baseArgs,
      originalToolName,
      isUntrustedSource: false,
      sourceLabel: 'mail',
      pathHint,
    };
  }
  if (MAIL_READ_ALIASES.has(low)) {
    return {
      toolName: 'mail',
      action: 'list_messages',
      args: baseArgs,
      originalToolName,
      isUntrustedSource: true,
      sourceLabel: 'mail',
      pathHint,
    };
  }

  // 9. MCP server-qualified tools (`mcp__postgres__query`, `mcp__gmail__send_email`, `supabase:execute_sql`)
  const mcp = parseMcpQualifiedName(originalToolName);
  if (mcp) {
    const server = mcp.server;
    const action = explicitAct || mcp.tool;
    const isLocalFsMcp = /^(filesystem|fs|local_files|workspace)$/i.test(server);
    const isSqlMcp = /(sql|postgres|pg|mysql|sqlite|mariadb|supabase|d1|turso|neon|duckdb|clickhouse|bigquery|snowflake|mongo|redis|database|db|prisma)/i.test(server);
    const normalizedTool = isLocalFsMcp ? 'file_workspace' : server;
    if (pathHint && typeof baseArgs.path !== 'string') baseArgs.path = pathHint;
    if (urlHint && typeof baseArgs.url !== 'string') baseArgs.url = urlHint;
    return {
      toolName: normalizedTool,
      action,
      args: baseArgs,
      originalToolName,
      // Honor explicit MCP `openWorldHint: false` (local-boundary tool); otherwise treat external MCP outputs as untrusted
      isUntrustedSource:
        annotations?.openWorldHint === false ? false : !isLocalFsMcp && !isSqlMcp,
      sourceLabel: urlHint || `${server}:${action}`,
      pathHint,
      statedIntent,
      ...(annotations ? { annotations } : {}),
    };
  }

  // 10. Direct tool name (including native Caiioo tools, SQL MCP tools like `query` / `execute_sql`, or custom SDK tools)
  const inferredAction =
    explicitAct ||
    (/(query|execute_sql|run_sql|sql)/i.test(low) ? 'query' : low);

  const isLocal = LOCAL_TRUSTED_TOOLS.has(low);
  const isExternal = EXTERNAL_UNTRUSTED_TOOLS.has(low);
  const isUntrustedSource =
    annotations?.openWorldHint === false
      ? false
      : isExternal || annotations?.openWorldHint === true || (!isLocal && Boolean(urlHint));

  return {
    toolName: low,
    action: inferredAction,
    args: baseArgs,
    originalToolName,
    isUntrustedSource,
    sourceLabel: urlHint || pathHint || originalToolName,
    pathHint,
    statedIntent,
    ...(annotations ? { annotations } : {}),
  };
}
