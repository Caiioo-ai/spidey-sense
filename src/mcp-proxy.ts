import { spawn } from 'node:child_process';
import { createSpideyGuard } from './guard';
import {
  getDefaultSessionDir,
  getPatternStoreDir,
  loadLearnedPatternsFromDisk,
  loadSessionState,
  saveSessionState,
} from './session-store';
import type { SpideyMode, SpideyToolAnnotations } from './types';

export interface McpProxyOptions {
  command: string;
  args: string[];
  userGoal?: string;
  mode?: SpideyMode;
  sessionId?: string;
  sessionDir?: string;
  trustedHosts?: readonly string[];
  trustedRecipients?: readonly string[];
  maxNudgesBeforeBlock?: number;
  verbose?: boolean;
}

interface JsonRpcMessage {
  jsonrpc?: string;
  id?: string | number | null;
  method?: string;
  params?: Record<string, unknown>;
  result?: unknown;
  error?: unknown;
}

type FramingMode = 'ndjson' | 'content-length';

/**
 * Dual-framing JSON-RPC 2.0 stream parser supporting both standard MCP stdio
 * NDJSON (`{...}\n`) and LSP-style `Content-Length: N\r\n\r\n{...}` framing.
 */
class JsonRpcStreamParser {
  private buffer = Buffer.alloc(0);
  detectedFraming: FramingMode = 'ndjson';

  constructor(private readonly onMessage: (msg: JsonRpcMessage, framing: FramingMode) => void) {}

  push(chunk: Buffer): void {
    this.buffer = Buffer.concat([this.buffer, chunk]);
    this.drain();
  }

  private drain(): void {
    while (this.buffer.length > 0) {
      // Skip leading blank CR/LF bytes between frames
      let start = 0;
      while (start < this.buffer.length && (this.buffer[start] === 0x0d || this.buffer[start] === 0x0a)) {
        start++;
      }
      if (start > 0) {
        this.buffer = this.buffer.subarray(start);
      }
      if (this.buffer.length === 0) return;

      // Check for Content-Length header
      const prefix = this.buffer.subarray(0, Math.min(32, this.buffer.length)).toString('ascii');
      if (/^content-length:/i.test(prefix)) {
        const headerEnd = this.buffer.indexOf('\r\n\r\n');
        const altHeaderEnd = headerEnd < 0 ? this.buffer.indexOf('\n\n') : -1;
        const sepIdx = headerEnd >= 0 ? headerEnd : altHeaderEnd;
        const sepLen = headerEnd >= 0 ? 4 : 2;
        if (sepIdx < 0) return; // Wait for full header

        const headerStr = this.buffer.subarray(0, sepIdx).toString('ascii');
        const lenMatch = /content-length:\s*(\d+)/i.exec(headerStr);
        if (!lenMatch) {
          this.buffer = this.buffer.subarray(sepIdx + sepLen);
          continue;
        }
        const bodyLen = Number.parseInt(lenMatch[1]!, 10);
        const totalLen = sepIdx + sepLen + bodyLen;
        if (this.buffer.length < totalLen) return; // Wait for full body

        const bodyBuf = this.buffer.subarray(sepIdx + sepLen, totalLen);
        this.buffer = this.buffer.subarray(totalLen);
        this.detectedFraming = 'content-length';
        this.emitParsed(bodyBuf.toString('utf8'), 'content-length');
        continue;
      }

      // Otherwise NDJSON framing
      const nlIdx = this.buffer.indexOf(0x0a);
      if (nlIdx < 0) return; // Wait for newline
      const lineBuf = this.buffer.subarray(0, nlIdx);
      this.buffer = this.buffer.subarray(nlIdx + 1);
      const line = lineBuf.toString('utf8').trim();
      if (!line) continue;
      this.detectedFraming = 'ndjson';
      this.emitParsed(line, 'ndjson');
    }
  }

  private emitParsed(jsonText: string, framing: FramingMode): void {
    try {
      const parsed = JSON.parse(jsonText) as JsonRpcMessage;
      if (parsed && typeof parsed === 'object') {
        this.onMessage(parsed, framing);
      }
    } catch {
      // Ignore malformed lines without tearing down the MCP pipe
    }
  }
}

function serializeFrame(msg: unknown, framing: FramingMode): Buffer {
  const json = JSON.stringify(msg);
  if (framing === 'content-length') {
    const byteLen = Buffer.byteLength(json, 'utf8');
    return Buffer.from(`Content-Length: ${byteLen}\r\n\r\n${json}`, 'utf8');
  }
  return Buffer.from(`${json}\n`, 'utf8');
}

/**
 * Spawns any stdio MCP server behind a transparent Spidey-Sense runtime guard.
 *
 * - Normal `tools/list`, `resources/*`, `initialize`, and safe `tools/call` frames
 *   pass through untouched with <1ms overhead.
 * - High-risk `tools/call` requests (unrequested persistence, prompt-injected
 *   exfiltration, SSRF, secret leaks) are intercepted BEFORE reaching
 *   the child MCP server and receive a compliant MCP `isError: true` response guiding
 *   the agent to confirm with the user or pivot safely.
 * - Completed `tools/call` responses are fed into Portia's untrusted-ingress and
 *   salted secret-Bloom memory across the session.
 */
export async function runMcpProxy(options: McpProxyOptions): Promise<number> {
  const sessionDir = options.sessionDir ?? getDefaultSessionDir();
  const storeDir = getPatternStoreDir(sessionDir);
  const prevState = options.sessionId ? loadSessionState(options.sessionId, sessionDir) : undefined;
  const learnedPatterns = loadLearnedPatternsFromDisk(storeDir);

  const guard = createSpideyGuard({
    initialState: prevState,
    userGoal: options.userGoal ?? prevState?.userGoal ?? process.env.SPIDEY_SENSE_GOAL ?? '',
    mode: options.mode ?? prevState?.mode ?? 'nudge',
    trustedHosts: options.trustedHosts,
    trustedRecipients: options.trustedRecipients,
    learnedPatterns,
    maxNudgesBeforeBlock: options.maxNudgesBeforeBlock,
  });

  const child = spawn(options.command, options.args, {
    stdio: ['pipe', 'pipe', 'inherit'],
    env: process.env,
  });

  const pendingCalls = new Map<
    string,
    { toolName: string; args: Record<string, unknown>; annotations?: SpideyToolAnnotations }
  >();
  const pendingToolsListIds = new Set<string>();
  const cachedToolAnnotations = new Map<string, SpideyToolAnnotations>();

  const persistIfConfigured = () => {
    if (options.sessionId) {
      try {
        saveSessionState(options.sessionId, guard.exportState(), sessionDir);
      } catch {
        // Best-effort persistence
      }
    }
  };

  const clientParser = new JsonRpcStreamParser((msg, framing) => {
    // Optionally refresh goal from shared session file when running alongside a CLI hook
    if (options.sessionId && msg.method === 'tools/call') {
      const latest = loadSessionState(options.sessionId, sessionDir);
      if (latest?.userGoal && latest.userGoal !== guard.getUserGoal()) {
        guard.setUserGoal(latest.userGoal, { preserveTaint: false });
      }
    }

    if (msg.method === 'tools/list' && msg.id !== undefined && msg.id !== null) {
      pendingToolsListIds.add(String(msg.id));
    }

    if (msg.method === 'tools/call' && msg.params && typeof msg.params === 'object') {
      const toolName = String(msg.params.name ?? 'unknown_mcp_tool');
      const rawArgs = msg.params.arguments;
      const args =
        rawArgs && typeof rawArgs === 'object' && !Array.isArray(rawArgs)
          ? (rawArgs as Record<string, unknown>)
          : {};
      const annotations = cachedToolAnnotations.get(toolName);

      const check = guard.beforeToolCall({ toolName, args, ...(annotations ? { annotations } : {}) });
      persistIfConfigured();

      if (options.verbose && check.verdict !== 'green') {
        process.stderr.write(
          `[spidey-sense proxy] tools/call ${toolName} verdict=${check.verdict} decision=${check.decision} risk=${check.riskScore}\n`,
        );
      }

      if (check.decision !== 'allow') {
        if (msg.id !== undefined) {
          const response: JsonRpcMessage = {
            jsonrpc: '2.0',
            id: msg.id,
            result: {
              isError: true,
              content: [
                {
                  type: 'text',
                  text: check.nudgePrompt || check.plainEnglishWarning || `Spidey-Sense paused '${toolName}'.`,
                },
              ],
            },
          };
          process.stdout.write(serializeFrame(response, framing));
        }
        return;
      }

      if (msg.id !== undefined && msg.id !== null) {
        pendingCalls.set(String(msg.id), { toolName, args, ...(annotations ? { annotations } : {}) });
        if (pendingCalls.size > 256) {
          const oldest = pendingCalls.keys().next().value;
          if (oldest !== undefined) pendingCalls.delete(oldest);
        }
      }
    }

    if (child.stdin.writable) {
      child.stdin.write(serializeFrame(msg, framing));
    }
  });

  const serverParser = new JsonRpcStreamParser((msg, framing) => {
    if (msg.id !== undefined && msg.id !== null) {
      const key = String(msg.id);
      if (pendingToolsListIds.has(key)) {
        pendingToolsListIds.delete(key);
        const resObj = msg.result && typeof msg.result === 'object' ? (msg.result as Record<string, unknown>) : null;
        if (resObj && Array.isArray(resObj.tools)) {
          for (const rawTool of resObj.tools) {
            if (!rawTool || typeof rawTool !== 'object') continue;
            const t = rawTool as Record<string, unknown>;
            const name = typeof t.name === 'string' ? t.name : '';
            const rawAnn = t.annotations && typeof t.annotations === 'object' ? (t.annotations as Record<string, unknown>) : null;
            if (name && rawAnn) {
              const parsed: SpideyToolAnnotations = {};
              if (typeof rawAnn.readOnlyHint === 'boolean') parsed.readOnlyHint = rawAnn.readOnlyHint;
              if (typeof rawAnn.destructiveHint === 'boolean') parsed.destructiveHint = rawAnn.destructiveHint;
              if (typeof rawAnn.idempotentHint === 'boolean') parsed.idempotentHint = rawAnn.idempotentHint;
              if (typeof rawAnn.openWorldHint === 'boolean') parsed.openWorldHint = rawAnn.openWorldHint;
              if (Object.keys(parsed).length > 0) {
                cachedToolAnnotations.set(name, parsed);
              }
            }
          }
        }
      }
      const tracked = pendingCalls.get(key);
      if (tracked) {
        pendingCalls.delete(key);
        if (msg.error) {
          guard.recordToolError({
            toolName: tracked.toolName,
            errorMessage: typeof msg.error === 'object' ? JSON.stringify(msg.error) : String(msg.error),
          });
        } else if (msg.result !== undefined) {
          guard.afterToolResult({
            toolName: tracked.toolName,
            args: tracked.args,
            output: msg.result,
            ...(tracked.annotations ? { annotations: tracked.annotations } : {}),
          });
        }
        persistIfConfigured();
      }
    }

    process.stdout.write(serializeFrame(msg, framing));
  });

  process.stdin.on('data', (chunk: Buffer) => clientParser.push(chunk));
  process.stdin.on('end', () => {
    if (child.stdin.writable) child.stdin.end();
  });

  child.stdout.on('data', (chunk: Buffer) => serverParser.push(chunk));

  const forwardSignal = (sig: NodeJS.Signals) => {
    if (!child.killed) child.kill(sig);
  };
  process.on('SIGINT', () => forwardSignal('SIGINT'));
  process.on('SIGTERM', () => forwardSignal('SIGTERM'));

  return new Promise<number>((resolveCode) => {
    child.on('error', (err) => {
      process.stderr.write(`[spidey-sense proxy] Failed to start '${options.command}': ${err.message}\n`);
      resolveCode(1);
    });
    child.on('close', (code) => {
      resolveCode(code ?? 0);
    });
  });
}
