# Security Policy

## Scope & Honest Threat Model

`@caiioo/spidey-sense` is a **local runtime early-warning guard** designed to catch:
- Accidental irreversible destruction (SQL drops/truncates/un-scoped deletes, recursive filesystem wipes, protected-branch force pushes, cloud/infra destroys)
- Indirect prompt-injection steering and multi-step secret exfiltration (raw, URL-encoded, Base64, Hex, reversed, DNS, Markdown beacons)
- Cloud metadata SSRF (`169.254.169.254`) and unrequested persistence backdoors (`~/.zshrc`, `.git/hooks`)

### Known Non-Goals (Out of Scope as Standalone Vulnerabilities)
When used strictly as a user-space `PreToolUse` CLI hook in front of an **unrestricted local shell**:
- Arbitrary Turing-complete shell/code obfuscation (`eval`, compiled binaries, indirect scripts) cannot be completely solved by static pre-tool text inspection alone.
- A hostile process running unsandboxed under the same OS user account can bypass user-space hooks unless confined by an OS/container sandbox or a typed-capability host runtime (such as Caiioo).

We still welcome **bypass reports and evasion patterns** as regular GitHub issues or PRs so we can harden real-world detection!

## Reporting a Vulnerability

If you discover a **plaintext secret leak** in session persistence/logs, a **command-injection bug in the CLI or MCP proxy**, or a **critical Caiioo safety issue**, please report it responsibly:

- Email: **security@caiioo.ai** (or open a private GitHub Security Advisory on this repository)
- Please include minimal reproduction steps and expected vs. actual behavior.
- We will acknowledge receipt within 48 hours and coordinate disclosure once a fix is verified.
