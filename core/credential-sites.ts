// =============================================================================
// SYNCED FROM Caiioo-ai/Caiioo @ a30391a209e3
// Upstream path: src/shared/credential-sites.ts (standalone extract)
// Kept current automatically via Caiioo anti-drift sync (.spidey-sense-sync.json).
// PRs & improvements here are welcome and upstreamed into Caiioo!
// =============================================================================
import { getDomain } from 'tldts';

export interface CredentialAddress {
  site: string;
  host: string;
  scheme: 'https:' | 'http:';
  loopback: boolean;
}

const LOOPBACK_HOSTS = new Set(['localhost', '127.0.0.1', '[::1]']);

/**
 * Resolves a host or URL to its Public-Suffix-List registrable site (eTLD+1,
 * private domains included) using bundled `tldts` with zero network calls.
 */
export function credentialAddressOf(address: string): CredentialAddress | null {
  const raw = address.trim();
  if (!raw) return null;
  let url: URL;
  try {
    url = new URL(raw.includes('://') ? raw : `https://${raw}`);
  } catch {
    return null;
  }
  if (url.protocol !== 'https:' && url.protocol !== 'http:') return null;
  const host = url.hostname.toLowerCase().replace(/\.$/, '');
  if (!host) return null;
  const domain = host.startsWith('[')
    ? null
    : getDomain(host, { allowPrivateDomains: true, detectIp: true, validateHostname: false });
  return {
    site: (domain ?? host).toLowerCase(),
    host,
    scheme: url.protocol,
    loopback: LOOPBACK_HOSTS.has(host),
  };
}
