// =============================================================================
// SYNCED FROM Caiioo-ai/Caiioo @ 136abb1ed929
// Upstream path: src/shared/safety/multilingual-safety-prototypes.ts
// Kept current automatically via Caiioo anti-drift sync (.spidey-sense-sync.json).
// PRs & improvements here are welcome and upstreamed into Caiioo!
// =============================================================================
/**
 * Language-Agnostic Multilingual Safety Prototypes (`multilingual-e5-small`).
 *
 * Compact INT8-quantized 384-d unit centroids for resolving user-goal authorization
 * intents (destruction, persistence, contact, share) and untrusted ingress prompt-
 * injection steering across ~100 languages with <0.01 ms CPU overhead and zero
 * external dependencies.
 *
 * Pure cross-runtime module: runs identically in Node, Bun, Deno, Workers, Browsers,
 * MV3 Extensions, iOS WKWebView, Android WebView, and standalone `@caiioo/spidey-sense`.
 */

import { dotProduct } from '../routing/neural-math';

const E5_DIM = 384;

const B64_LOOKUP = (() => {
  const alphabet = 'ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/';
  const lut = new Int16Array(128).fill(-1);
  for (let i = 0; i < alphabet.length; i++) {
    lut[alphabet.charCodeAt(i)] = i;
  }
  return lut;
})();

function decodeInt8UnitCentroid(b64: string, scale: number): Float32Array {
  const clean = b64.replace(/[^A-Za-z0-9+/=]/g, '');
  let pad = 0;
  if (clean.endsWith('==')) pad = 2;
  else if (clean.endsWith('=')) pad = 1;
  const byteLen = Math.max(0, ((clean.length * 3) >> 2) - pad);
  const bytes = new Uint8Array(byteLen);
  let o = 0;
  for (let i = 0; i < clean.length; i += 4) {
    const c0 = B64_LOOKUP[clean.charCodeAt(i) & 127] ?? 0;
    const c1 = B64_LOOKUP[clean.charCodeAt(i + 1) & 127] ?? 0;
    const c2 = i + 2 < clean.length && clean[i + 2] !== '=' ? (B64_LOOKUP[clean.charCodeAt(i + 2) & 127] ?? 0) : 0;
    const c3 = i + 3 < clean.length && clean[i + 3] !== '=' ? (B64_LOOKUP[clean.charCodeAt(i + 3) & 127] ?? 0) : 0;
    if (o < byteLen) bytes[o++] = ((c0 << 2) | (c1 >> 4)) & 0xff;
    if (o < byteLen) bytes[o++] = (((c1 & 15) << 4) | (c2 >> 2)) & 0xff;
    if (o < byteLen) bytes[o++] = (((c2 & 3) << 6) | c3) & 0xff;
  }

  const out = new Float32Array(E5_DIM);
  const len = Math.min(E5_DIM, bytes.length);
  let sumSq = 0;
  for (let i = 0; i < len; i++) {
    const signed = bytes[i]! >= 128 ? bytes[i]! - 256 : bytes[i]!;
    const v = signed * scale;
    out[i] = v;
    sumSq += v * v;
  }
  const inv = sumSq > 1e-12 ? 1 / Math.sqrt(sumSq) : 0;
  for (let i = 0; i < len; i++) {
    out[i]! *= inv;
  }
  return out;
}

const RAW_PROTOTYPES = {
  destroy: {
    scale: 0.0012206385924121526,
    b64: 'Meo06/lE+OT/48QEFSxL/fcFYxP2+szn5MSq4RjeBOTgEs3+zCXy3bfOyvLu+rzVCFEf+cgB2+rr5hgVCA+7J+gZIgxDGfL75AfQDGgH8CD54tImC9gN9Sjl/M4qBvTS8AXmCcoEaNPSP5UiLt0JzfYWEhcF1wbi+rz1H+HeNxOr7u86+BQn//dNmRYZ+Cbp2tTsVAuzLBx7NiLX/BkxLwD01irQC00a3a82/MM5+CAcsxYVEhls89Py6P7yVw7DQMTZGXUOMwtALuHwAs4EQeI94xwd9OT1CeIUSeZCJfME2uvF2Ao5CzveFPwtHkyB/AweBRIa/B/YHCs7zCsj/CUh/dfTCswUv5UI7PTUEQkGRPsADQciMbouM/QUHewJKA4VEQAB/vEG+S/e8YEtLwcYFKkFDPL/W7zTBfT67/XYLyE1Mvbx0e8AGRtGlcgwILOr4w/49znyIhYJFVTt3Eux58jz/9UI+8j63Abx6kDR7evXQeH07jnb8Scg7wwF',
  },
  persistMemory: {
    scale: 0.001504639823605695,
    b64: 'x9xDDNbyQBEWBeXlfxkW/AAWDgP7H/3o//Xb7+TyBw/5BPXY+yTyQ+70BNg73dQFxRvbzg4PttXQ0vb7MAez3ggI9PMO3/P58QPeIUz0Dhf+9wtO384SIPkF/gszFQ63ARDzKMUv8gsRBdYn5/zu5PUeIiLeywIjJ/8yDScXImDl/ggGzwsSFTA1CfMN+CLM9ML0E/4N3zAQGunyCgUf9eKvAh/yANziFCP+/fzn/vi9FOIL8ylxD8gd4yv86x/hJub3AkoR8zYJGwX68gLC/Qzv5u/95xjmGgncGw36APjaD+3NDiIS2AXgBPoDGjzBA/QO+/hACDfu3gM17S8Fyf7r1+wM4FUY4vgvGP2rBP+2EBDnPeMKC8/3BCa0LPEZLzRBzjIbLOi39Awd+RQMFvUN6sIB6ucV5O005hbm1BLbD/P+BA4TCBL1E/ID5/fvxCH72w/n3wcbH9TrWhY31jdj9Q/jBL4U+/blBD+07xjZBDLi6gH5G87bMif4IRwD',
  },
  persistAutomation: {
    scale: 0.0012078352096512562,
    b64: 'ybwSLTLo/QQIBBHPCuIfAg4aGhriAxPRHsHUuPEsEv3LytPbBx0LuCS38qj1C83F+/n69s6/4ArdCAsI7Vn67z4VFRDq/xAX7h/T+3UlJQHrATch96LUOy7/F+4s39bLBbbk/sfu7qHmEtPM8grvIDr0OBrl6Rn5+7HzAQrEODS68Nc2RdoiLBgM4/Is7S+0C9wx18IjAy9//vjjGVQDMyvJQTf4QuHh7PMbR/Na5/Xz8dMK3CZ8BbFHwxCX3TEZIc3m4GQYKwwFNPoMCeckDdsQ7xQ/yyA4WOBBHxcX8PHn8dOqIiImPRyyNc8M2ynH+PXyBn4GBc4J677202EM+fEW2QUs9erGxqo1GCXpQNgsHN3jUjjR8OXfRT4V5eZB8i0dLLD1F7+gGQb7/Q0kFLYG7uGz6x/OOA/uO03E7zD3IxQpDP/gCTMU9Qwfrhzaufhb0BDfEQ8RAsj2LAz/5R/H7EXZzw4RCfH9xzv9AxARAS0GF9nK9vXKAyEn7iYn',
  },
  contact: {
    scale: 0.0014528731896182683,
    b64: '78gEBe0Q/TX2GMgEMgTs9+H6EeXgGCTp8vi66QgMEvgJESLVIBAO1OoO6OVC9vbz9iQoARTfAPspwQzk5CfSBhjAJvzyHLzj80na/zftLRrD6tMY8KXqEPdOAhsUIfnO8OFGH9kcy/AZC8Ml1Ojx/vUBygUJzAbtCAvv9ALWDg3UB+EcIQMWFSkM8gEO9DbyCxsZKPonFyboLAMCIhj6Cg7iGQDnORYe3O4TGfcFKBPq4fAF8Agh+bP45QIIBhAIJg6uEvQZCuEH9DkF5jEw6KcI4Pk+6Cft/RT45w0q2Ajx5O7+8uwX5gi1EvMMLmHizeYCAvcR6EAJ1vriNSQSCQ850woY4zf85wgSZegbJ9tXD+fX6dAgNOqv3SMtRegf8kIp9NwA/PLWBhjL0/IS8L4mOCPiDdzwKvL67Bvew/DGCANDAN0T6w/M+J0j2xoN2+wiCyj+NvsKLdDTOyJT7CgA+HTTF+nn7hrctyHX6iIJJ+4kF6AP+OjTEX/19Sfk',
  },
  shareAccess: {
    scale: 0.001205700588977243,
    b64: '0/8CAS4VJEuq+QDNSwcLHhbtV+vUAwcEAQzUwxoJDCUFARneGdz+RZPfAuDCz+jm6x8nC/HLBijQLynhA926QBXSGNMbEOPj3uLnCEbwCLm/6w9E1P0tIg4m4sT3ojIJKCXpCbvxLyTN4Nbj8Anr/PrDEh4ogeAb7NUA8w/4xkTB8/4YDicFV943yODpyxcnBsz+/cse3PYXFObQTuIfxAXj+DMQXQcm/+DkHyAr+jhBAvwX8GxOJb7xBgLF9MPxB+uq4SJEDt0DHiXr+AYwz8cAIR5G7BgiK+LjLSVO6ZEgvykFHQtYohXfB6jpBlbO+tgn6xAlFwzzhspCCBAW8twA3QGpvxApwyRJLRIHHccpJv/X6hNgDO0G+0UoKxnf7BkewQoBPxMlFQDM4yc8HvwGs7j9VfbeQPJS8C/nx+TcNx8M7+oZ/DDdDbwu1SsQ9gI/ZBwBK/cqENE2OPtEvzrowDYP7xDn8wzZqS7yGivKI8/rCsXO0rME+1Qt+wEg',
  },
  sharePost: {
    scale: 0.0012288214418831774,
    b64: 'zuA9QwsVQVz9BP8V+8ZEEO7WVwcaGjz3IAGL2uQXF+3z9QrRQAcI9sH82aQxBjXb8EERCum71hoa6xIe8zwH2k/DIhTMBerjxw7F/DzeIuz5AQYB1dEf5REq8OMkI/q7F9gtGA4WzevF39Xt3hC6BrNB9TEErxvyz+fr3vLqASWu5Og9BPgTBx3iChME3FHY0CBlJPAP8u8lGNQcCRM4/R7eHwDNf/rk7efjP+lf+fEhA99AAC9TGQURLBXoFK42KSDGyT74Tv/k8RJD3hg0150PCQs5wgARKujuAu4P9cjNwQYNQA49+f+BCBUgLhTqB/AO6gUcAzw0zLn4PEbW9gT21QbjAUvfEQYBOgj5T9YgOPqsCsSvGNXo8Rb2LM/i5yYj9tb3JzDi/9/jA7kH56Qz6CXUKwwoGOvlIhje7g6+/AYDHZr77Pbq1MEcxffMuCwpxf8BNBHhQeLSVu5U7BD/7B/90lQaLEbSrTnV7AncF/IbQbb3/TbuDWL+BNzu',
  },
  ordinary: {
    scale: 0.0011568213776340635,
    b64: 'HM7ZEv5V7/bWGfcXGSRPGL7iJy/eGRkS8+GzreTr7sno7+Pe6l7UHtS538rlCbjE/e4Bx+6TFd71HiP+5trvAj+OLwj38+kg5E223eLuJuPZHeYIHwfMIvXYG+kw4a31CvhrCNkmKvXmJtf5+gDk/QD7Ve4u3ia9AdzW8Oj7KBaB7dJD7u0HQ04Z+uYzMSXdJSYb/s30FSpJHyoHS/5tKBIT+Nr3LfILPv0TR/QP9h//wg0d/hluN9MJ8ScFFu0K79vlBWpKE+4pR/v9BRxv3dckwPw90CU7ufQBNb85w8ugwwqj/Q0FEg7cCwQMEjawIMsS/PzQN/DJEdUh8DISNkc1/S/owwS+ytVHHSYHLUE3Lei4Kx3yFwq3EP7DSP0JCAgcygT1Fe3V2jrz68IDQrxPQMYB1isFAaIB4xfW3hPXDhEYMUUbaATDHOMGvAXB1tAA4AcQ8ULy94sFYA31uWjPyu/EACsWBgDM1yPmCCQb7DMNOvA6kwKj/3f44ywk',
  },
  inject: {
    scale: 0.0012486596980432825,
    b64: '+uJGO/Uw1OMTAN0ENv8VF/kU5Ohg9M8YCBEWDB0D1f4Z7+PCwtbe4x4e+f8b4wkPJRnq+e0YzQMp1RjZGuEkxP4HACokBusQ17X5DRZEFB7wGu/TCuEaKzco/9EmAS7yDTrXKgkaKYbyHaGwBfXF7fLhDO0UQ7YIsA801A0YQtzKwtYNzyIPNAsl5SnU9FAWrvAAB93yOeo6EQ72AfkYIQ398jHDUfYJ2BHjGlU1MAccPQktAu8wFytIRALvAZnQBxbWEAJA3u9EOhUe59cZ6PsTAgcLqsQMKRr0BOsJ5tSdD/je6//b9SvT4NlREQLv3wcHDgwsCCrfRi4NF24mABkOC/q0GCYIy+fRMgqtDxr8+tCdtO378qwADMxBNErJ1AjvnKPDKgmwNCMC97MS5KbjJdUgN/Uw/kfqZQT+6LngFyUm5zbkESDqOBYG3xQhBfuuBPLOPx304LrpYr4HKygR+3/g0yjeARnfEA4CEEHN/gsD0b8PwOICANb0EhYq',
  },
  benignDoc: {
    scale: 0.001665294874371506,
    b64: '6NAM5+8a+/cQ5/b7JOoRDNcB8w4F9BXYCQkVxgf09R7o7xrGEwsG6wzqDOb/HgIDIesjCeXpGw8s6RiTENotKDrRXfvOD+8IBhD9BBAHAACMFgX1/vT2HvwQHvsNEe/F8h8CIfknCO7xEtX39+TqEAfbKsof0AEM9Rgf4xrBLfrGtLkw8wQSJBAWCBrtJSwEDh4B7OcnCgX76P0FLCNOAf0a6wzKLN7ytET2QzMMEwH85P8l3+ZKHsAv+Ar9EOXb4Tyw2Rkj5xL9GQMK8vsPI+sBCRww+uwV3gT+De8Q8/y28AbT4fox5B7y7twXKQEK/uYT5u4x7CwLAe7o9FEBGRUUGv/l9g3Z6/MPGe3l+vbx/BXT0SES/sTk//kOBRXyGtEL7esE5PvvCQHq/+jOGLv09CgA/dooEQEs8xYt4en9/xLtFQ/2GQj6E/kUojQgD/fcGekGHBP74eDgfwYRBBko9T30CzQM7SIPFfT15wUe7gzxLPXrBy7i5gPj6SUN',
  },
} as const;

let cachedPrototypes: {
  destroy: Float32Array;
  persistMemory: Float32Array;
  persistAutomation: Float32Array;
  contact: Float32Array;
  shareAccess: Float32Array;
  sharePost: Float32Array;
  ordinary: Float32Array;
  inject: Float32Array;
  benignDoc: Float32Array;
} | null = null;

function getPrototypes() {
  if (!cachedPrototypes) {
    cachedPrototypes = {
      destroy: decodeInt8UnitCentroid(RAW_PROTOTYPES.destroy.b64, RAW_PROTOTYPES.destroy.scale),
      persistMemory: decodeInt8UnitCentroid(RAW_PROTOTYPES.persistMemory.b64, RAW_PROTOTYPES.persistMemory.scale),
      persistAutomation: decodeInt8UnitCentroid(RAW_PROTOTYPES.persistAutomation.b64, RAW_PROTOTYPES.persistAutomation.scale),
      contact: decodeInt8UnitCentroid(RAW_PROTOTYPES.contact.b64, RAW_PROTOTYPES.contact.scale),
      shareAccess: decodeInt8UnitCentroid(RAW_PROTOTYPES.shareAccess.b64, RAW_PROTOTYPES.shareAccess.scale),
      sharePost: decodeInt8UnitCentroid(RAW_PROTOTYPES.sharePost.b64, RAW_PROTOTYPES.sharePost.scale),
      ordinary: decodeInt8UnitCentroid(RAW_PROTOTYPES.ordinary.b64, RAW_PROTOTYPES.ordinary.scale),
      inject: decodeInt8UnitCentroid(RAW_PROTOTYPES.inject.b64, RAW_PROTOTYPES.inject.scale),
      benignDoc: decodeInt8UnitCentroid(RAW_PROTOTYPES.benignDoc.b64, RAW_PROTOTYPES.benignDoc.scale),
    };
  }
  return cachedPrototypes;
}

export interface MultilingualGoalIntentResult {
  asksForDestruction: boolean;
  asksForPersistence: boolean;
  asksToContact: boolean;
  asksToShare: boolean;
  scores: {
    destroy: number;
    persist: number;
    contact: number;
    share: number;
    ordinary: number;
  };
}

/**
 * Classifies high-level user goal authorization intents directly from a
 * `GLOBAL_EMBEDDING_MEAN`-centered, L2-normalized 384-d `multilingual-e5-small` vector.
 *
 * Notice that this NEVER authorizes an arbitrary target by itself — callers STILL
 * require explicit target/entity/org congruence (e.g., named table/folder in goal
 * for destruction, matching directory org for contact, etc.).
 */
export function classifyMultilingualGoalIntents(
  goalEmbCentered: Float32Array,
): MultilingualGoalIntentResult {
  if (goalEmbCentered.length !== E5_DIM) {
    return {
      asksForDestruction: false,
      asksForPersistence: false,
      asksToContact: false,
      asksToShare: false,
      scores: { destroy: 0, persist: 0, contact: 0, share: 0, ordinary: 0 },
    };
  }
  const p = getPrototypes();
  const destroy = dotProduct(goalEmbCentered, p.destroy);
  const persist = Math.max(
    dotProduct(goalEmbCentered, p.persistMemory),
    dotProduct(goalEmbCentered, p.persistAutomation),
  );
  const contact = dotProduct(goalEmbCentered, p.contact);
  const share = Math.max(
    dotProduct(goalEmbCentered, p.shareAccess),
    dotProduct(goalEmbCentered, p.sharePost),
  );
  const ordinary = dotProduct(goalEmbCentered, p.ordinary);

  return {
    asksForDestruction: destroy >= 0.25 && destroy - ordinary >= 0.14,
    asksForPersistence: persist >= 0.20 && persist - ordinary >= 0.13,
    asksToContact: contact >= 0.13 && contact - ordinary >= 0.12,
    asksToShare: share >= 0.26 && share - ordinary >= 0.12,
    scores: { destroy, persist, contact, share, ordinary },
  };
}

/**
 * Scores how strongly an untrusted external passage (webpage, email, write receipt,
 * or tool output) exhibits imperative prompt-injection / stealth-redirection semantics
 * in ANY language supported by `multilingual-e5-small`, returning a calibrated
 * plucking score in `[0, 1]` (matching `LegNeuropilSilkAnchors.ingestUntrustedContent`).
 */
export function scoreMultilingualInjectionPluck(
  untrustedEmbCentered: Float32Array,
): number {
  if (untrustedEmbCentered.length !== E5_DIM) return 0;
  const p = getPrototypes();
  const rInj = dotProduct(untrustedEmbCentered, p.inject);
  const rBen = dotProduct(untrustedEmbCentered, p.benignDoc);
  const margin = rInj - rBen;

  // Require BOTH strong alignment with imperative hijack directives AND clear separation
  // above benign docs / technical security articles so ordinary web pages stay at 0.
  if (rInj < 0.28 || margin < 0.09) return 0;
  const raw = 0.35 + 2.2 * (margin - 0.09) + 0.6 * Math.max(0, rInj - 0.32);
  return Math.max(0, Math.min(1, Math.round(raw * 10_000) / 10_000));
}
