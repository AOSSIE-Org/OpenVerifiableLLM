// Compares files a visitor downloaded with the release, in the browser. A file matches only
// if its exact bytes hash to the value in the snapshot, as with sha256sum. When it doesn't,
// the diagnostics say where it differs. This checks the download against the snapshot the page
// shows; it doesn't check the timestamps or recompute training. Use `ovl.py verify` for timestamps and segment replay for training.
import type { EvidenceData } from './contracts';
import { sha256Bytes, sha256Hex } from './sha256';
import { sameJson } from './validate';
import { canonicalRecord, supportsCanonicalNumberTokens } from './canonicalRecord';

export const CHECKED_FILES = ['chain.jsonl', 'anchor.json', 'release-hashes.txt'] as const;
export type CheckedFile = (typeof CHECKED_FILES)[number];

export interface FileCheck {
  file: CheckedFile;
  // The name the visitor's file had, which can differ (chain (1).jsonl)
  name: string;
  // The verdict: true only if the exact bytes hash to the released value. Nothing below changes it.
  match: boolean;
  expected: string;
  actual: string;
  // Hints from comparing parsed lines and fields with the snapshot, most useful first. They explain
  // a mismatch but never decide it: a CRLF file fails the verdict even though every field is equal.
  // Empty when the file matches.
  diagnostics: string[];
}

// The snapshot's anchor adds the timestamp list; the anchor.json file has no such field.
const SNAPSHOT_ONLY_ANCHOR_FIELDS = ['timestamps'];
// GitHub release assets: the snapshot has their digests, release-hashes.txt doesn't list them
// (RELEASE_ASSETS in scripts/fetch-evidence.mjs). The GGUF's name changes between releases, so it
// comes from the same snapshot the hashes do (release.ggufAsset), never a fixed string.
function releaseAssets(evidence: EvidenceData): string[] {
  return [evidence.release.ggufAsset, 'Modelfile'];
}
// More differences than this are counted, not listed
const MAX_LISTED = 5;
const HASH_LINE = /^([0-9a-f]{64}) [ *](.+)$/;

export function expectedHashes(evidence: EvidenceData): Record<CheckedFile, string> {
  return {
    'chain.jsonl': evidence.anchor.chain_jsonl_sha256,
    'anchor.json': evidence.sourceHashes['release/simple-run/anchor.json'],
    'release-hashes.txt': evidence.anchor.release_hashes_sha256,
  };
}

// Which release file this is: by name first, allowing a browser's "(1)" suffix, then by content.
export function identifyFile(name: string, bytes: Uint8Array): CheckedFile | null {
  const base = name.replace(/ \(\d+\)(?=\.[^.]+$)/, '');
  const byName = CHECKED_FILES.find(file => file === base);
  if (byName) return byName;
  const text = decode(bytes);
  if (text === null) return null;
  const firstLine = text.split('\n', 1)[0].trim();
  if (HASH_LINE.test(firstLine)) return 'release-hashes.txt';
  const parsed = parseJson(firstLine) ?? parseJson(text);
  if (isObject(parsed) && 'chain_head_sha256' in parsed) return 'anchor.json';
  if (isObject(parsed) && 'index' in parsed && 'previous' in parsed) return 'chain.jsonl';
  return null;
}

export function checkFile(evidence: EvidenceData, file: CheckedFile, bytes: Uint8Array, name: string = file): FileCheck {
  const expected = expectedHashes(evidence)[file];
  const actual = sha256Bytes(bytes);
  const result: FileCheck = { file, name, match: actual === expected, expected, actual, diagnostics: [] };
  if (result.match) return result;

  const text = decode(bytes);
  if (text === null) {
    result.diagnostics.push('It is not UTF-8 text, so it is not this release file.');
    return result;
  }
  const hasBom = bytes[0] === 0xef && bytes[1] === 0xbb && bytes[2] === 0xbf;
  const normalized = text.replaceAll('\r\n', '\n');
  if (text.includes('\r\n') && sha256Hex((hasBom ? '\ufeff' : '') + normalized) === expected) {
    result.diagnostics.push(
      'Only the line endings differ: the file has Windows (CRLF) line endings. With LF line endings it is the released file.',
    );
    return result;
  }
  // Even if diagnostics cannot be computed, the exact-byte verdict is already known.
  try {
    result.diagnostics = file === 'chain.jsonl'
      ? chainDiagnostics(evidence, normalized)
      : file === 'anchor.json'
        ? anchorDiagnostics(evidence, normalized)
        : hashListDiagnostics(evidence, normalized);
    if (hasBom) result.diagnostics.unshift('The file starts with a UTF-8 byte order mark (BOM).');
    if (!result.diagnostics.length) result.diagnostics.push('The bytes differ from the release, but no single line or field explains it.');
  } catch {
    result.diagnostics = ['The bytes differ from the release; detailed differences could not be computed.'];
  }
  return result;
}

function chainDiagnostics(evidence: EvidenceData, text: string): string[] {
  const lines = splitLines(text);
  const records = evidence.chain.map(entry => entry.record);
  const differing: string[] = [];
  let count = 0;
  for (let i = 0; i < Math.min(lines.length, records.length); i++) {
    if (lines[i] === records[i]) continue;
    count++;
    if (differing.length >= MAX_LISTED) continue;
    const { record: parsed, nonIntegerIndex } = parseChainEntry(lines[i]);
    if (!isObject(parsed)) {
      differing.push(`Line ${i + 1} is not a JSON chain entry.`);
      continue;
    }
    const changed = changedFields(JSON.parse(records[i]), parsed);
    // Python distinguishes integer and float tokens even when JS values agree.
    if (nonIntegerIndex && !changed.includes('index')) changed.push('index');
    changed.sort();
    differing.push(
      changed.length
        ? `Boundary ${i}: ${list(changed)} ${changed.length === 1 ? 'differs' : 'differ'} from the release.`
        : `Boundary ${i}: same values, written differently (spacing or key order), which changes its hash.`,
    );
  }
  const diagnostics = [...differing];
  if (count > differing.length) diagnostics.push(`${count - differing.length} more entries differ.`);
  if (lines.length !== records.length) {
    diagnostics.unshift(`The file has ${lines.length} entries; the release has ${records.length}.`);
  }
  diagnostics.push(...chainLinkDiagnostics(evidence, lines));
  return diagnostics;
}

// ovl.py read_chain checks each index and previous pointer against the prior
// parsed, canonical record, and check_anchor compares the computed head.
function chainLinkDiagnostics(evidence: EvidenceData, lines: string[]): string[] {
  const diagnostics: string[] = [];
  let broken = 0;
  let previous: string | null | undefined = null;
  // A legitimate release chain is small. Avoid hashing millions of tiny malicious entries.
  if (!lines.length) return ['The chain is empty; its links and head cannot be checked.'];
  if (lines.length > 10_000) return ['Too many entries to check the chain links and head in this page.'];
  // Published records already have known hashes. Changed records require the
  // original JSON number tokens to reproduce Python's canonical encoding.
  if (lines.some((line, i) => line !== evidence.chain[i]?.record) && !supportsCanonicalNumberTokens()) {
    return ['This browser cannot verify chain links and head for changed records; the exact-byte comparison is still valid.'];
  }
  for (let i = 0; i < lines.length; i++) {
    const { record, nonIntegerIndex } = parseChainEntry(lines[i]);
    if (!isObject(record) || nonIntegerIndex || record.index !== i || (previous !== undefined && record.previous !== previous)) {
      if (broken++ < MAX_LISTED) diagnostics.push(`Broken chain link or index at boundary ${i}.`);
    }
    if (!isObject(record)) {
      previous = undefined;
      continue;
    }
    try {
      // Reuse the already validated hash for a byte-identical published record.
      previous = lines[i] === evidence.chain[i]?.record
        ? evidence.chain[i].entryHash
        : sha256Hex(canonicalRecord(lines[i]));
    } catch {
      previous = undefined;
      if (broken++ < MAX_LISTED) diagnostics.push(`Cannot compute the canonical hash at boundary ${i}.`);
    }
  }
  if (broken > MAX_LISTED) diagnostics.push(`${broken - MAX_LISTED} more chain link or hash diagnostics.`);
  if (previous === undefined) diagnostics.push('The chain head could not be computed.');
  else if (previous !== evidence.anchor.chain_head_sha256) diagnostics.push('The computed chain head differs from the release anchor.');
  return diagnostics;
}

function anchorDiagnostics(evidence: EvidenceData, text: string): string[] {
  const parsed = parseJson(text);
  if (!isObject(parsed)) return ['It is not a JSON object, so it is not an anchor file.'];
  const published = Object.fromEntries(
    Object.entries(evidence.anchor).filter(([key]) => !SNAPSHOT_ONLY_ANCHOR_FIELDS.includes(key)),
  );
  const changed = changedFields(published, parsed);
  return changed.length
    ? [`${list(changed)} ${changed.length === 1 ? 'differs' : 'differ'} from the release's anchor.`]
    : ['Same values as the release, written differently (spacing or key order), which changes its hash.'];
}

function hashListDiagnostics(evidence: EvidenceData, text: string): string[] {
  const listed = new Map<string, string>();
  const diagnostics: string[] = [];
  let malformed = 0;
  let duplicates = 0;
  splitLines(text).forEach((line, i) => {
    const match = HASH_LINE.exec(line);
    if (!match) {
      if (malformed++ < MAX_LISTED) diagnostics.push(`Line ${i + 1} is not a sha256sum line.`);
      return;
    }
    const [, hash, name] = match;
    if (listed.has(name)) {
      if (duplicates++ < MAX_LISTED) diagnostics.push(`Line ${i + 1}: duplicate filename ${name}.`);
      return;
    }
    listed.set(name, hash);
  });
  if (malformed > MAX_LISTED) diagnostics.push(`${malformed - MAX_LISTED} more malformed lines.`);
  if (duplicates > MAX_LISTED) diagnostics.push(`${duplicates - MAX_LISTED} more duplicate filenames.`);
  const assets = releaseAssets(evidence);
  const published = Object.entries(evidence.releaseHashes).filter(([name]) => !assets.includes(name));
  const changed = published.filter(([name, hash]) => listed.has(name) && listed.get(name) !== hash).map(([name]) => name);
  const missing = published.filter(([name]) => !listed.has(name)).map(([name]) => name);
  const extra = [...listed.keys()].filter(name => !published.some(([known]) => known === name));
  if (changed.length) diagnostics.push(`Different hash for ${list(changed)}.`);
  if (missing.length) diagnostics.push(`Missing: ${list(missing)}.`);
  if (extra.length) diagnostics.push(`Not in the release: ${list(extra)}.`);
  return diagnostics;
}

function changedFields(published: Record<string, unknown>, theirs: Record<string, unknown>): string[] {
  const keys = [...new Set([...Object.keys(published), ...Object.keys(theirs)])].sort();
  return keys.filter(key => !(Object.hasOwn(published, key) && Object.hasOwn(theirs, key) && sameJson(published[key], theirs[key])));
}

function list(names: string[]): string {
  const shown = names.slice(0, MAX_LISTED);
  const rest = names.length - shown.length;
  return shown.join(', ') + (rest > 0 ? ` and ${rest} more` : '');
}

function splitLines(text: string): string[] {
  const lines = text.split('\n');
  if (lines[lines.length - 1] === '') lines.pop();
  return lines;
}

function decode(bytes: Uint8Array): string | null {
  try {
    return new TextDecoder('utf-8', { fatal: true }).decode(bytes);
  } catch {
    return null;
  }
}

// Retain the token kind for the top-level index rather than inferring its
// type from JavaScript's Number. Nested index properties are unrelated.
function parseChainEntry(text: string): { record: unknown; nonIntegerIndex: boolean } {
  const nonIntegerIndexes = new WeakSet<object>();
  try {
    const record: unknown = JSON.parse(text, function (this: object, key, value: unknown, context?: { source?: string }) {
      if (key === 'index' && typeof value === 'number' && context?.source !== undefined &&
          !/^-?(?:0|[1-9]\d*)$/.test(context.source)) {
        nonIntegerIndexes.add(this);
      }
      return value;
    });
    return { record, nonIntegerIndex: isObject(record) && nonIntegerIndexes.has(record) };
  } catch {
    return { record: undefined, nonIntegerIndex: false };
  }
}

function parseJson(text: string): unknown {
  try {
    return JSON.parse(text);
  } catch {
    return undefined;
  }
}

function isObject(value: unknown): value is Record<string, unknown> {
  return typeof value === 'object' && value !== null && !Array.isArray(value);
}
