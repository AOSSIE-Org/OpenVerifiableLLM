// Compares files a visitor downloaded with the release, in the browser. A file matches only
// if its exact bytes hash to the value in the snapshot, as with sha256sum. When it doesn't,
// the findings say where it differs. This checks the download against the snapshot the page
// shows; it doesn't check the timestamps or recompute training. `ovl.py verify` does that.
import type { EvidenceData } from './contracts';
import { sha256Bytes, sha256Hex } from './sha256';
import { sameJson } from './validate';

export const CHECKED_FILES = ['chain.jsonl', 'anchor.json', 'release-hashes.txt'] as const;
export type CheckedFile = (typeof CHECKED_FILES)[number];

export interface FileCheck {
  file: CheckedFile;
  // The name the visitor's file had, which can differ (chain (1).jsonl)
  name: string;
  match: boolean;
  expected: string;
  actual: string;
  // Where the file differs from the release, most useful first. Empty when it matches.
  findings: string[];
}

// The snapshot's anchor adds the timestamp list; the anchor.json file has no such field.
const SNAPSHOT_ONLY_ANCHOR_FIELDS = ['timestamps'];
// GitHub release assets: the snapshot has their digests, release-hashes.txt doesn't list them
// (RELEASE_ASSETS in scripts/fetch-evidence.mjs).
const NOT_IN_HASH_LIST = ['ovl-23m-chat.gguf', 'Modelfile'];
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
  const result: FileCheck = { file, name, match: actual === expected, expected, actual, findings: [] };
  if (result.match) return result;

  const text = decode(bytes);
  if (text === null) {
    result.findings.push('It is not UTF-8 text, so it is not this release file.');
    return result;
  }
  if (text.includes('\r\n') && sha256Hex(text.replaceAll('\r\n', '\n')) === expected) {
    result.findings.push(
      'Only the line endings differ: the file has Windows (CRLF) line endings. With LF line endings it is the released file.',
    );
    return result;
  }
  const findings =
    file === 'chain.jsonl'
      ? chainFindings(evidence, text)
      : file === 'anchor.json'
        ? anchorFindings(evidence, text)
        : hashListFindings(evidence, text);
  result.findings.push(
    ...(findings.length ? findings : ['The bytes differ from the release, but no single line or field explains it.']),
  );
  return result;
}

function chainFindings(evidence: EvidenceData, text: string): string[] {
  const lines = splitLines(text);
  const records = evidence.chain.map(entry => entry.record);
  const differing: string[] = [];
  let count = 0;
  for (let i = 0; i < Math.min(lines.length, records.length); i++) {
    if (lines[i] === records[i]) continue;
    count++;
    if (differing.length >= MAX_LISTED) continue;
    const parsed = parseJson(lines[i]);
    if (!isObject(parsed)) {
      differing.push(`Line ${i + 1} is not a JSON chain entry.`);
      continue;
    }
    const changed = changedFields(JSON.parse(records[i]), parsed);
    differing.push(
      changed.length
        ? `Boundary ${i}: ${list(changed)} ${changed.length === 1 ? 'differs' : 'differ'} from the release.`
        : `Boundary ${i}: same values, written differently (spacing or key order), which changes its hash.`,
    );
  }
  const findings = [...differing];
  if (count > differing.length) findings.push(`${count - differing.length} more entries differ.`);
  if (lines.length !== records.length) {
    findings.unshift(`The file has ${lines.length} entries; the release has ${records.length}.`);
  }
  return findings;
}

function anchorFindings(evidence: EvidenceData, text: string): string[] {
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

function hashListFindings(evidence: EvidenceData, text: string): string[] {
  const listed = new Map<string, string>();
  const findings: string[] = [];
  splitLines(text).forEach((line, i) => {
    const match = HASH_LINE.exec(line);
    if (!match) {
      findings.push(`Line ${i + 1} is not a sha256sum line.`);
      return;
    }
    listed.set(match[2], match[1]);
  });
  const published = Object.entries(evidence.releaseHashes).filter(([name]) => !NOT_IN_HASH_LIST.includes(name));
  const changed = published.filter(([name, hash]) => listed.has(name) && listed.get(name) !== hash).map(([name]) => name);
  const missing = published.filter(([name]) => !listed.has(name)).map(([name]) => name);
  const extra = [...listed.keys()].filter(name => !published.some(([known]) => known === name));
  if (changed.length) findings.push(`Different hash for ${list(changed)}.`);
  if (missing.length) findings.push(`Missing: ${list(missing)}.`);
  if (extra.length) findings.push(`Not in the release: ${list(extra)}.`);
  return findings;
}

function changedFields(published: Record<string, unknown>, theirs: Record<string, unknown>): string[] {
  const keys = [...new Set([...Object.keys(published), ...Object.keys(theirs)])].sort();
  return keys.filter(key => !(key in published && key in theirs && sameJson(published[key], theirs[key])));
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
