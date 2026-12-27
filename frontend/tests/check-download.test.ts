import { describe, it, expect } from 'vitest';
import { checkFile, expectedHashes, identifyFile } from '../src/data/checkDownload';
import { sha256Bytes, sha256Hex } from '../src/data/sha256';
import { createHash } from 'node:crypto';
import { loadEvidence } from './evidence-cases';

const evidence = loadEvidence();
const encode = (text: string) => new TextEncoder().encode(text);

// The release files, rebuilt from the snapshot the way ovl.py and sha256sum wrote them
const chainText = `${evidence.chain.map(entry => entry.record).join('\n')}\n`;
const { timestamps: _timestamps, ...anchorFields } = evidence.anchor;
const sorted = (value: Record<string, unknown>) =>
  Object.fromEntries(
    Object.keys(value)
      .sort()
      .map(key => [key, value[key]]),
  );
const anchorText = `${JSON.stringify(sorted(anchorFields), null, 1)}\n`;
const hashListText = Object.entries(evidence.releaseHashes)
  .filter(([name]) => !['ovl-23m-chat.gguf', 'Modelfile'].includes(name))
  .sort(([a], [b]) => (a < b ? -1 : 1))
  .map(([name, hash]) => `${hash}  ${name}\n`)
  .join('');

describe('sha256Bytes', () => {
  it('agrees with node:crypto on bytes that are not UTF-8', () => {
    const bytes = new Uint8Array(1000).map((_, i) => (i * 37) & 0xff);
    expect(sha256Bytes(bytes)).toBe(createHash('sha256').update(bytes).digest('hex'));
  });

  it('gives sha256Hex the same result for text', () => {
    expect(sha256Bytes(encode(chainText))).toBe(sha256Hex(chainText));
  });
});

describe('checkFile on the honest release files', () => {
  it.each([
    ['chain.jsonl', chainText],
    ['anchor.json', anchorText],
    ['release-hashes.txt', hashListText],
  ] as const)('%s matches', (file, text) => {
    const check = checkFile(evidence, file, encode(text));
    expect(check.actual).toBe(expectedHashes(evidence)[file]);
    expect(check.match).toBe(true);
    expect(check.findings).toEqual([]);
  });
});

describe('checkFile on changed files', () => {
  it('names the boundary and field of a changed chain entry', () => {
    const record = JSON.parse(evidence.chain[12].record);
    record.model = '0'.repeat(64);
    const lines = evidence.chain.map(entry => entry.record);
    lines[12] = JSON.stringify(sorted(record)).replaceAll('":', '": ').replaceAll(',"', ', "');
    const check = checkFile(evidence, 'chain.jsonl', encode(`${lines.join('\n')}\n`));
    expect(check.match).toBe(false);
    expect(check.findings).toEqual(['Boundary 12: model differs from the release.']);
  });

  it('reports a truncated chain', () => {
    const lines = evidence.chain.map(entry => entry.record).slice(0, -1);
    const check = checkFile(evidence, 'chain.jsonl', encode(`${lines.join('\n')}\n`));
    expect(check.findings[0]).toBe(`The file has ${lines.length} entries; the release has ${evidence.chain.length}.`);
  });

  it('tells a reformatted entry from a changed one', () => {
    const lines = evidence.chain.map(entry => entry.record);
    lines[3] = JSON.stringify(JSON.parse(lines[3]));
    const check = checkFile(evidence, 'chain.jsonl', encode(`${lines.join('\n')}\n`));
    expect(check.findings).toEqual([
      'Boundary 3: same values, written differently (spacing or key order), which changes its hash.',
    ]);
  });

  it('points at Windows line endings and nothing else', () => {
    const check = checkFile(evidence, 'chain.jsonl', encode(chainText.replaceAll('\n', '\r\n')));
    expect(check.match).toBe(false);
    expect(check.findings).toHaveLength(1);
    expect(check.findings[0]).toMatch(/CRLF/);
  });

  it('names a changed anchor field', () => {
    const changed = anchorText.replace(anchorFields.chain_head_sha256, 'f'.repeat(64));
    const check = checkFile(evidence, 'anchor.json', encode(changed));
    expect(check.findings).toEqual(["chain_head_sha256 differs from the release's anchor."]);
  });

  it('names changed, missing and extra files in release-hashes.txt', () => {
    const lines = hashListText.split('\n').filter(Boolean);
    const changed = lines
      .filter(line => !line.endsWith('  recipe.json'))
      .map(line => (line.endsWith('  chain.jsonl') ? `${'a'.repeat(64)}  chain.jsonl` : line));
    changed.push(`${'b'.repeat(64)}  extra.bin`);
    const check = checkFile(evidence, 'release-hashes.txt', encode(`${changed.join('\n')}\n`));
    expect(check.findings).toEqual([
      'Different hash for chain.jsonl.',
      'Missing: recipe.json.',
      'Not in the release: extra.bin.',
    ]);
  });

  it('fails a one-byte change in every file', () => {
    for (const [file, text] of [
      ['chain.jsonl', chainText],
      ['anchor.json', anchorText],
      ['release-hashes.txt', hashListText],
    ] as const) {
      const bytes = encode(text);
      bytes[10] ^= 1;
      const check = checkFile(evidence, file, bytes);
      expect(check.match, file).toBe(false);
      expect(check.findings.length, file).toBeGreaterThan(0);
    }
  });

  it('rejects bytes that are not text', () => {
    const check = checkFile(evidence, 'anchor.json', new Uint8Array([0xff, 0xfe, 0x00]));
    expect(check.findings).toEqual(['It is not UTF-8 text, so it is not this release file.']);
  });
});

describe('identifyFile', () => {
  it('goes by name, allowing a browser download suffix', () => {
    expect(identifyFile('chain (1).jsonl', encode(''))).toBe('chain.jsonl');
    expect(identifyFile('anchor.json', encode(''))).toBe('anchor.json');
  });

  it('falls back to the content for renamed files', () => {
    expect(identifyFile('a.txt', encode(chainText))).toBe('chain.jsonl');
    expect(identifyFile('b.txt', encode(anchorText))).toBe('anchor.json');
    expect(identifyFile('c', encode(hashListText))).toBe('release-hashes.txt');
    expect(identifyFile('notes.txt', encode('hello'))).toBeNull();
  });
});
