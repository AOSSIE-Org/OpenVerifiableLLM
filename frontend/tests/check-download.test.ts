import { describe, it, expect, vi } from 'vitest';
import { checkFile, expectedHashes, identifyFile } from '../src/data/checkDownload';
import { canonicalRecord } from '../src/data/canonicalRecord';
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
  .filter(([name]) => ![evidence.release.ggufAsset, 'Modelfile'].includes(name))
  .sort(([a], [b]) => (a < b ? -1 : 1))
  .map(([name, hash]) => `${hash}  ${name}\n`)
  .join('');

describe('canonicalRecord', () => {
  it('reproduces the Python hashes for every published record', () => {
    for (const entry of evidence.chain) {
      expect(canonicalRecord(entry.record)).toBe(entry.record);
      expect(sha256Hex(canonicalRecord(entry.record))).toBe(entry.entryHash);
    }
  });

  it('sorts nested keys, escapes Unicode, and preserves Python number forms', () => {
    const input = '{"z":1.0,"a":{"b":1e-7,"a":9007199254740993},"s":"é","n":-0.0}';
    expect(canonicalRecord(input)).toBe('{"a": {"a": 9007199254740993, "b": 1e-07}, "n": -0.0, "s": "\\u00e9", "z": 1.0}');
  });
});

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
    expect(check.diagnostics).toEqual([]);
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
    expect(check.diagnostics).toEqual([
      'Boundary 12: model differs from the release.',
      'Broken chain link or index at boundary 13.',
    ]);
  });

  it('computes a different head when the last record changes', () => {
    const lines = evidence.chain.map(entry => entry.record);
    const last = JSON.parse(lines[lines.length - 1]);
    last.model = 'a'.repeat(64);
    lines[lines.length - 1] = JSON.stringify(last);
    const check = checkFile(evidence, 'chain.jsonl', encode(lines.join('\n') + '\n'));
    expect(check.match).toBe(false);
    expect(check.diagnostics).toContain('The computed chain head differs from the release anchor.');
  });

  it('checks indexes even when the previous pointers match', () => {
    const lines = evidence.chain.map(entry => entry.record);
    const record = JSON.parse(lines[0]);
    record.index = 2;
    lines[0] = JSON.stringify(record);
    const check = checkFile(evidence, 'chain.jsonl', encode(lines.join('\n') + '\n'));
    expect(check.diagnostics).toContain('Broken chain link or index at boundary 0.');
  });

  it.each(['0.0', '0e0', '0E+0'])('rejects a non-integer index token %s', token => {
    const lines = evidence.chain.map(entry => entry.record);
    lines[0] = lines[0].replace(/"index": 0(?=,|})/, '"index": ' + token);
    const check = checkFile(evidence, 'chain.jsonl', encode(lines.join('\n') + '\n'));
    expect(check.match).toBe(false);
    expect(check.diagnostics).toContain('Boundary 0: index differs from the release.');
    expect(check.diagnostics).toContain('Broken chain link or index at boundary 0.');
  });

  it('accepts an integer negative zero index for chain-link diagnostics', () => {
    const lines = evidence.chain.map(entry => entry.record);
    lines[0] = lines[0].replace(/"index": 0(?=,|})/, '"index": -0');
    const check = checkFile(evidence, 'chain.jsonl', encode(lines.join('\n') + '\n'));
    expect(check.match).toBe(false);
    expect(check.diagnostics).toEqual([
      'Boundary 0: same values, written differently (spacing or key order), which changes its hash.',
    ]);
  });

  it('identifies the changed field in a chain with CRLF line endings', () => {
    const lines = evidence.chain.map(entry => entry.record);
    const record = JSON.parse(lines[12]);
    lines[12] = lines[12].replace(record.model, '0'.repeat(64));
    const check = checkFile(evidence, 'chain.jsonl', encode(lines.join('\r\n') + '\r\n'));
    expect(check.match).toBe(false);
    expect(check.diagnostics).toEqual([
      'Boundary 12: model differs from the release.',
      'Broken chain link or index at boundary 13.',
    ]);
  });

  it('identifies a changed hash in a hash list with CRLF line endings', () => {
    const changed = hashListText.replace(evidence.releaseHashes['chain.jsonl'], 'a'.repeat(64));
    const check = checkFile(evidence, 'release-hashes.txt', encode(changed.replaceAll('\n', '\r\n')));
    expect(check.match).toBe(false);
    expect(check.diagnostics).toEqual(['Different hash for chain.jsonl.']);
  });

  it('reports a truncated chain', () => {
    const lines = evidence.chain.map(entry => entry.record).slice(0, -1);
    const check = checkFile(evidence, 'chain.jsonl', encode(`${lines.join('\n')}\n`));
    expect(check.diagnostics[0]).toBe(`The file has ${lines.length} entries; the release has ${evidence.chain.length}.`);
  });

  it('reports a last entry cut off partway through', () => {
    const lines = evidence.chain.map(entry => entry.record);
    const last = lines[lines.length - 1];
    lines[lines.length - 1] = last.slice(0, Math.floor(last.length / 2));
    const check = checkFile(evidence, 'chain.jsonl', encode(lines.join('\n')));
    expect(check.match).toBe(false);
    expect(check.diagnostics).toContain(`Line ${lines.length} is not a JSON chain entry.`);
  });

  it('tells a reformatted entry from a changed one', () => {
    const lines = evidence.chain.map(entry => entry.record);
    lines[3] = JSON.stringify(JSON.parse(lines[3]));
    const check = checkFile(evidence, 'chain.jsonl', encode(`${lines.join('\n')}\n`));
    expect(check.diagnostics).toEqual([
      'Boundary 3: same values, written differently (spacing or key order), which changes its hash.',
    ]);
  });

  it('reports unavailable chain verification once when the browser lacks JSON number token context', () => {
    const lines = evidence.chain.map(entry => entry.record);
    const edited = JSON.parse(lines[3]);
    edited.model = 'a'.repeat(64);
    lines[3] = JSON.stringify(edited);
    lines[4] = JSON.stringify(JSON.parse(lines[4]));
    const originalParse = JSON.parse;
    const parse = vi.spyOn(JSON, 'parse').mockImplementation((text, reviver) =>
      originalParse(text, reviver ? function (this: unknown, key: string, value: unknown) {
        return reviver.call(this, key, value);
      } : undefined),
    );
    try {
      const check = checkFile(evidence, 'chain.jsonl', encode(lines.join('\n') + '\n'));
      expect(check.match).toBe(false);
      expect(check.diagnostics).toEqual([
        'Boundary 3: model differs from the release.',
        'Boundary 4: same values, written differently (spacing or key order), which changes its hash.',
        'This browser cannot verify chain links and head for changed records; the exact-byte comparison is still valid.',
      ]);
      expect(checkFile(evidence, 'chain.jsonl', encode(chainText)).match).toBe(true);
    } finally {
      parse.mockRestore();
    }
  });

  it('points at Windows line endings and nothing else', () => {
    const check = checkFile(evidence, 'chain.jsonl', encode(chainText.replaceAll('\n', '\r\n')));
    expect(check.match).toBe(false);
    expect(check.diagnostics).toHaveLength(1);
    expect(check.diagnostics[0]).toMatch(/CRLF/);
  });

  it('does not claim CRLF is the only difference if a BOM is present', () => {
    const check = checkFile(evidence, 'chain.jsonl', encode('\ufeff' + chainText.replaceAll('\n', '\r\n')));
    expect(check.match).toBe(false);
    expect(check.diagnostics.some(f => f.includes('Only the line endings'))).toBe(false);
    expect(check.diagnostics.some(f => f.includes('BOM'))).toBe(true);
  });

  it('names a changed anchor field', () => {
    const changed = anchorText.replace(anchorFields.chain_head_sha256, 'f'.repeat(64));
    const check = checkFile(evidence, 'anchor.json', encode(changed));
    expect(check.diagnostics).toEqual(["chain_head_sha256 differs from the release's anchor."]);
  });

  it('names changed, missing and extra files in release-hashes.txt', () => {
    const lines = hashListText.split('\n').filter(Boolean);
    const changed = lines
      .filter(line => !line.endsWith('  recipe.json'))
      .map(line => (line.endsWith('  chain.jsonl') ? `${'a'.repeat(64)}  chain.jsonl` : line));
    changed.push(`${'b'.repeat(64)}  extra.bin`);
    const check = checkFile(evidence, 'release-hashes.txt', encode(`${changed.join('\n')}\n`));
    expect(check.diagnostics).toEqual([
      'Different hash for chain.jsonl.',
      'Missing: recipe.json.',
      'Not in the release: extra.bin.',
    ]);
  });

  it('takes the GGUF asset name from the snapshot, so a renamed GGUF is not reported missing', () => {
    const { [evidence.release.ggufAsset]: ggufHash, ...others } = evidence.releaseHashes;
    const renamed = {
      ...evidence,
      release: { ...evidence.release, ggufAsset: 'ovl-23m-chat-F32.gguf' },
      releaseHashes: { ...others, 'ovl-23m-chat-F32.gguf': ggufHash },
    };
    expect(checkFile(renamed, 'release-hashes.txt', encode(hashListText)).match).toBe(true);
    // Diagnosing a different change names only that change, not the renamed asset
    const changed = hashListText.replace(evidence.releaseHashes['chain.jsonl'], 'a'.repeat(64));
    expect(checkFile(renamed, 'release-hashes.txt', encode(changed)).diagnostics).toEqual(['Different hash for chain.jsonl.']);
  });

  it('reports a duplicate filename even when the correct hash follows it', () => {
    const check = checkFile(evidence, 'release-hashes.txt', encode('0'.repeat(64) + '  chain.jsonl\n' + hashListText));
    expect(check.match).toBe(false);
    expect(check.diagnostics.some(f => f.includes('duplicate filename chain.jsonl'))).toBe(true);
  });

  it('bounds diagnostics for a large malformed hash list', () => {
    const check = checkFile(evidence, 'release-hashes.txt', encode('bad\n'.repeat(200_000)));
    expect(check.match).toBe(false);
    expect(check.diagnostics).toContain('199995 more malformed lines.');
    expect(check.diagnostics.length).toBeLessThan(10);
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
      expect(check.diagnostics.length, file).toBeGreaterThan(0);
    }
  });

  it('rejects bytes that are not text', () => {
    const check = checkFile(evidence, 'anchor.json', new Uint8Array([0xff, 0xfe, 0x00]));
    expect(check.diagnostics).toEqual(['It is not UTF-8 text, so it is not this release file.']);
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
