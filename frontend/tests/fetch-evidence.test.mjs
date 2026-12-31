import { describe, it, expect } from 'vitest';
import { parseReleaseHashes } from '../scripts/fetch-evidence.mjs';

const H1 = '1'.repeat(64);
const H2 = '2'.repeat(64);
const H3 = '3'.repeat(64);
const H4 = '4'.repeat(64);

describe('parseReleaseHashes', () => {
  it('parses a normal text-mode sha256sum manifest', () => {
    const manifest = `${H1}  chain.jsonl\n${H2}  recipe.json\n`;
    expect(parseReleaseHashes(manifest)).toEqual({
      'chain.jsonl': H1,
      'recipe.json': H2,
    });
  });

  it('parses a binary-mode sha256sum manifest without the binary-mode marker', () => {
    const manifest = `${H1} *checkpoint.pt\n${H2} *base-model.pt\n`;
    const parsed = parseReleaseHashes(manifest);
    expect(parsed).toEqual({
      'checkpoint.pt': H1,
      'base-model.pt': H2,
    });
    expect(Object.hasOwn(parsed, '*checkpoint.pt')).toBe(false);
    expect(Object.hasOwn(parsed, '*base-model.pt')).toBe(false);
  });

  it('distinguishes text-mode and binary-mode separators for filenames starting with an asterisk', () => {
    expect(parseReleaseHashes(`${H1}  *checkpoint.pt\n`)).toEqual({
      '*checkpoint.pt': H1,
    });
    expect(parseReleaseHashes(`${H1} **checkpoint.pt\n`)).toEqual({
      '*checkpoint.pt': H1,
    });
    expect(() => parseReleaseHashes(`${H1}  *checkpoint.pt\n${H2} **checkpoint.pt\n`)).toThrow(
      /Duplicate entry in release-hashes\.txt line 2: \*checkpoint\.pt/,
    );
  });

  it('parses multiple mixed binary and text entries including CRLF and no trailing newline', () => {
    const manifest = [
      `${H1} *ckpt-00000.pt`,
      `${H2}  chain.jsonl`,
      `${H3} *conversation-model.pt`,
      `${H4}  recipe.json`,
    ].join('\r\n');
    expect(parseReleaseHashes(manifest)).toEqual({
      'ckpt-00000.pt': H1,
      'chain.jsonl': H2,
      'conversation-model.pt': H3,
      'recipe.json': H4,
    });
  });

  it('rejects duplicate identical filenames across text and binary modes', () => {
    expect(() => parseReleaseHashes(`${H1}  chain.jsonl\n${H1}  chain.jsonl\n`)).toThrow(
      /Duplicate entry in release-hashes\.txt line 2: chain\.jsonl/,
    );
    expect(() => parseReleaseHashes(`${H1} *ckpt-00000.pt\n${H1} *ckpt-00000.pt\n`)).toThrow(
      /Duplicate entry in release-hashes\.txt line 2: ckpt-00000\.pt/,
    );
    expect(() => parseReleaseHashes(`${H1}  chain.jsonl\n${H1} *chain.jsonl\n`)).toThrow(
      /Duplicate entry in release-hashes\.txt line 2: chain\.jsonl/,
    );
  });

  it('rejects duplicate conflicting filenames instead of overwriting', () => {
    expect(() => parseReleaseHashes(`${H1}  chain.jsonl\n${H2}  chain.jsonl\n`)).toThrow(
      /Duplicate entry in release-hashes\.txt line 2: chain\.jsonl/,
    );
    expect(() => parseReleaseHashes(`${H1} *ckpt-00000.pt\n${H2}  ckpt-00000.pt\n`)).toThrow(
      /Duplicate entry in release-hashes\.txt line 2: ckpt-00000\.pt/,
    );
  });

  it('rejects invalid hashes', () => {
    const badHashes = [
      '1'.repeat(63),
      '1'.repeat(65),
      'g'.repeat(64),
      'A'.repeat(64),
      'not-a-hash',
    ];
    for (const badHash of badHashes) {
      expect(() => parseReleaseHashes(`${badHash}  chain.jsonl\n`)).toThrow(
        /Malformed release-hashes\.txt line 1/,
      );
    }
  });

  it('rejects lines with a missing filename', () => {
    expect(() => parseReleaseHashes(`${H1}\n`)).toThrow(/Malformed release-hashes\.txt line 1/);
    expect(() => parseReleaseHashes(`${H1}  \n`)).toThrow(/Missing filename in release-hashes\.txt line 1/);
    expect(() => parseReleaseHashes(`${H1} *\n`)).toThrow(/Missing filename in release-hashes\.txt line 1/);
  });

  it('rejects malformed lines', () => {
    const malformedManifests = [
      'garbage\n',
      `${H1}chain.jsonl\n`,
      `${H1} chain.jsonl\n`,
      `${H1}\tchain.jsonl\n`,
      `${H1}  chain.jsonl extra\n`,
      `${H1} * chain.jsonl\n`,
      `  ${H1}  chain.jsonl\n`,
      `${H1}  chain.jsonl  \n`,
      `${H1}  chain.jsonl\n\n${H2}  recipe.json\n`,
      `${H1}  chain.jsonl\n\n`,
    ];
    for (const manifest of malformedManifests) {
      expect(() => parseReleaseHashes(manifest)).toThrow(/Malformed release-hashes\.txt line/);
    }
  });

  it('rejects empty and whitespace-only manifests', () => {
    for (const manifest of ['', '\n', '\r\n', '   \n\t  ']) {
      expect(() => parseReleaseHashes(manifest)).toThrow(/release-hashes\.txt must not be empty/);
    }
  });
});
