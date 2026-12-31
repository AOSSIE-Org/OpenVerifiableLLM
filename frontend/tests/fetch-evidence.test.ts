import { describe, expect, it } from 'vitest';
import { parseReleaseHashes } from '../scripts/fetch-evidence.mjs';

const hashA = 'a'.repeat(64);
const hashB = 'b'.repeat(64);

describe('parseReleaseHashes', () => {
  it('strips the binary-mode marker from GNU sha256sum entries', () => {
    const parsed = parseReleaseHashes(`${hashA} *ckpt-00000.pt\n${hashB}  chain.jsonl\n`);
    expect(parsed).toEqual({
      'ckpt-00000.pt': hashA,
      'chain.jsonl': hashB,
    });
  });

  it('keeps filenames with spaces intact', () => {
    const parsed = parseReleaseHashes(`${hashA} *my model.pt\n`);
    expect(parsed).toEqual({ 'my model.pt': hashA });
  });

  it('keeps a literal leading asterisk from a text-mode filename', () => {
    const parsed = parseReleaseHashes(`${hashA}  *chain.jsonl\n${hashB} *chain.jsonl\n`);
    expect(parsed).toEqual({ '*chain.jsonl': hashA, 'chain.jsonl': hashB });
  });

  it('ignores blank lines and handles CRLF input', () => {
    const parsed = parseReleaseHashes(`\r\n${hashA} *ckpt-00000.pt\r\n\r\n`);
    expect(parsed).toEqual({ 'ckpt-00000.pt': hashA });
  });
});
