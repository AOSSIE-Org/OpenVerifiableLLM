import { expect, it } from 'vitest';
import { readChecks } from '../scripts/fetch-evidence.mjs';
import { loadEvidence } from './evidence-cases';

it('reads the published run and fork logs with their own segment bounds', () => {
  const { chain, verifications, exclusion } = loadEvidence();
  const { fork, forkChecks } = exclusion;
  for (const [rows, first, end] of [
    [verifications.rawChecks, 0, chain.length - 1],
    [forkChecks, fork.fromEntry, fork.entries - 1],
  ] as const) {
    const text = rows.map(row => JSON.stringify(row)).join('\n');
    expect(readChecks(text, first, end)).toEqual(rows);
    const row = rows[0];
    const parse = (changes: object) => readChecks(JSON.stringify({ ...row, ...changes }), first, end);
    expect(() => parse({ checker: 'unknown' })).toThrow('Unclassified checker');
    expect(() => parse({ segment: first - 1 })).toThrow('Invalid verification segment');
    expect(() => parse({ segment: end })).toThrow('Invalid verification segment');
  }
});
