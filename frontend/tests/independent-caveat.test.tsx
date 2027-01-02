import { describe, it, expect } from 'vitest';
import { render, screen } from '@testing-library/react';
import { Hero } from '../src/components/Hero';
import { Results } from '../src/components/Results';
import { summarize, needsIndependentCaveat } from '../src/data/facts';
import type { EvidenceData, RawVerificationCheck } from '../src/data/contracts';
import { loadEvidence } from './evidence-cases';

function withIndependentChecks(
  mode: 'none' | 'partial' | 'all-match' | 'all-with-mismatch',
): EvidenceData {
  const evidence = loadEvidence();
  if (mode === 'none') return evidence;

  const sample = evidence.verifications.rawChecks[0];
  const segments =
    mode === 'partial'
      ? [0]
      : Array.from({ length: evidence.verifications.uniqueSegments }, (_, s) => s);

  const extraChecks: RawVerificationCheck[] = segments.map(segment => ({
    ...sample,
    checker: 'independent checker',
    segment,
    result: mode === 'all-with-mismatch' && segment === 0 ? 'MISMATCH' : 'MATCH',
  }));

  evidence.verifications.rawChecks.push(...extraChecks);
  evidence.verifications.coverage = evidence.verifications.coverage.map(seg => {
    const ind = extraChecks.find(c => c.segment === seg.segment);
    if (!ind) return seg;
    return {
      ...seg,
      independentResult: ind.result,
      checks: [...seg.checks, ind],
    };
  });
  return evidence;
}

describe('independent check caveat indicator', () => {
  it('applies caveat when independent checks are missing, partial, or mismatching', () => {
    for (const mode of ['none', 'partial', 'all-with-mismatch'] as const) {
      const evidence = withIndependentChecks(mode);
      const facts = summarize(evidence);
      expect(needsIndependentCaveat(facts), mode).toBe(true);

      const { container, unmount } = render(
        <>
          <Hero facts={facts} />
          <Results
            facts={facts}
            coverage={evidence.verifications.coverage}
            hardwareMap={evidence.hardwareMap}
            preparation={evidence.preparation}
          />
        </>,
      );

      const heroCard = container.querySelectorAll('.figures > div')[1];
      expect(heroCard, mode).toHaveClass('caveat');
      expect(screen.getByText(/Independent:/)).toHaveClass('caveat');
      unmount();
    }
  });

  it('clears caveat once every segment has a matching independent check', () => {
    const evidence = withIndependentChecks('all-match');
    const facts = summarize(evidence);
    expect(needsIndependentCaveat(facts)).toBe(false);

    const { container } = render(
      <>
        <Hero facts={facts} />
        <Results
          facts={facts}
          coverage={evidence.verifications.coverage}
          hardwareMap={evidence.hardwareMap}
          preparation={evidence.preparation}
        />
      </>,
    );

    const heroCard = container.querySelectorAll('.figures > div')[1];
    expect(heroCard).not.toHaveClass('caveat');
    expect(screen.getByText('Independent: 37 / 37 checked')).not.toHaveClass('caveat');
  });
});
