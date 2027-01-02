import React, { useEffect, useState } from 'react';
import type { EvidenceData } from './data/contracts';
import { type Facts, summarize } from './data/facts';
import { agreesWithEarlierSnapshot, validateEvidence, OlderSnapshotError, SCHEMA_VERSION, SnapshotError } from './data/validate';
import { ErrorBoundary, SnapshotProblem } from './components/ErrorBoundary';
import { Header } from './components/Header';
import { Contents } from './components/Contents';
import { Hero } from './components/Hero';
import { HowItWorks } from './components/HowItWorks';
import { Results } from './components/Results';
import { TrainingHistory } from './components/TrainingHistory';
import { CheckLadder } from './components/CheckLadder';
import { Downloads } from './components/Downloads';
import { Faq } from './components/Faq';
import { Footer } from './components/Footer';

export interface AppProps {
  initialData?: { evidence: EvidenceData; facts: Facts };
}

export const App: React.FC<AppProps> = ({ initialData }) => {
  const [loaded, setLoaded] = useState<{ evidence: EvidenceData; facts: Facts } | null>(
    () => initialData ?? null,
  );
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    let active = true;

    async function loadEvidence() {
      let res: Response;
      try {
        // Versioned by schema, so a response cached before a release upgrade isn't reused.
        res = await fetch(`data/evidence.json?schema=${SCHEMA_VERSION}`);
        if (!res.ok) {
          throw new SnapshotError(`Failed to load evidence.json: HTTP ${res.status}`);
        }
      } catch (err) {
        // A network failure says nothing about the evidence. If the prerendered report is
        // already up, and its embedded snapshot passed validation, keep showing it.
        if (active && !initialData) {
          setError(err instanceof Error ? err.message : String(err));
        }
        return;
      }
      let body: string;
      try {
        body = await res.text();
      } catch (err) {
        // An interrupted body says nothing about the evidence. Keep the prerendered report,
        // just as for a failed fetch, when its embedded snapshot passed validation.
        if (active && !initialData) {
          setError(err instanceof Error ? err.message : String(err));
        }
        return;
      }

      // A complete body that is invalid still replaces the page with the error.
      try {
        const evidence = validateEvidence(JSON.parse(body));
        const facts = summarize(evidence);
        if (active) {
          setLoaded({ evidence, facts });
        }
      } catch (err) {
        // An earlier snapshot (a stale cache) that says exactly what the prerendered one says,
        // apart from its schema version and release.ggufAsset, changes nothing: keep the page.
        // One that disagrees, or anything malformed, replaces the page with the error.
        let message = err instanceof Error ? err.message : String(err);
        if (err instanceof OlderSnapshotError && initialData) {
          if (agreesWithEarlierSnapshot(err.snapshot, initialData.evidence)) return;
          message = `The evidence snapshot fetched for this page (schema ${err.version}) disagrees with the one it was built with. Reload to fetch the current snapshot.`;
        }
        if (active) {
          setError(message);
        }
      }
    }

    loadEvidence();
    return () => {
      active = false;
    };
  }, [initialData]);

  if (error) {
    return <SnapshotProblem message={error} />;
  }

  if (!loaded) {
    return (
      <main className="page-msg" role="status">
        <p>Loading display snapshot…</p>
      </main>
    );
  }

  const { evidence, facts } = loaded;

  return (
    <ErrorBoundary>
      <a className="skip" href="#main">
        Skip to content
      </a>

      <Header evidenceHref={facts.evidenceUrl} />
      <Contents />

      <main id="main" className="page" tabIndex={-1}>
        <Hero facts={facts} />
        <HowItWorks facts={facts} />
        <Results
          facts={facts}
          coverage={evidence.verifications.coverage}
          hardwareMap={evidence.hardwareMap}
          preparation={evidence.preparation}
        />
        <TrainingHistory
          facts={facts}
          chain={evidence.chain}
          coverage={evidence.verifications.coverage}
          exclusion={evidence.exclusion}
        />
        <CheckLadder facts={facts} />
        <Downloads facts={facts} releaseHashes={evidence.releaseHashes} evidence={evidence} />
        <Faq facts={facts} />
      </main>

      <Footer facts={facts} />
    </ErrorBoundary>
  );
};
export default App;
