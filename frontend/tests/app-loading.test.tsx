import { describe, it, expect, afterEach, vi } from 'vitest';
import { render, screen, waitFor } from '@testing-library/react';
import { App } from '../src/App';
import { summarize } from '../src/data/facts';
import { SCHEMA_VERSION } from '../src/data/validate';
import { loadEvidence } from './evidence-cases';

type Loose = Record<string, any>;

// The page as prerendered with the current snapshot, then the background fetch answering
function renderWithResponse(body: unknown) {
  const fetchMock = vi.fn(async () => new Response(JSON.stringify(body), { status: 200 }));
  vi.stubGlobal('fetch', fetchMock);
  const evidence = loadEvidence();
  render(<App initialData={{ evidence, facts: summarize(evidence) }} />);
  return fetchMock;
}

// evidence.json as the previous release served it: schema 4, before release.ggufAsset existed
function previousReleaseSnapshot(): Loose {
  const older = loadEvidence() as unknown as Loose;
  older.schemaVersion = 4;
  delete older.release.ggufAsset;
  return older;
}

describe('App loading evidence after a release upgrade', () => {
  afterEach(() => {
    vi.unstubAllGlobals();
  });

  it('versions the fetch URL by schema, so a response cached before the upgrade is not reused', async () => {
    const fetchMock = renderWithResponse(loadEvidence());
    await waitFor(() => expect(fetchMock).toHaveBeenCalled());
    expect(fetchMock).toHaveBeenCalledWith(`data/evidence.json?schema=${SCHEMA_VERSION}`);
  });

  it('keeps the prerendered report when a cached earlier snapshot comes back', async () => {
    const fetchMock = renderWithResponse(previousReleaseSnapshot());
    await waitFor(() => expect(fetchMock).toHaveBeenCalled());
    await new Promise(resolve => setTimeout(resolve, 0));
    expect(screen.queryByRole('alert')).not.toBeInTheDocument();
    expect(screen.getByRole('heading', { level: 1 })).not.toHaveTextContent('Snapshot unavailable');
  });

  it('still replaces the page with the error for a malformed current snapshot', async () => {
    const broken = loadEvidence() as unknown as Loose;
    broken.release.ggufAsset = 'Modelfile';
    renderWithResponse(broken);
    expect(await screen.findByRole('alert')).toHaveTextContent('release.ggufAsset must be a single .gguf filename');
  });

  it('still reports a malformed earlier snapshot', async () => {
    const broken = previousReleaseSnapshot();
    broken.anchor.chain_entries = 12;
    renderWithResponse(broken);
    expect(await screen.findByRole('alert')).toHaveTextContent('Anchor records 12 chain entries');
  });
});
