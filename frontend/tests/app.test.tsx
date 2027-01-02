import { act, render, screen, waitFor } from '@testing-library/react';
import { afterEach, describe, expect, it, vi } from 'vitest';
import App from '../src/App';
import { summarize } from '../src/data/facts';
import { loadEvidence } from './evidence-cases';

const evidence = loadEvidence();
const initialData = { evidence, facts: summarize(evidence) };

afterEach(() => {
  vi.unstubAllGlobals();
});

describe('App response body handling', () => {
  it('preserves the prerendered report when response-body reading is interrupted', async () => {
    const error = new Error('Response body was interrupted');
    let rejectBody!: (reason: Error) => void;
    const body = new Promise<string>((_resolve, reject) => {
      rejectBody = reject;
    });
    const text = vi.fn(() => body);
    vi.stubGlobal('fetch', vi.fn().mockResolvedValue({ ok: true, text }));

    render(<App initialData={initialData} />);

    await waitFor(() => expect(text).toHaveBeenCalledOnce());
    await act(async () => {
      rejectBody(error);
      await body.catch(() => undefined);
    });

    expect(screen.getByRole('heading', { level: 1, name: 'OpenVerifiableLLM' })).toBeInTheDocument();
    expect(screen.queryByRole('alert')).not.toBeInTheDocument();
  });

  it('shows an error when response-body reading fails without prerendered data', async () => {
    const error = new Error('Response body was interrupted');
    const text = vi.fn().mockRejectedValue(error);
    vi.stubGlobal('fetch', vi.fn().mockResolvedValue({ ok: true, text }));

    render(<App />);

    expect(await screen.findByRole('alert')).toHaveTextContent('Response body was interrupted');
    expect(screen.getByRole('heading', { level: 1, name: 'Snapshot unavailable or invalid' })).toBeInTheDocument();
  });

  it('shows an error for a completely received but invalid response', async () => {
    const text = vi.fn().mockResolvedValue('{invalid json');
    vi.stubGlobal('fetch', vi.fn().mockResolvedValue({ ok: true, text }));

    render(<App initialData={initialData} />);

    await waitFor(() => expect(text).toHaveBeenCalledOnce());
    expect(await screen.findByRole('heading', { level: 1, name: 'Snapshot unavailable or invalid' })).toBeInTheDocument();
    expect(screen.getByRole('alert')).toBeInTheDocument();
  });
});
