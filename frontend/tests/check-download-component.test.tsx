import { describe, it, expect } from 'vitest';
import { render, screen, within } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import { CheckDownload } from '../src/components/CheckDownload';
import { loadEvidence } from './evidence-cases';

// jsdom's File has no arrayBuffer(); read it the older way, as browsers can
if (!Blob.prototype.arrayBuffer) {
  Blob.prototype.arrayBuffer = function (this: Blob) {
    return new Promise<ArrayBuffer>((resolve, reject) => {
      const reader = new FileReader();
      reader.onload = () => resolve(reader.result as ArrayBuffer);
      reader.onerror = () => reject(reader.error);
      reader.readAsArrayBuffer(this);
    });
  };
}

const evidence = loadEvidence();
const chainText = `${evidence.chain.map(entry => entry.record).join('\n')}\n`;

describe('CheckDownload component', () => {
  it('shows an honest chain.jsonl as the same as the release', async () => {
    render(<CheckDownload evidence={evidence} />);
    await userEvent.upload(screen.getByLabelText('Choose files', { selector: 'input' }), new File([chainText], 'chain.jsonl'));
    const result = await screen.findByText(/Same as the release/);
    expect(result.closest('li')).toHaveTextContent('chain.jsonl');
  });

  it('shows where a changed file differs, and skips files it does not know', async () => {
    const lines = evidence.chain.map(entry => entry.record).slice(0, 5);
    render(<CheckDownload evidence={evidence} />);
    await userEvent.upload(screen.getByLabelText('Choose files', { selector: 'input' }), [
      new File([`${lines.join('\n')}\n`], 'chain (1).jsonl'),
      new File(['hello'], 'notes.txt'),
    ]);
    const differs = await screen.findByText(/Differs from the release/);
    const item = differs.closest('li') as HTMLElement;
    expect(within(item).getByText(/The file has 5 entries/)).toBeInTheDocument();
    expect(item).toHaveTextContent('(chain.jsonl)');
    expect(screen.getByText(/wasn't checked/).closest('li')).toHaveTextContent('notes.txt');
  });

  it('says what it does not check', () => {
    render(<CheckDownload evidence={evidence} />);
    expect(screen.getByText(/run ovl.py verify/)).toBeInTheDocument();
  });
});
