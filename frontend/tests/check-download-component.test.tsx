import { describe, it, expect } from 'vitest';
import { act, fireEvent, render, screen, within } from '@testing-library/react';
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

  it('keeps the latest results when an older file read finishes later', async () => {
    render(<CheckDownload evidence={evidence} />);
    const input = screen.getByLabelText('Choose files', { selector: 'input' });
    const oldFile = new File([chainText], 'chain.jsonl');
    let finish!: (value: ArrayBuffer) => void;
    oldFile.arrayBuffer = () => new Promise(resolve => { finish = resolve; });
    fireEvent.change(input, { target: { files: [oldFile] } });
    expect(screen.getByRole('status')).toHaveTextContent('Checking');
    const newFile = new File(['invalid'], 'chain.jsonl');
    fireEvent.change(input, { target: { files: [newFile] } });
    expect(await screen.findByText(/Differs from the release/)).toBeInTheDocument();
    await act(async () => finish(new TextEncoder().encode(chainText).buffer as ArrayBuffer));
    expect(screen.getByText(/Differs from the release/)).toBeInTheDocument();
    expect(screen.queryByText(/Same as the release/)).not.toBeInTheDocument();
  });

  it('keeps the highlight when moving between children of the drop zone', () => {
    render(<CheckDownload evidence={evidence} />);
    const button = screen.getByRole('button', { name: 'Choose files' });
    const zone = button.parentElement!;
    fireEvent.dragOver(zone);
    expect(zone).toHaveClass('over');
    const leave = new Event('dragleave', { bubbles: true });
    Object.defineProperty(leave, 'relatedTarget', { value: button });
    fireEvent(zone, leave);
    expect(zone).toHaveClass('over');
    fireEvent.dragLeave(zone);
    expect(zone).not.toHaveClass('over');
  });

  it('fails a CRLF copy on its bytes, explains it separately, and names the snapshot it compared with', async () => {
    render(<CheckDownload evidence={evidence} />);
    await userEvent.upload(
      screen.getByLabelText('Choose files', { selector: 'input' }),
      new File([chainText.replaceAll('\n', '\r\n')], 'chain.jsonl'),
    );
    const verdict = await screen.findByText(/Differs from the release/);
    const item = verdict.closest('li') as HTMLElement;
    expect(within(item).getByText(/the verdict comes from the exact bytes/)).toBeInTheDocument();
    expect(within(item).getByText(/CRLF/)).toBeInTheDocument();
    const compared = screen.getByText(/compared these local files with evidence snapshot/);
    expect(compared).toHaveTextContent(evidence.revision);
    expect(compared).toHaveTextContent('has not independently verified a timestamp or replayed training');
  });

  it('keeps naming the snapshot the results were compared with when the evidence changes', async () => {
    const { rerender } = render(<CheckDownload evidence={evidence} />);
    await userEvent.upload(screen.getByLabelText('Choose files', { selector: 'input' }), new File([chainText], 'chain.jsonl'));
    await screen.findByText(/Same as the release/);
    rerender(<CheckDownload evidence={{ ...evidence, revision: 'newer-snapshot' }} />);
    const compared = screen.getByText(/compared these local files with evidence snapshot/);
    expect(compared).toHaveTextContent(evidence.revision);
    expect(compared).not.toHaveTextContent('newer-snapshot');
  });

  it('names no snapshot before any file is checked', () => {
    render(<CheckDownload evidence={evidence} />);
    expect(screen.queryByText(/compared these local files/)).not.toBeInTheDocument();
  });

  it('says what it does not check', () => {
    render(<CheckDownload evidence={evidence} />);
    expect(screen.getByText(/run ovl.py verify/)).toBeInTheDocument();
  });
});
