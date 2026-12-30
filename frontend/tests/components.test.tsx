import type React from 'react';
import { describe, it, expect, beforeEach, afterEach, vi } from 'vitest';
import { render, screen, fireEvent, act, within } from '@testing-library/react';
import { ErrorBoundary } from '../src/components/ErrorBoundary';
import { Header } from '../src/components/Header';
import { Hero } from '../src/components/Hero';
import { CopyButton } from '../src/components/CopyButton';
import { Outcome } from '../src/components/Outcome';
import { Results } from '../src/components/Results';
import { TrainingHistory } from '../src/components/TrainingHistory';
import { BoundaryInspector } from '../src/components/BoundaryInspector';
import { deriveCoverage, summarize } from '../src/data/facts';
import type { EvidenceData } from '../src/data/contracts';
import { loadEvidence, withMismatch, withoutChecks } from './evidence-cases';

const PINNED = 'https://huggingface.co/datasets/AOSSIE/openverifiable-enwiki-20260901-20260918-r1-evidence/tree/96dc282a';

const renderResults = (evidence: EvidenceData) =>
  render(
    <Results
      facts={summarize(evidence)}
      coverage={evidence.verifications.coverage}
      hardwareMap={evidence.hardwareMap}
      preparation={evidence.preparation}
    />,
  );

const renderHistory = (evidence: EvidenceData) =>
  render(
    <TrainingHistory
      facts={summarize(evidence)}
      chain={evidence.chain}
      coverage={evidence.verifications.coverage}
      exclusion={evidence.exclusion}
    />,
  );

const projectCells = (container: HTMLElement) => [...container.querySelectorAll('.covgrid .cells')][0].children;
const independentCells = (container: HTMLElement) => [...container.querySelectorAll('.covgrid .cells')][1].children;

describe('Header component', () => {
  beforeEach(() => {
    localStorage.clear();
    document.documentElement.removeAttribute('data-theme');
  });

  afterEach(() => {
    document.documentElement.removeAttribute('data-theme');
  });

  it('renders branding and section links', () => {
    render(<Header evidenceHref={PINNED} />);
    expect(screen.getByText('OpenVerifiable')).toBeInTheDocument();
    expect(screen.getByText('LLM')).toBeInTheDocument();
    expect(screen.getByRole('link', { name: 'Source' })).toBeInTheDocument();
    expect(screen.getByRole('link', { name: 'Evidence' })).toHaveAttribute('href', PINNED);
  });

  it('starts light and toggles to dark', () => {
    render(<Header evidenceHref={PINNED} />);
    const toDark = screen.getByRole('button', { name: 'Switch to dark theme' });
    expect(document.documentElement.getAttribute('data-theme')).toBeNull();

    fireEvent.click(toDark);
    expect(document.documentElement.getAttribute('data-theme')).toBe('dark');
    expect(localStorage.getItem('ovl-theme')).toBe('dark');

    fireEvent.click(screen.getByRole('button', { name: 'Switch to light theme' }));
    expect(document.documentElement.getAttribute('data-theme')).toBeNull();
  });
});

describe('CopyButton component', () => {
  beforeEach(() => {
    vi.useFakeTimers();
    Object.assign(navigator, {
      clipboard: {
        writeText: vi.fn().mockResolvedValue(undefined),
      },
    });
  });

  afterEach(() => {
    vi.useRealTimers();
  });

  it('copies text and provides feedback', async () => {
    render(<CopyButton textToCopy="test command" label="Copy" />);
    const btn = screen.getByRole('button', { name: /copy/i });
    expect(btn).toHaveTextContent('Copy');

    await act(async () => {
      fireEvent.click(btn);
    });

    expect(navigator.clipboard.writeText).toHaveBeenCalledWith('test command');
    expect(btn).toHaveTextContent('Copied ✓');

    act(() => {
      vi.advanceTimersByTime(2500);
    });

    expect(btn).toHaveTextContent('Copy');
  });

  it('says so when the copy fails, rather than doing nothing', async () => {
    Object.assign(navigator, { clipboard: { writeText: vi.fn().mockRejectedValue(new Error('denied')) } });
    render(<CopyButton textToCopy="x" />);
    await act(async () => {
      fireEvent.click(screen.getByRole('button'));
    });
    expect(screen.getByRole('button')).toHaveTextContent('Copy failed');
  });
});

describe('Outcome', () => {
  it('shows no result as not checked, never as a pass', () => {
    const { container } = render(<Outcome result={null} />);
    expect(container).toHaveTextContent('NOT CHECKED');
    expect(container).not.toHaveTextContent('✓');
    expect(container).not.toHaveTextContent('MATCH');
  });
});

describe('Hero', () => {
  it('links the displayed revision to that exact revision', () => {
    render(<Hero facts={summarize(loadEvidence())} />);
    expect(screen.getByRole('link', { name: '96dc282a' })).toHaveAttribute('href', PINNED);
  });

  it('counts only matched segments, and only says all matching when they did', () => {
    render(<Hero facts={summarize(withMismatch(5))} />);
    expect(screen.getByText('36 / 37')).toBeInTheDocument();
    expect(screen.queryByText('37 / 37')).toBeNull();
    expect(screen.getByText('project checks, 1 mismatching')).toBeInTheDocument();
  });

  it('puts each label before its value, for screen readers', () => {
    const { container } = render(<Hero facts={summarize(loadEvidence())} />);
    for (const group of container.querySelectorAll('.figures > div')) {
      expect(group.firstElementChild?.tagName).toBe('DT');
    }
  });
});

describe('ErrorBoundary', () => {
  it('shows the problem instead of a blank page if rendering fails', () => {
    const Broken = (): React.ReactNode => {
      throw new Error('bad field');
    };
    const quiet = vi.spyOn(console, 'error').mockImplementation(() => undefined);
    render(
      <ErrorBoundary>
        <Broken />
      </ErrorBoundary>,
    );
    quiet.mockRestore();
    expect(screen.getByRole('alert')).toHaveTextContent('bad field');
    expect(screen.getByRole('heading', { level: 1 })).toHaveTextContent('Snapshot unavailable or invalid');
  });
});

describe('Hero honesty', () => {
  it('says the page checks consistency, and points to the real checks', () => {
    render(<Hero facts={summarize(loadEvidence())} />);
    expect(screen.getByText(/consistent with itself/)).toBeInTheDocument();
  });
});

describe('Results coverage map', () => {
  it('shows the real snapshot: every project cell matched, every independent cell unchecked', () => {
    const { container } = renderResults(loadEvidence());
    expect(screen.getByText('Project: 37 / 37 matched')).toBeInTheDocument();
    expect(screen.getByText('Independent: 0 / 37 checked')).toHaveClass('caveat');
    expect([...projectCells(container)].every(c => c.classList.contains('match'))).toBe(true);
    expect([...independentCells(container)].every(c => c.classList.contains('none'))).toBe(true);
    expect(independentCells(container)[0]).toHaveAttribute('title', 'Segment 0: not checked, by anyone independent');
  });

  it('marks a mismatched segment, and only that one', () => {
    const { container } = renderResults(withMismatch(5));
    expect(projectCells(container)[5]).toHaveClass('mismatch');
    expect(projectCells(container)[5]).toHaveAttribute('title', 'Segment 5: MISMATCH, by the project');
    expect(projectCells(container)[4]).toHaveClass('match');
    expect(container.querySelector('.covgrid')).toHaveAttribute('aria-label', expect.stringContaining('36 matched, 1 mismatched, 0 not checked'));
    expect(container.textContent).not.toContain('Every segment matched');
    expect(container.textContent).not.toContain('all matching');
  });

  it('shows a segment with no checks as not checked, not as a pass or a mismatch', () => {
    const { container } = renderResults(withoutChecks(7));
    expect(projectCells(container)[7]).toHaveClass('none');
    expect(projectCells(container)[7]).toHaveAttribute('title', 'Segment 7: not checked, by the project');
    expect(screen.getByText(/Project: 36 \/ 37 matched \(1 not checked\)/)).toBeInTheDocument();
  });

  it('keeps an independent result in the independent row', () => {
    const evidence = loadEvidence();
    const rows = evidence.verifications.rawChecks.filter(c => c.segment === 3);
    const categories = Object.fromEntries(rows.map(c => [c.checker, 'project' as const]));
    const outside = { ...rows[0], checker: 'outside checker', result: 'MISMATCH' as const };
    evidence.verifications.coverage = deriveCoverage(
      [...evidence.verifications.rawChecks, outside],
      37,
      { ...categories, 'project second pod': 'project', 'project training pod': 'project', 'project fresh machine public files only': 'project', 'outside checker': 'independent' },
    );
    const { container } = renderResults(evidence);
    expect(independentCells(container)[3]).toHaveClass('mismatch');
    expect(independentCells(container)[3]).toHaveAttribute('title', 'Segment 3: MISMATCH, by anyone independent');
    expect(projectCells(container)[3]).toHaveClass('match');
    expect(independentCells(container)[2]).toHaveClass('none');
  });

  it('offers a per-segment table to screen readers', () => {
    renderResults(withMismatch(5));
    const table = screen.getByRole('table', { name: /Result of each segment/ });
    const row = within(table).getByRole('row', { name: /^5 MISMATCH not checked$/ });
    expect(row).toBeInTheDocument();
  });

  it('labels hardware probes from the data', () => {
    renderResults(loadEvidence());
    expect(screen.getByText('All 37 segments')).toBeInTheDocument();
    expect(screen.getAllByText('Segment 32').length).toBeGreaterThan(0);
  });

  it('works out the odds from the segment count', () => {
    const { container } = renderResults(loadEvidence());
    const odds = container.querySelector<HTMLElement>('.figures.small:not(.data)')!;
    expect(within(odds).getByText('110')).toBeInTheDocument();
    expect(within(odds).getByText('169')).toBeInTheDocument();
    expect(screen.getByText('P = 1 − (36/37)^M, with N = 37')).toBeInTheDocument();
  });

  it('counts the training code from the pinned file', () => {
    renderResults(loadEvidence());
    expect(screen.getByText('529 lines')).toBeInTheDocument();
  });
});

describe('Training history', () => {
  it('marks both events with the results of their segments', () => {
    const { container } = renderHistory(loadEvidence());
    expect(container.querySelectorAll('.milestones .res.match')).toHaveLength(2);
    expect(container.querySelector('.sub')).toHaveTextContent('still matched');
    expect(container.querySelector('figcaption')).toHaveTextContent('37 segments, all matched by the project');
  });

  it('shows a mismatch on the host failure segment', () => {
    const { container } = renderHistory(withMismatch(10));
    expect(container.querySelector('.milestones li .res')).toHaveTextContent('MISMATCH');
    expect(container.textContent).not.toContain('still matched');
    expect(container.textContent).not.toContain('all matched');
  });

  it('fails the code change result if any later segment mismatched', () => {
    const { container } = renderHistory(withMismatch(30));
    expect(container.querySelectorAll('.milestones li .res')[1]).toHaveTextContent('MISMATCH');
  });

  it('shows a missing check on the code change as not checked', () => {
    const { container } = renderHistory(withoutChecks(25));
    expect(container.querySelectorAll('.milestones li .res')[1]).toHaveTextContent('NOT CHECKED');
    const rect = container.querySelectorAll('.tl-chart rect')[25];
    expect(rect).toHaveAttribute('fill', 'none');
    expect(rect.querySelector('title')).toHaveTextContent('Segment 25: not checked');
  });

  it('colours each timeline segment from its result', () => {
    const { container } = renderHistory(withMismatch(5));
    const rects = container.querySelectorAll('.tl-chart rect');
    expect(rects).toHaveLength(37);
    expect(rects[5]).toHaveAttribute('fill', 'var(--miss)');
    expect(rects[6]).toHaveAttribute('fill', 'var(--match-fill)');
    expect(rects[5].querySelector('title')).toHaveTextContent('Segment 5: MISMATCH');
  });

  it('reports the exclusion from its own checks and counts', () => {
    renderHistory(loadEvidence());
    expect(screen.getByText('Loss on 50 control articles')).toBeInTheDocument();
    expect(screen.getByText(/All 8 segments from the split onward matched, recomputed by the project/)).toBeInTheDocument();
    expect(screen.getByText(/no timestamp of its own/)).toBeInTheDocument();
    expect(screen.getByRole('link', { name: 'docs/how-it-works.md' })).toHaveAttribute(
      'href',
      'https://github.com/AOSSIE-Org/OpenVerifiableLLM/blob/v1.1.0/docs/how-it-works.md',
    );
  });

  it('does not claim the fork matched when one of its checks did not', () => {
    const evidence = loadEvidence();
    evidence.exclusion.forkChecks[2].result = 'MISMATCH';
    renderHistory(evidence);
    expect(screen.getByText(/7 of the 8 segments from the split onward matched/)).toBeInTheDocument();
  });
});

describe('Boundary inspector', () => {
  beforeEach(() => {
    Object.assign(navigator, {
      clipboard: {
        writeText: vi.fn().mockResolvedValue(undefined),
      },
    });
  });

  it('defaults to boundary 0 metadata with empty-predecessor notice', () => {
    const evidence = loadEvidence();
    const boundary0 = evidence.chain[0];
    renderHistory(evidence);

    const inspector = screen.getByRole('region', { name: 'Training boundary inspector' });
    expect(within(inspector).getByRole('heading', { level: 3 })).toHaveTextContent('Inspect boundary 0');
    expect(within(inspector).getByRole('button', { name: /^Boundary 0:/ })).toHaveAttribute('aria-pressed', 'true');
    expect(within(inspector).getByText('None (initial boundary)')).toBeInTheDocument();
    expect(within(inspector).getByText(boundary0.model)).toBeInTheDocument();
    expect(within(inspector).getByText(boundary0.state)).toBeInTheDocument();
    expect(within(inspector).getByText(boundary0.entryHash)).toBeInTheDocument();
    expect(within(inspector).getByText(new Date(boundary0.time * 1000).toISOString())).toBeInTheDocument();
    expect(within(inspector).getByText(/has no preceding boundary to compare/)).toBeInTheDocument();
    expect(within(inspector).getByRole('button', { name: 'Previous boundary' })).toBeDisabled();
  });

  it('selects boundaries via selector buttons, SVG nodes, and Previous/Next controls', () => {
    const evidence = loadEvidence();
    const { container } = renderHistory(evidence);
    const inspector = screen.getByRole('region', { name: 'Training boundary inspector' });

    fireEvent.click(within(inspector).getByRole('button', { name: /^Boundary 5:/ }));
    expect(within(inspector).getByRole('heading', { level: 3 })).toHaveTextContent('Inspect boundary 5');
    expect(within(inspector).getByRole('button', { name: /^Boundary 5:/ })).toHaveAttribute('aria-pressed', 'true');
    expect(container.querySelectorAll('.tl-chart .tl-node')[5]).toHaveClass('selected');

    fireEvent.click(within(inspector).getByRole('button', { name: 'Next boundary' }));
    expect(within(inspector).getByRole('heading', { level: 3 })).toHaveTextContent('Inspect boundary 6');

    fireEvent.click(within(inspector).getByRole('button', { name: 'Previous boundary' }));
    expect(within(inspector).getByRole('heading', { level: 3 })).toHaveTextContent('Inspect boundary 5');

    fireEvent.click(container.querySelectorAll('.tl-chart .tl-node')[12]);
    expect(within(inspector).getByRole('heading', { level: 3 })).toHaveTextContent('Inspect boundary 12');
    expect(within(inspector).getByText(evidence.chain[12].model)).toBeInTheDocument();
  });

  it('supports keyboard navigation with ArrowLeft, ArrowRight, Home, and End', () => {
    renderHistory(loadEvidence());
    const inspector = screen.getByRole('region', { name: 'Training boundary inspector' });
    const boundary0Btn = within(inspector).getByRole('button', { name: /^Boundary 0:/ });
    const boundary1Btn = within(inspector).getByRole('button', { name: /^Boundary 1:/ });
    const boundaryLastBtn = within(inspector).getByRole('button', { name: /^Boundary 37:/ });

    expect(boundary0Btn).toHaveAttribute('tabindex', '0');
    expect(boundary1Btn).toHaveAttribute('tabindex', '-1');

    boundary0Btn.focus();
    fireEvent.keyDown(boundary0Btn, { key: 'ArrowRight' });
    expect(within(inspector).getByRole('heading', { level: 3 })).toHaveTextContent('Inspect boundary 1');
    expect(boundary1Btn).toHaveFocus();
    expect(boundary1Btn).toHaveAttribute('tabindex', '0');

    fireEvent.keyDown(boundary1Btn, { key: 'End' });
    expect(within(inspector).getByRole('heading', { level: 3 })).toHaveTextContent('Inspect boundary 37');
    expect(boundaryLastBtn).toHaveFocus();
    expect(within(inspector).getByRole('button', { name: 'Next boundary' })).toBeDisabled();

    fireEvent.keyDown(boundaryLastBtn, { key: 'ArrowLeft' });
    expect(within(inspector).getByRole('heading', { level: 3 })).toHaveTextContent('Inspect boundary 36');

    fireEvent.keyDown(within(inspector).getByRole('button', { name: /^Boundary 36:/ }), { key: 'Home' });
    expect(within(inspector).getByRole('heading', { level: 3 })).toHaveTextContent('Inspect boundary 0');
    expect(boundary0Btn).toHaveFocus();
  });

  it('expands the raw JSON record and copies hashes and raw record cleanly', async () => {
    const evidence = loadEvidence();
    renderHistory(evidence);
    const inspector = screen.getByRole('region', { name: 'Training boundary inspector' });

    fireEvent.click(within(inspector).getByRole('button', { name: /^Boundary 1:/ }));
    const b1 = evidence.chain[1];

    await act(async () => {
      fireEvent.click(within(inspector).getByRole('button', { name: 'Copy model' }));
    });
    expect(navigator.clipboard.writeText).toHaveBeenLastCalledWith(b1.model);

    await act(async () => {
      fireEvent.click(within(inspector).getByRole('button', { name: 'Copy previous' }));
    });
    expect(navigator.clipboard.writeText).toHaveBeenLastCalledWith(b1.previous);

    const summary = within(inspector).getByText('Raw chain.jsonl record (boundary 1)');
    fireEvent.click(summary);
    const pre = inspector.querySelector('pre');
    expect(pre).toHaveTextContent(b1.model);
    expect(pre).toHaveTextContent('"global_step": 18080');

    await act(async () => {
      fireEvent.click(within(inspector).getByRole('button', { name: 'Copy raw JSON' }));
    });
    expect(navigator.clipboard.writeText).toHaveBeenLastCalledWith(b1.record);
  });

  it('handles clipboard failures gracefully inside the inspector', async () => {
    Object.assign(navigator, { clipboard: { writeText: vi.fn().mockRejectedValue(new Error('denied')) } });
    renderHistory(loadEvidence());
    const inspector = screen.getByRole('region', { name: 'Training boundary inspector' });

    await act(async () => {
      fireEvent.click(within(inspector).getByRole('button', { name: 'Copy entry' }));
    });
    expect(within(inspector).getByRole('button', { name: 'Copy failed' })).toBeInTheDocument();
  });

  it('compares consecutive boundaries neutrally without implying failure', () => {
    const evidence = loadEvidence();
    renderHistory(evidence);
    const inspector = screen.getByRole('region', { name: 'Training boundary inspector' });

    fireEvent.click(within(inspector).getByRole('button', { name: /^Boundary 2:/ }));
    const compareTable = within(inspector).getByRole('table');
    expect(within(compareTable).getByText('Boundary 1')).toBeInTheDocument();
    expect(within(compareTable).getByText('Boundary 2')).toBeInTheDocument();
    expect(within(compareTable).getByText('+18,080')).toBeInTheDocument();
    expect(compareTable.textContent).not.toContain('FAIL');
    expect(compareTable.textContent).not.toContain('MISMATCH');
  });

  it('displays actual segment verification results without fabricating outcomes', () => {
    const mismatchEvidence = withMismatch(5);
    renderHistory(mismatchEvidence);
    const inspector = screen.getByRole('region', { name: 'Training boundary inspector' });

    fireEvent.click(within(inspector).getByRole('button', { name: /^Boundary 6:/ }));
    const coverageBox = inspector.querySelector<HTMLElement>('.bi-coverage')!;
    expect(coverageBox).toHaveTextContent('Incoming segment 5');
    expect(coverageBox).toHaveTextContent('MISMATCH');
    expect(coverageBox).toHaveTextContent('Outgoing segment 6');
    expect(coverageBox).toHaveTextContent('MATCH');
    expect(coverageBox).toHaveTextContent('NOT CHECKED');

    const missingEvidence = withoutChecks(5);
    renderHistory(missingEvidence);
    const inspectors = screen.getAllByRole('region', { name: 'Training boundary inspector' });
    const latest = inspectors[inspectors.length - 1];
    fireEvent.click(within(latest).getByRole('button', { name: /^Boundary 6:/ }));
    const incomingPanel = latest.querySelectorAll<HTMLElement>('.bi-seg')[0];
    expect(incomingPanel).toHaveTextContent('Incoming segment 5');
    expect(incomingPanel).toHaveTextContent('NOT CHECKED');
    expect(incomingPanel).toHaveTextContent('No recorded check rows for this segment.');
  });

  it('handles missing optional batches, invalid raw record fallback, and single/empty chain safely', () => {
    const evidence = loadEvidence();
    const modified = {
      ...evidence.chain[0],
      control: { ...evidence.chain[0].control, batches: undefined },
      record: '{not valid json',
    };
    const { rerender } = render(
      <BoundaryInspector
        chain={[modified]}
        coverage={[]}
        selectedIndex={0}
        onSelect={() => undefined}
      />,
    );

    expect(screen.getByText('Not recorded')).toBeInTheDocument();
    expect(screen.queryByRole('button', { name: 'Copy batches' })).toBeNull();
    expect(screen.getByText(/At least two boundaries are required/)).toBeInTheDocument();
    fireEvent.click(screen.getByText('Raw chain.jsonl record (boundary 0)'));
    expect(screen.getByText('{not valid json')).toBeInTheDocument();

    rerender(
      <BoundaryInspector
        chain={[]}
        coverage={[]}
        selectedIndex={0}
        onSelect={() => undefined}
      />,
    );
    expect(screen.getByText('No training boundaries recorded.')).toBeInTheDocument();
  });

  it('guards malformed positions and formats signed and zero comparison deltas consistently', () => {
    const evidence = loadEvidence();
    const prev = {
      ...evidence.chain[0],
      time: 1000,
      control: {
        ...evidence.chain[0].control,
        global_step: 20,
        cursor: 100,
        pos: undefined as unknown as [number, number],
      },
    };
    const curr = {
      ...evidence.chain[1],
      time: 995,
      control: {
        ...evidence.chain[1].control,
        global_step: 15,
        cursor: 100,
        pos: [10, 20] as [number, number],
      },
    };
    const sameTime = { ...curr, time: 1000 };

    const { rerender } = render(
      <BoundaryInspector
        chain={[prev, curr]}
        coverage={[]}
        selectedIndex={1}
        onSelect={() => undefined}
      />,
    );

    const compareTable = screen.getByRole('table');
    expect(within(compareTable).getByText('-5')).toBeInTheDocument();
    expect(within(compareTable).getByText('Unchanged (+0)')).toBeInTheDocument();
    expect(within(compareTable).getByText('-5.0 s')).toBeInTheDocument();
    expect(within(compareTable).getByText('Not compared')).toBeInTheDocument();
    expect(compareTable.textContent).not.toContain('+-');

    rerender(
      <BoundaryInspector
        chain={[prev, sameTime]}
        coverage={[]}
        selectedIndex={1}
        onSelect={() => undefined}
      />,
    );
    expect(within(screen.getByRole('table')).getByText('0.0 s')).toBeInTheDocument();
  });
});
