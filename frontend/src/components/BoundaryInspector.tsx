import React, { useRef } from 'react';
import type { ChainBoundary, SegmentCoverage } from '../data/contracts';
import { CopyButton } from './CopyButton';
import { Outcome } from './Outcome';

interface BoundaryInspectorProps {
  chain: ChainBoundary[];
  coverage: SegmentCoverage[];
  selectedIndex: number;
  onSelect: (index: number) => void;
}

const formatUtc = (timeSeconds: number): string => {
  if (!Number.isFinite(timeSeconds)) return 'Not recorded';
  const date = new Date(timeSeconds * 1000);
  return Number.isNaN(date.getTime()) ? 'Not recorded' : date.toISOString();
};

const formatCount = (value: number): string =>
  Number.isFinite(value) ? value.toLocaleString('en-US') : 'Not recorded';

const isPosition = (pos: unknown): pos is [number, number] =>
  Array.isArray(pos) &&
  pos.length === 2 &&
  typeof pos[0] === 'number' &&
  Number.isFinite(pos[0]) &&
  typeof pos[1] === 'number' &&
  Number.isFinite(pos[1]);

const formatPosition = (pos: [number, number] | undefined): string =>
  isPosition(pos) ? `[${pos[0]}, ${pos[1]}]` : 'Not recorded';

const formatSignedCountDelta = (before: number, after: number): string => {
  if (!Number.isFinite(before) || !Number.isFinite(after)) return 'Not computed';
  const delta = after - before;
  if (delta === 0) return 'Unchanged (+0)';
  const sign = delta > 0 ? '+' : '-';
  return `${sign}${Math.abs(delta).toLocaleString('en-US')}`;
};

const formatElapsedDelta = (before: number, after: number): string => {
  if (!Number.isFinite(before) || !Number.isFinite(after)) return 'Not computed';
  const delta = after - before;
  if (Math.abs(delta) < 0.05) return '0.0 s';
  const sign = delta > 0 ? '+' : '-';
  return `${sign}${Math.abs(delta).toFixed(1)} s`;
};

const formatRecord = (record: string): string => {
  try {
    return JSON.stringify(JSON.parse(record), null, 2);
  } catch {
    return record;
  }
};

const shortHash = (hash: string | null | undefined): string => {
  if (!hash) return 'None';
  return hash.length > 16 ? `${hash.slice(0, 12)}…${hash.slice(-4)}` : hash;
};

interface SegmentCoveragePanelProps {
  direction: 'Incoming' | 'Outgoing';
  fromBoundary: number;
  toBoundary: number;
  segmentIndex: number;
  entry: SegmentCoverage | undefined;
}

const SegmentCoveragePanel: React.FC<SegmentCoveragePanelProps> = ({
  direction,
  fromBoundary,
  toBoundary,
  segmentIndex,
  entry,
}) => (
  <div className="bi-seg">
    <p className="bi-seg-head">
      <b>
        {direction} segment {segmentIndex}
      </b>{' '}
      <span className="note">
        (boundary {fromBoundary} → {toBoundary})
      </span>
    </p>
    {!entry ? (
      <p className="note">No coverage record available for segment {segmentIndex}.</p>
    ) : (
      <>
        <dl className="bi-outcomes">
          <div>
            <dt>Project checks</dt>
            <dd>
              <Outcome result={entry.projectResult} />
            </dd>
          </div>
          <div>
            <dt>Independent checks</dt>
            <dd>
              <Outcome result={entry.independentResult} />
            </dd>
          </div>
        </dl>
        {entry.checks.length === 0 ? (
          <p className="note">No recorded check rows for this segment.</p>
        ) : (
          <details className="more">
            <summary>{`Recorded checks (${entry.checks.length})`}</summary>
            <ul className="bi-check-list">
              {entry.checks.map((check, idx) => (
                <li key={`${check.checker}-${check.gpu}-${idx}`}>
                  <span>{check.checker}</span>
                  <span className="note">{check.gpu}</span>
                  <Outcome result={check.result} />
                </li>
              ))}
            </ul>
          </details>
        )}
      </>
    )}
  </div>
);

export const BoundaryInspector: React.FC<BoundaryInspectorProps> = ({
  chain,
  coverage,
  selectedIndex,
  onSelect,
}) => {
  const buttonRefs = useRef<(HTMLButtonElement | null)[]>([]);

  if (chain.length === 0) {
    return (
      <div className="bi" role="region" aria-label="Training boundary inspector">
        <h3>Boundary inspector</h3>
        <p className="note">No training boundaries recorded.</p>
      </div>
    );
  }

  const index = Math.min(Math.max(selectedIndex, 0), chain.length - 1);
  const boundary = chain[index];
  const prev = index > 0 ? chain[index - 1] : null;
  const incomingCoverage = index > 0 ? coverage[index - 1] : undefined;
  const outgoingCoverage = index < chain.length - 1 ? coverage[index] : undefined;

  const focusAndSelect = (nextIndex: number) => {
    const clamped = Math.min(Math.max(nextIndex, 0), chain.length - 1);
    onSelect(clamped);
    buttonRefs.current[clamped]?.focus();
  };

  const handleBoundaryKeyDown = (event: React.KeyboardEvent<HTMLButtonElement>, currentIndex: number) => {
    let target: number | null = null;
    if (event.key === 'ArrowRight' || event.key === 'ArrowDown') {
      target = Math.min(currentIndex + 1, chain.length - 1);
    } else if (event.key === 'ArrowLeft' || event.key === 'ArrowUp') {
      target = Math.max(currentIndex - 1, 0);
    } else if (event.key === 'Home') {
      target = 0;
    } else if (event.key === 'End') {
      target = chain.length - 1;
    }
    if (target !== null) {
      event.preventDefault();
      focusAndSelect(target);
    }
  };

  const comparisonRows = prev
    ? [
      {
        label: 'Kind',
        before: prev.kind,
        after: boundary.kind,
        diff: prev.kind === boundary.kind ? 'Unchanged' : 'Changed',
      },
      {
        label: 'Phase',
        before: prev.control.phase,
        after: boundary.control.phase,
        diff: prev.control.phase === boundary.control.phase ? 'Unchanged' : 'Changed',
      },
      {
        label: 'Global step',
        before: formatCount(prev.control.global_step),
        after: formatCount(boundary.control.global_step),
        diff: formatSignedCountDelta(prev.control.global_step, boundary.control.global_step),
      },
      {
        label: 'Phase step',
        before: formatCount(prev.control.phase_step),
        after: formatCount(boundary.control.phase_step),
        diff: prev.control.phase_step === boundary.control.phase_step ? 'Unchanged' : 'Changed',
      },
      {
        label: 'Epoch',
        before: String(prev.control.epoch),
        after: String(boundary.control.epoch),
        diff: prev.control.epoch === boundary.control.epoch ? 'Unchanged' : 'Changed',
      },
      {
        label: 'Cursor',
        before: formatCount(prev.control.cursor),
        after: formatCount(boundary.control.cursor),
        diff: formatSignedCountDelta(prev.control.cursor, boundary.control.cursor),
      },
      {
        label: 'Stream position',
        before: formatPosition(prev.control.pos),
        after: formatPosition(boundary.control.pos),
        diff:
          isPosition(prev.control.pos) && isPosition(boundary.control.pos)
            ? prev.control.pos[0] === boundary.control.pos[0] &&
              prev.control.pos[1] === boundary.control.pos[1]
              ? 'Unchanged'
              : 'Changed'
            : 'Not compared',
      },
      {
        label: 'Timestamp (UTC)',
        before: formatUtc(prev.time),
        after: formatUtc(boundary.time),
        diff: formatElapsedDelta(prev.time, boundary.time),
      },
      {
        label: 'Model digest',
        before: shortHash(prev.model),
        after: shortHash(boundary.model),
        diff: prev.model === boundary.model ? 'Unchanged' : 'Updated',
      },
      {
        label: 'State digest',
        before: shortHash(prev.state),
        after: shortHash(boundary.state),
        diff: prev.state === boundary.state ? 'Unchanged' : 'Updated',
      },
      {
        label: 'Batches digest',
        before: shortHash(prev.control.batches),
        after: shortHash(boundary.control.batches),
        diff:
          (prev.control.batches ?? null) === (boundary.control.batches ?? null)
            ? 'Unchanged'
            : 'Updated',
      },
    ]
    : [];

  return (
    <div className="bi" role="region" aria-label="Training boundary inspector">
      <div className="bi-selector">
        <div className="bi-selector-head">
          <div>
            <h3>Inspect boundary {boundary.index}</h3>
            <p className="note bi-sub">
              Recorded chain.jsonl state, digests, adjacent segment checks, and step-to-step changes. Select a boundary on the chart or below.
            </p>
          </div>
          <div className="bi-step-btns">
            <button
              type="button"
              className="btn"
              onClick={() => onSelect(Math.max(index - 1, 0))}
              disabled={index === 0}
              aria-label="Previous boundary"
            >
              Previous
            </button>
            <button
              type="button"
              className="btn"
              onClick={() => onSelect(Math.min(index + 1, chain.length - 1))}
              disabled={index === chain.length - 1}
              aria-label="Next boundary"
            >
              Next
            </button>
          </div>
        </div>

        <div className="bi-list" role="group" aria-label="Select training boundary">
          {chain.map((entry, i) => {
            const isSelected = i === index;
            return (
              <button
                key={entry.index}
                ref={el => {
                  buttonRefs.current[i] = el;
                }}
                type="button"
                className={isSelected ? 'bi-chip selected' : 'bi-chip'}
                aria-pressed={isSelected}
                aria-label={`Boundary ${entry.index}: ${entry.kind}, phase ${entry.control.phase}, step ${entry.control.global_step}`}
                tabIndex={isSelected ? 0 : -1}
                onClick={() => onSelect(i)}
                onKeyDown={event => handleBoundaryKeyDown(event, i)}
              >
                {entry.index}
              </button>
            );
          })}
        </div>
      </div>

      <div className="bi-panel" key={boundary.index}>
        <dl className="bi-meta">
          <div>
            <dt>Boundary</dt>
            <dd>{boundary.index}</dd>
          </div>
          <div>
            <dt>Kind</dt>
            <dd>{boundary.kind}</dd>
          </div>
          <div>
            <dt>Phase</dt>
            <dd>{boundary.control.phase}</dd>
          </div>
          <div>
            <dt>Global step</dt>
            <dd>{formatCount(boundary.control.global_step)}</dd>
          </div>
          <div>
            <dt>Phase step</dt>
            <dd>{formatCount(boundary.control.phase_step)}</dd>
          </div>
          <div>
            <dt>Epoch</dt>
            <dd>{boundary.control.epoch}</dd>
          </div>
          <div>
            <dt>Cursor</dt>
            <dd>{formatCount(boundary.control.cursor)}</dd>
          </div>
          <div>
            <dt>Stream position</dt>
            <dd>
              <code>{formatPosition(boundary.control.pos)}</code>
            </dd>
          </div>
          <div>
            <dt>Timestamp (UTC)</dt>
            <dd>
              <code>{formatUtc(boundary.time)}</code>
            </dd>
          </div>
        </dl>

        <div className="bi-hashes">
          <h4>Cryptographic evidence</h4>
          <p className="note bi-sub">
            Model, state, previous, and batches values come from the recorded entry; entry hash is the SHA-256 digest of the raw line.
          </p>
          <dl className="bi-hash-list">
            <div>
              <dt>Model digest</dt>
              <dd>
                <code>{boundary.model}</code>
                <CopyButton textToCopy={boundary.model} label="Copy model" className="copy-btn inline" />
              </dd>
            </div>
            <div>
              <dt>State digest</dt>
              <dd>
                <code>{boundary.state}</code>
                <CopyButton textToCopy={boundary.state} label="Copy state" className="copy-btn inline" />
              </dd>
            </div>
            <div>
              <dt>Previous hash</dt>
              <dd>
                {boundary.previous ? (
                  <>
                    <code>{boundary.previous}</code>
                    <CopyButton textToCopy={boundary.previous} label="Copy previous" className="copy-btn inline" />
                  </>
                ) : (
                  <span className="note">None (initial boundary)</span>
                )}
              </dd>
            </div>
            <div>
              <dt>Entry hash</dt>
              <dd>
                <code>{boundary.entryHash}</code>
                <CopyButton textToCopy={boundary.entryHash} label="Copy entry" className="copy-btn inline" />
              </dd>
            </div>
            <div>
              <dt>Batches digest</dt>
              <dd>
                {boundary.control.batches ? (
                  <>
                    <code>{boundary.control.batches}</code>
                    <CopyButton
                      textToCopy={boundary.control.batches}
                      label="Copy batches"
                      className="copy-btn inline"
                    />
                  </>
                ) : (
                  <span className="note">Not recorded</span>
                )}
              </dd>
            </div>
          </dl>

          <details className="more">
            <summary>{`Raw chain.jsonl record (boundary ${boundary.index})`}</summary>
            <div className="code">
              <CopyButton textToCopy={boundary.record} label="Copy raw JSON" />
              <pre tabIndex={0} aria-label={`Raw JSON record for boundary ${boundary.index}`}>
                {formatRecord(boundary.record)}
              </pre>
            </div>
          </details>
        </div>

        <div className="bi-coverage">
          <h4>Verification coverage at this boundary</h4>
          {chain.length <= 1 ? (
            <p className="note">
              At least two boundaries are required to define a training segment with verification coverage.
            </p>
          ) : (
            <div className="bi-seg-grid">
              {index > 0 && (
                <SegmentCoveragePanel
                  direction="Incoming"
                  fromBoundary={index - 1}
                  toBoundary={index}
                  segmentIndex={index - 1}
                  entry={incomingCoverage}
                />
              )}
              {index < chain.length - 1 && (
                <SegmentCoveragePanel
                  direction="Outgoing"
                  fromBoundary={index}
                  toBoundary={index + 1}
                  segmentIndex={index}
                  entry={outgoingCoverage}
                />
              )}
            </div>
          )}
        </div>

        <div className="bi-compare">
          <h4>Consecutive comparison</h4>
          {!prev ? (
            <p className="note">
              Boundary 0 is the initial state and has no preceding boundary to compare.
            </p>
          ) : (
            <table className="table bi-table">
              <thead>
                <tr>
                  <th scope="col">Field</th>
                  <th scope="col">{`Boundary ${prev.index}`}</th>
                  <th scope="col">{`Boundary ${boundary.index}`}</th>
                  <th scope="col">Difference</th>
                </tr>
              </thead>
              <tbody>
                {comparisonRows.map(row => (
                  <tr
                    key={row.label}
                    className={
                      row.diff.startsWith('Unchanged') ||
                        row.diff === '0.0 s' ||
                        row.diff === 'Not compared'
                        ? undefined
                        : 'bi-diff'
                    }
                  >
                    <th scope="row">{row.label}</th>
                    <td data-label={`Boundary ${prev.index}`}>
                      <code>{row.before}</code>
                    </td>
                    <td data-label={`Boundary ${boundary.index}`}>
                      <code>{row.after}</code>
                    </td>
                    <td data-label="Difference">{row.diff}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          )}
        </div>
      </div>
    </div>
  );
};
