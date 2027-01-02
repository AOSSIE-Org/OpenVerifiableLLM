import React, { useRef, useState } from 'react';
import { copy } from '../content/copy';
import type { EvidenceData } from '../data/contracts';
import { checkFile, identifyFile, type FileCheck } from '../data/checkDownload';

interface CheckDownloadProps {
  evidence: EvidenceData;
}

// The three files are a few kilobytes; anything this big is a model or a checkpoint.
const MAX_BYTES = 5 * 1024 * 1024;

type Outcome = { kind: 'checked'; check: FileCheck } | { kind: 'skipped'; name: string; reason: string };

// Hashes files the visitor picks or drops, in the page, and compares them with the release.
export const CheckDownload: React.FC<CheckDownloadProps> = ({ evidence }) => {
  const text = copy.downloads.check;
  const input = useRef<HTMLInputElement>(null);
  const latest = useRef(0);
  // The results and the snapshot they were compared with are stored together, so a later
  // evidence update can't relabel old results with a revision they weren't checked against.
  const [checked, setChecked] = useState<{ outcomes: Outcome[]; revision: string }>({ outcomes: [], revision: '' });
  const outcomes = checked.outcomes;
  const [busy, setBusy] = useState(false);
  const [over, setOver] = useState(false);

  async function check(files: FileList | null) {
    if (!files || files.length === 0) return;
    const invocation = ++latest.current;
    const snapshot = evidence;
    setBusy(true);
    const results: Outcome[] = [];
    try {
      for (const file of Array.from(files)) {
        if (invocation !== latest.current) return;
        if (file.size > MAX_BYTES) {
          results.push({ kind: 'skipped', name: file.name, reason: text.tooLarge });
          continue;
        }
        let bytes: Uint8Array;
        try {
          bytes = new Uint8Array(await file.arrayBuffer());
        } catch {
          results.push({ kind: 'skipped', name: file.name, reason: text.unreadable });
          continue;
        }
        if (invocation !== latest.current) return;
        try {
          const which = identifyFile(file.name, bytes);
          results.push(
            which
              ? { kind: 'checked', check: checkFile(snapshot, which, bytes, file.name) }
              : { kind: 'skipped', name: file.name, reason: text.unknown },
          );
        } catch {
          results.push({ kind: 'skipped', name: file.name, reason: text.uncheckable });
        }
      }
    } finally {
      if (invocation === latest.current) {
        setChecked({ outcomes: results, revision: snapshot.revision });
        setBusy(false);
      }
    }
  }

  return (
    <div className="dl-check">
      <h3>{text.title}</h3>
      <p className="sub">{text.intro}</p>
      <div
        className={over ? 'dropzone over' : 'dropzone'}
        onDragOver={event => {
          event.preventDefault();
          setOver(true);
        }}
        onDragLeave={event => {
          if (!(event.relatedTarget instanceof Node) || !event.currentTarget.contains(event.relatedTarget)) setOver(false);
        }}
        onDrop={event => {
          event.preventDefault();
          setOver(false);
          void check(event.dataTransfer.files);
        }}
      >
        {/* The button opens the file picker; the input itself stays hidden and out of the tab order */}
        <button type="button" className="btn" onClick={() => input.current?.click()}>
          {text.choose}
        </button>
        <input
          ref={input}
          hidden
          type="file"
          multiple
          accept=".jsonl,.json,.txt"
          aria-label={text.choose}
          onChange={event => {
            void check(event.target.files);
            event.target.value = '';
          }}
        />
        <span className="source">{text.drop}</span>
      </div>

      <div aria-live="polite">
        {busy && <p role="status">{text.checking}</p>}
        {!busy && outcomes.length > 0 && (
          <ul className="dl-results">
            {outcomes.map((outcome, i) =>
              outcome.kind === 'skipped' ? (
                <li key={i}>
                  <code>{outcome.name}</code> {outcome.reason}
                </li>
              ) : (
                <li key={i}>
                  <p>
                    <code>{outcome.check.name}</code>
                    {outcome.check.name !== outcome.check.file && <span className="source"> ({outcome.check.file})</span>}
                    {': '}
                    <strong className={outcome.check.match ? 'dl-same' : 'dl-differs'}>
                      {outcome.check.match ? `✓ ${text.same}` : `✗ ${text.differs}`}
                    </strong>
                  </p>
                  {outcome.check.diagnostics.length > 0 && (
                    <div className="dl-diagnostics">
                      <p className="source">{text.diagnostics}</p>
                      <ul>
                        {outcome.check.diagnostics.map(diagnostic => (
                          <li key={diagnostic}>{diagnostic}</li>
                        ))}
                      </ul>
                    </div>
                  )}
                  <details className="more">
                    <summary>SHA-256</summary>
                    <p className="hash">
                      {text.expected}: <code>{outcome.check.expected}</code>
                      <br />
                      {text.actual}: <code>{outcome.check.actual}</code>
                    </p>
                  </details>
                </li>
              ),
            )}
          </ul>
        )}
        {!busy && outcomes.some(outcome => outcome.kind === 'checked') && (
          <p className="source dl-compared">
            {text.comparedWith} <code>{checked.revision}</code>. {text.notVerified}
          </p>
        )}
      </div>
      <p className="source">{text.limit}</p>
    </div>
  );
};
