// @ts-check
// Plain ESM keeps the evidence builder and the browser on the same rules.
/** @import { CanonicalCheckerCategory, CheckOutcome, RawVerificationCheck, SegmentCoverage } from './contracts' */
import checkers from './checkers.json' with { type: 'json' };

/** @typedef {Readonly<Record<string, CanonicalCheckerCategory>>} Categories */
export const KNOWN_CHECKER_MAP = /** @type {Categories} */ (Object.freeze(checkers));

/**
 * @param {readonly Pick<RawVerificationCheck, 'result'>[]} checks
 * @returns {CheckOutcome}
 */
export function verdict(checks) {
  if (!checks.length) return null;
  return checks.every(c => c.result === 'MATCH') ? 'MATCH' : 'MISMATCH';
}

/**
 * @param {readonly RawVerificationCheck[]} rawChecks
 * @param {number} segmentCount
 * @param {Categories} categories
 * @returns {SegmentCoverage[]}
 */
export function deriveCoverage(rawChecks, segmentCount, categories = KNOWN_CHECKER_MAP) {
  /** @type {RawVerificationCheck[][]} */
  const groups = Array.from({ length: segmentCount }, () => []);
  for (const check of rawChecks) groups[check.segment].push(check);

  return groups.map((checks, segment) => ({
    segment,
    projectResult: verdict(checks.filter(c => categories[c.checker] === 'project')),
    independentResult: verdict(checks.filter(c => categories[c.checker] === 'independent')),
    checks,
  }));
}
