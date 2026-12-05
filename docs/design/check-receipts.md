# Check receipts (roadmap item 6, format v0)

## The problem

A check today is a line in `local-verifications.jsonl` pasted into an issue. A checker chooses which
segment to recompute, and nothing cryptographically ties a posted line to a committed key.

A signed check receipt picks the segment(s) from public drand quicknet randomness at a round the
checker committed to before that randomness existed, and signs the outcome with a registered Ed25519 key.

## The flow

```text
release anchor (RFC 3161 time T_a)
  └─ registration: PR adding checkers/<key_fp>.json, merged at T_r > T_a   signs: key, release, k, m
       R0 = first drand round strictly after T_r
       ├─ check 1 uses round R0 + 1 -> segments -> receipt 1 (MATCH / MISMATCH / WRONG_STACK / ERROR / ABANDONED)
       ├─ check 2 uses round R0 + 2 -> segments -> receipt 2, linking receipt 1 by URL and SHA-256
       └─ ... up to check m. Gaps or overdue checks are reported as MISSING, with their drawn segments.
```

Commands:

```bash
python simple/receipt.py keygen   --out ~/.ovl/checker.key
python simple/receipt.py register --key ~/.ovl/checker.key --k 1 --m 3 --anchor RUN/anchor.json > checkers/KEY_FP.json
# open a pull request that adds only checkers/<key_fp>.json; after merge:
python simple/receipt.py schedule --registration PR_URL --anchor RUN/anchor.json
SEGMENTS="$(python simple/receipt.py derive --registration PR_URL --j 1 --anchor RUN/anchor.json --quiet)" bash simple/verify_segment.sh
python simple/receipt.py sign     --registration PR_URL --j 1 --key ~/.ovl/checker.key --report RUN/local-verifications.jsonl --anchor RUN/anchor.json
python simple/receipt.py abandon  --registration PR_URL --j 2 --previous RECEIPT_1_URL --key ~/.ovl/checker.key --reason "..." --anchor RUN/anchor.json
python simple/receipt.py verify   RECEIPT_URL --anchor RUN/anchor.json
python simple/receipts_report.py  --issue AOSSIE-Org/OpenVerifiableLLM#NNN --anchor RUN/anchor.json --independent KEY_FP ...
```

Offline M1 usage (`sign --round ... --signature ...` and `verify receipt.json --rounds ROUNDS.json`) remains supported on `simple/receipt.py` for standalone local envelopes.

## Format & verification rules

- **DSSE + Ed25519:** Registrations (`application/vnd.ovllm.checker-registration.v0+json`) and receipts
  (`application/vnd.in-toto+json`, schema `ovllm.check-receipt/v0`) are single-signature DSSE envelopes
  over `PAE(payloadType, payload)`.
- **Unbiased selection (`ovllm-select-v0`):** Seed `SHA-256("OVLLM-check-seed-v0" || randomness || chain_head || key_fp || u64_be(j))`
  drives rejection-sampled 64-bit Fisher–Yates selection over `N = chain_entries - 1` segments.
- **Fail-closed `verify`:** Verifies unedited issue comment (`created_at == updated_at`), single-signature DSSE envelope,
  merged single-file registration PR on `main`, `merged_at > anchor_time` (via RFC 3161 `.tsr` replies unless `--anchor-time`),
  `R0 = next_round(merged_at)` and `round == R0 + j`, `previous_outcome` URL + hash continuity (`j > 1`),
  drand signature verification (`beacon.verify_round` with `py_ecc` or recorded `--rounds`; pass `--allow-unverified-beacon` only for structure-only `WELL_FORMED` checks),
  post time strictly after `round_time(round)`, exact derived `[s, s+1]` segments, and non-mixed outcomes.
- **First registration & ledger (`receipts_report.py`):** Scans merged PR history on `checkers/`, keeps only the
  earliest registration per `key_fp` (so deleting and re-adding a key cannot reset `R0`), keeps the earliest valid outcome
  per `(key_fp, j)`, marks gaps and expired deadlines (`MISSING`) with their recomputed segments, flags `MATCH`/`MISMATCH` disputes,
  and computes `p_detect = 1 - ((N - 1)/N)^draws` from independent keys only.

## Trust assumptions & non-claims

- A signature proves attribution to the key holder, not honest GPU execution or key independence (`--independent` is human-supplied).
- Pre-commitment relies on drand quicknet threshold honesty and GitHub server timestamps (`merged_at`, `created_at`).
- `--posts` mirrors are untrusted inputs (`"source": "mirror"` with warning).
