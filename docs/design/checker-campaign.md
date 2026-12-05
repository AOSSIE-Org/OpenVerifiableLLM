# Checker campaign summary and detection bound (roadmap item 6)

`simple/campaign.py` turns the JSON printed by `simple/receipts_report.py` into a campaign table,
a list of disputed segments, follow-up targets for incomplete checks, and an explicit statistical
bound on undetected forged segments.

## Usage

```bash
python simple/campaign.py REPORT.json --classes classes.json [--author KEY_FP ...] [--alpha 0.05] [--json]
```

- `--classes` maps each `key_fp` (64 lowercase hex) to `project`, `contributor`, or `independent`.
- `--author` names release-author keys; marking any author key `independent` is rejected.
- Unclassified keys appear in the output for visibility and count toward no bound.

Exit status: `0` when CLEAN, `2` when DISPUTED (any `MISMATCH` or segment conflict), `1` on rejected input.

## The bound

For `N` segments and independent MATCH checks each drawing `k_i` distinct segments uniformly without
replacement:

```text
miss(F) = prod_i C(N - F, k_i) / C(N, k_i)
```

`F_max` is the largest `F` with `miss(F) > alpha` (default `0.05`), evaluated with exact rational
arithmetic (`fractions.Fraction`). Only completed `MATCH` checks from keys classed `independent`
count toward the headline bound; the headline explicitly reports the count of `abandoned`, `missing`,
and `incomplete` independent checks because selective drop-outs violate non-adaptive sampling.

| independent MATCH draws (`N=37`, `k=1`) | `F_max` at 95% | continuous approx | `P(catch 1 forged)` |
|---|---:|---:|---:|
| 1 | 35 (94.6%) | 95.0% | 2.7% |
| 10 | 9 (24.3%) | 25.9% | 24.0% |
| 30 | 3 (8.1%) | 9.5% | 56.0% |
| 50 | 2 (5.4%) | 5.8% | 74.6% |
| 100 | 1 (2.7%) | 3.0% | 93.5% |

## Non-guarantees

- Classifying keys as `independent` is a human trust decision; two keys can belong to one person.
- A signed `MATCH` receipt is an attributable claim, not cryptographic proof of GPU execution; any
  segment can be independently re-checked.
- Campaign summaries exclude `WRONG_STACK`, `ERROR`, `ABANDONED`, `MISSING`, and `PENDING` checks
  from coverage and surface abandoned/missing/incomplete draws as follow-up targets.
