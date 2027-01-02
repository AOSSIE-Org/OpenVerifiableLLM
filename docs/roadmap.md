# Roadmap

**First priority: make independent replay easy to perform and assess.** The project repeated
all 37 segments. The [published snapshot](../README.md#read-the-record) contains no outside
checks. You can [check the files on a CPU](verify.md#1-consistency-check-without-a-gpu)
or [repeat a segment on an RTX 5090](verify.md#2-one-segment-one-click).

[Next](#next) · [Open research questions](#open-research-questions) · [Funding](#planned-pending-funding) · [History](#done)

## Next

These are proposed outcomes. Follow the linked discussions before starting work.
See [how to contribute](../CONTRIBUTING.md) to coordinate with other contributors.

### Count independent checks

- [Collect replay results](https://github.com/AOSSIE-Org/OpenVerifiableLLM/issues/406). Keep the release revision, segment, hardware, software,
  selection method and outcome together. Record the source and evidence for each report.
  Separate project checks, outside self-reports and independently substantiated replays.
  Show mismatches and repeats. Count distinct segments within each group.
- [Distinguish transitions](https://github.com/AOSSIE-Org/OpenVerifiableLLM/issues/548). A draw of segment 31, 33 or 35 checks a transition.
  Report it separately from the 34 segments with training updates.
- Compare [signed receipts and public randomness](https://github.com/AOSSIE-Org/OpenVerifiableLLM/issues/320) with the
  [alternative assignment design](https://github.com/AOSSIE-Org/OpenVerifiableLLM/issues/527). Test duplicate submissions, missed assignments
  and conflicting results. A signature identifies a key. It cannot establish that someone
  independently ran the computation.

### Reduce the download for one replay

[Publish the data each segment needs](https://github.com/AOSSIE-Org/OpenVerifiableLLM/issues/411). Compare a replay using a slice with the
same replay using the full data. Show how the slice ties back to the released data. Compare
input batches where a boundary falls inside an article. Require the same final state. Reject
missing, shifted or changed inputs. Compare bytes transferred with the current 22 GB download.

### Measure what excluding one article changes

The [3I/ATLAS fork](how-it-works.md#verifiable-exclusion) skipped 10,395 targets from one
article after boundary 30. Other articles could still contain the same facts.

- [Check the control sample](https://github.com/AOSSIE-Org/OpenVerifiableLLM/issues/608). Compare the historical post-fork sample with
  controls from the article’s segment in the original run. Report each group separately.
  Match on rarity as well as length.
- [Measure overlap](https://github.com/AOSSIE-Org/OpenVerifiableLLM/issues/315). Count mentions and compare both models’ loss on those passages.
  Before testing topic exclusion, list which ranges the fork can still omit. Record the filter
  version in the chain and measure missed matches against a hand-checked sample.

## Open research questions

- **Can different hardware reproduce the same bits?** Test a separate, versioned
  [exact training mode](https://github.com/AOSSIE-Org/OpenVerifiableLLM/issues/629) across initialization, training and restart. Keep the
  released recipe reproducible.
- **Can a check cost less than a full replay?** Compare proofs for selected steps and
  random sampling. Report what remains unchecked and the chance of missing an error under
  each sampling rule.

## Planned, pending funding

These are **projections** for one Wikipedia training pass and an equally long replay.
They use [measured update times and a historical RTX 5090 rate](how-it-works.md#cost) of
US$1.19/hour. They exclude setup, conversation training, storage and transfer.

| Parameters | Estimated compute cost |
|---|---|
| 42M | US$34 |
| 70M | US$52 |
| 110M | US$73 |

## Not planned

A hosted chat service. [Run the model locally](../README.md#try-the-model).

## Done

- **July 2026: reproducibility study.** Same-GPU recomputation matches bit for bit; other
  architectures do not. A segmented replay audit cost 0.173 of training, against a theoretical
  0.15.
- **September 2026: data provenance.** The 2026-09-01 Wikipedia dump and OpenAssistant files
  were published with a signed source statement, together with the prepared token streams.
- **October 2026: the simple run.** A 23M model was trained on one exact pass over eligible English
  Wikipedia, then on conversations. The project recomputed all 37 segments bit for bit. The data rebuild from the raw dump
  gives a byte-identical `preparation.json`. It also includes:
  - a hardware reproducibility map;
  - a verifiable exclusion fork (one article the run hadn't reached, retrained without it);
  - a release timestamp on 20 Oct and support for per-boundary timestamps from 21 Oct;
  - a one-click segment check on RunPod.

  See [how it works](how-it-works.md).
- **Late October 2026: hardening `verify`.** Contributor fixes: `verify` fails when it ran no
  checks, clearer output for non-released weights, and CPU tests for `simple/ovl.py`. Since v1.0.1,
  a missing `anchor.json` is a failure unless `--no-anchor` is given explicitly. Since v1.0.2,
  `verify` also checks both timestamps on `anchor.json`, ties each chain entry's model digest to its
  weights, and accepts the released base model (#263, #267; see the peer evaluation in
  [`audit/`](../audit/README.md)).
- **31 October – 1 November 2026: cleanup (v1.1.0).** The old pipeline and the July study were
  removed from `main`; the training and verification scripts moved to `simple/`. The model has
  its own Hugging Face repository,
  [`AOSSIE/OpenVerifiableLLM-23M`](https://huggingface.co/AOSSIE/OpenVerifiableLLM-23M), and the
  exclusion fork is anchored.
- **November 2026: per-article segment lookup and project site.**
  - Article-to-segment mapping: `simple/proof.py` maps a Wikipedia page ID's target interval
    against `chain.jsonl` entry 0 and `stream.json` commitments, listing the overlapping segments
    in the supplied chain (or any recorded exclusion range) (#298).
  - A static project site: added in `frontend/` to display training and verification evidence,
    run records, and model limits (#265).
