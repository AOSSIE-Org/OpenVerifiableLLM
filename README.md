<a name="openverifiablellm--language-models-you-can-check-yourself"></a>

<a name="openverifiablellm"></a>

# Replay training

<img align="right" width="64" src="docs/images/openverifiablellm_logo.png" alt="">

**OpenVerifiableLLM** publishes the data, code and checkpoints for a
[23.1M-parameter language model](https://huggingface.co/AOSSIE/OpenVerifiableLLM-23M).
Start from a checkpoint, replay one segment and compare the result bit for bit.

The project reproduced **37 of 37 segments** on a second RTX 5090.
The [46 reports](#read-the-record) include **no outside checks**.

[CPU check](#check-the-release-on-a-cpu) · [RTX 5090 replay](#replay-a-segment) · [Ollama](#try-the-model) · [Contribute](CONTRIBUTING.md)

<a name="getting-started"></a>

## Check the release on a CPU

Compare the weights with the timestamped record. The script saves about 189 MiB of files
plus Python dependencies in `./ovl-check/`.

Use Bash, Git, Python 3.12 or newer with `venv` and pip, OpenSSL, system CA certificates
and an internet connection. On macOS, [set up OpenSSL 3 first](docs/verify.md#macos-setup).

```bash
git clone --depth 1 https://github.com/AOSSIE-Org/OpenVerifiableLLM
bash OpenVerifiableLLM/simple/check_release.sh
```

From an existing clone, run `bash simple/check_release.sh` instead. Look for both lines.

```text
verify PASS: 2 checks; 0 of 37 segments
OVL release check PASS: the released model matches its timestamped training record.
```

**Why zero?** The script checks file hashes, the chain, both timestamps and the conversation
weights. It repeats no training. The final line confirms the check passed.

[Find the report or fix a failed check](docs/verify.md#1-consistency-check-without-a-gpu) · [Chat with the checked weights](simple/README.md#chat-with-the-checked-weights)

## Replay a segment

On an **RTX 5090**, load checkpoint 8, repeat the training steps in segment 8 and compare
the hash of the resulting model and optimizer state with entry 9. A match covers that segment.

[Follow the replay instructions](docs/verify.md#2-one-segment-one-click) before renting.
Allow about 22 GB of downloads and an hour. The project estimated US$1–1.50 at the time.
Check the current rate and terminate the pod even if the check fails.

## Try the model

[Install Ollama](https://ollama.com/download) to generate text locally. The first run downloads
about 143 MB of weights, separate from the PyTorch files above.

```bash
ollama run ryoari/openverifiablellm "Tell me about the Moon."
```

The model often gets facts wrong. In [one CPU example](simple/README.md#chat-with-the-checked-weights)
it described the Moon as a game. [Check the Ollama model digest](simple/README.md#run-the-model-in-ollama).

## Read the record

[Open the report for segment 8](https://huggingface.co/datasets/AOSSIE/openverifiable-enwiki-20260901-20260918-r1-evidence/blob/96dc282a/release/simple-run/verifications.jsonl#L9)
in a browser. The checker is `project second pod` and the result is `MATCH`.

The [release snapshot](https://huggingface.co/datasets/AOSSIE/openverifiable-enwiki-20260901-20260918-r1-evidence/tree/96dc282a/release/simple-run)
contains **46 reports for 37 distinct segments**. Repeated checks add rows without increasing
coverage. The timestamped release hash list excludes this report file, `verifications.jsonl`.

| What the project replayed | Segments |
|---|---:|
| Training updates | 34 |
| Phase or epoch changes only (31, 33 and 35) | 3 |

[How to interpret the results](docs/how-it-works.md#results)

## How it works

1. **Training data.** The model saw each eligible English Wikipedia article once, then
   made three passes over 3,481 conversations.
2. **Checkpoints.** Each of the 38 entries in `chain.jsonl` records the training
   position and a hash of the full model and optimizer state. Each entry after the first
   links to the previous one. The run used a fixed seed and CUDA kernels with TF32 disabled.
3. **Timestamps.** DigiCert and FreeTSA timestamped the release record on
   20 October 2026. This shows it existed by that date. It cannot establish when or how
   training took place.

[Method and limits](docs/how-it-works.md) · [Excluding one article](docs/how-it-works.md#verifiable-exclusion) · [Releases](https://github.com/AOSSIE-Org/OpenVerifiableLLM/releases)

[![Terminal output from a release check and a segment replay](docs/images/check_snippet.svg)](docs/verify.md)

## Words used here

| Word | Meaning |
|---|---|
| **checkpoint** | A saved copy of the full model and optimizer state |
| **boundary** | A point in training where a checkpoint is saved. This run has 38 |
| **segment** | The interval between two boundaries. A segment can contain training updates or just a change of phase or epoch |
| **chain entry** | One line of `chain.jsonl`, written at each boundary: the training position, a SHA-256 of the full state, and the hash of the previous entry |
| **chain head** | The hash of the last chain entry. It fixes the whole record |
| **anchor** | `anchor.json`: the chain head and the release's file hashes, timestamped by DigiCert and FreeTSA (RFC 3161) |
| **consistency check** | A check on a laptop: the released files match the timestamped record. It recomputes no training |
| **verification** | Recomputing a segment from its checkpoint and comparing the result bit for bit |

## Repository

| Path | What it is |
|---|---|
| [`simple/`](simple/README.md) | `ovl.py` (train, verify, fork, chat) and the scripts around it |
| [`frontend/`](frontend/README.md) | The project site and a local copy of the evidence |
| `tests/` | Tests for `simple/`. They run on a CPU |
| [`docs/`](docs/README.md) | [How it works](docs/how-it-works.md), [verify](docs/verify.md), [roadmap](docs/roadmap.md), the [GSoC 2026 report](docs/gsoc-2026-report.md) |
| [`audit/`](audit/README.md) | Outside reviews and our responses |
| [`security-reviews/`](security-reviews/) | Security reviews and their fixes |
| `requirements/preparation.lock` | The hash-locked CPU environment that CI installs |
| [`brand/`](brand/Brand.md) | Logo, colours and typography |
| [`.github/workflows/`](.github/workflows/) | GitHub Actions workflows: CI, CodeQL and Scorecard |
| [`MAINTAINERS.md`](MAINTAINERS.md) | Project maintainers, mentors and vulnerability reporting |
| [`BestPracticesChecklist.md`](BestPracticesChecklist.md) | OpenSSF best practices criteria and evidence |

## Development

See [Contributing](CONTRIBUTING.md) for the workflow, [site setup](frontend/README.md#commands)
for the frontend and the [roadmap](docs/roadmap.md#next) for open work.

### Setup

Use Python 3.12 for the CPU tests. From the repository root on Linux or macOS, run

```bash
python3.12 -m venv .venv
source .venv/bin/activate
```

On Windows, use Git Bash and run these two commands instead.

```bash
py -3.12 -m venv .venv
source .venv/Scripts/activate
```

In the activated environment, install both locks and run the checks.

```bash
python -m pip install --require-hashes -r requirements/preparation.lock   # the same CPU environment as CI
python -m pip install --require-hashes -r requirements/ci.lock            # pytest, ruff and the export tools
OVL_DEVICE=cpu OVL_TIMESTAMP=0 python -m pytest -q tests
ruff check simple tests
```

With `make`, run `make setup` and `make check`. Use `make help` to list the commands.
To run Ruff on each commit, install the optional hook with `uv tool install pre-commit`
and then `pre-commit install`.

With `uv`, pass both locks in one command. On Windows, pytest needs the colorama pin
and hashes from the preparation lock.

```bash
uv pip install --index-strategy unsafe-best-match --require-hashes -r requirements/preparation.lock -r requirements/ci.lock
```

Training and segment checks need an RTX 5090. Everything in `tests/` runs on a CPU. To add a
dependency, add it to the lock file, so that every install stays pinned by hash.

### Rules for changes

This is verification software, so three rules apply:

1. **Don't change the bits.** A change to seeds, data order, dtypes, kernels, determinism settings,
   RNG or optimizer state, or how `chain.jsonl` and checkpoints are written changes the hashes and
   can break verification of the published run. Discuss it on an issue first and describe the
   effect in the PR.
2. **Test the failure, not only the success.** A change to `verify`, the chain or checkpoints needs
   a test where honest input passes and a test where tampered input fails.
3. **Fail closed.** A missing file, hash, timestamp or field must give a failure, never a silent
   skip that ends in PASS.

If a change alters behaviour, commands or output, update the docs in the same PR. Make sure the
tests and `ruff` pass: CI runs both on every PR.

### Bug reports

A good bug report has the exact command, your OS, Python and PyTorch versions (and for
reproducibility problems, the GPU and CUDA version), what you expected and what happened.

## Join us

<p align="center">
  <a href="https://scorecard.dev/viewer/?uri=github.com/AOSSIE-Org/OpenVerifiableLLM"><img src="https://api.scorecard.dev/projects/github.com/AOSSIE-Org/OpenVerifiableLLM/badge" alt="OpenSSF Scorecard"></a>
  <a href="https://www.bestpractices.dev/projects/15952"><img src="https://www.bestpractices.dev/projects/15952/badge" alt="OpenSSF Best Practices"></a>
  <a href="BestPracticesChecklist.md"><img src="https://img.shields.io/badge/dynamic/json?url=https%3A%2F%2Fraw.githubusercontent.com%2FAOSSIE-Org%2FOpenVerifiableLLM%2Fmain%2Fchecklist-status.json&query=%24.percent&suffix=%25&label=Best%20Practices&logo=openssf" alt="Best Practices"></a>
  <a href="https://discord.gg/hjUhu33uAn"><img src="https://img.shields.io/discord/1022871757289422898?logo=discord&logoColor=white&label=Discord&labelColor=5865F2&color=57F287" alt="Discord"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-GPL--3.0-blue" alt="License: GPL-3.0"></a>
</p>

-   **Check a segment.** [Replay a segment](#replay-a-segment) and share the result.
-   **Contribute code or docs.** Read [CONTRIBUTING.md](CONTRIBUTING.md)
-   **Talk to us** in the project's
    [Discord channel](https://discord.com/channels/1022871757289422898/1472946773235466443) on the
    [AOSSIE Discord](https://discord.gg/hjUhu33uAn) or in
    [GitHub issues](https://github.com/AOSSIE-Org/OpenVerifiableLLM/issues)
-   **Report a security problem** privately: see [SECURITY.md](SECURITY.md)

OpenVerifiableLLM is an [AOSSIE](https://aossie.org) project, licensed under [GPL-3.0](LICENSE).
It follows AOSSIE's [code of conduct](https://github.com/AOSSIE-Org/.github/blob/master/CODE_OF_CONDUCT.md).
