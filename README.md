# OpenVerifiableLLM: <br/> Language models you can check yourself

<p align="center">
  <img src="docs/images/openverifiablellm_logo.png" width="160" alt="OpenVerifiableLLM logo: a speech bubble with a check mark">
</p>

<p align="center">
  <a href="https://scorecard.dev/viewer/?uri=github.com/AOSSIE-Org/OpenVerifiableLLM"><img src="https://api.scorecard.dev/projects/github.com/AOSSIE-Org/OpenVerifiableLLM/badge" alt="OpenSSF Scorecard"></a>
  <a href="https://www.bestpractices.dev/projects/15952"><img src="https://www.bestpractices.dev/projects/15952/badge" alt="OpenSSF Best Practices"></a>
  <a href="BestPracticesChecklist.md"><img src="https://img.shields.io/badge/dynamic/json?url=https%3A%2F%2Fraw.githubusercontent.com%2FAOSSIE-Org%2FOpenVerifiableLLM%2Fmain%2Fchecklist-status.json&query=%24.percent&suffix=%25&label=Best%20Practices&logo=openssf" alt="Best Practices"></a>
  <a href="https://discord.gg/hjUhu33uAn"><img src="https://img.shields.io/discord/1022871757289422898?logo=discord&logoColor=white&label=Discord&labelColor=5865F2&color=57F287" alt="Discord"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-GPL--3.0-blue" alt="License: GPL-3.0"></a>
</p>

When a model is published, you usually have to trust how it was made. OpenVerifiableLLM makes the
training itself the evidence: anyone with the same GPU type can recompute any part of the training
and get exactly the same bits.

**The first release** is a 23.1M-parameter model, trained on one exact pass over all of English
Wikipedia. Its training was saved at 38 points and so split into 37 pieces, called segments. Every
segment was recomputed bit for bit on a second machine. The other terms are defined
[below](#words-used-here).
[Model on Hugging Face](https://huggingface.co/AOSSIE/OpenVerifiableLLM-23M)
· [Data and training record](https://huggingface.co/datasets/AOSSIE/openverifiable-enwiki-20260901-20260918-r1-evidence)
· [Releases](https://github.com/AOSSIE-Org/OpenVerifiableLLM/releases) · `ollama run ryoari/openverifiablellm`

<a href="docs/verify.md">
<img src="docs/images/check_snippet.svg" align="right" width="440"
     alt="Terminal session: the published weights match chain entry 37, and a recomputed training segment matches. Follow the link to check one yourself.">
</a>

**What is shown**

-   37 of 37 segments recomputed bit for bit (by the project, on a second RTX 5090)
-   The training data rebuilds byte for byte from the raw Wikipedia dump
-   The record is timestamped by two independent authorities (20 Oct 2026)
-   A fork that provably never trained on one article

**What is not shown**

-   That the model's answers are true. It is small and often wrong
-   That it works on other GPUs. Bits match only on the training GPU type
-   An independent check. No one outside the project has checked a segment yet

<br clear="right"/>

## Words used here

| Word | Meaning |
|---|---|
| **checkpoint** | A saved copy of the full model and optimizer state |
| **boundary** | A point in training where a checkpoint is saved. This run has 38 |
| **segment** | The training between two boundaries. This run has 37. Each one takes about 20 minutes on one GPU |
| **chain entry** | One line of `chain.jsonl`, written at each boundary: the training position, a SHA-256 of the full state, and the hash of the previous entry |
| **chain head** | The hash of the last chain entry. It fixes the whole record |
| **anchor** | `anchor.json`: the chain head and the release's file hashes, timestamped by DigiCert and FreeTSA (RFC 3161) |
| **consistency check** | A check on a laptop: the released files match the timestamped record. It recomputes no training |
| **verification** | Recomputing a segment from its checkpoint and comparing the result bit for bit |

## Getting started

**1. Try the model (2 minutes).** This checks nothing; it is a demo.

```bash
ollama run ryoari/openverifiablellm "Tell me about the Moon."
```

**2. Consistency check, no GPU (about 2 minutes).** Needs Python 3.12 or newer, `git`, `openssl`
and network access. On native Windows, `check_release.sh` cannot complete the DigiCert timestamp
check because `simple/stamp.py` only searches Unix CA bundle paths; run it in WSL, or follow the
manual steps in [docs/verify.md](docs/verify.md#1-consistency-check-without-a-gpu) (passing
`--no-timestamps` and checking both timestamps with `openssl`). One command sets up a CPU-only
Python environment, downloads the release without its checkpoints, checks both models, the chain
and the recipe against the anchored hash list, and checks the record and the weights:

```bash
git clone -q --depth 1 https://github.com/AOSSIE-Org/OpenVerifiableLLM
bash OpenVerifiableLLM/simple/check_release.sh
# anchor anchor.json: chain head MATCH (38 entries)
# anchor timestamp freetsa: OK (Oct 20 14:38:43 2026 GMT)
# anchor timestamp digicert: OK (Oct 20 14:38:43 2026 GMT)
# weights conversation-model.pt: MATCH chain entry 37
# OVL release check PASS: the released model matches its timestamped training record.
```

To run each step yourself, pinned to the v1.1.0 code, see [docs/verify.md](docs/verify.md#1-consistency-check-without-a-gpu).

**3. Verification, on an RTX 5090 (about 1 hour, about US$1.50).**
[Deploy the RunPod template](https://console.runpod.io/deploy?template=mai1ozh35g), wait, and read
the last line of the log. Then terminate the pod. Post the line in Discord: every independent check
counts.

All the details, including macOS and checking by hand: [docs/verify.md](docs/verify.md).

## How it works

```text
 raw Wikipedia dump ──rebuild──▶ prepared tokens ──┐
                                                    ▼
 entry 0 ─▶ entry 1 ─▶ entry 2 ─▶ … ─▶ entry 37     chain.jsonl: each entry hashes the full
   │          │          │                │          model + optimizer state, the data
 ckpt 0     ckpt 1     ckpt 2    …     ckpt 37       position and the previous entry

 check segment k:  load ckpt k ─▶ train to boundary k+1 ─▶ compare with entry k+1, bit for bit
```

Training is deterministic (fixed seed, deterministic CUDA kernels, no TF32). Every step checks that
its data continues exactly where the previous step stopped. So recomputing a segment gives the same
bits, and checking all 37 verifies the whole training. Segments are independent: many people can
check different segments at the same time.

Method, results, cost and lessons: [docs/how-it-works.md](docs/how-it-works.md).

## Repository

| Path | What it is |
|---|---|
| [`simple/`](simple/README.md) | All the code: `ovl.py` (train, verify, fork, chat) and the scripts around it |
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

All the code is in [`simple/`](simple/README.md). `simple/ovl.py` is the training loop behind the
released model. Open pull requests against `main`. Issues labeled `good first issue` are a good
start, and the [roadmap](docs/roadmap.md) lists what is most useful.

For a small fix (a typo, a doc fix, an obvious bug), open a pull request directly. For anything
larger, open an issue first, or comment on an existing one. A change to determinism, the chain
format or `verify` is much cheaper to discuss before you write it.

### Setup

Use Python 3.12: the lock file was compiled for it, and `--require-hashes` installs can fail on
other versions.

```bash
git clone https://github.com/<your-username>/OpenVerifiableLLM
cd OpenVerifiableLLM
pip install --require-hashes -r requirements/preparation.lock   # the same CPU environment as CI
pip install --require-hashes -r requirements/ci.lock            # pytest, ruff and the export tools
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
   breaks verification of the published run. If a change must do this, say so in the PR.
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

-   **Check a segment.** See step 3 above. It is the most useful contribution right now
-   **Contribute code or docs.** Read [CONTRIBUTING.md](CONTRIBUTING.md)
-   **Talk to us** in the project's
    [Discord channel](https://discord.com/channels/1022871757289422898/1472946773235466443) on the
    [AOSSIE Discord](https://discord.gg/hjUhu33uAn) or in
    [GitHub issues](https://github.com/AOSSIE-Org/OpenVerifiableLLM/issues)
-   **Report a security problem** privately: see [SECURITY.md](SECURITY.md)

OpenVerifiableLLM is an [AOSSIE](https://aossie.org) project, licensed under [GPL-3.0](LICENSE).
It follows AOSSIE's [code of conduct](https://github.com/AOSSIE-Org/.github/blob/master/CODE_OF_CONDUCT.md).
