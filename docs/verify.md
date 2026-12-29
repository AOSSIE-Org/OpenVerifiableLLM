# Verify the release

The released model's training is split into 37 segments. Each segment starts from a published
checkpoint, so you can recompute one segment on its own and compare the result, bit for bit, with
the published record. This page gives every way to check, from a laptop to a rented GPU.

The files are in the Hugging Face dataset
[`AOSSIE/openverifiable-enwiki-20260901-20260918-r1-evidence`](https://huggingface.co/datasets/AOSSIE/openverifiable-enwiki-20260901-20260918-r1-evidence/tree/main/release/simple-run),
folder `release/simple-run/`. The terms (segment, boundary, chain entry, anchor) are defined in the
[README](../README.md#words-used-here).

- [1. Consistency check, without a GPU](#1-consistency-check-without-a-gpu)
- [2. One segment, one click](#2-one-segment-one-click)
- [3. One segment, by hand](#3-one-segment-by-hand)
- [4. Map an article to chain segments](#4-map-an-article-to-chain-segments)
- [Check the timestamps by hand](#check-the-timestamps-by-hand)
- [What a check proves, and what it relies on](#what-a-check-proves-and-what-it-relies-on)

## 1. Consistency check, without a GPU

Run `bash simple/check_release.sh` from a clone of the current repository (about 2 minutes).
It checks the SHA-256 of `release-hashes.txt` against `anchor.json` and requires both
model files, the chain and the recipe.

For a manual check, download `release/simple-run/` without the `ckpt-*.pt` files. The
commands below check the downloaded files against the hash list before verifying the
release. They need Python 3.12 or newer, `git`, `openssl`, a SHA-256 checksum utility
and network access.

On macOS, the system `openssl` is LibreSSL, which cannot build the DigiCert timestamp
chain. Install Homebrew OpenSSL 3 (`brew install openssl@3`) and export
`OVL_OPENSSL="$(brew --prefix openssl@3)/bin/openssl"` before running the current verifier.
The manual commands below use the pinned v1.1.0 verifier, which ignores `OVL_OPENSSL`;
for those commands and the by-hand `openssl ts -verify` commands, put Homebrew OpenSSL 3
first on PATH instead (`export PATH="$(brew --prefix openssl@3)/bin:$PATH"`). If you use
a python.org Python on macOS and the FreeTSA certificate download fails with a certificate
error, export `SSL_CERT_FILE=/etc/ssl/cert.pem` as well.

On macOS, install `sha256sum` with `brew install coreutils`; the command is named
`gsha256sum`. If neither `sha256sum` nor `gsha256sum` is available, stop and install
the required utility before continuing.

**Important:** These manual checksum commands use `--ignore-missing` and do not compare
`release-hashes.txt` with `anchor.json`. They verify only the files that are present. A
successful check of a subset does not confirm that all four required release files are present.

From the downloaded `release/simple-run/` folder:

```bash
# On Linux, add --index-url https://download.pytorch.org/whl/cpu to the torch install:
# the default download includes CUDA (several GB), and this check needs only the CPU.
pip install torch
pip install huggingface_hub numpy

if command -v sha256sum >/dev/null 2>&1; then
  sha256sum -c --ignore-missing release-hashes.txt
elif command -v gsha256sum >/dev/null 2>&1; then
  gsha256sum -c --ignore-missing release-hashes.txt
else
  echo "STOP: install sha256sum or gsha256sum before continuing."
fi
```

Continue only if the checksum command ran and all downloaded files matched.

### Legacy verification with the v1.1.0 tag

The following command uses the older `v1.1.0` code. That version does not include the
Windows `certifi` fallback. On Windows, skip automatic timestamp verification with
`--no-timestamps`, then follow [Check the timestamps by hand](#check-the-timestamps-by-hand)
below to verify both timestamp replies with OpenSSL.

```bash
git clone -q --depth 1 --branch v1.1.0 https://github.com/AOSSIE-Org/OpenVerifiableLLM ovl-code
OVL_DEVICE=cpu python ovl-code/simple/ovl.py verify --run . --weights conversation-model.pt
```

On Windows, use this command instead:

```bash
OVL_DEVICE=cpu python ovl-code/simple/ovl.py verify --run . --weights conversation-model.pt --no-timestamps
```

### Verification with the current checkout

For the current repository checkout, Windows users can use automatic DigiCert timestamp
verification by installing `certifi` in the same Python interpreter used to run `ovl.py`:

```bash
python -m pip install certifi
RELEASE_DIR=/path/to/downloaded/release/simple-run
OVL_DEVICE=cpu python simple/ovl.py verify --run "$RELEASE_DIR" --weights "$RELEASE_DIR/conversation-model.pt"
```

Run the command from the repository root in Git Bash. Replace the example `RELEASE_DIR`
with the absolute path to the downloaded `release/simple-run/` folder. Do not use
`--no-timestamps`: the current checkout supports the `certifi` fallback when no system
CA bundle is available.

**Platform-specific CA handling:** The Windows `certifi` fallback in `simple/stamp.py` provides
a CA bundle for OpenSSL timestamp verification. Separately, `simple/check_release.sh` configures
Python HTTPS certificate handling on macOS, using `/etc/ssl/cert.pem` when Python cannot find a
usable CA bundle while downloading FreeTSA certificates. These are separate platform-specific
fallbacks for different certificate-handling paths.

`verify` checks four things:

1. Every chain entry links to the hash of the previous one.
2. The chain ends at the head recorded in `anchor.json`.
3. Both timestamps on `anchor.json` verify for the exact bytes of `anchor.json`. DigiCert is checked
   against the system CA bundle where available (`/etc/ssl/certs/ca-certificates.crt` on Linux,
   `/etc/ssl/cert.pem` on macOS), or the `certifi` CA bundle when no system bundle is available.
   FreeTSA certificates are downloaded from freetsa.org.
4. The weights file is exactly the state at a released entry. `base-model.pt` gives
   `MATCH chain entry 31`; `conversation-model.pt` gives `MATCH chain entry 37`. A `.safetensors`
   copy of either model, from
   [`AOSSIE/OpenVerifiableLLM-23M`](https://huggingface.co/AOSSIE/OpenVerifiableLLM-23M), gives the same
   result (it needs `pip install safetensors`). With `ovl.py` from `main` (the check is not in the
   v1.1.0 tag used above yet), each tensor must also have the shape this recipe builds, when entry 0
   records the recipe, as the release does: the digest covers tensor bytes and element count but
   not tensor shape, so a reshaped copy fails here.

It fails if any of these checks fail, or if `anchor.json` or a required timestamp is missing. `--no-anchor` allows verification of a run that does not yet have an `anchor.json`; it does not bypass checking an existing anchor. `--no-timestamps` skips verification of the anchor RFC 3161 timestamps, so the anchor is not authenticated by those timestamps. Both options print a warning and should not be used for complete release verification.

The exclusion fork (`release/unlearning-3i-atlas/`) has its own anchor, timestamped on 2026-10-31 14:28:00 UTC. That is later than the main run's, because the fork was anchored after the release. The same verification command in that folder gives `chain head MATCH (39 entries)` and `MATCH chain entry 38`.

`verify` appends its local result to `local-verifications.jsonl` in the run folder, so the published
`verifications.jsonl` (one MATCH/MISMATCH line per segment) is left unchanged. With the prepared data
(`--data PREP`), `verify` also checks that its own recipe is the one the chain was trained with, then
regenerates the seeded starting weights on the CPU and compares them with entry 0. That reproduces
entry 0 on Linux x86-64 with the AVX2 CPU path in torch. On Windows, Apple Silicon or an x86-64 CPU
without AVX2 it prints `initialization: MISMATCH` and the result is FAIL, even for an unchanged
release (see the table in [how-it-works.md](how-it-works.md#results)). The prepared-data check
compares each phase `stream.json` hash with entry 0. It does not hash the token files; a changed
token file is caught when a segment is recomputed.

This is a **consistency check**. It shows that the release matches its timestamped record. It recomputes no training, and the record comes from the publisher.

## 2. One segment, one click

Recomputing a segment needs an **NVIDIA RTX 5090**, the GPU type the run was trained on. Other
GPU types run different low-level kernels and do not reproduce the bits.

1. Deploy the public RunPod template "OpenVerifiableLLM segment check" on an RTX 5090:
   <https://console.runpod.io/deploy?template=mai1ozh35g> (60 GB container disk, no volume).
2. Wait about an hour: a 22 GB download, then about 20 minutes of training.
3. Open the pod's **Logs**, or run `tail /workspace/check.log`. The last lines look like:

   ```text
   OVL check PASS: segment 8 MATCH | NVIDIA GeForce RTX 5090, 595.91.07 | torch 2.8.0+cu128 | final state 934d681c99e5 | release 96dc282a | 2026-10-21
   ```

4. Post that line in the project Discord, then **terminate the pod**. It costs about US$1–1.50.

The template runs [`simple/checker_pod.sh`](../simple/checker_pod.sh) at a fixed commit. It
downloads the release's own code from Hugging Face at a pinned revision and runs
`verify_segment.sh`. Nothing is uploaded, and no account or token is needed. Set `K=3` to check
three random segments, or `SEGMENTS="7 8"` to choose them.

## 3. One segment, by hand

Use an RTX 5090 with the image `runpod/pytorch:1.0.2-cu1281-torch280-ubuntu2404` (PyTorch 2.8.0,
CUDA 12.8). From the release's `code/` folder, or a clone of this repository:

```bash
bash simple/verify_segment.sh                  # one random segment (~20 min)
K=3 bash simple/verify_segment.sh              # three random segments
SEGMENTS="7 8" bash simple/verify_segment.sh   # chosen segments
```

The script downloads the prepared data (hash-checked), the record and only the checkpoints it
needs. It prints `segment k->k+1: MATCH` or `MISMATCH` for each segment, and appends the local
result to `local-verifications.jsonl` (the published `verifications.jsonl` stays untouched).

## 4. Map an article to chain segments

Given a Wikipedia article page ID, `simple/proof.py` maps the article's target interval in the
prepared Wikipedia stream to the segments in the run's `chain.jsonl`. It runs on any CPU.

```bash
python simple/proof.py --data PREP --run RUN --article 12 > proof-12.json
# anchor RUN/anchor.json: chain head MATCH (38 entries)
# anchor timestamp freetsa: OK (Oct 20 14:38:43 2026 GMT)
# anchor timestamp digicert: OK (Oct 20 14:38:43 2026 GMT)
```

How the mapping works:
1. **Chain and stream check:** loads `RUN/chain.jsonl` (verifying consecutive hash links from entry 0), checks that `PREP/wikipedia/stream.json` matches entry 0's `data.wikipedia` hash, and checks `PREP/wikipedia/documents.jsonl` against its SHA-256 entry in `stream.json`.
2. **Anchor check:** compares the chain with `RUN/anchor.json` (or `--anchor FILE`) and the anchor's RFC 3161 timestamps, the same check `ovl.py verify` runs. A rewritten chain fails here, even when its links have been recomputed.
3. **Target interval lookup:** finds the document matching `--article` in `wikipedia/documents.jsonl` and reads its half-open target-ID interval `[target_start, target_start + targets)`.
4. **Overlap across segments:** for each Wikipedia-phase boundary pair `k -> k+1` in the chain, tests whether `[target_start, target_end)` overlaps `[cursor_k, cursor_{k+1})` (`max(target_start, cursor_k) < min(target_end, cursor_{k+1})`). Articles that span one or more boundary checkpoints list every overlapping segment and its `article_overlap_targets` sub-interval in order, along with the matching `ovl.py verify --segment` commands. If no segment reaches `target_start`, it reports `unreached`.
5. **Recorded exclusions:** scans `control.exclude.wikipedia` across entries in the chain; if any range covers `[target_start, target_end)`, it reports `excluded` with an empty `segments` list.

The progress lines go to stderr and the proof JSON to stdout:

```json
{
  "article": {"page_id": "12", "revision_id": "1372193622", "source_sha256": "859cf6cc…",
              "targets": {"start": 0, "end": 9037, "count": 9037}, "tokens": 9037},
  "membership_status": "trained",
  "data_provenance": {"bound_to_chain": true, "stream_genesis_hash": "77911f50…"},
  "segments": [0],
  "segment_details": [{"segment": 0, "boundary_start": 0, "boundary_end": 1,
                       "cursor_interval": [0, 274561003], "article_overlap_targets": [0, 9037],
                       "boundary_start_state": "64041a47…", "boundary_end_state": "ef509032…",
                       "verify_cmd": "python simple/ovl.py verify --data PREP --run RUN --segment 0"}],
  "anchor": {"path": "RUN/anchor.json", "chain_entries": 38, "chain_head_sha256": "26191cd9…",
             "timestamps": {"freetsa": "Oct 20 14:38:43 2026 GMT", "digicert": "Oct 20 14:38:43 2026 GMT"}}
}
```

`anchor` names the chain head that the proof is tied to. Each `verify_cmd` repeats the proof's
anchor choices, so recomputing a segment checks the same anchor:

| Anchor file | Options | Result | `"anchor"` in the proof | End of each `verify_cmd` |
|---|---|---|---|---|
| exists, matches the chain | (none) | proof | path, head, timestamps | `--segment k` |
| exists, matches the chain | `--no-timestamps` | proof, with a warning | path, head, `"timestamps": null` | `--segment k --no-timestamps` |
| `FILE`, matches the chain | `--anchor FILE` | proof | `FILE`, head, timestamps | `--segment k --anchor=FILE` |
| exists, does not match the chain | any, including `--no-anchor` | fails: `chain head differs from …` | (no proof) | (none) |
| missing | (none) | fails: `anchor … not found` | (no proof) | (none) |
| missing | `--no-anchor` | proof, with a warning | `null` | `--segment k --no-anchor` |

A missing anchor and an anchor that doesn't match are different cases. `--no-anchor` is only for a
run that has no `anchor.json` yet: there is nothing to compare the chain with, so the proof says so
with `"anchor": null`. An `anchor.json` that exists is always checked, so `--no-anchor` can't skip
one that doesn't match. With no anchor there are no timestamps either, so `--no-timestamps` adds
nothing to that proof or its `verify_cmd`.

**Current limits:** `proof.py` does not check whether an exclusion entry appeared after
training had already passed that cursor, and does not replay segments. Reporting
`excluded` or `trained` therefore depends on checking the run separately with
`simple/ovl.py verify`.

## Check the timestamps by hand

`verify` already does this. To do it yourself with `openssl`:

```bash
# DigiCert on Linux
openssl ts -verify -in anchor.digicert.tsr -data anchor.json -CAfile /etc/ssl/certs/ca-certificates.crt

# DigiCert on macOS
openssl ts -verify -in anchor.digicert.tsr -data anchor.json -CAfile /etc/ssl/cert.pem

# DigiCert on Windows (Git Bash; requires certifi and cygpath)
openssl ts -verify -in anchor.digicert.tsr -data anchor.json -CAfile "$(cygpath -m "$(python -c 'import certifi; print(certifi.where())')")"

# FreeTSA
curl -sO https://freetsa.org/files/cacert.pem
curl -sO https://freetsa.org/files/tsa.crt
openssl ts -verify -in anchor.freetsa.tsr -data anchor.json -CAfile cacert.pem -untrusted tsa.crt
```

Each verification command should print `Verification: OK` when successful. On Windows, the
commands above require Git Bash, Python, the installed `certifi` package, and OpenSSL.

Runs trained with the current `simple/ovl.py` also stamp every chain entry as it is written.
Check those with `python simple/stamp.py RUN --check`. On macOS, run the `openssl ts -verify`
commands above with Homebrew OpenSSL 3 first on PATH instead of the system LibreSSL, as
described in [section 1](#1-consistency-check-without-a-gpu), or the DigiCert check fails
even when the anchor is unchanged.

## Check a release file's signature

Download the file and its matching `<file>.sigstore.json` bundle from the same
[GitHub release](https://github.com/AOSSIE-Org/OpenVerifiableLLM/releases). If the bundle is
missing, you cannot verify a signature for that file. For source code, use the attached
`OpenVerifiableLLM-<tag>.tar.gz` archive.

The [signing workflow](../.github/workflows/sign-release.yml) uses the release tag as its
identity on publication. For the four older releases (v1.0.0, v1.0.1, v1.0.2 and v1.1.0),
only a manual run from `main` can add missing signatures. For example, when the v1.1.0 bundle
is available, check it with:

```bash
pip install sigstore
sigstore verify github --repository AOSSIE-Org/OpenVerifiableLLM \
  --cert-identity "https://github.com/AOSSIE-Org/OpenVerifiableLLM/.github/workflows/sign-release.yml@refs/heads/main" \
  --bundle ovl-23m-chat.gguf.sigstore.json ovl-23m-chat.gguf
```

For a new release, replace `@refs/heads/main` with `@refs/tags/<tag>` and use the exact tag
and file names. A signature identifies the workflow that signed those bytes. It does not prove
how the file was built or that a model matches its training record.

## What a check proves, and what it relies on

A MATCH means: the published checkpoint k, trained under the published recipe on the published
data, produces exactly the published state k+1. If all 37 segments match, the whole training
computation is verified. A check does not show that the model's answers are true.

A check relies on:

- **The same GPU type.** Bits match on the RTX 5090. An RTX 4090, an H100 and a CPU give a
  mismatch. The release can be checked only while RTX 5090s are available.
- **The same toolchain.** Checkers run the same PyTorch, CUDA and container image. A deterministic
  error in that toolchain would match everywhere. That doesn't help a forger, but "verified" means
  "this code on this stack produced these weights".
- **Enough independent checkers.** With N segments, M checkers who each pick one random segment
  catch one forged segment with probability 1 − ((N−1)/N)^M. For N = 37, that is about 110 checks
  for 95% and 169 for 99% (proved in [`spec/OVL/Odds.lean`](../spec/OVL/Odds.lean)). So far there are 0 independent checks.
- **Honest reporting.** A check result is a self-reported line. It is not signed, and nothing proves
  that the checker picked the segment at random. Signed results and segment choice from public
  randomness are on the [roadmap](roadmap.md).
- **Cost.** A full check costs as much compute as the training. Each boundary stores the model and
  optimizer state (284 MB here). For large models, assurance comes from many people each checking a
  random sample.

The timestamps prove that the record existed by 2026-10-20 14:38:43 UTC. They do not prove when or
how the training happened.
