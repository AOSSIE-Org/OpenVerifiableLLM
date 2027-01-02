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

Run `bash simple/check_release.sh` from a clone of this repository (about 2 minutes). It also checks
the SHA-256 of `release-hashes.txt` against `anchor.json` and requires both model files, the chain
and the recipe. The manual commands below skip missing files and do not authenticate the hash list.

One macOS limitation applies to both checks: the system `openssl` is LibreSSL, which cannot build
the DigiCert timestamp chain, so the DigiCert timestamp check fails there even when the anchor is
unchanged. Install Homebrew OpenSSL 3 (`brew install openssl@3`) and export
`OVL_OPENSSL="$(brew --prefix openssl@3)/bin/openssl"` before running either check, so the current
verifier selects it. The manual commands below clone the pinned v1.1.0 verifier, which always runs
the literal `openssl` command and ignores `OVL_OPENSSL`; for those commands, and for the by-hand
`openssl ts -verify` commands below, put Homebrew OpenSSL 3 first on PATH instead
(`export PATH="$(brew --prefix openssl@3)/bin:$PATH"`), so `openssl` resolves to Homebrew. If you use
a python.org Python on macOS and the FreeTSA certificate download fails with a certificate error,
export `SSL_CERT_FILE=/etc/ssl/cert.pem` as well.

The manual check needs Python 3.12 or newer, `git`, `openssl`, `sha256sum` and network access. On
macOS, `sha256sum` comes with `brew install coreutils` (as `gsha256sum`). Download `release/simple-run/`
without the `ckpt-*.pt` files, then from that folder:

```bash
# On Linux, add --index-url https://download.pytorch.org/whl/cpu to the torch install: the default
# download includes CUDA (several GB), and this check needs only the CPU.
pip install torch
pip install huggingface_hub numpy
sha256sum -c --ignore-missing release-hashes.txt   # every downloaded file matches the hash list
git clone -q --depth 1 --branch v1.1.0 https://github.com/AOSSIE-Org/OpenVerifiableLLM ovl-code
OVL_DEVICE=cpu python ovl-code/simple/ovl.py verify --run . --weights conversation-model.pt
# anchor anchor.json: chain head MATCH (38 entries)
# anchor timestamp freetsa: OK (Oct 20 14:38:43 2026 GMT)
# anchor timestamp digicert: OK (Oct 20 14:38:43 2026 GMT)
# weights conversation-model.pt: MATCH chain entry 37
```

`verify` checks four things:

1. Every chain entry links to the hash of the previous one.
2. The chain ends at the head recorded in `anchor.json`.
3. Both timestamps on `anchor.json` verify, for the exact bytes of `anchor.json`. DigiCert is checked
   against the system CA bundle (`/etc/ssl/certs/ca-certificates.crt` on Linux, `/etc/ssl/cert.pem`
   on macOS). FreeTSA's certificates are downloaded from freetsa.org.
4. The weights file is exactly the state at a released entry. `base-model.pt` gives
   `MATCH chain entry 31`; `conversation-model.pt` gives `MATCH chain entry 37`. A `.safetensors`
   copy of either model, from
   [`AOSSIE/OpenVerifiableLLM-23M`](https://huggingface.co/AOSSIE/OpenVerifiableLLM-23M), gives the same
   result (it needs `pip install safetensors`). With `ovl.py` from `main` (the check is not in the
   v1.1.0 tag used above yet), each tensor must also have the shape this recipe builds, when entry 0
   records the recipe, as the release does: the digest covers a tensor's bytes and element count but
   not its shape, so a reshaped copy fails here. If entry 0 records no recipe, or a different
   one, the shapes can't be checked: it prints a `WARNING` and records `"shapes_checked": false` in
   `local-verifications.jsonl`, and only the digest is compared. Reports written before this field
   existed have no `shapes_checked`: a missing field means the report doesn't say whether the shapes
   were checked, not that they were.

It fails if any of these fails, or if `anchor.json` or a timestamp is missing. `--no-anchor` and
`--no-timestamps` skip those checks and print a warning; use them only for a run that has no anchor
yet. Use `ovl.py` from the v1.1.0 tag: the copy in the download's `code/` folder is older and does
not check the anchor.

The exclusion fork (`release/unlearning-3i-atlas/`) has its own anchor, timestamped on 2026-10-31
14:28:00 UTC. That is later than the main run's, because the fork was anchored after the release. The
same command in that folder gives `chain head MATCH (39 entries)` and `MATCH chain entry 38`.
Its first 31 entries are the main run's, and it has checkpoints 30–38 only, so `--all` and `--random`
there choose from segments 30–37 and print a warning. Segments keep the main run's numbers: `--all`
ends with `8 of 38 segments; 8 of 8 replayable here (30..37), 0..29 need the source run`. `--random`
with more than 8 checks all 8 and ends the same way. A `--segment` below 30, alone or with others, as in
`--segment 29 30`, stops before anything is loaded with `segments 0..29 are the source run's and the
fork has no checkpoints for them; verify them in that run`. Check segments 0–29 in `release/simple-run/`.

`verify` appends its local result to `local-verifications.jsonl` in the run folder, so the published
`verifications.jsonl` (one MATCH/MISMATCH line per segment) is left unchanged. With the prepared data (`--data PREP`), `verify` also checks that its own recipe is the one
the chain was trained with, then regenerates the seeded starting weights on the CPU and compares
them with entry 0. That reproduces entry 0 on Linux x86-64 with torch's AVX2 CPU path. On Windows,
Apple Silicon or an x86-64 CPU without AVX2 it prints `initialization: MISMATCH` and the result is
FAIL, even for an unchanged release (see the table in [how-it-works.md](how-it-works.md#results)). The
prepared-data check compares each phase's `stream.json` hash with entry 0. It does not hash the
token files; a changed token file is caught when a segment is recomputed.

This is a **consistency check**. It shows that the release matches its timestamped record. It
recomputes no training, and the record comes from the publisher.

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

**Current limits:** `proof.py` does not check whether an exclusion entry appeared after training had already passed that cursor (#365), and does not replay segments, so reporting `excluded` or `trained` depends on checking the run separately with `simple/ovl.py verify`.

## 5. Signed check results

A line in `local-verifications.jsonl` is something anyone can write, and a checker who picks their
own segment can be steered to segments the publisher knows are honest. `simple/checks.py` makes a
check countable. It needs no PyTorch, only Python and OpenSSH 8.2 or newer.

1. **A check window.** The project announces a future [drand](https://drand.love) quicknet round
   `R`. Nobody, the publisher included, knows its randomness before it is published.
2. **Your segments.** Once round `R` exists, your segments follow from the chain head, your GitHub
   login and the round's randomness:
   `sha256("ovl-check/1", chain head, login, randomness, i) mod segments`. You can't choose them,
   and anyone can recompute them.
3. **Check and sign.** Recompute them with `ovl.py verify` (it must check the anchor and its
   timestamps), then sign the result with an SSH key that GitHub lists for you at
   `https://github.com/LOGIN.keys`. A MISMATCH is signed and counted the same way.
4. **Count.** Anyone validates the signed results against an `allowed_signers` file built from the
   checkers' GitHub keys. Each result must verify for its checker, cover exactly the assigned
   segments and name round `R` and this chain head. One result per checker per round.

Checker (here `alice`, round `R`):

```bash
python simple/checks.py assign --run RUN --checker alice --round R                 # prints e.g. "7"
python simple/ovl.py verify --data PREP --run RUN --segment 7
mkdir -p results
python simple/checks.py sign --run RUN --checker alice --round R --key ~/.ssh/id_ed25519 --out results/alice-R.json
```

Anyone, with the submitted files collected in `results/`:

```bash
python simple/checks.py signers alice bob > allowed_signers
python simple/checks.py validate --run RUN --round R --allowed-signers allowed_signers results/*.json
# ACCEPT results/alice-R.json: alice segments [7]: MATCH
# ACCEPT results/bob-R.json: bob segments [21]: MATCH
# round R: 2 accepted from 2 checkers, 0 rejected; segments covered 2 of 37: [7, 21]
```

`validate` exits 0 when every result is accepted, 1 when any is rejected, and 2 when all are
accepted but at least one reports a MISMATCH. `--beacon FILE` uses a saved drand reply instead of
fetching it.

`--count K` assigns K segments per checker. Pass the same `--count` to `assign`, `sign` and
`validate`, and recompute all K segments in one `ovl.py verify` run
(`--segment 7 21 30`): `sign` looks for one report that recomputed exactly the assigned segments,
and `validate` rejects a result whose segments don't match the assignment for its `--count`.

**Current limits:**
- The drand BLS signature is not verified, so the relay or saved beacon file is trusted for the
  randomness. `checks.py` does check that the reply's randomness is `sha256(signature)`, but that
  is a consistency check only: it catches randomness that doesn't match the signature, not a
  fabricated reply whose randomness and signature agree. It tries two relays.
- A signature shows which GitHub account vouches for a result. It doesn't show that the account
  belongs to an independent person: that depends on who is admitted to `allowed_signers`.
- The round must be announced before it happens. A round announced after its randomness was
  public could be picked to steer checkers, so checkers should only count rounds announced in advance.
- `verify` still writes the local report the checker signs; the signature makes the checker
  accountable for it, it doesn't prove the recomputation happened.

## Check the timestamps by hand

`verify` already does this. To do it yourself with `openssl`:

```bash
# DigiCert. On macOS, use -CAfile /etc/ssl/cert.pem
openssl ts -verify -in anchor.digicert.tsr -data anchor.json -CAfile /etc/ssl/certs/ca-certificates.crt
# FreeTSA
curl -sO https://freetsa.org/files/cacert.pem; curl -sO https://freetsa.org/files/tsa.crt
openssl ts -verify -in anchor.freetsa.tsr -data anchor.json -CAfile cacert.pem -untrusted tsa.crt
```

Each prints `Verification: OK`. Runs trained with the current `simple/ovl.py` also stamp every chain
entry as it is written. Check those with `python simple/stamp.py RUN --check`. On macOS, run the
`openssl ts -verify` commands above with Homebrew OpenSSL 3 first on PATH instead of the system
LibreSSL, as described in [section 1](#1-consistency-check-without-a-gpu), or the DigiCert check
fails even when the anchor is unchanged.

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
