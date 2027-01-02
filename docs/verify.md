# Verify the release

The released model's training is split into 37 segments. Each segment starts from a published
checkpoint, so you can recompute one segment on its own and compare the result, bit for bit, with
the published record. This page gives every way to check, from a laptop to a rented GPU.

The files are in the Hugging Face dataset
[`AOSSIE/openverifiable-enwiki-20260901-20260918-r1-evidence`](https://huggingface.co/datasets/AOSSIE/openverifiable-enwiki-20260901-20260918-r1-evidence/tree/96dc282a/release/simple-run),
folder `release/simple-run/`. The terms (segment, boundary, chain entry, anchor) are defined in the
[README](../README.md#words-used-here).

- [1. Consistency check, without a GPU](#1-consistency-check-without-a-gpu)
- [2. One segment, one click](#2-one-segment-one-click)
- [3. One segment, by hand](#3-one-segment-by-hand)
- [4. Map an article to chain segments](#4-map-an-article-to-chain-segments)
- [Check the timestamps by hand](#check-the-timestamps-by-hand)
- [Check a release file’s signature](#check-a-release-files-signature)
- [What a check proves, and what it relies on](#what-a-check-proves-and-what-it-relies-on)

## 1. Consistency check, without a GPU

### Check the published files

Follow the [CPU setup and commands](../README.md#check-the-release-on-a-cpu). From the repository
root, run `bash simple/check_release.sh`. The script checks the hash list against `anchor.json`
before checking both models, the chain and the recipe. It does not download training checkpoints.

| What you see | What to do |
|---|---|
| `verify PASS: 2 checks; 0 of 37 segments` | Look for the final `OVL release check PASS` line. This command checks the record and weights. Only a [replay](#2-one-segment-one-click) repeats training. |
| `release hash check failed` | Read the preceding error. Keep the original files. Retry in a new directory with `bash simple/check_release.sh ovl-retry`. Stop if the files still differ. |
| A timestamp or certificate error | Check OpenSSL and system certificates below. Keep both timestamp checks enabled. |

On `main`, look for the local report in `./ovl-check/release/simple-run/local-verifications.jsonl`.
The wrapper can stop before writing a report. A report from a previous run cannot confirm a new one.

### macOS setup

The system LibreSSL can fail to build the DigiCert chain. Use Homebrew OpenSSL 3 for the
wrapper, the tagged verifier and the manual timestamp commands. In the same terminal, run

```bash
brew install openssl@3
export PATH="$(brew --prefix openssl@3)/bin:$PATH"
openssl version
```

Check that the version starts with `OpenSSL 3`. The current verifier also accepts `OVL_OPENSSL`
as a path to the binary. The v1.1.0 verifier uses `PATH` only. If a python.org Python fails to
download the FreeTSA certificates, try `export SSL_CERT_FILE=/etc/ssl/cert.pem`.

### Manual check with v1.1.0

The manual hash check skips missing files and does not authenticate the hash list. Use a separate
copy of the download. The tagged verifier appends to `verifications.jsonl` in that copy.

Use the [Python 3.12 environment](../README.md#setup), Git, OpenSSL and network access.
On macOS, install GNU coreutils with `brew install coreutils`. Start in the copy of
`release/simple-run/` containing the eight files from the CPU check, without checkpoints.

```bash
(
  set -e
  sum=sha256sum
  if ! command -v sha256sum >/dev/null; then sum=gsha256sum; fi
  "$sum" -c --ignore-missing release-hashes.txt
  git clone -q --depth 1 --branch v1.1.0 https://github.com/AOSSIE-Org/OpenVerifiableLLM ovl-code
  OVL_DEVICE=cpu python ovl-code/simple/ovl.py verify --run . --weights conversation-model.pt
)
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
4. The model digest matches a released entry. This comparison excludes optimizer state.
   `base-model.pt` gives `MATCH chain entry 31`. The conversation model gives
   `MATCH chain entry 37`. A `.safetensors` copy of either model from
   [`AOSSIE/OpenVerifiableLLM-23M`](https://huggingface.co/AOSSIE/OpenVerifiableLLM-23M), gives the same
   result with `safetensors` installed. On `main`, each tensor must also have the shape this
   recipe builds when entry 0 records the recipe, as the release does. The digest covers each
   tensor’s bytes and element count. A separate check rejects reshaped copies. If the recipe
   is missing or different, the verifier prints a `WARNING` and records `"shapes_checked": false` in
   `local-verifications.jsonl`, and only the digest is compared. Reports written before this field
   existed have no `shapes_checked`: a missing field means the report doesn't say whether the shapes
   were checked.
   For an FP32 `.gguf` file or an extensionless Ollama model blob, use the
   [GGUF verifier on main](../simple/README.md#verify-a-gguf-file). It requires the recipe
   committed at entry 0 and always checks tensor shapes.

It fails if any of these fails, or if `anchor.json` or a timestamp is missing. `--no-anchor` and
`--no-timestamps` skip those checks and print a warning; use them only for a run that has no anchor
yet. Use `ovl.py` from the v1.1.0 tag: the copy in the download's `code/` folder is older and does
not check the anchor.

### Additional checks on main

Use `simple/ovl.py` from `main` for the following checks. The tagged verifier does not limit
random draws to the checkpoints available in a fork.

The exclusion fork (`release/unlearning-3i-atlas/`) has its own anchor, timestamped on 2026-10-31
14:28:00 UTC. That is later than the main run's, because the fork was anchored after the release. The
same command in that folder gives `chain head MATCH (39 entries)` and `MATCH chain entry 38`.
Its first 31 entries are the main run's, and it has checkpoints 30–38 only, so `--all` and `--random`
there choose from segments 30–37 and print a warning. Segments keep the main run's numbers: `--all`
ends with `8 of 38 segments; 8 of 8 replayable here (30..37), 0..29 need the source run`. `--random`
with more than 8 checks all 8 and ends the same way. A `--segment` below 30, alone or with others, as in
`--segment 29 30`, stops before anything is loaded with `segments 0..29 are the source run's and the
fork has no checkpoints for them; verify them in that run`. Check segments 0–29 in `release/simple-run/`.

With the prepared data (`--data PREP`), `verify` also checks that its own recipe is the one
the chain was trained with, then regenerates the seeded starting weights on the CPU and compares
them with entry 0. That reproduces entry 0 on Linux x86-64 with torch's AVX2 CPU path. On Windows,
Apple Silicon or an x86-64 CPU without AVX2 it prints `initialization: MISMATCH` and the result is
FAIL, even for an unchanged release (see the table in [how-it-works.md](how-it-works.md#results)). The
prepared-data check compares each phase's `stream.json` hash with entry 0. It does not hash the
token files; a changed token file is caught when a segment is recomputed.

The CPU check shows that the release matches the publisher’s timestamped record. It does not
recompute training.

## 2. One segment, one click

Use an **NVIDIA RTX 5090** to match the training GPU. RunPod requires an account and charges
for the rental. Check the rate first. The original estimate was US$1–1.50 for about an hour,
including a 22 GB download. A slow transfer can increase the cost.

The template chooses a random segment. Segments 31, 33 and 35 check transitions without an
optimizer update. To repeat training for a known example, add an environment variable before deployment.
Enter `SEGMENTS` as the name and `8` as the value, without quotes.

1. Deploy the public RunPod template "OpenVerifiableLLM segment check" on an RTX 5090:
   <https://console.runpod.io/deploy?template=mai1ozh35g> (60 GB container disk, no volume).
2. Open **Logs** immediately or run `tail -f /workspace/check.log`. Watch for setup errors.
3. Look for the overall `OVL check` result. The format depends on the pinned script. For example,
   the [current checker](../simple/checker_pod.sh) can print a line that starts with

   ```text
   OVL check PASS: segment 8 MATCH | anchor MATCH, timestamp OK |
   ```

   A segment can match while the overall check fails. On `main`, PASS also requires an anchor
   match and valid timestamps from both DigiCert and FreeTSA.

4. Save the `OVL check` line or the error. **Terminate the pod even if the check fails.**
5. If you want to share the result, post the line in the [project channel](https://discord.com/channels/1022871757289422898/1472946773235466443)
   on [AOSSIE Discord](https://discord.gg/hjUhu33uAn). Include how you chose the segment.
   Remove private details. A missing result or a `FAIL` does not count as a match.

The template runs [`simple/checker_pod.sh`](../simple/checker_pod.sh) at a fixed commit. It
downloads the release's own code from Hugging Face at a pinned revision and runs
`verify_segment.sh`. The checker does not post results. The public dataset needs no
Hugging Face token. Set `K` to `3` for three random segments, or `SEGMENTS` to `7 8` for two
specific segments.

## 3. One segment, by hand

Use an RTX 5090 with the image `runpod/pytorch:1.0.2-cu1281-torch280-ubuntu2404` (PyTorch 2.8.0,
CUDA 12.8). From the release's `code/` folder, or a clone of this repository:

```bash
bash simple/verify_segment.sh                  # one random segment (~20 min)
K=3 bash simple/verify_segment.sh              # three random segments
SEGMENTS="7 8" bash simple/verify_segment.sh   # chosen segments
```

The script downloads the prepared data (hash-checked), the record and only the checkpoints it
needs. It prints `segment k->k+1: MATCH` or `MISMATCH` for each segment. At `v1.1.0` and in the
release bundle, `verify` appends to `verifications.jsonl`. The verifier on `main` appends the local
result to `local-verifications.jsonl` (the published `verifications.jsonl` stays untouched).
With `ovl.py` from `main`, a segment named more than once (`SEGMENTS="7 7"`) is checked and
counted once. Older code, including the v1.1.0 tag and the release's `code/` folder, checks it
each time it is named.

The full path on `main` is `$WORK/hf/$RUN_PATH/local-verifications.jsonl`. The default directory
is `/workspace/hf/release/simple-run` for each revision. Set `WORK` (default `/workspace`) to
change the workspace or `RUN_PATH` (default `release/simple-run`) to select another published run.

**Interrupted checks.** `verify` writes one report after all requested segments finish. If you stop
`SEGMENTS="7 8"` during segment 8, the command leaves no new report, even if segment 7 printed
`MATCH`. Repeating the command replays both segments.

To keep a separate report for each segment, run `SEGMENTS=7 bash simple/verify_segment.sh` and
then `SEGMENTS=8 bash simple/verify_segment.sh` in the same workspace. Check each command's exit
status (zero means success). If the second check is interrupted, rerun just that command. It
restarts segment 8 from its checkpoint. With `SEGMENTS` unset, repeating `K=3` draws a new sample
that may include the same segments.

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

A replay MATCH means that starting from checkpoint k and applying the recorded steps produced
state k+1. Matching all 37 intervals covers all recorded updates and transitions. Checking the
seeded starting state and rebuilding the data are separate tasks. A check does not show that
the model's answers are true.

A replay relies on the following conditions.

- **The same GPU type.** Bits match on the RTX 5090. An RTX 4090, an H100 and a CPU give a
  mismatch in the [hardware tests](how-it-works.md#results). The CPU file check remains available
  without this GPU.
- **The same toolchain.** Checkers run the same PyTorch, CUDA and container image. A deterministic
  error in that toolchain could produce a match on every machine. Reproduction establishes the
  result for this code and toolchain.
- **Enough independent checkers.** With N segments, M independent uniform draws with replacement
  catch one forged segment with probability 1 − ((N−1)/N)^M. For N = 37, that is about 110 checks
  for 95% and 169 for 99% (proved in [`spec/OVL/Odds.lean`](../spec/OVL/Odds.lean)). These odds do not apply
  to deliberate choices such as segment 8. [The release snapshot](../README.md#read-the-record)
  contains no independent checks.
- **Honest reporting.** A check result is a self-reported line. It is not signed, and nothing proves
  that the checker picked the segment at random. Signed results and segment choice from public
  randomness are on the [roadmap](roadmap.md).
- **Cost.** A full check costs as much compute as the training. Each boundary stores the model and
  optimizer state (284 MB here). For large models, assurance comes from many people each checking a
  random sample.

The timestamps prove that the record existed by 2026-10-20 14:38:43 UTC. They do not prove when or
how the training happened.
