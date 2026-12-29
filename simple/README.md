# `simple/`: the verifiable training loop

Everything that trained, checked and published the released model. `ovl.py` is the core: one file
that trains with a hash-linked record of every checkpoint, verifies any segment bit for bit, forks
a run to remove documents, and chats with the result. The shell scripts wrap it for rented GPU
pods. For the method and results, see [how it works](../docs/how-it-works.md); to check the release,
see [verify](../docs/verify.md).

## Which script do I want?

| I want to… | Run | Needs |
|---|---|---|
| Check the release in one command (download, hashes, record, weights) | `bash simple/check_release.sh` | any CPU, ~2 minutes |
| Check the released weights and record | `python simple/ovl.py verify --run RUN --weights RUN/conversation-model.pt` | any CPU |
| Check one training segment of the release | `bash simple/verify_segment.sh` | RTX 5090 |
| Do that in one click on a fresh pod | the RunPod template in [`checker_template.md`](checker_template.md), which runs [`checker_pod.sh`](checker_pod.sh) | RTX 5090 pod |
| Chat with a trained model | `python simple/ovl.py chat --run RUN --tokenizer PREP/tokenizer/tokenizer.json "..."` | any CPU |
| Check the release's timestamps | `python simple/stamp.py RUN --check` | `openssl` |
| Map an article to chain segments | `python simple/proof.py --data PREP --run RUN --article 12` | any CPU |
| Train a model from scratch | `bash simple/run_full.sh` | RTX 5090 pod |
| Rebuild the training data from the raw dump | `bash simple/rebuild_prep.sh` | CPU, ~150 GB disk, ~1 day |
| Test whether another GPU reproduces the bits | `bash simple/hwmap_check.sh` | any GPU |
| Remove documents from a run and retrain | `python simple/ovl.py fork ...`, then `loo_eval.py` | RTX 5090 |
| Estimate the cost of a bigger model | `python simple/bench_sizes.py --data PREP` | RTX 5090 |
| Run the model in Ollama | `ollama run ryoari/openverifiablellm`, or build it yourself ([below](#run-the-model-in-ollama)) | any CPU |
| Sign or verify a check receipt ([example](#check-receipts)) | `python simple/receipt.py verify RECEIPT.json --anchor RUN/anchor.json --rounds ROUNDS.json` | any CPU |
| List every registered check of a release | `python simple/checkers.py ledger --anchor RUN/anchor.json --rounds ROUNDS.json --receipts DIR` | any CPU |

`RUN` is a run directory (`chain.jsonl`, `recipe.json`, models, `ckpt-*.pt`). `PREP` is the prepared
data directory, `prepared/8de1d600…` in the
[release dataset](https://huggingface.co/datasets/AOSSIE/openverifiable-enwiki-20260901-20260918-r1-evidence).
On a CPU, set `OVL_DEVICE=cpu`.

`run_full.sh` determines training completion from the last validated entry in `chain.jsonl`.
An incomplete record resumes from its last committed checkpoint even if `conversation-model.pt`
was already installed. A missing or empty record starts training normally; an invalid record
stops the script. A committed `final` entry skips training and continues through verification,
which rejects a missing released model rather than regenerating it.

`fork --at K` requires an existing, nonnegative boundary index in the source chain.
Out-of-range indices are rejected before creating the fork output directory.

If a fork excludes every remaining Wikipedia document, resuming `train` still records a
`base` boundary and writes `base-model.pt` before conversation training. This boundary keeps
the fork's model, optimizer and control unchanged: no Wikipedia update is needed. Resuming
from the saved base continues to conversation training without writing another base boundary.
Replay also supports older forks whose next recorded boundary is the conversation transition
instead of a base; the recorded control and state digests must still match exactly.

`loo_eval.py --controls N` requires a positive count no larger than the eligible
control-document pool. Invalid counts fail before model loading; evaluation never
silently reduces the requested sample size.

`loo_eval.py` also checks provenance before evaluating: it reads both the original and fork chains,
verifies the recipe and prepared-data hashes, hashes `wikipedia/documents.jsonl`, `tokens.u16` and
`mask.u8` against the table in `wikipedia/stream.json`, proves that the fork extends the original chain
at its recorded boundary (comparing entries as the JSON the links hash), checks that the original was
never forked and that the fork's base keeps exactly the fork entry's exclusions, so every control
document was trained by both models, and compares the model files with the hashes in the chains. Any mismatch stops
the comparison before the first loss is computed. The output's `provenance` field lists what was checked
and what was not: the tokenizer is recorded in neither the chain nor `stream.json`, and the anchor,
timestamps and training steps are left to `ovl.py verify`.

`loo_eval.py --prompt` sets the completions of the base models and `--chat-prompt`
the question asked to the conversation models. Both default to prompts about the
removed 3I/ATLAS articles, so pass your own when a fork removes other pages.

`loo_eval.py` reports `base_weight_relative_distance`: the norm of the difference between
the two base models' weights, divided by the original's norm. It assumes both state dicts
are tied, as training and `load()` make them: the embedding is stored twice, as
`transformer.wte.weight` and `lm_head.weight`, so `lm_head.weight` is skipped and the
embedding counts once in both norms. Outputs from before
[#437](https://github.com/AOSSIE-Org/OpenVerifiableLLM/pull/437) counted it twice, so they
are not comparable: they read high when a fork mostly changes the embedding and low when
it mostly changes other layers.

## Files

| File | What it does |
|---|---|
| [`ovl.py`](ovl.py) | The loop. Commands: `train` (re-running it with the same `--out` resumes, after checking that the recipe and the prepared data are the ones entry 0 recorded), `verify` (`--weights`, `--segment`, `--random`, `--all`, `--data`; it needs the run's `anchor.json` and its two timestamps, or `--anchor FILE`; `--no-anchor` and `--no-timestamps` are only for a run that hasn't been anchored yet), `fork`, `chat`, `bench` |
| [`model.py`](model.py), [`data.py`](data.py) | The GPT model, and the token ids, batch layout and seeding shared with the data preparation (copied unchanged from commit `3f882ad`) |
| [`stamp.py`](stamp.py) | RFC 3161 timestamps (FreeTSA and DigiCert) for each chain entry while training runs; `--check` verifies them. `OVL_TIMESTAMP=0` turns stamping off. `OVL_OPENSSL` points verification at a specific openssl binary; on macOS use Homebrew `openssl@3`, because the system LibreSSL cannot verify the DigiCert chain |
| [`check_release.sh`](check_release.sh) | The laptop check in one command: a CPU-only Python environment, the release without its checkpoints, the hash list, then `ovl.py verify` |
| [`verify_segment.sh`](verify_segment.sh) | Downloads the release's data, record and the needed checkpoints, then checks `K` random segments (or `SEGMENTS="7 8"`) |
| [`checker_pod.sh`](checker_pod.sh) | One-click check for a fresh RTX 5090 pod: fetches the release code at a pinned revision, runs `verify_segment.sh`, prints one result line to share |
| [`receipt.py`](receipt.py) | Check receipts (roadmap item 6): `keygen`, `derive` the segments a drand round, the release and the checker's key give, `sign` the result from a `verify` report, and `verify` a receipt (`--position P` for a check in a campaign). VALID means the round's signature matches a rounds file you supply. A receipt alone doesn't show that the checker didn't try rounds or keys until one drew the segment they wanted; a registered check does |
| [`checkers.py`](checkers.py) | [Registered checks](../docs/verify.md#registered-checks): `register` a key and m checks by a pull request, whose merge time picks the drand round. `ledger` lists every registered check, reported or not, and bounds the forged segments the independent MATCHes could miss. `campaign` opens a campaign, in which independent checks stop drawing the same segments, and `plan` says how many checks a bound needs |
| [`checker_template.md`](checker_template.md) | The description and start command of the public RunPod template |
| [`beacon.py`](beacon.py) | drand quicknet rounds for roadmap item 6: maps rounds to times, fetches a round and checks its BLS signature offline with `py_ecc`. Without `py_ecc` it refuses the round ([below](#drand-rounds)) |
| [`run_full.sh`](run_full.sh) | Whole production loop on one pod: bench, train, spot-check segments, chat sample. Re-running resumes |
| [`follow.sh`](follow.sh) | Runs on a second pod during training: mirrors every checkpoint off the training pod and checks each segment as it closes |
| [`fetch.sh`](fetch.sh) | Parallel ranged downloads from the release dataset; sourced by the other scripts |
| [`rebuild_prep.sh`](rebuild_prep.sh) | Rebuilds the prepared token streams from the raw Wikipedia dump and compares them with the published `preparation.json` |
| [`hwmap_check.sh`](hwmap_check.sh) | Recomputes one short published segment (32→33) on whatever GPU it runs on and reports MATCH or MISMATCH |
| [`loo_eval.py`](loo_eval.py) | Compares an original run with a fork that removed documents: loss on the removed text against control articles, after checking both chains, the recipe and prepared data, the fork's inherited prefix, and the model hashes |
| [`bench_sizes.py`](bench_sizes.py) | Times the deterministic training step for several model sizes and prints the cost of training plus a full check |
| [`review_ckpt.py`](review_ckpt.py) | Inspects checkpoints before publication: exact hashes, zip members, restricted load, allowed strings |
| [`proof.py`](proof.py) | Maps a Wikipedia article's target interval in `documents.jsonl` to overlapping segments (or recorded exclusion ranges) in a supplied `chain.jsonl`, checked against entry 0's `stream.json` commitment and against `anchor.json` and its timestamps, as `verify` does |
| [`export_safetensors.py`](export_safetensors.py) | Exports a released model to safetensors with every weight unchanged; `verify --weights` accepts the result |
| [`export_gguf.py`](export_gguf.py), [`Modelfile`](Modelfile) | Export a released model to GGUF for llama.cpp and Ollama, and the Ollama build file with the training chat format |

## Requirements

- Python 3.12, PyTorch and NumPy. `chat` and `loo_eval.py` also need `tokenizers==0.23.2`, and
  `export_gguf.py` needs `gguf`. The shell scripts install what they need. For development, use the
  hash-locked environment in [README.md](../README.md#setup).
- Bit-exact training and segment checks: an RTX 5090 with the image
  `runpod/pytorch:1.0.2-cu1281-torch280-ubuntu2404` (PyTorch 2.8.0, CUDA 12.8). Other GPU
  architectures don't reproduce the bits; see [hardware](../docs/how-it-works.md#results).

Tests: `OVL_DEVICE=cpu OVL_TIMESTAMP=0 python -m pytest tests`.

## Check receipts

A check receipt says which segments a drand round drew for one checker's key, and whether each
replayed as MATCH or MISMATCH. The checker signs it with that key. `receipt.py verify` checks the
receipt, not the release: VALID means the key signed it, the segments are the ones the round draws
for that key, and the round's signature is the one in your rounds file. **A VALID receipt can report
a MISMATCH**, so read its `results`.

Take the rounds file from drand, not from the receipt. Ask two relays run by different operators for
the round the receipt names (`52db9ba7…e971` is drand's quicknet chain) and compare:

```bash
Q=52db9ba70e0cc0f6eaf7803dd07447a1f5477735fd3f661792ba94600c84e971
curl -s https://api.drand.sh/$Q/public/33803213         # League of Entropy
curl -s https://drand.cloudflare.com/$Q/public/33803213  # Cloudflare
```

Both print the same `signature`. Write it to `rounds.json`:

```json
{"33803213": "96e8f240423fbf4413bc2b4307c21997415c54fcd4a41e7bb0737725f983677179567037f503ddea716ada317e63a845"}
```

`verify` compares only this string; it does not check drand's BLS signature.

The example below uses a throwaway key and two report lines written by hand, in the format
`ovl.py verify` appends to `local-verifications.jsonl`: in `match.jsonl` the drawn segment matched,
in `mismatch.jsonl` it did not. It is not a check of the release. Hashes are shortened, and the
JSON is shown more compactly than the commands print it.

Both lines include the anchor check that `verify` records. `sign` refuses a report made with
`--no-anchor`, which has no anchor check, or with `--no-timestamps`, whose anchor check has
`"timestamps": null`: a receipt must not cover a check that skipped them.

```text
$ python simple/receipt.py keygen --out checker.key
{"key_fp": "e78c138f…3627", "public_key": "9f1b69ca…2ec7"}
$ python simple/receipt.py derive --anchor RUN/anchor.json --key-fp e78c138f…3627 --round 33803213 --signature 96e8f240…a845
{"round": 33803213, "j": 1, "segments": [13]}
$ python simple/receipt.py sign --key checker.key --anchor RUN/anchor.json --round 33803213 --signature 96e8f240…a845 --report match.jsonl --out receipt-match.json
$ python simple/receipt.py sign --key checker.key --anchor RUN/anchor.json --round 33803213 --signature 96e8f240…a845 --report mismatch.jsonl --out receipt-mismatch.json
$ python simple/receipt.py verify receipt-match.json --anchor RUN/anchor.json --rounds rounds.json
{
  "verdict": "VALID",
  "checker_key_fp": "e78c138f…3627",
  "round": 33803213,
  "j": 1,
  "results": [{"outcome": "MATCH", "segment": [13, 14]}],
  "envelope_id": "814498b4…1475"
}
$ python simple/receipt.py verify receipt-mismatch.json --anchor RUN/anchor.json --rounds rounds.json
{
  "verdict": "VALID",
  "checker_key_fp": "e78c138f…3627",
  "round": 33803213,
  "j": 1,
  "results": [{"outcome": "MISMATCH", "segment": [13, 14]}],
  "envelope_id": "06474ff9…382f"
}
```

Both exit with status 0. The verdict depends on what your rounds file says about the receipt's round:

| Round 33803213 in your rounds file | `--allow-unverified-beacon` | `verify` prints | Exit |
|---|---|---|---|
| Same signature as the receipt | with or without | `"verdict": "VALID"` | 0 |
| Another signature | with or without | `FAIL: the signature for round 33803213 differs from the rounds file` | 1 |
| Missing, or no rounds file | without | `FAIL: round 33803213 is not in the rounds file (pass --rounds, or --allow-unverified-beacon)` | 1 |
| Missing, or no rounds file | with | `"verdict": "WELL_FORMED"` | 0 |

`WELL_FORMED` means the key signed the receipt and the segments follow from the round signature written
in it, but nothing outside the receipt confirms that signature: the checker could have made it up to
draw the segment they wanted. The option is for reading a receipt before you have its round. `VALID` and
`WELL_FORMED` both exit with 0 and differ only in `verdict`, so a tool that counts checks must read
`verdict` and take only `VALID`.

## drand rounds

A check is assigned from a [drand](https://drand.love) quicknet round: its randomness is the SHA-256
of the round's BLS signature. `beacon.py` fetches a round from a relay and checks that signature
against quicknet's public key with `py_ecc`, so no relay has to be trusted:

```text
$ python simple/beacon.py --at 1794213000
{"round_at": 33803212, "next_round": 33803213}
$ python simple/beacon.py 33803213
{"round": 33803213, "signature": "96e8f240…a845", "randomness": "ce27d409…652e", "bls_verified": true}
```

Without `py_ecc` (it is in `requirements/preparation.lock`), the signature can't be checked, so
`beacon.py` and `verify_round()` refuse the round:

```text
$ python simple/beacon.py 33803213
round 33803213: INVALID (py_ecc is needed to check the BLS signature)
$ python simple/beacon.py 33803213 --allow-unverified
{"round": 33803213, "signature": "96e8f240…a845", "randomness": "ce27d409…652e", "bls_verified": false}
```

`--allow-unverified` (`require_bls=False`) is only for looking at a round. Code that assigns a check
from a round keeps the default, which fails unless `bls_verified` is true.

The tests need no network. `tests/simple/test_beacon.py` holds round 33803213's real signature,
the same signature plus a point of order 3 (on the curve but outside the prime-order subgroup), and
the signature of round 33803214. Only the first verifies for round 33803213.

## Run the model in Ollama

The chat model is on the Ollama registry as
[`ryoari/openverifiablellm`](https://ollama.com/ryoari/openverifiablellm). The GGUF file is also
on the [model repository](https://huggingface.co/AOSSIE/OpenVerifiableLLM-23M) as `ovl-23m-chat-F32.gguf`
(all weights are F32) and attached to each [release](https://github.com/AOSSIE-Org/OpenVerifiableLLM/releases)
(as `ovl-23m-chat.gguf` up to v1.1.0). All copies are the same file, SHA-256 `541d49c97b87cd4ed0acb90b4327535ee20b8c11c452e2583d460154e9d980de`;
`ollama show --modelfile ryoari/openverifiablellm` prints a `FROM` line that ends in that hash.

This is for trying the model, not for verifying it. llama.cpp uses a slightly different GELU and
different kernels, so its outputs are close to PyTorch's but not bit-identical. To check the model,
use the released `.pt` files and `ovl.py verify`.

To build it yourself, you need the run folder and the tokenizer, and `pip install gguf torch`:

```bash
python simple/export_gguf.py --run RUN --tokenizer PREP/tokenizer/tokenizer.json --out ovl-23m-chat-F32.gguf
cp simple/Modelfile .                                     # its FROM line is ./ovl-23m-chat-F32.gguf
ollama create openverifiablellm -f Modelfile
ollama run openverifiablellm "Tell me about the Moon."
```

`--model base` exports the Wikipedia-only model instead; it continues text and doesn't chat. The
GGUF's description records the SHA-256 of the `.pt` file it came from.

| | |
|---|---|
| Architecture | llama.cpp `gpt2`: 6 layers, 6 heads, 384 dimensions, 512-token context |
| Weights | float32, unchanged from the released `.pt` file (143 MB) |
| Tokenizer | GPT-2-style byte-level BPE, 32,000 tokens: `<\|pad\|>`, `<\|bos\|>`, `<\|eos\|>`, `<\|user\|>` and `<\|assistant\|>` at ids 0–4, then the trained vocabulary |
| Chat format | `<\|user\|>` question `<\|eos\|>` `<\|assistant\|>` answer `<\|eos\|>`, as in training |

Running the exported tensors with llama.cpp's GPT-2 computation reproduces the PyTorch model's
greedy output token for token on a test prompt.
