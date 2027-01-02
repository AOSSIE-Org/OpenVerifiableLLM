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
| Check the per-entry timestamps of a run you trained (the release has only the anchor's, which `verify` checks) | `python simple/stamp.py RUN --check` | `openssl` |
| Map an article to chain segments | `python simple/proof.py --data PREP --run RUN --article 12` | any CPU |
| Train a model from scratch | `bash simple/run_full.sh` | RTX 5090 pod |
| Rebuild the training data from the raw dump | `bash simple/rebuild_prep.sh` | Linux, CPU, ~150 GB disk, ~1 day |
| Test whether another GPU reproduces the bits | `bash simple/hwmap_check.sh` | any GPU |
| Remove documents from a run and retrain | `python simple/ovl.py fork ...`, then `loo_eval.py` | RTX 5090 |
| Estimate the cost of a bigger model | `python simple/bench_sizes.py --data PREP` | RTX 5090 |
| Run the model in Ollama | `ollama run ryoari/openverifiablellm`, or build it yourself ([below](#run-the-model-in-ollama)) | any CPU |

`RUN` is a run directory (`chain.jsonl`, `recipe.json`, models, `ckpt-*.pt`). `PREP` is the prepared
data directory, `prepared/8de1d600…` in the
[release dataset](https://huggingface.co/datasets/AOSSIE/openverifiable-enwiki-20260901-20260918-r1-evidence).
On a CPU, set `OVL_DEVICE=cpu`.

`chat` rejects encoded input IDs outside the model's embedding vocabulary and generated text
IDs absent from the supplied tokenizer. Unused embedding entries are allowed; these checks do
not establish that the supplied tokenizer is the one used for training.
`run_full.sh` determines training completion from the last validated entry in `chain.jsonl`.
An incomplete record resumes from its last committed checkpoint even if `conversation-model.pt`
was already installed. A missing or empty record starts training normally; an invalid record
stops the script. A committed `final` entry skips training and continues through verification,
which rejects a missing released model rather than regenerating it.

`fork --at K` requires an existing, nonnegative boundary index in the source chain.
Out-of-range indices are rejected before creating the fork output directory.
When resolving article IDs to exclusion ranges, `fork` checks `wikipedia/documents.jsonl`
against its SHA-256 entry in the chain-committed `wikipedia/stream.json`. A missing index,
invalid hash entry or hash mismatch is rejected before the output directory is created.
Hashing and candidate collection share one binary pass. The complete index digest is checked
before the already-trained-page and missing-page checks, so unauthenticated candidates cannot
determine the fork's exclusions. The row-size bound matches pinned preparation revision `3f882ad`:
[`rows()`](https://github.com/AOSSIE-Org/OpenVerifiableLLM/blob/3f882ad9d57a0eeacb7c5db288af4242f8de5779/src/ovl_pipeline/data.py#L25-L30)
calls [`parse_json()`](https://github.com/AOSSIE-Org/OpenVerifiableLLM/blob/3f882ad9d57a0eeacb7c5db288af4242f8de5779/src/ovl_pipeline/canonical.py#L42-L44),
which limits the complete line, including its newline, to 16 MiB.

If a fork excludes every remaining Wikipedia document, resuming `train` still records a
`base` boundary and writes `base-model.pt` before conversation training. This boundary keeps
the fork's model, optimizer and control unchanged: no Wikipedia update is needed. Resuming
from the saved base continues to conversation training without writing another base boundary.
Replay also supports older forks whose next recorded boundary is the conversation transition
instead of a base; the recorded control and state digests must still match exactly.

`loo_eval.py --controls N` requires a positive count no larger than the eligible
control-document pool. Invalid counts fail before model loading; evaluation never
silently reduces the requested sample size.

`--control-scope post-fork` (the default) preserves the historical control pool: retained
documents wholly between the fork cursor and the smaller of the two base cursors, with
3,000–15,000 targets. `--control-scope same-segment` additionally restricts controls to the
original Wikipedia segment containing the removed document. Original segments use adjacent
committed Wikipedia cursors as half-open target intervals `[start, end)`; fork boundaries can
shift after exclusions and are not used. A document ending exactly at a boundary belongs to
the preceding segment, and one starting there belongs to the following segment.

Same-segment scope supports exactly one removed document wholly contained in one original
segment. It rejects spanning or multiple removed documents (including multiple documents in
one segment), ambiguous segment membership, and duplicate identities among the removed and
eligible control documents. Controls spanning a boundary are ineligible. Insufficient pools
fail without broadening the scope or reducing the requested count. Post-fork scope retains
its existing support for spanning and multiple removals. Both scopes preserve index order
and sample with `random.Random(1234)`; the JSON `control_scope` field identifies the policy.

Document loss remains a mean over that document's targets, and controls remain equally
weighted document means. A control-adjusted change compares the removed document's
fork-minus-original loss with the mean paired change for controls. Different control pools
can change this comparison; segment matching alone establishes neither statistical
superiority nor successful knowledge removal. These options do not establish any impact
on the published 3I/ATLAS result.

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
| [`stamp.py`](stamp.py) | RFC 3161 timestamps (FreeTSA and DigiCert) for each chain entry while training runs; `--check` verifies them. Both stop first if a line of `chain.jsonl` is not a chain entry or a link is broken, as `ovl.py verify` does. `OVL_TIMESTAMP=0` turns stamping off. `OVL_OPENSSL` points verification at a specific openssl binary; on macOS use Homebrew `openssl@3`, because the system LibreSSL cannot verify the DigiCert chain |
| [`check_release.sh`](check_release.sh) | The laptop check in one command: a CPU-only Python environment, the release without its checkpoints, the hash list, then `ovl.py verify` |
| [`verify_segment.sh`](verify_segment.sh) | Downloads the release's data, record and the needed checkpoints, then checks `K` random segments (or `SEGMENTS="7 8"`) |
| [`checker_pod.sh`](checker_pod.sh) | One-click check for a fresh RTX 5090 pod: fetches the release code at a pinned revision, runs `verify_segment.sh`, prints one result line to share |
| [`checker_template.md`](checker_template.md) | The description and start command of the public RunPod template |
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
