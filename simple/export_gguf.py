"""Export a released model to GGUF, the file format llama.cpp and Ollama load.

    python simple/export_gguf.py --run RUN --tokenizer PREP/tokenizer/tokenizer.json --out ovl-23m-chat-F32.gguf
    python simple/export_gguf.py ... --model base      # the Wikipedia-only model instead of the chat model

The model is a GPT-2-style transformer and the tokenizer a GPT-2-style byte-level BPE, so the file
uses llama.cpp's `gpt2` architecture and tokenizer. The five control tokens (pad, bos, eos, user,
assistant) take ids 0-4, exactly as in training, and the BPE vocabulary follows at id 5.
Weights are stored as float32, unchanged. Needs `pip install gguf`.

llama.cpp uses a tanh GELU approximation and different kernels, so its outputs can differ from
PyTorch's. Use `ovl.py verify --weights` to check an FP32 GGUF against the release record.
"""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import sys

import numpy as np
import torch

# Keep CLI help available even when the optional GGUF dependency is absent.
try:
    import gguf
except ModuleNotFoundError as exc:
    if exc.name != "gguf":
        raise
    gguf = None

CONTROLS = ["<|pad|>", "<|bos|>", "<|eos|>", "<|user|>", "<|assistant|>"]  # ids 0-4, see data.py
# The published v1.1.0 chat file predates the BOS prefix added in #478.
PUBLISHED_CHAT_SHA256 = "541d49c97b87cd4ed0acb90b4327535ee20b8c11c452e2583d460154e9d980de"
PUBLISHED_CHAT_TEMPLATE = (
    "{% for m in messages %}{% if m['role'] == 'user' %}<|user|>{{ m['content'] }}<|eos|>"
    "{% elif m['role'] == 'assistant' %}<|assistant|>{{ m['content'] }}<|eos|>{% endif %}{% endfor %}"
    "{% if add_generation_prompt %}<|assistant|>{% endif %}"
)
CHAT_TEMPLATE = "{{ bos_token }}" + PUBLISHED_CHAT_TEMPLATE


LAYER_MAP = (
    ("ln_1", "attn_norm"),
    ("attn.c_attn", "attn_qkv"),
    ("attn.c_proj", "attn_output"),
    ("ln_2", "ffn_norm"),
    ("mlp.0", "ffn_up"),
    ("mlp.3", "ffn_down"),
)


def tensor_pairs(layers):
    yield "token_embd.weight", "transformer.wte.weight"
    yield "position_embd.weight", "transformer.wpe.weight"
    for i in range(layers):
        p, b = f"transformer.h.{i}.", f"blk.{i}."
        for src, dst in LAYER_MAP:
            yield b + dst + ".weight", p + src + ".weight"
            yield b + dst + ".bias", p + src + ".bias"
    yield "output_norm.weight", "transformer.ln_f.weight"
    yield "output_norm.bias", "transformer.ln_f.bias"
    yield "output.weight", "lm_head.weight"


def tensors(sd, layers):
    for gguf_name, pt_name in tensor_pairs(layers):
        yield gguf_name, sd["transformer.wte.weight" if gguf_name == "output.weight" else pt_name]


RECIPE_FIELDS = ["vocab_size", "max_seq_len", "embed_dim", "num_layers", "num_heads"]


def source_tensor_names(layers):
    """The checkpoint tensors the export reads, in the order `tensors` reads them."""
    names = []
    for gguf_name, pt_name in tensor_pairs(layers):
        src = "transformer.wte.weight" if gguf_name == "output.weight" else pt_name
        if src not in names:
            names.append(src)
    return names


def same_file(a, b):
    """True if both paths name one file, also through a different spelling or a hard link."""
    if a.resolve() == b.resolve():
        return True
    try:
        return b.exists() and os.path.samefile(a, b)
    except OSError:
        return False


def read_json(path, what):
    if not path.is_file():
        sys.exit(f"{what} {path} not found")
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        sys.exit(f"{what} {path} is invalid: {exc}")


def gguf_to_pt_map(layers):
    """Reverse tensor-name mapping from GGUF gpt2 names back to TinyGPT state_dict keys."""
    return dict(tensor_pairs(layers))


def expected_pt_shapes(cfg):
    """Expected tensor shapes for every exported TinyGPT tensor in `cfg`."""
    vocab, ctx, dim, layers = cfg["vocab_size"], cfg["max_seq_len"], cfg["embed_dim"], cfg["num_layers"]
    shapes = {
        "transformer.wte.weight": (vocab, dim),
        "transformer.wpe.weight": (ctx, dim),
        "transformer.ln_f.weight": (dim,),
        "transformer.ln_f.bias": (dim,),
        "lm_head.weight": (vocab, dim),
    }
    for i in range(layers):
        p = f"transformer.h.{i}."
        shapes.update({
            p + "ln_1.weight": (dim,), p + "ln_1.bias": (dim,),
            p + "attn.c_attn.weight": (3 * dim, dim), p + "attn.c_attn.bias": (3 * dim,),
            p + "attn.c_proj.weight": (dim, dim), p + "attn.c_proj.bias": (dim,),
            p + "ln_2.weight": (dim,), p + "ln_2.bias": (dim,),
            p + "mlp.0.weight": (4 * dim, dim), p + "mlp.0.bias": (4 * dim,),
            p + "mlp.3.weight": (dim, 4 * dim), p + "mlp.3.bias": (dim,),
        })
    return shapes


def _read_field(reader, key, *, string_array=False):
    if key not in reader.fields:
        raise ValueError(f"missing GGUF metadata field {key}")
    field = reader.fields[key]
    # contents() can flatten nested arrays, so check the serialized type first.
    if string_array and field.types != [gguf.GGUFValueType.ARRAY, gguf.GGUFValueType.STRING]:
        raise ValueError(f"GGUF metadata {key} must be a STRING array")
    try:
        return field.contents()
    except Exception as exc:
        raise ValueError(f"invalid GGUF metadata field {key}: {exc}") from exc


def _read_tokenizer_json(path, vocab_size, *, tokenizer_sha256=None):
    try:
        contents = Path(path).read_bytes()
        if tokenizer_sha256 is not None and hashlib.sha256(contents).hexdigest() != tokenizer_sha256:
            raise ValueError(f"tokenizer {path} differs from the prepared streams' tokenizer_sha256")
        raw = json.loads(contents.decode("utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ValueError(f"invalid tokenizer {path}: {exc}") from exc
    tok = raw.get("model") if isinstance(raw, dict) else None
    if not isinstance(tok, dict) or not isinstance(tok.get("vocab"), dict) or not isinstance(tok.get("merges"), list):
        raise ValueError(f"tokenizer {path} must have model.vocab and model.merges")
    if not all(isinstance(t, str) and isinstance(i, int) and not isinstance(i, bool) for t, i in tok["vocab"].items()):
        raise ValueError(f"tokenizer {path}: model.vocab must map tokens to integer ids")
    vocab = sorted(tok["vocab"].items(), key=lambda kv: kv[1])
    if [i for _, i in vocab] != list(range(len(vocab))):
        raise ValueError(f"tokenizer {path}: tokenizer ids must be contiguous")
    if len(CONTROLS) + len(vocab) != vocab_size:
        raise ValueError(f"tokenizer {path}: vocabulary size differs from the recipe")
    merges = []
    for m in tok["merges"]:
        if isinstance(m, str):
            merges.append(m)
        elif isinstance(m, list) and len(m) == 2 and all(isinstance(x, str) for x in m):
            merges.append(" ".join(m))
        else:
            raise ValueError(f"tokenizer {path}: invalid merge entry {m!r}")
    return CONTROLS + [t for t, _ in vocab], merges


def _validate_gguf_metadata(reader, cfg):
    # We verify one complete file and never load or authenticate companion shards.
    for key in reader.fields:
        if key.startswith("split."):
            raise ValueError(f"single-file GGUF verification does not support split metadata: {key}")

    # Decoding loses integer signedness and float width. Check the GGUF type too.
    vt = gguf.GGUFValueType
    expected = {
        "general.architecture": (vt.STRING, "gpt2"),
        "general.file_type": (vt.UINT32, int(gguf.LlamaFileType.ALL_F32)),
        "gpt2.block_count": (vt.UINT32, cfg["num_layers"]),
        "gpt2.context_length": (vt.UINT32, cfg["max_seq_len"]),
        "gpt2.embedding_length": (vt.UINT32, cfg["embed_dim"]),
        "gpt2.feed_forward_length": (vt.UINT32, 4 * cfg["embed_dim"]),
        "gpt2.attention.head_count": (vt.UINT32, cfg["num_heads"]),
        "gpt2.attention.layer_norm_epsilon": (vt.FLOAT32, float(np.float32(1e-5))),
        "tokenizer.ggml.model": (vt.STRING, "gpt2"),
        "tokenizer.ggml.pre": (vt.STRING, "gpt-2"),
        "tokenizer.ggml.padding_token_id": (vt.UINT32, 0),
        "tokenizer.ggml.bos_token_id": (vt.UINT32, 1),
        "tokenizer.ggml.eos_token_id": (vt.UINT32, 2),
    }
    for key, (want_type, want) in expected.items():
        got = _read_field(reader, key)
        types = reader.fields[key].types
        if types != [want_type]:
            actual = "/".join(t.name for t in types)
            raise ValueError(f"GGUF metadata {key} has type {actual}, expected {want_type.name}")
        if type(got) is not type(want) or got != want:
            raise ValueError(f"GGUF metadata {key} is {got!r}, expected {want!r}")
    add_bos = _read_field(reader, "tokenizer.ggml.add_bos_token")
    if not isinstance(add_bos, bool):
        raise ValueError(f"GGUF metadata tokenizer.ggml.add_bos_token must be bool, got {add_bos!r}")
    tokens = _read_field(reader, "tokenizer.ggml.tokens", string_array=True)
    if not isinstance(tokens, list) or len(tokens) != cfg["vocab_size"] or tokens[:len(CONTROLS)] != CONTROLS:
        raise ValueError("GGUF metadata tokenizer.ggml.tokens does not match model vocabulary size and control tokens")
    token_types = _read_field(reader, "tokenizer.ggml.token_type")
    # FLOAT32 values like 3.0 compare equal to integers but are invalid for llama.cpp.
    if reader.fields["tokenizer.ggml.token_type"].types != [vt.ARRAY, vt.INT32]:
        raise ValueError("GGUF metadata tokenizer.ggml.token_type must be an INT32 array")
    want_types = [int(gguf.TokenType.CONTROL)] * len(CONTROLS) + [int(gguf.TokenType.NORMAL)] * (cfg["vocab_size"] - len(CONTROLS))
    if token_types != want_types:
        raise ValueError("GGUF metadata tokenizer.ggml.token_type does not match expected control/normal layout")
    chat_template = _read_field(reader, "tokenizer.chat_template") if "tokenizer.chat_template" in reader.fields else None
    if chat_template is not None and not isinstance(chat_template, str):
        raise ValueError("GGUF metadata tokenizer.chat_template must be a string")
    merges = _read_field(reader, "tokenizer.ggml.merges", string_array=True)
    if not isinstance(merges, list) or not all(isinstance(m, str) for m in merges):
        raise ValueError("GGUF metadata tokenizer.ggml.merges must be a list of strings")
    # Rebuilds may change the text labels. Other general.* fields can affect sampling.
    labels = {"general.name", "general.description"}
    for key in labels:
        if key in reader.fields and not isinstance(_read_field(reader, key), str):
            raise ValueError(f"GGUF metadata {key} must be a string")
    allowed_keys = set(expected) | labels | {
        "tokenizer.ggml.add_bos_token",
        "tokenizer.ggml.tokens",
        "tokenizer.ggml.token_type",
        "tokenizer.ggml.merges",
        "tokenizer.chat_template",
    }
    extra_runtime = sorted(
        k for k in reader.fields
        if k.startswith(("general.", "gpt2.", "tokenizer.")) and k not in allowed_keys
    )
    if extra_runtime:
        raise ValueError(f"unexpected GGUF runtime/tokenizer metadata key(s): {', '.join(extra_runtime[:5])}")
    return {"add_bos_token": add_bos, "chat_template": chat_template, "tokens": tokens, "merges": merges}


def validate_gguf_release_kind(metadata, kind):
    """Check the release-specific settings and report where GGUF supplies BOS."""
    if kind == "base":
        if metadata["add_bos_token"] is not True:
            raise ValueError("base GGUF must have tokenizer.ggml.add_bos_token=True")
        if metadata["chat_template"] is not None:
            raise ValueError("base GGUF must not carry a tokenizer.chat_template")
        return "automatic"
    if kind != "final":
        raise ValueError(f"unexpected GGUF release kind {kind!r}")
    if metadata["add_bos_token"] is not False:
        raise ValueError("conversation GGUF must have tokenizer.ggml.add_bos_token=False")
    if metadata["chat_template"] == CHAT_TEMPLATE:
        return "template"
    if metadata["published_chat"]:
        return "none"
    raise ValueError("conversation GGUF tokenizer.chat_template differs from the training chat format")


def load_gguf(path, cfg, tokenizer_path=None, *, tokenizer_sha256=None):
    """Read an FP32 GGUF, validate tensors and metadata, and reconstruct TinyGPT state_dict."""
    if gguf is None:
        raise ValueError("verifying GGUF files requires the gguf package; run `pip install gguf`")
    try:
        reader = gguf.GGUFReader(str(path))
    except Exception as exc:
        raise ValueError(f"cannot read GGUF file: {exc}") from exc
    try:
        metadata = _validate_gguf_metadata(reader, cfg)
        if tokenizer_path is not None:
            want_tokens, want_merges = _read_tokenizer_json(
                tokenizer_path, cfg["vocab_size"], tokenizer_sha256=tokenizer_sha256)
            if metadata["tokens"] != want_tokens:
                raise ValueError("GGUF embedded vocabulary differs from tokenizer.json")
            if metadata["merges"] != want_merges:
                raise ValueError("GGUF embedded BPE merges differ from tokenizer.json")
        name_map = gguf_to_pt_map(cfg["num_layers"])
        shapes = expected_pt_shapes(cfg)
        sd = {}
        seen = set()
        for t in reader.tensors:
            if t.name in seen:
                raise ValueError(f"duplicate GGUF tensor {t.name!r}")
            if t.name not in name_map:
                raise ValueError(f"unexpected GGUF tensor {t.name!r}")
            seen.add(t.name)
            if t.tensor_type != gguf.GGMLQuantizationType.F32:
                raise ValueError(f"unsupported GGUF tensor type {t.tensor_type.name} for {t.name} (only F32 is verifiable)")
            pt_name = name_map[t.name]
            want_shape = shapes[pt_name]
            got_shape = tuple(int(d) for d in reversed(t.shape))
            if got_shape != want_shape or t.data.size != math.prod(want_shape):
                raise ValueError(f"GGUF tensor {t.name} has shape {got_shape} (size {t.data.size}), expected {want_shape}")
            arr = np.array(t.data, dtype=np.float32, copy=True).reshape(want_shape)
            sd[pt_name] = torch.from_numpy(arr)
        missing = sorted(set(shapes) - set(sd))
        if missing:
            raise ValueError(f"missing GGUF tensor(s): {', '.join(missing[:5])}")
        if not torch.equal(sd["transformer.wte.weight"], sd["lm_head.weight"]):
            raise ValueError("GGUF output.weight differs from tied token_embd.weight")
        max_seq = cfg["max_seq_len"]
        mask = torch.tril(torch.ones(max_seq, max_seq, dtype=torch.float32)).view(1, 1, max_seq, max_seq)
        for i in range(cfg["num_layers"]):
            sd[f"transformer.h.{i}.attn.bias"] = mask.clone()
        # Only the exact published file may omit BOS. Hash the same mapping we read,
        # and only for the old template, so a stripped current export cannot pass.
        published_chat = (metadata["chat_template"] == PUBLISHED_CHAT_TEMPLATE
                          and hashlib.sha256(reader.data).hexdigest() == PUBLISHED_CHAT_SHA256)
        return sd, {"add_bos_token": metadata["add_bos_token"], "chat_template": metadata["chat_template"],
                    "published_chat": published_chat}
    finally:
        del reader


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--run", required=True, help="run directory with recipe.json and the *-model.pt files")
    p.add_argument("--tokenizer", required=True, help="tokenizer JSON file (PREP/tokenizer/tokenizer.json)")
    p.add_argument("--model", default="conversation", choices=["conversation", "base"],
                   help="model to export (default: conversation)")
    p.add_argument("--out", required=True, help="destination .gguf file")
    a = p.parse_args()
    if gguf is None:
        p.error("exporting GGUF files requires the gguf package; run `pip install gguf`")

    run, out = Path(a.run), Path(a.out)
    recipe_path = run / "recipe.json"
    weights = run / f"{a.model}-model.pt"
    tok_path = Path(a.tokenizer)
    for protected, label in [(recipe_path, "the recipe"), (weights, "the source checkpoint"), (tok_path, "the tokenizer")]:
        if protected.is_file() and same_file(protected, out):
            p.error(f"--out must not overwrite {label}")

    # Everything is checked before anything is written.
    cfg = read_json(recipe_path, "recipe")
    cfg = cfg.get("model") if isinstance(cfg, dict) else None
    if not isinstance(cfg, dict):
        sys.exit(f"recipe {recipe_path} has no model section")
    for field in RECIPE_FIELDS:
        value = cfg.get(field)
        if not isinstance(value, int) or isinstance(value, bool) or value <= 0:
            sys.exit(f"recipe {recipe_path}: model.{field} must be a positive integer, got {value!r}")

    if not weights.is_file():
        sys.exit(f"source checkpoint {weights} not found")
    try:
        sd = torch.load(weights, map_location="cpu", weights_only=True)
    except Exception as exc:  # torch raises many types for a damaged file
        sys.exit(f"source checkpoint {weights} is invalid: {exc}")
    if not isinstance(sd, dict):
        sys.exit(f"source checkpoint {weights} is not a state dict")
    missing = [n for n in source_tensor_names(cfg["num_layers"]) if not isinstance(sd.get(n), torch.Tensor)]
    if missing:
        shown = ", ".join(missing[:5]) + (f" and {len(missing) - 5} more" if len(missing) > 5 else "")
        sys.exit(f"source checkpoint {weights} is missing tensors: {shown}")

    tok = read_json(tok_path, "tokenizer")
    tok = tok.get("model") if isinstance(tok, dict) else None
    if not isinstance(tok, dict) or not isinstance(tok.get("vocab"), dict) or not isinstance(tok.get("merges"), list):
        sys.exit(f"tokenizer {tok_path} must have model.vocab and model.merges")
    if not all(isinstance(t, str) and isinstance(i, int) and not isinstance(i, bool) for t, i in tok["vocab"].items()):
        sys.exit(f"tokenizer {tok_path}: model.vocab must map tokens to integer ids")

    vocab = sorted(tok["vocab"].items(), key=lambda kv: kv[1])
    if [i for _, i in vocab] != list(range(len(vocab))):
        sys.exit("tokenizer ids must be contiguous")
    if len(CONTROLS) + len(vocab) != cfg["vocab_size"]:
        sys.exit("vocabulary size differs from the recipe")
    merges = []
    for m in tok["merges"]:
        if isinstance(m, str):
            merges.append(m)
        elif isinstance(m, list) and len(m) == 2 and all(isinstance(x, str) for x in m):
            merges.append(" ".join(m))
        else:
            sys.exit(f"tokenizer {tok_path}: invalid merge {m!r}")

    # Written beside the target and renamed only once complete, so a failure halfway
    # never leaves a broken .gguf where a good one is expected.
    tmp = out.with_name(f".{out.name}.{os.getpid()}.tmp")
    try:
        write(a, cfg, sd, vocab, merges, weights, tmp)
        reader = gguf.GGUFReader(tmp)
        written = len(reader.tensors)
        del reader  # releases its memory map before the rename
        expected = 2 + 12 * cfg["num_layers"] + 3
        if written != expected:
            raise ValueError(f"wrote {written} tensors, expected {expected}")
        os.replace(tmp, out)
    except Exception as exc:
        tmp.unlink(missing_ok=True)
        sys.exit(f"could not write {out}: {exc}")
    print(f"wrote {out}")


def write(a, cfg, sd, vocab, merges, weights, path):
    w = gguf.GGUFWriter(path, "gpt2")
    # Closed even when writing fails, so the file is released and can be removed.
    try:
        w.add_name(f"OpenVerifiableLLM 23M {a.model}")
        w.add_description(f"Exported from {weights.name} (sha256 {hashlib.sha256(weights.read_bytes()).hexdigest()})")
        w.add_context_length(cfg["max_seq_len"])
        w.add_embedding_length(cfg["embed_dim"])
        w.add_feed_forward_length(4 * cfg["embed_dim"])
        w.add_block_count(cfg["num_layers"])
        w.add_head_count(cfg["num_heads"])
        w.add_layer_norm_eps(1e-5)
        w.add_file_type(gguf.LlamaFileType.ALL_F32)

        w.add_tokenizer_model("gpt2")
        w.add_tokenizer_pre("gpt-2")
        w.add_token_list(CONTROLS + [t for t, _ in vocab])
        w.add_token_types([gguf.TokenType.CONTROL] * len(CONTROLS) + [gguf.TokenType.NORMAL] * len(vocab))
        w.add_token_merges(merges)
        w.add_pad_token_id(0)
        w.add_bos_token_id(1)
        w.add_eos_token_id(2)
        w.add_add_bos_token(a.model == "base")
        if a.model == "conversation":
            w.add_chat_template(CHAT_TEMPLATE)

        for name, t in tensors(sd, cfg["num_layers"]):
            w.add_tensor(name, t.float().contiguous().numpy().astype(np.float32))
        w.write_header_to_file()
        w.write_kv_data_to_file()
        w.write_tensors_to_file()
    finally:
        w.close()


if __name__ == "__main__":
    main()
