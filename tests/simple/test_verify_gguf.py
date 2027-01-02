"""CPU-only verification tests for FP32 GGUF files and extensionless Ollama blobs."""
import argparse
import contextlib
import hashlib
import importlib.util
import io
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path
from unittest import mock

import numpy as np
import pytest
import torch

gguf = pytest.importorskip("gguf")
os.environ["OVL_DEVICE"] = "cpu"
os.environ["OVL_TIMESTAMP"] = "0"

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "simple")]
import export_gguf  # noqa: E402
from model import TinyGPT  # noqa: E402

_spec = importlib.util.spec_from_file_location("ovl_simple_gguf_verify", ROOT / "simple" / "ovl.py")
ovl = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(ovl)

CFG = {"attn_impl": "manual", "dropout": 0, "embed_dim": 16, "max_seq_len": 8,
       "num_heads": 2, "num_layers": 2, "vocab_size": 9}
TOK = {"pre_tokenizer": {"type": "ByteLevel", "add_prefix_space": False, "trim_offsets": True, "use_regex": True},
       "model": {"type": "BPE", "vocab": {"a": 0, "b": 1, "ab": 2, "Ġa": 3}, "merges": [["a", "b"]]}}


@pytest.fixture(autouse=True)
def use_tiny_recipe(monkeypatch):
    monkeypatch.setattr(ovl, "RECIPE", {**ovl.RECIPE, "model": CFG})


def link(entry):
    return hashlib.sha256(json.dumps(entry, sort_keys=True).encode()).hexdigest()


def write_chain(run, chain):
    for i, entry in enumerate(chain):
        entry["previous"] = link(chain[i - 1]) if i else None
    (run / "chain.jsonl").write_text("".join(json.dumps(e, sort_keys=True) + "\n" for e in chain), encoding="utf-8")


def make_run(tmp_path):
    torch.manual_seed(0)
    base = TinyGPT(**CFG)
    base.lm_head.weight = base.transformer["wte"].weight
    base_sd = {k: v.detach().clone() for k, v in base.state_dict().items()}

    torch.manual_seed(1)
    conv = TinyGPT(**CFG)
    conv.lm_head.weight = conv.transformer["wte"].weight
    conv_sd = {k: v.detach().clone() for k, v in conv.state_dict().items()}

    torch.save(base_sd, tmp_path / "base-model.pt")
    torch.save(conv_sd, tmp_path / "conversation-model.pt")
    recipe = json.dumps(ovl.RECIPE, sort_keys=True).encode()
    (tmp_path / "recipe.json").write_bytes(recipe)
    (tmp_path / "tokenizer.json").write_text(json.dumps(TOK), encoding="utf-8")

    # Include transition repeating base_sd's digest, matching the published run layout.
    entries = [("initial", base_sd), ("progress", base_sd), ("base", base_sd),
               ("transition", base_sd), ("final", conv_sd)]
    chain = []
    for i, (kind, sd) in enumerate(entries):
        chain.append({"index": i, "kind": kind, "control": {"global_step": i},
                      "state": f"{i:064x}", "model": ovl.model_digest(sd)})
    chain[0]["recipe"] = hashlib.sha256(recipe).hexdigest()
    write_chain(tmp_path, chain)
    return base_sd, conv_sd, chain


def write_prep(data, tokenizer, manifest):
    raw = json.dumps(manifest).encode()
    for phase in ("wikipedia", "conversation"):
        (data / phase).mkdir(parents=True)
        (data / phase / "stream.json").write_bytes(raw)
    (data / "tokenizer").mkdir()
    shutil.copyfile(tokenizer, data / "tokenizer" / "tokenizer.json")
    return {p: hashlib.sha256(raw).hexdigest() for p in ("wikipedia", "conversation")}


def prepare_data(run, chain, manifest):
    data = run / "prep"
    chain[0]["data"] = write_prep(data, run / "tokenizer.json", manifest)
    write_chain(run, chain)
    return data


def write_custom_gguf(out_path, sd, *, model_kind="conversation", cfg=CFG, tok=TOK,
                      arch="gpt2", file_type=gguf.LlamaFileType.ALL_F32, eps=1e-5,
                      add_bos=None, chat_template=None, skip_tensors=(), extra_tensors=(),
                      extra_kv=(), tensor_overrides=None, name="OpenVerifiableLLM test", desc="test"):
    vocab = sorted(tok["model"]["vocab"].items(), key=lambda kv: kv[1])
    merges = [m if isinstance(m, str) else " ".join(m) for m in tok["model"]["merges"]]
    w = gguf.GGUFWriter(str(out_path), arch)
    try:
        w.add_name(name)
        w.add_description(desc)
        w.add_context_length(cfg["max_seq_len"])
        w.add_embedding_length(cfg["embed_dim"])
        w.add_feed_forward_length(4 * cfg["embed_dim"])
        w.add_block_count(cfg["num_layers"])
        w.add_head_count(cfg["num_heads"])
        w.add_layer_norm_eps(eps)
        w.add_file_type(file_type)
        w.add_tokenizer_model("gpt2")
        w.add_tokenizer_pre("gpt-2")
        w.add_token_list(export_gguf.CONTROLS + [t for t, _ in vocab])
        w.add_token_types([gguf.TokenType.CONTROL] * len(export_gguf.CONTROLS) + [gguf.TokenType.NORMAL] * len(vocab))
        w.add_token_merges(merges)
        w.add_pad_token_id(0)
        w.add_bos_token_id(1)
        w.add_eos_token_id(2)
        w.add_add_bos_token((model_kind == "base") if add_bos is None else add_bos)
        tmpl = (export_gguf.CHAT_TEMPLATE if model_kind == "conversation" else None) if chat_template is None else chat_template
        if tmpl:
            w.add_chat_template(tmpl)
        for key, val in extra_kv:
            if isinstance(val, bool):
                w.add_bool(key, val)
            elif key in ("split.count", "split.no"):
                w.add_uint16(key, val)
            elif key in ("split.tensors.count", "general.sampling.top_k"):
                w.add_int32(key, val)
            else:
                w.add_float32(key, val)

        overrides = tensor_overrides or {}
        for tname, tensor in export_gguf.tensors(sd, cfg["num_layers"]):
            if tname in skip_tensors:
                continue
            arr = overrides[tname] if tname in overrides else tensor.float().contiguous().numpy().astype(np.float32)
            w.add_tensor(tname, arr)
        for tname, arr in extra_tensors:
            w.add_tensor(tname, arr)
        w.write_header_to_file()
        w.write_kv_data_to_file()
        w.write_tensors_to_file()
    finally:
        w.close()
    return out_path


def run_verify(run, weights, *, tokenizer=None, data=None, tokenizer_data=None):
    a = argparse.Namespace(run=str(run), data=str(data) if data is not None else None, weights=str(weights),
                           tokenizer=str(tokenizer) if tokenizer is not None else None,
                           tokenizer_data=str(tokenizer_data) if tokenizer_data is not None else None,
                           segment=None, random=0, all=False, anchor=None, no_anchor=True, no_timestamps=True)
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        ovl.cmd_verify(a)
    record = json.loads((Path(run) / "local-verifications.jsonl").read_text(encoding="utf-8").splitlines()[-1])
    return out.getvalue(), record


def export_cli(run, model_kind="conversation", out_name="model.gguf"):
    out = run / out_name
    # Keep the export inputs separate from manifests that verification tests may deliberately change.
    prep = run / "export-prep"
    tokenizer = run / "tokenizer.json"
    write_prep(prep, tokenizer, {"tokenizer_sha256": hashlib.sha256(tokenizer.read_bytes()).hexdigest()})
    subprocess.run([sys.executable, str(ROOT / "simple" / "export_gguf.py"),
                    "--run", str(run), "--tokenizer", str(prep / "tokenizer" / "tokenizer.json"),
                    "--model", model_kind, "--out", str(out)], check=True)
    return out


def test_verify_conversation_gguf_with_tokenizer_reports_reference_match(tmp_path):
    make_run(tmp_path)
    gguf_path = export_cli(tmp_path, "conversation", "ovl-chat.gguf")
    with mock.patch.object(ovl, "model_digest", wraps=ovl.model_digest) as digest:
        out, rec = run_verify(tmp_path, gguf_path, tokenizer=tmp_path / "tokenizer.json")
    digest.assert_called_once()
    assert "MATCH chain entry 4" in out
    assert "match the supplied reference" in out
    assert rec["result"] == "PASS"
    assert rec["checks"][0]["format"] == "gguf"
    assert rec["checks"][0]["metadata_verified"] is True
    assert rec["checks"][0]["tokenizer_matches_reference"] is True
    assert rec["checks"][0]["tokenizer_verified"] is False


@pytest.mark.parametrize("kind,entry,bos_source", [("base", 2, "automatic"), ("conversation", 4, "template")])
def test_export_verify_round_trip(tmp_path, kind, entry, bos_source):
    _, _, chain = make_run(tmp_path)
    digest = hashlib.sha256((tmp_path / "tokenizer.json").read_bytes()).hexdigest()
    prep = prepare_data(tmp_path, chain, {"tokenizer_sha256": digest})
    anchor = {"chain_entries": len(chain), "chain_head_sha256": link(chain[-1])}
    (tmp_path / "anchor.json").write_text(json.dumps(anchor), encoding="utf-8")
    path = export_cli(tmp_path, kind)
    fields = gguf.GGUFReader(str(path)).fields
    assert {k for k in fields if k.startswith("general.")} == {
        "general.architecture", "general.file_type", "general.name", "general.description",
    }
    assert fields["tokenizer.ggml.add_bos_token"].contents() is (kind == "base")
    if kind == "base":
        assert "tokenizer.chat_template" not in fields
    else:
        template = fields["tokenizer.chat_template"].contents()
        assert template.startswith("{{ bos_token }}")
        assert template.count("bos_token") == 1

    subprocess.run([sys.executable, str(ROOT / "simple" / "ovl.py"), "verify", "--run", str(tmp_path),
                    "--weights", str(path), "--tokenizer-data", str(prep), "--no-timestamps"], check=True)
    report = json.loads((tmp_path / "local-verifications.jsonl").read_text(encoding="utf-8"))
    assert report["result"] == "PASS"
    anchor_check, weights = report["checks"]
    assert anchor_check["match"] is True
    assert weights["match"] is True
    assert weights["chain_entry"] == entry  # the transition repeats the base digest
    assert weights["shapes_checked"] is True  # the CLI uses this run's tiny recipe, not its built-in RECIPE
    assert weights["metadata_verified"] is True
    assert weights["bos_source"] == bos_source
    assert weights["tokenizer_matches_reference"] is True
    assert weights["tokenizer_verified"] is True


def test_verify_extensionless_ollama_blob_passes(tmp_path):
    make_run(tmp_path)
    gguf_path = export_cli(tmp_path, "conversation", "ovl-chat.gguf")
    blob_path = tmp_path / "sha256-541d49c97b87cd4ed0acb90b4327535ee20b8c11c452e2583d460154e9d980de"
    shutil.copyfile(gguf_path, blob_path)
    out, rec = run_verify(tmp_path, blob_path, tokenizer=tmp_path / "tokenizer.json")
    assert "MATCH chain entry 4" in out
    assert rec["result"] == "PASS"


def test_verify_gguf_without_tokenizer_warns_and_records_partial_flag(tmp_path):
    make_run(tmp_path)
    gguf_path = export_cli(tmp_path, "conversation", "ovl-chat.gguf")
    out, rec = run_verify(tmp_path, gguf_path)
    assert "MATCH chain entry 4" in out
    assert "WARNING: GGUF tokenizer vocabulary and merges were not verified" in out
    assert rec["checks"][0]["metadata_verified"] is True
    assert rec["checks"][0]["tokenizer_matches_reference"] is False
    assert rec["checks"][0]["tokenizer_verified"] is False


def test_cli_empty_tokenizer_data_fails_after_omission_passes(tmp_path):
    _, conv_sd, _ = make_run(tmp_path)
    path = write_custom_gguf(tmp_path / "model.gguf", conv_sd)
    cmd = [sys.executable, str(ROOT / "simple" / "ovl.py"), "verify", "--run", str(tmp_path),
           "--weights", str(path), "--no-anchor"]
    omitted = subprocess.run(cmd, capture_output=True, text=True, check=True)
    assert "verify PASS" in omitted.stdout
    assert "were not verified" in omitted.stdout

    empty = subprocess.run([*cmd, "--tokenizer-data", ""], capture_output=True, text=True)
    assert empty.returncode != 0
    assert "--tokenizer-data requires a non-empty path" in empty.stderr
    assert "verify PASS" not in empty.stdout
    passed, failed = map(json.loads, (tmp_path / "local-verifications.jsonl").read_text().splitlines())
    assert passed["result"] == "PASS"
    assert passed["checks"][0]["tokenizer_verified"] is False
    assert failed["result"] == "FAIL"
    (check,) = failed["checks"]
    assert check["match"] is False
    assert check["error"] in empty.stderr


@pytest.mark.parametrize("option", ["tokenizer", "tokenizer_data", "data"])
def test_empty_path_cannot_fall_back_to_other_inputs(tmp_path, option):
    _, conv_sd, chain = make_run(tmp_path)
    path = write_custom_gguf(tmp_path / "blob", conv_sd)
    tokenizer = tmp_path / "tokenizer.json"
    prep = prepare_data(tmp_path, chain, {"tokenizer_sha256": hashlib.sha256(tokenizer.read_bytes()).hexdigest()})
    inputs = {"tokenizer": tokenizer, "tokenizer_data": prep, "data": prep}
    inputs[option] = ""
    with mock.patch.object(ovl, "check_anchor") as anchor:
        with pytest.raises(SystemExit, match=f"--{option.replace('_', '-')} requires a non-empty path"):
            run_verify(tmp_path, path, **inputs)
    anchor.assert_not_called()


@pytest.mark.parametrize("option", ["data", "tokenizer_data"])
def test_verify_gguf_authenticates_tokenizer_from_stream_manifests(tmp_path, option):
    _, _, chain = make_run(tmp_path)
    gguf_path = export_cli(tmp_path, "conversation", "ovl-chat.gguf")
    tok_bytes = (tmp_path / "tokenizer.json").read_bytes()
    if option == "data":
        model, opt = ovl.fresh()
        chain[0].update(control=ovl.initial_control(), model=ovl.model_digest(model.state_dict()),
                        state=ovl.state_digest(model, opt))
    data = prepare_data(tmp_path, chain, {"tokenizer_sha256": hashlib.sha256(tok_bytes).hexdigest()})
    out, rec = run_verify(tmp_path, gguf_path, **{option: data})
    assert "match the tokenizer committed by the stream manifests" in out
    assert any("initialization" in c for c in rec["checks"]) == (option == "data")
    assert rec["result"] == "PASS"
    assert rec["checks"][0]["tokenizer_matches_reference"] is True
    assert rec["checks"][0]["tokenizer_verified"] is True


def test_tokenizer_manifests_cannot_replace_replay_data(tmp_path):
    _, conv_sd, chain = make_run(tmp_path)
    path = write_custom_gguf(tmp_path / "model.gguf", conv_sd)
    digest = hashlib.sha256((tmp_path / "tokenizer.json").read_bytes()).hexdigest()
    data = prepare_data(tmp_path, chain, {"tokenizer_sha256": digest})
    args = argparse.Namespace(run=str(tmp_path), weights=str(path), tokenizer_data=str(data),
                              data=None, segment=[0], random=None, all=False, anchor=None,
                              no_anchor=True, no_timestamps=True)
    with pytest.raises(SystemExit, match="need --data"):
        ovl.cmd_verify(args)
    report = json.loads((tmp_path / "local-verifications.jsonl").read_text())
    assert report["result"] == "FAIL"
    assert report["checks"] == []


@pytest.mark.parametrize("phase", ["wikipedia", "conversation"])
@pytest.mark.parametrize("option", ["data", "tokenizer_data"])
def test_changed_stream_manifest_fails(tmp_path, phase, option):
    _, conv_sd, chain = make_run(tmp_path)
    path = write_custom_gguf(tmp_path / "model.gguf", conv_sd)
    digest = hashlib.sha256((tmp_path / "tokenizer.json").read_bytes()).hexdigest()
    data = prepare_data(tmp_path, chain, {"tokenizer_sha256": digest})
    manifest = data / phase / "stream.json"
    manifest.write_bytes(manifest.read_bytes() + b" ")
    with pytest.raises(SystemExit, match="prepared data differs"):
        run_verify(tmp_path, path, **{option: data})
    report = json.loads((tmp_path / "local-verifications.jsonl").read_text())
    assert report["result"] == "FAIL"
    assert "prepared data differs" in report["checks"][-1]["error"]


def test_rebuilt_gguf_with_different_description_and_name_still_passes(tmp_path):
    _, conv_sd, _ = make_run(tmp_path)
    a = write_custom_gguf(tmp_path / "a.gguf", conv_sd, name="Build A", desc="first build")
    b = write_custom_gguf(tmp_path / "b.gguf", conv_sd, name="Build B", desc="rebuilt copy with different metadata")
    assert hashlib.sha256(a.read_bytes()).hexdigest() != hashlib.sha256(b.read_bytes()).hexdigest()
    out, rec = run_verify(tmp_path, b, tokenizer=tmp_path / "tokenizer.json")
    assert "MATCH chain entry 4" in out
    assert rec["result"] == "PASS"


@pytest.mark.parametrize("label", ["name", "description"])
def test_descriptive_metadata_must_be_text(tmp_path, monkeypatch, label):
    _, conv_sd, _ = make_run(tmp_path)
    key = f"general.{label}"
    monkeypatch.setattr(gguf.GGUFWriter, f"add_{label}", lambda writer, value: writer.add_uint32(key, 1))
    path = write_custom_gguf(tmp_path / "invalid-label.gguf", conv_sd)
    with pytest.raises(SystemExit, match=f"{key} must be a string"):
        run_verify(tmp_path, path)


def test_modified_weight_fails(tmp_path):
    _, conv_sd, _ = make_run(tmp_path)
    tampered = {k: v.clone() for k, v in conv_sd.items()}
    tampered["transformer.wte.weight"][0, 0] += 1e-6
    gguf_path = write_custom_gguf(tmp_path / "tampered.gguf", tampered)
    with pytest.raises(SystemExit):
        run_verify(tmp_path, gguf_path, tokenizer=tmp_path / "tokenizer.json")
    rec = json.loads((tmp_path / "local-verifications.jsonl").read_text().splitlines()[-1])
    assert rec["result"] == "FAIL"
    assert rec["checks"][0]["match"] is False
    assert rec["checks"][0]["metadata_verified"] is False


@pytest.mark.parametrize("method,key", [
    ("add_file_type", "general.file_type"),
    ("add_block_count", "gpt2.block_count"),
    ("add_context_length", "gpt2.context_length"),
    ("add_embedding_length", "gpt2.embedding_length"),
    ("add_feed_forward_length", "gpt2.feed_forward_length"),
    ("add_head_count", "gpt2.attention.head_count"),
    ("add_pad_token_id", "tokenizer.ggml.padding_token_id"),
    ("add_bos_token_id", "tokenizer.ggml.bos_token_id"),
    ("add_eos_token_id", "tokenizer.ggml.eos_token_id"),
])
def test_signed_metadata_rejected_even_when_values_match(tmp_path, monkeypatch, method, key):
    _, conv_sd, _ = make_run(tmp_path)
    monkeypatch.setattr(gguf.GGUFWriter, method, lambda writer, value: writer.add_int32(key, value))
    path = write_custom_gguf(tmp_path / "signed.gguf", conv_sd)
    with pytest.raises(SystemExit, match="UINT32") as exc:
        run_verify(tmp_path, path, tokenizer=tmp_path / "tokenizer.json")
    assert key in str(exc.value)


def test_float64_epsilon_rejected_even_when_value_matches(tmp_path, monkeypatch):
    _, conv_sd, _ = make_run(tmp_path)
    key = "gpt2.attention.layer_norm_epsilon"
    # Round first so only the storage type differs from the exported FLOAT32.
    monkeypatch.setattr(gguf.GGUFWriter, "add_layer_norm_eps",
                        lambda writer, value: writer.add_float64(key, float(np.float32(value))))
    path = write_custom_gguf(tmp_path / "float64.gguf", conv_sd)
    with pytest.raises(SystemExit, match="layer_norm_epsilon.*FLOAT32"):
        run_verify(tmp_path, path, tokenizer=tmp_path / "tokenizer.json")


def test_float_token_types_rejected_even_when_values_match(tmp_path, monkeypatch):
    _, conv_sd, _ = make_run(tmp_path)
    monkeypatch.setattr(gguf.GGUFWriter, "add_token_types",
                        lambda writer, values: writer.add_array("tokenizer.ggml.token_type", list(map(float, values))))
    path = write_custom_gguf(tmp_path / "float-types.gguf", conv_sd)
    with pytest.raises(SystemExit, match=r"token_type must be an INT32 array"):
        run_verify(tmp_path, path, tokenizer=tmp_path / "tokenizer.json")


@pytest.mark.parametrize("method,field", [("add_token_list", "tokens"), ("add_token_merges", "merges")])
def test_nested_string_arrays_rejected_even_when_values_match(tmp_path, monkeypatch, method, field):
    _, conv_sd, _ = make_run(tmp_path)
    key = f"tokenizer.ggml.{field}"
    monkeypatch.setattr(gguf.GGUFWriter, method, lambda writer, values: writer.add_array(key, [values]))
    path = write_custom_gguf(tmp_path / "nested.gguf", conv_sd)
    with pytest.raises(SystemExit, match=f"{field} must be a STRING array"):
        run_verify(tmp_path, path, tokenizer=tmp_path / "tokenizer.json")


@pytest.mark.parametrize("failure,pattern", [
    ("load", "cannot read GGUF file"),
    ("release", "add_bos_token=False"),
    ("recipe", "differs from the recipe"),
    ("tokenizer", "tokenizer .* not found"),
])
def test_gguf_rejection_appends_one_failure_after_pass(tmp_path, failure, pattern):
    _, conv_sd, chain = make_run(tmp_path)
    anchor = {"chain_entries": len(chain), "chain_head_sha256": link(chain[-1])}
    (tmp_path / "anchor.json").write_text(json.dumps(anchor))
    path = write_custom_gguf(tmp_path / "model.gguf", conv_sd)
    tokenizer = tmp_path / "tokenizer.json"
    _, passed = run_verify(tmp_path, path, tokenizer=tokenizer)
    if failure == "load":
        path.write_bytes(b"invalid")
    elif failure == "release":
        write_custom_gguf(path, conv_sd, add_bos=True)
    elif failure == "recipe":
        (tmp_path / "recipe.json").write_text(json.dumps({"model": {**CFG, "num_layers": 3}}))
    else:
        tokenizer.unlink()
    with pytest.raises(SystemExit, match=pattern) as exc:
        run_verify(tmp_path, path, tokenizer=tokenizer)
    first, last = map(json.loads, (tmp_path / "local-verifications.jsonl").read_text().splitlines())
    assert first == passed and first["result"] == "PASS"
    assert last["result"] == "FAIL"
    assert last["chain_head"] == chain[-1]["state"]
    checked_anchor, rejected = last["checks"]
    assert checked_anchor == first["checks"][0]
    assert rejected["weights"] == str(path)
    assert rejected["format"] == "gguf"
    assert rejected["match"] is False
    assert rejected["error"] == exc.value.code


def test_untied_output_weight_fails(tmp_path):
    _, conv_sd, _ = make_run(tmp_path)
    bad_out = conv_sd["transformer.wte.weight"].clone().numpy().astype(np.float32)
    bad_out[0, 0] += 1.0
    gguf_path = write_custom_gguf(tmp_path / "untied.gguf", conv_sd, tensor_overrides={"output.weight": bad_out})
    with pytest.raises(SystemExit, match="output.weight differs from tied token_embd.weight"):
        run_verify(tmp_path, gguf_path)


def test_quantized_or_non_f32_tensor_fails(tmp_path):
    _, conv_sd, _ = make_run(tmp_path)
    f16_w = conv_sd["transformer.ln_f.weight"].half().numpy()
    gguf_path = write_custom_gguf(tmp_path / "f16.gguf", conv_sd, tensor_overrides={"output_norm.weight": f16_w})
    with pytest.raises(SystemExit, match="unsupported GGUF tensor type F16"):
        run_verify(tmp_path, gguf_path)


def test_missing_tensor_fails(tmp_path):
    _, conv_sd, _ = make_run(tmp_path)
    gguf_path = write_custom_gguf(tmp_path / "missing.gguf", conv_sd, skip_tensors={"output_norm.bias"})
    with pytest.raises(SystemExit, match="missing GGUF tensor"):
        run_verify(tmp_path, gguf_path)


def test_extra_unexpected_tensor_fails(tmp_path):
    _, conv_sd, _ = make_run(tmp_path)
    gguf_path = write_custom_gguf(tmp_path / "extra.gguf", conv_sd,
                                  extra_tensors=[("extra.weight", np.zeros(4, dtype=np.float32))])
    with pytest.raises(SystemExit, match="unexpected GGUF tensor"):
        run_verify(tmp_path, gguf_path)


def test_duplicate_tensor_name_fails(tmp_path):
    make_run(tmp_path)
    gguf_path = export_cli(tmp_path, "conversation", "dup.gguf")
    raw = gguf_path.read_bytes()
    assert b"blk.1.attn_norm.bias" in raw
    gguf_path.write_bytes(raw.replace(b"blk.1.attn_norm.bias", b"blk.0.attn_norm.bias", 1))
    with pytest.raises(SystemExit, match=r"duplicat"):
        run_verify(tmp_path, gguf_path)


def test_wrong_tensor_shape_fails(tmp_path):
    _, conv_sd, _ = make_run(tmp_path)
    bad = np.zeros((CFG["embed_dim"] + 1,), dtype=np.float32)
    gguf_path = write_custom_gguf(tmp_path / "badshape.gguf", conv_sd, tensor_overrides={"output_norm.bias": bad})
    with pytest.raises(SystemExit, match="has shape"):
        run_verify(tmp_path, gguf_path)


@pytest.mark.parametrize("kwargs,pattern", [
    ({"eps": 1e-4}, "layer_norm_epsilon"),
    ({"arch": "llama"}, "general.architecture"),
    ({"file_type": gguf.LlamaFileType.MOSTLY_F16}, "general.file_type"),
])
def test_tampered_runtime_metadata_fails(tmp_path, kwargs, pattern):
    _, conv_sd, _ = make_run(tmp_path)
    gguf_path = write_custom_gguf(tmp_path / "badmeta.gguf", conv_sd, **kwargs)
    with pytest.raises(SystemExit, match=pattern):
        run_verify(tmp_path, gguf_path)


def test_tampered_head_count_fails(tmp_path):
    _, conv_sd, _ = make_run(tmp_path)
    bad_cfg = {**CFG, "num_heads": CFG["num_heads"] + 1}
    gguf_path = write_custom_gguf(tmp_path / "badheads.gguf", conv_sd, cfg=bad_cfg)
    with pytest.raises(SystemExit, match="head_count"):
        run_verify(tmp_path, gguf_path)


def test_only_published_chat_file_can_omit_bos(tmp_path, monkeypatch):
    # From ovl-23m-chat-F32.gguf (SHA-256 541d49c97b87...). Keep this fixture
    # independent of the exporter so a new template cannot hide a release regression.
    template = (
        "{% for m in messages %}{% if m['role'] == 'user' %}<|user|>{{ m['content'] }}<|eos|>"
        "{% elif m['role'] == 'assistant' %}<|assistant|>{{ m['content'] }}<|eos|>{% endif %}{% endfor %}"
        "{% if add_generation_prompt %}<|assistant|>{% endif %}"
    )
    _, conv_sd, _ = make_run(tmp_path)
    path = write_custom_gguf(tmp_path / "chat.gguf", conv_sd, add_bos=False, chat_template=template)
    with pytest.raises(SystemExit, match="chat_template differs"):
        run_verify(tmp_path, path)
    # Stand in for the 136 MiB release with the exact digest of this tiny file.
    monkeypatch.setattr(export_gguf, "PUBLISHED_CHAT_SHA256", hashlib.sha256(path.read_bytes()).hexdigest())
    out, report = run_verify(tmp_path, path, tokenizer=tmp_path / "tokenizer.json")
    assert "omits BOS" in out
    assert report["result"] == "PASS"
    assert report["checks"][0]["metadata_verified"] is True
    assert report["checks"][0]["bos_source"] == "none"


def test_conversation_cannot_add_bos_twice(tmp_path):
    _, conv_sd, _ = make_run(tmp_path)
    path = write_custom_gguf(tmp_path / "double-bos.gguf", conv_sd, add_bos=True)
    with pytest.raises(SystemExit, match="add_bos_token=False"):
        run_verify(tmp_path, path)


def test_tampered_chat_template_fails_even_without_tokenizer(tmp_path):
    _, conv_sd, _ = make_run(tmp_path)
    gguf_path = write_custom_gguf(tmp_path / "badtmpl.gguf", conv_sd, chat_template="tampered {{ prompt }}")
    with pytest.raises(SystemExit, match="chat_template differs"):
        run_verify(tmp_path, gguf_path)


def test_base_gguf_with_chat_template_or_wrong_add_bos_fails(tmp_path):
    base_sd, _, _ = make_run(tmp_path)
    bad_bos = write_custom_gguf(tmp_path / "badbos.gguf", base_sd, model_kind="base", add_bos=False)
    with pytest.raises(SystemExit, match="add_bos_token=True"):
        run_verify(tmp_path, bad_bos)
    bad_tmpl = write_custom_gguf(tmp_path / "basetmpl.gguf", base_sd, model_kind="base", chat_template="injected")
    with pytest.raises(SystemExit, match="must not carry a tokenizer.chat_template"):
        run_verify(tmp_path, bad_tmpl)


def test_tampered_tokenizer_vocab_and_merges_fail(tmp_path):
    make_run(tmp_path)
    gguf_path = export_cli(tmp_path, "conversation", "ovl-chat.gguf")
    bad_vocab = tmp_path / "bad_vocab.json"
    bad_vocab.write_text(json.dumps({"model": {"type": "BPE", "vocab": {"a": 0, "b": 1, "evil": 2, "Ġa": 3},
                                               "merges": [["a", "b"]]}}))
    with pytest.raises(SystemExit, match="embedded vocabulary differs"):
        run_verify(tmp_path, gguf_path, tokenizer=bad_vocab)
    bad_merges = tmp_path / "bad_merges.json"
    bad_merges.write_text(json.dumps({"model": {"type": "BPE", "vocab": TOK["model"]["vocab"],
                                                "merges": [["b", "a"]]}}))
    with pytest.raises(SystemExit, match="embedded BPE merges differ"):
        run_verify(tmp_path, gguf_path, tokenizer=bad_merges)


def test_tampered_recipe_json_fails_against_chain(tmp_path):
    make_run(tmp_path)
    gguf_path = export_cli(tmp_path, "conversation", "ovl-chat.gguf")
    changed_recipe = {**ovl.RECIPE, "model": {**CFG, "num_heads": 4}}
    (tmp_path / "recipe.json").write_text(json.dumps(changed_recipe), encoding="utf-8")
    with pytest.raises(SystemExit, match="differs from the recipe recorded in chain entry 0"):
        run_verify(tmp_path, gguf_path)


def test_gguf_requires_committed_recipe(tmp_path):
    _, _, chain = make_run(tmp_path)
    gguf_path = export_cli(tmp_path)
    del chain[0]["recipe"]
    write_chain(tmp_path, chain)
    with pytest.raises(SystemExit, match="missing the recipe hash required for GGUF verification"):
        run_verify(tmp_path, gguf_path)


def test_corrupt_gguf_missing_gguf_and_missing_dependency_fail_cleanly(tmp_path):
    make_run(tmp_path)
    bad = tmp_path / "corrupt.gguf"
    bad.write_bytes(b"not a gguf")
    with pytest.raises(SystemExit, match="cannot read GGUF file"):
        run_verify(tmp_path, bad)
    with pytest.raises(SystemExit, match="weights file .*missing.gguf not found"):
        run_verify(tmp_path, tmp_path / "missing.gguf")
    with pytest.raises(SystemExit, match="--tokenizer can only be used"):
        run_verify(tmp_path, tmp_path / "conversation-model.pt", tokenizer=tmp_path / "tokenizer.json")
    with pytest.raises(SystemExit, match="--tokenizer-data can only be used"):
        run_verify(tmp_path, tmp_path / "conversation-model.pt", tokenizer_data=tmp_path)
    gguf_path = export_cli(tmp_path, "conversation", "ovl-chat.gguf")
    with mock.patch.dict(sys.modules, {"gguf": None}):
        sys.modules.pop("export_gguf", None)  # import the exporter without the optional package
        with pytest.raises(SystemExit, match="requires the gguf package"):
            run_verify(tmp_path, gguf_path)


@pytest.mark.parametrize("kv", [
    ("tokenizer.ggml.add_eos_token", True),
    ("gpt2.rope.freq_base", 10000.0),
    ("general.sampling.top_k", 40),
    ("general.sampling.top_p", 0.95),
    ("general.name.extra", True),
    ("general.unknown", True),
])
def test_unexpected_runtime_or_tokenizer_override_key_fails(tmp_path, kv):
    _, conv_sd, _ = make_run(tmp_path)
    gguf_path = write_custom_gguf(tmp_path / "override.gguf", conv_sd, extra_kv=[kv])
    with pytest.raises(SystemExit, match="unexpected GGUF runtime/tokenizer metadata key"):
        run_verify(tmp_path, gguf_path)


@pytest.mark.parametrize("extra_kv, error", [
    ([("split.count", 2), ("split.no", 0)], "split metadata"),
    ([("general.sampling.temp", 5.0)], "general.sampling.temp"),
], ids=["split", "sampling"])
def test_gguf_metadata_cli_exits_nonzero_and_records_failure_after_pass(tmp_path, extra_kv, error):
    _, conv_sd, _ = make_run(tmp_path)
    path = write_custom_gguf(tmp_path / "model.gguf", conv_sd)
    cmd = [sys.executable, str(ROOT / "simple" / "ovl.py"), "verify", "--run", str(tmp_path),
           "--weights", str(path), "--tokenizer", str(tmp_path / "tokenizer.json"), "--no-anchor"]
    subprocess.run(cmd, check=True)
    # Keep all tensors intact and change only the metadata.
    write_custom_gguf(path, conv_sd, extra_kv=extra_kv)
    rejected = subprocess.run(cmd, capture_output=True, text=True)
    assert rejected.returncode != 0
    assert error in rejected.stderr
    passed, failed = map(json.loads, (tmp_path / "local-verifications.jsonl").read_text().splitlines())
    assert passed["result"] == "PASS"
    assert passed["checks"][0]["metadata_verified"] is True
    assert failed["result"] == "FAIL"
    (check,) = failed["checks"]
    assert check["weights"] == str(path)
    assert check["match"] is False
    assert not check.get("metadata_verified")
    assert extra_kv[0][0] in check["error"]
    assert check["error"] in rejected.stderr


@pytest.mark.parametrize("kv", [
    ("split.count", 1), ("split.no", 0), ("split.tensors.count", 29), ("split.unknown", True),
])
def test_reject_any_split_key_on_ollama_blob(tmp_path, kv):
    _, conv_sd, _ = make_run(tmp_path)
    path = write_custom_gguf(tmp_path / "sha256-blob", conv_sd, extra_kv=[kv])
    with pytest.raises(SystemExit) as exc:
        run_verify(tmp_path, path)
    assert kv[0] in str(exc.value)


@pytest.mark.parametrize("manifest, error", [
    ({}, "must contain a valid tokenizer_sha256"),
    ({"tokenizer_sha256": "f" * 64}, "differs from the prepared streams' tokenizer_sha256"),
])
def test_data_tokenizer_requires_matching_commitment(tmp_path, manifest, error):
    _, _, chain = make_run(tmp_path)
    gguf_path = export_cli(tmp_path)
    data = prepare_data(tmp_path, chain, manifest)
    with pytest.raises(SystemExit, match=error):
        run_verify(tmp_path, gguf_path, tokenizer_data=data)


def test_gguf_with_data_requires_tokenizer_file(tmp_path):
    _, _, chain = make_run(tmp_path)
    gguf_path = export_cli(tmp_path)
    data = prepare_data(tmp_path, chain, {"tokenizer_sha256": "f" * 64})
    (data / "tokenizer" / "tokenizer.json").unlink()
    with pytest.raises(SystemExit, match=r"tokenizer .*tokenizer\.json not found"):
        run_verify(tmp_path, gguf_path, data=data)


def test_indivisible_embed_dim_and_num_heads_fails(tmp_path):
    _, conv_sd, _ = make_run(tmp_path)
    bad_cfg = {**CFG, "num_heads": 3}  # 16 % 3 != 0
    (tmp_path / "recipe.json").write_text(json.dumps({"model": bad_cfg}))
    gguf_path = write_custom_gguf(tmp_path / "badcfg.gguf", conv_sd)
    with pytest.raises(SystemExit, match="must be divisible"):
        run_verify(tmp_path, gguf_path)
