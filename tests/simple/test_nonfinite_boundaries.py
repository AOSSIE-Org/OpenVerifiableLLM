"""Real CPU training must reject nonfinite boundary loss before writing evidence."""
import argparse
from contextlib import contextmanager
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import sys

import numpy as np
import pytest
import torch

os.environ["OVL_DEVICE"] = "cpu"
os.environ["OVL_TIMESTAMP"] = "0"
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "simple"))
spec = importlib.util.spec_from_file_location("ovl_nonfinite_tested", ROOT / "simple/ovl.py")
ovl = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ovl)


def prepare(prep, wikipedia=4):
    source = hashlib.sha256(b"synthetic boundary regression").hexdigest()
    for phase, count in (("wikipedia", wikipedia), ("conversation", 3)):
        directory = prep / phase
        directory.mkdir(parents=True, exist_ok=True)
        ids = [6, 7, 8, 2] if phase == "wikipedia" else [3, 7, 2, 4, 6, 7, 8, 2]
        mask = [1] * 4 if phase == "wikipedia" else [0] * 4 + [1] * 4
        np.array(ids * count, dtype="<u2").tofile(directory / "tokens.u16")
        np.array(mask * count, dtype="u1").tofile(directory / "mask.u8")
        docs = [{"identity": [source, str(i + 1)], "offset": i * len(ids), "tokens": len(ids),
                 "target_start": 4 * i, "targets": 4} for i in range(count)]
        (directory / "documents.jsonl").write_text("".join(json.dumps(d) + "\n" for d in docs))
        files = [{"path": name, "sha256": hashlib.sha256((directory / name).read_bytes()).hexdigest()}
                 for name in ("tokens.u16", "mask.u8", "documents.jsonl")]
        (directory / "stream.json").write_text(json.dumps({"targets": 4 * count, "files": files}))


@pytest.fixture
def training(tmp_path, monkeypatch):
    monkeypatch.setenv("OVL_THREADS", "1")
    monkeypatch.setenv("OVL_LOADER", "fast")
    monkeypatch.setattr(ovl, "RECIPE", {**ovl.RECIPE, "context": 4, "batch_size": 1,
                                      "boundary_every": 2, "conversation_epochs": 2,
                                      "model": {"vocab_size": 16, "embed_dim": 8, "num_heads": 2,
                                                "num_layers": 1, "max_seq_len": 4,
                                                "dropout": 0, "attn_impl": "manual"}})
    prep = tmp_path / "prep"
    prepare(prep)
    return argparse.Namespace(data=str(prep), out=str(tmp_path / "run"))


def files(run):
    return {p.name: p.read_bytes() for p in Path(run).iterdir() if p.is_file()}


@contextmanager
def failing_update(args, monkeypatch, at, fault="nan"):
    """Inject only logits; initialization, loss, backward, AdamW and writer stay real."""
    run, before, handles = Path(args.out), {}, []
    count = ovl.read_chain(run)[-1]["control"]["global_step"] if (run / "chain.jsonl").exists() else 0
    fresh = ovl.fresh

    def hook(_module, _inputs, output):
        nonlocal count
        count += 1
        if count != at:
            return output
        before.update(files(run))
        if fault == "interrupt":
            raise InterruptedError("test interruption between checkpoints")
        assert bool(torch.isfinite(output).all())
        if fault == "nan":
            return output * output.new_tensor(float("nan"))
        # -Inf target logits yield real +Inf cross-entropy, with valid labels.
        delta = torch.zeros_like(output)
        delta[..., [2, 6, 7, 8]] = -float("inf")
        return output + delta

    def instrumented_fresh():
        model, opt = fresh()
        handles.append(model.lm_head.register_forward_hook(hook))
        return model, opt

    with monkeypatch.context() as patch:
        patch.setattr(ovl, "fresh", instrumented_fresh)
        try:
            yield before
        finally:
            for handle in handles:
                handle.remove()


@pytest.mark.parametrize(("kind", "at", "fault"), [
    ("progress", 2, "nan"), ("progress", 2, "inf"),
    ("base", 4, "nan"), ("epoch", 7, "nan"), ("final", 10, "nan"),
])
def test_nonfinite_boundary_preserves_previous_checkpoints(training, monkeypatch, capsys, kind, at, fault):
    with failing_update(training, monkeypatch, at, fault) as before:
        with pytest.raises(SystemExit, match=f"nonfinite loss at step {at}$"):
            ovl.cmd_train(training)
    assert before and files(training.out) == before
    chain = ovl.read_chain(training.out)
    assert chain[-1]["control"]["global_step"] < at
    assert not any(e["kind"] == kind and e["control"]["global_step"] == at for e in chain)
    assert "training complete" not in capsys.readouterr().out


@pytest.mark.parametrize("interval", [1000, 18080])
def test_periodic_guard_with_and_without_checkpoint(training, monkeypatch, capsys, interval):
    prepare(Path(training.data), wikipedia=1001)
    monkeypatch.setitem(ovl.RECIPE, "boundary_every", interval)
    with failing_update(training, monkeypatch, 1000) as before:
        with pytest.raises(SystemExit, match="nonfinite loss at step 1000$"):
            ovl.cmd_train(training)
    assert before and files(training.out) == before
    assert len(ovl.read_chain(training.out)) == 1  # only the initial checkpoint
    assert "training complete" not in capsys.readouterr().out


def boundary_states(run):
    result = []
    for entry in ovl.read_chain(run):
        model, _ = ovl.fresh()
        opt = ovl.load_checkpoint(run, entry, model)
        assert all(bool(torch.isfinite(p).all()) for p in model.parameters())
        assert all(bool(torch.isfinite(t).all()) for state in opt.state.values() for t in state.values())
        optimizer = ovl._digest([(f"opt.{i}.{key}", value)
                                 for i, p in enumerate(model.parameters())
                                 for key, value in sorted(opt.state.get(p, {}).items())])
        result.append((entry["kind"], entry["control"], entry["model"], entry["state"], optimizer))
    return result


@pytest.mark.parametrize("loader", ["fast", "reference"])
def test_finite_resume_and_replay_after_rejected_boundary(training, monkeypatch, capsys, loader):
    monkeypatch.setenv("OVL_LOADER", loader)
    baseline = argparse.Namespace(data=training.data, out=training.out + "-baseline")
    ovl.cmd_train(baseline)
    expected = boundary_states(baseline.out)
    assert [(kind, ctl["global_step"]) for kind, ctl, *_ in expected] == [
        ("initial", 0), ("progress", 2), ("base", 4), ("transition", 4),
        ("progress", 6), ("epoch", 7), ("transition", 7), ("progress", 9), ("final", 10)]
    with failing_update(training, monkeypatch, 3, "interrupt"):
        with pytest.raises(InterruptedError):
            ovl.cmd_train(training)
    prefix, saved = ovl.read_chain(training.out), files(training.out)
    assert prefix[-1]["kind"] == "progress" and prefix[-1]["control"]["global_step"] == 2
    capsys.readouterr()
    with failing_update(training, monkeypatch, 4):
        with pytest.raises(SystemExit, match="nonfinite loss at step 4$"):
            ovl.cmd_train(training)
    assert files(training.out) == saved
    assert "training complete" not in capsys.readouterr().out
    ovl.cmd_train(training)
    assert "training complete" in capsys.readouterr().out
    assert ovl.read_chain(training.out)[:len(prefix)] == prefix
    assert boundary_states(training.out) == expected
    chain = ovl.read_chain(training.out)
    for k in range(len(chain) - 1):
        assert ovl.verify_segment(training.data, training.out, chain, k)


def test_loss_scalar_read_once_only_when_reporting_or_checkpointing(training, monkeypatch, capsys):
    prepare(Path(training.data), wikipedia=1001)
    monkeypatch.setitem(ovl.RECIPE, "boundary_every", 1000)
    step, item = ovl.step, torch.Tensor.item
    current, reads = [], []

    def observed_step(model, opt, batch, ctl):
        result = step(model, opt, batch, ctl)
        current[:] = [result[0], ctl["global_step"] + 1]
        return result

    def observed_item(tensor, *args):
        # Count the loop's call, excluding Torch's default-device redispatch.
        if current and tensor is current[0] and sys._getframe(1).f_code is ovl.run_phases.__code__:
            reads.append(current[1])
        return item(tensor, *args)

    monkeypatch.setattr(ovl, "step", observed_step)  # delegates every real update unchanged
    monkeypatch.setattr(torch.Tensor, "item", observed_item)
    ovl.cmd_train(training)
    # No scalar reads on ordinary updates or no-update initial/transition boundaries.
    # At 1000 reporting and checkpointing share one read; phase ends also validate.
    assert reads == [1000, 1001, 1004, 1007]
    output = capsys.readouterr().out
    assert output.count(" loss ") == 1 and "wikipedia step 1000 loss " in output


def verification_args(training):
    return argparse.Namespace(data=training.data, run=training.out, segment=[0, 1],
                              all=False, random=None, weights=None, anchor=None,
                              no_anchor=True, no_timestamps=True)


@contextmanager
def replay_fault(monkeypatch, fault, at=2):
    """Keep the real update; inject logits only at the selected replay step."""
    real_step = ovl.step
    observed = {"updates": []}

    def injected_step(model, opt, batch, ctl):
        update = ctl["global_step"] + 1
        observed["updates"].append(update)
        if update != at:
            return real_step(model, opt, batch, ctl)
        if isinstance(fault, BaseException):
            raise fault

        def logits(_module, _inputs, output):
            if fault == "nan":
                return output * output.new_tensor(float("nan"))
            delta = torch.zeros_like(output)
            delta[..., [2, 6, 7, 8]] = -float("inf")
            return output + delta

        if fault == "reported_inf":
            # A nonfinite reported loss is independently a replay failure, even
            # when a real finite update has exactly the expected state digests.
            loss, cursor, bh = real_step(model, opt, batch, ctl)
            result = (loss + float("inf"), cursor, bh)
        else:
            handle = model.lm_head.register_forward_hook(logits)
            try:
                result = real_step(model, opt, batch, ctl)
            finally:
                handle.remove()
        observed.update(loss=str(result[0].item()), model=ovl.model_digest(model.state_dict()),
                        state=ovl.state_digest(model, opt),
                        model_finite=all(bool(torch.isfinite(p).all()) for p in model.parameters()),
                        optimizer_finite=all(bool(torch.isfinite(t).all())
                                             for s in opt.state.values() for t in s.values()))
        return result

    with monkeypatch.context() as patch:
        patch.setattr(ovl, "step", injected_step)
        yield observed


@pytest.mark.parametrize("fault", ["nan", "inf", "reported_inf"])
def test_nonfinite_replay_records_failure_and_continues(training, monkeypatch, capsys, fault):
    ovl.cmd_train(training)
    chain = ovl.read_chain(training.out)
    capsys.readouterr()
    with replay_fault(monkeypatch, fault) as observed:
        with pytest.raises(SystemExit) as exc:
            ovl.cmd_verify(verification_args(training))
    assert exc.value.code == 1
    assert observed["updates"] == [1, 2, 3, 4]
    assert observed["loss"] == ("nan" if fault == "nan" else "inf")
    if fault != "nan":
        assert observed["model_finite"] and observed["optimizer_finite"]
    if fault == "reported_inf":
        assert observed["model"] == chain[1]["model"]
        assert observed["state"] == chain[1]["state"]
    report = json.loads((Path(training.out) / "local-verifications.jsonl").read_text())
    assert report["result"] == "FAIL"
    assert report["checks"] == [{"initialization": True},
                                {"segment": [0, 1], "match": False},
                                {"segment": [1, 2], "match": True}]
    output = capsys.readouterr().out
    assert "nonfinite loss at step 2" in output
    assert "segment 0->1 (progress): MISMATCH" in output
    assert "segment 1->2 (base): MATCH" in output


def test_finite_multisegment_verification_report(training):
    ovl.cmd_train(training)
    ovl.cmd_verify(verification_args(training))
    report = json.loads((Path(training.out) / "local-verifications.jsonl").read_text())
    assert report["result"] == "PASS"
    assert report["checks"] == [{"initialization": True},
                                {"segment": [0, 1], "match": True},
                                {"segment": [1, 2], "match": True}]


@pytest.mark.parametrize("error", [RuntimeError("unrelated runtime failure"),
                                   SystemExit("unrelated coverage failure")])
def test_unrelated_replay_errors_propagate(training, monkeypatch, error):
    ovl.cmd_train(training)
    with replay_fault(monkeypatch, error):
        with pytest.raises(type(error), match=str(error)):
            ovl.cmd_verify(verification_args(training))
    assert not (Path(training.out) / "local-verifications.jsonl").exists()


@pytest.mark.parametrize("interval", [1000, 18080])
def test_replay_at_reporting_interval_only_recovers_at_checkpoint(training, monkeypatch, interval):
    prepare(Path(training.data), wikipedia=1001)
    monkeypatch.setitem(ovl.RECIPE, "boundary_every", interval)
    ovl.cmd_train(training)
    with replay_fault(monkeypatch, "nan", at=1000):
        with pytest.raises(SystemExit) as exc:
            ovl.cmd_verify(verification_args(training))
    report = Path(training.out) / "local-verifications.jsonl"
    if interval == 1000:
        assert exc.value.code == 1
        result = json.loads(report.read_text())
        assert result["result"] == "FAIL"
        assert result["checks"][1:] == [{"segment": [0, 1], "match": False},
                                       {"segment": [1, 2], "match": True}]
    else:
        assert type(exc.value) is SystemExit
        assert str(exc.value) == "nonfinite loss at step 1000"
        assert not report.exists()
