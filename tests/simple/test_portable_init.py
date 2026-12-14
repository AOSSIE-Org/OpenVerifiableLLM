"""portable_init gives the released starting weights on any OS, including Windows builds of torch."""
import argparse
import json
from pathlib import Path
import sys

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "simple"))
import ovl  # noqa: E402
import portable_init  # noqa: E402
from test_ovl import fake_chain, tiny_state, write_chain  # noqa: E402

# Chain entry 0 of the released simple run.
MODEL_0 = "2b167bcb407f94ac3f1dead8f316ea180823a1cb40489b8a1ff974bf2bcd959d"
STATE_0 = "64041a4736bd76b64b149c2a784950a312fb19ed641c7eb87e7300c171d002fc"


def test_gives_the_released_starting_weights():
    model, opt = portable_init.fresh()
    assert (ovl.model_digest(model.state_dict()), ovl.state_digest(model, opt)) == (MODEL_0, STATE_0)


def test_fma_rounds_once():
    # a*b + c = 2**30 + 64 + 2**-40: above the midpoint between 2**30 and 2**30 + 128, but float64
    # rounds it onto the midpoint, and rounding that to float32 then goes down to 2**30.
    a, b, c = np.float32(8 + 2**-20), np.float32(-(8 - 2**-20)), np.float32(2**30 + 128)
    assert np.float32(np.float64(a) * np.float64(b) + np.float64(c)) == 2**30
    assert portable_init.fma(a, b, c) == 2**30 + 128


def test_refuses_a_tensor_it_would_fill_differently():
    for t, mean in ((torch.zeros(17), 0.0), (torch.zeros(16), 1.0), (torch.zeros(16, dtype=torch.float64), 0.0),
                    (torch.zeros(4, 8).T, 0.0)):
        with pytest.raises(ValueError, match="only contiguous float32"):
            portable_init.normal_(t, mean)


@pytest.mark.parametrize("portable,match", [("entry 0", True), ("other weights", False)])
def test_verify_falls_back_to_it(tmp_path, monkeypatch, portable, match):
    chain = fake_chain([("initial", tiny_state(0))])
    write_chain(tmp_path, [{**chain[0], "state": "entry 0"}])
    monkeypatch.setattr(ovl, "check_recipe_and_data", lambda chain, data: None)
    monkeypatch.setattr(ovl, "state_digest", lambda model, opt: model)
    monkeypatch.setattr(ovl, "fresh", lambda: ("rounded differently", None))
    monkeypatch.setattr(portable_init, "fresh", lambda: (portable, None))
    a = argparse.Namespace(run=str(tmp_path), data="prep", weights=None, segment=None, random=0, all=False, anchor=None,
                           no_anchor=True)
    if match:
        ovl.cmd_verify(a)
    else:
        with pytest.raises(SystemExit):
            ovl.cmd_verify(a)
    report = json.loads((tmp_path / "local-verifications.jsonl").read_text())
    assert report["checks"] == [{"initialization": match}]
