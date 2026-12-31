"""Configuration validation regression tests for simple/model.py (issue #614)."""
import subprocess
import sys
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[2]
SIMPLE_DIR = ROOT / "simple"
sys.path.insert(0, str(SIMPLE_DIR))

from model import CausalSelfAttention, TinyGPT  # noqa: E402

VALID_ATTN_IMPLS = ("manual", "sdpa")
INVALID_ATTN_IMPLS = ("", "SDPA", "MANUAL", "flash", "sdpaa", "invalid", None)


@pytest.mark.parametrize("attn_impl", VALID_ATTN_IMPLS)
def test_valid_attn_impl_supports_forward_and_backward(attn_impl):
    torch.manual_seed(0)
    attn = CausalSelfAttention(embed_dim=8, num_heads=2, max_seq_len=4, dropout=0.0, attn_impl=attn_impl)
    x = torch.randn(2, 4, 8, requires_grad=True)
    y = attn(x)
    assert y.shape == (2, 4, 8)
    y.sum().backward()
    assert x.grad is not None and torch.isfinite(x.grad).all()

    model = TinyGPT(
        vocab_size=16,
        embed_dim=8,
        num_heads=2,
        num_layers=1,
        max_seq_len=4,
        dropout=0.0,
        attn_impl=attn_impl,
    )
    idx = torch.randint(0, 16, (2, 4))
    targets = torch.randint(0, 16, (2, 4))
    logits = model(idx)
    assert logits.shape == (2, 4, 16)
    loss = F.cross_entropy(logits.reshape(-1, 16), targets.reshape(-1))
    loss.backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())


@pytest.mark.parametrize("attn_impl", INVALID_ATTN_IMPLS)
def test_invalid_attn_impl_rejected(attn_impl):
    with pytest.raises(ValueError, match="attn_impl"):
        CausalSelfAttention(embed_dim=8, num_heads=2, max_seq_len=4, dropout=0.0, attn_impl=attn_impl)
    with pytest.raises(ValueError, match="attn_impl"):
        TinyGPT(
            vocab_size=16,
            embed_dim=8,
            num_heads=2,
            num_layers=1,
            max_seq_len=4,
            dropout=0.0,
            attn_impl=attn_impl,
        )


@pytest.mark.parametrize("embed_dim", (True, 16.0, "16"))
def test_non_integer_embed_dim_rejected(embed_dim):
    with pytest.raises(ValueError, match="embed_dim must be an integer"):
        CausalSelfAttention(embed_dim=embed_dim, num_heads=2, max_seq_len=4, dropout=0.0)
    with pytest.raises(ValueError, match="embed_dim must be an integer"):
        TinyGPT(vocab_size=16, embed_dim=embed_dim, num_heads=2, num_layers=1, max_seq_len=4, dropout=0.0)


@pytest.mark.parametrize("num_heads", (True, 4.0, "4"))
def test_non_integer_num_heads_rejected(num_heads):
    with pytest.raises(ValueError, match="num_heads must be an integer"):
        CausalSelfAttention(embed_dim=16, num_heads=num_heads, max_seq_len=4, dropout=0.0)
    with pytest.raises(ValueError, match="num_heads must be an integer"):
        TinyGPT(vocab_size=16, embed_dim=16, num_heads=num_heads, num_layers=1, max_seq_len=4, dropout=0.0)


@pytest.mark.parametrize("num_heads", (0, -1, -2))
def test_non_positive_num_heads_rejected(num_heads):
    with pytest.raises(ValueError, match="num_heads"):
        CausalSelfAttention(embed_dim=8, num_heads=num_heads, max_seq_len=4, dropout=0.0)
    with pytest.raises(ValueError, match="num_heads"):
        TinyGPT(vocab_size=16, embed_dim=8, num_heads=num_heads, num_layers=1, max_seq_len=4, dropout=0.0)


@pytest.mark.parametrize("embed_dim", (0, -4, -16))
def test_non_positive_embed_dim_rejected(embed_dim):
    with pytest.raises(ValueError, match="embed_dim"):
        CausalSelfAttention(embed_dim=embed_dim, num_heads=2, max_seq_len=4, dropout=0.0)
    with pytest.raises(ValueError, match="embed_dim"):
        TinyGPT(vocab_size=16, embed_dim=embed_dim, num_heads=2, num_layers=1, max_seq_len=4, dropout=0.0)


@pytest.mark.parametrize(("embed_dim", "num_heads"), ((10, 3), (8, 3), (7, 2)))
def test_non_divisible_embed_dim_and_num_heads_rejected(embed_dim, num_heads):
    with pytest.raises(ValueError, match="divisible"):
        CausalSelfAttention(embed_dim=embed_dim, num_heads=num_heads, max_seq_len=4, dropout=0.0)
    with pytest.raises(ValueError, match="divisible"):
        TinyGPT(
            vocab_size=16,
            embed_dim=embed_dim,
            num_heads=num_heads,
            num_layers=1,
            max_seq_len=4,
            dropout=0.0,
        )


def test_validation_enforced_under_python_optimize():
    code = f"""
import sys
sys.path.insert(0, {str(SIMPLE_DIR)!r})
from model import CausalSelfAttention, TinyGPT

if __debug__:
    raise RuntimeError("subprocess did not run with -O")

cases = [
    ("embed_dim", dict(embed_dim=0, num_heads=2, max_seq_len=4, dropout=0.0, attn_impl="manual")),
    ("num_heads", dict(embed_dim=8, num_heads=0, max_seq_len=4, dropout=0.0, attn_impl="manual")),
    ("num_heads", dict(embed_dim=16, num_heads=-2, max_seq_len=4, dropout=0.0, attn_impl="manual")),
    ("divisible", dict(embed_dim=10, num_heads=3, max_seq_len=4, dropout=0.0, attn_impl="manual")),
    ("attn_impl", dict(embed_dim=8, num_heads=2, max_seq_len=4, dropout=0.0, attn_impl="SDPA")),
]

for match, kwargs in cases:
    for factory in (
        lambda kw=kwargs: CausalSelfAttention(**kw),
        lambda kw=kwargs: TinyGPT(vocab_size=16, num_layers=1, **kw),
    ):
        try:
            factory()
        except ValueError as err:
            if match not in str(err):
                raise AssertionError(f"Expected {{match!r}} in {{str(err)!r}}") from err
        else:
            raise AssertionError(f"Expected ValueError for {{kwargs!r}}")
"""
    proc = subprocess.run([sys.executable, "-O", "-c", code], capture_output=True, text=True)
    assert proc.returncode == 0, f"stdout:\n{proc.stdout}\nstderr:\n{proc.stderr}"
