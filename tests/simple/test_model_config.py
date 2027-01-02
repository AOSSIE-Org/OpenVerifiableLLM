import sys
from pathlib import Path
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "simple"))

from model import CausalSelfAttention


def test_causal_self_attention_rejects_invalid_config():
    with pytest.raises(ValueError, match="num_heads"):
        CausalSelfAttention(embed_dim=32, num_heads=0, max_seq_len=16)

    with pytest.raises(ValueError, match="num_heads"):
        CausalSelfAttention(embed_dim=32, num_heads=-2, max_seq_len=16)

    with pytest.raises(ValueError, match="divisible"):
        CausalSelfAttention(embed_dim=30, num_heads=4, max_seq_len=16)

    with pytest.raises(ValueError, match="attn_impl"):
        CausalSelfAttention(embed_dim=32, num_heads=4, max_seq_len=16, attn_impl="invalid")