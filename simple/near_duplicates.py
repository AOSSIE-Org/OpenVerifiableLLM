"""Near-duplicate and topic-level information leakage analysis for exclusion forks.

Compares next-token losses on matched text outside the excluded documents.
The analysis uses explicit search terms and descriptive controls. It cannot
establish whether the model knows a fact or whether a topic was removed.

Usage:
    python simple/near_duplicates.py --data PREP --original RUN --fork FORK [--entity "3I/ATLAS"]
"""

from bisect import bisect_left
import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
import loo_eval  # noqa: E402
import ovl  # noqa: E402
from data import BOS, OFFSET, stream_arrays  # noqa: E402

DEFAULT_SCAN_CHUNK_SIZE = 50_000_000


def find_token_subsequences(arr, sub):
    """Find all starting indices of a 1D token subsequence within a 1D array."""
    if len(sub) == 0 or len(sub) > len(arr):
        return []
    if len(sub) == 1:
        return [int(i) for i in np.where(arr == sub[0])[0]]

    # Vectorized search on candidate starts matching the first token
    candidates = np.where(arr[: -len(sub) + 1] == sub[0])[0]
    matches = []
    for idx in candidates:
        if np.array_equal(arr[idx : idx + len(sub)], sub):
            matches.append(int(idx))
    return matches


def build_entity_patterns(tokenizer, entity, extra_aliases=None):
    """Build token ID sequences for an entity and its aliases, including BPE leading spaces."""
    names = [entity] + list(extra_aliases or [])

    seen_names = []
    for name in names:
        if not name:
            continue
        for variant in (name, " " + name, name.lower(), " " + name.lower()):
            if variant not in seen_names:
                seen_names.append(variant)

    patterns = []
    seen_tokens = set()
    for name in seen_names:
        ids = [
            i + OFFSET
            for i in tokenizer.encode(name, add_special_tokens=False).ids
        ]
        tok_tuple = tuple(ids)
        if tok_tuple and tok_tuple not in seen_tokens:
            seen_tokens.add(tok_tuple)
            patterns.append(
                {"text": name.strip(), "tokens": np.array(ids, dtype=np.uint16)}
            )
    return patterns


def _target_boundaries(d, mask, ctx):
    """Absolute target offsets at each window boundary, including the document end."""
    # Match ovl.fast_batches: only nonzero mask entries advance the target cursor.
    start = d["offset"]
    valid = mask[start : start + d["tokens"]] != 0
    counts = np.add.reduceat(valid, np.arange(0, len(valid), ctx), dtype=np.int64)
    return np.cumsum(np.concatenate(([d["target_start"]], counts))).tolist()


def _emit_doc_windows(d, page_id, ident, match_idx, pat_text, pat_len, ctx, boundaries):
    """Build training-chunk aligned window entries for one match inside a document."""
    doc_offset = d["offset"]
    doc_len = d["tokens"]
    k_start = match_idx // ctx
    k_end = (match_idx + pat_len - 1) // ctx
    entries = []
    for k in range(k_start, k_end + 1):
        win_start = doc_offset + k * ctx
        win_len = min(ctx, doc_len - k * ctx)
        span_start = max(0, match_idx - k * ctx)
        span_end = min(win_len, match_idx + pat_len - k * ctx)

        target_start = boundaries[k]
        target_len = boundaries[k + 1] - target_start

        entries.append(
            {
                "doc_identity": ident,
                "page_id": page_id,
                "doc_offset": doc_offset,
                "window_idx": k,
                "window_start": win_start,
                "window_len": win_len,
                "target_start": target_start,
                "target_len": target_len,
                "pattern": pat_text,
                "mention_span": (span_start, span_end),
            }
        )
    return entries


def scan_entity_mentions_reference(data_dir, patterns, excluded_pages=None, ctx=None):
    """Reference doc-by-doc scan of documents.jsonl and tokens.u16 for entity mentions.

    Excludes the primary removed document(s) by page ID so only secondary mentions are measured.
    """
    ctx = ctx or ovl.RECIPE["context"]
    data_path = Path(data_dir) / "wikipedia"
    doc_path = data_path / "documents.jsonl"
    if not doc_path.is_file():
        sys.exit(f"documents file {doc_path} not found")

    tok, mask = stream_arrays(data_path)
    excluded_set = {str(p) for p in (excluded_pages or [])}

    results = []
    with doc_path.open("rb") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            d = json.loads(line)
            # documents.jsonl identity format: [source_sha256, page_id, revision_id]
            ident = d.get("identity", [])
            page_id = str(ident[1]) if len(ident) >= 2 else str(ident[0])
            if page_id in excluded_set:
                continue

            doc_offset = d["offset"]
            doc_len = d["tokens"]
            doc_tok = tok[doc_offset : doc_offset + doc_len]
            boundaries = None

            for pat in patterns:
                matches = find_token_subsequences(doc_tok, pat["tokens"])
                if matches and boundaries is None:
                    boundaries = _target_boundaries(d, mask, ctx)
                pat_len = len(pat["tokens"])
                for match_idx in matches:
                    results.extend(
                        _emit_doc_windows(
                            d, page_id, ident, match_idx, pat["text"], pat_len, ctx, boundaries
                        )
                    )
    return results


def _find_chunk_hits(tok, patterns, chunk_size=DEFAULT_SCAN_CHUNK_SIZE):
    """Scan tok once in chunks and return sorted (global_idx, pat_idx) matches."""
    if not patterns or len(tok) == 0:
        return []
    non_empty = []
    for i, pat in enumerate(patterns):
        pa = np.asarray(pat["tokens"], dtype=np.uint16)
        if len(pa) > 0:
            non_empty.append((i, pa))
    if not non_empty:
        return []

    max_pat_len = max(len(pa) for _, pa in non_empty)
    n_tok = len(tok)
    n_chunks = (n_tok + chunk_size - 1) // chunk_size
    show_progress = n_chunks > 10
    hits = []

    for c_idx, start in enumerate(range(0, n_tok, chunk_size)):
        end = min(start + chunk_size, n_tok)
        hi = min(n_tok, end + max_pat_len - 1)
        chunk = tok[start:hi]
        chunk_len = len(chunk)
        for pat_idx, p_tok in non_empty:
            pat_len = len(p_tok)
            valid_starts = min(end - start, chunk_len - pat_len + 1)
            if valid_starts <= 0:
                continue
            cand = np.where(chunk[:valid_starts] == p_tok[0])[0]
            for offset in range(1, pat_len):
                if len(cand) == 0:
                    break
                cand = cand[chunk[cand + offset] == p_tok[offset]]
            for rel_idx in cand:
                hits.append((start + int(rel_idx), pat_idx))
        if show_progress and ((c_idx + 1) % 20 == 0 or c_idx + 1 == n_chunks):
            print(f"scan chunk {c_idx + 1}/{n_chunks}", file=sys.stderr, flush=True)

    hits.sort(key=lambda item: item[0])
    return hits


def scan_pattern_groups(
    data_dir,
    pattern_groups,
    excluded_pages=None,
    ctx=None,
    chunk_size=DEFAULT_SCAN_CHUNK_SIZE,
):
    """Scan tokens.u16 once in chunks for multiple named pattern groups and map to windows.

    Matches are bounded to stay strictly within each document's [offset, offset + tokens)
    interval, producing identical results to running scan_entity_mentions_reference per group.
    """
    ctx = ctx or ovl.RECIPE["context"]
    data_path = Path(data_dir) / "wikipedia"
    doc_path = data_path / "documents.jsonl"
    if not doc_path.is_file():
        sys.exit(f"documents file {doc_path} not found")

    tok, mask = stream_arrays(data_path)
    excluded_set = {str(p) for p in (excluded_pages or [])}
    results_by_group = {k: [] for k in pattern_groups}

    flat_patterns = []
    flat_meta = []
    for group_key, pats in pattern_groups.items():
        for local_idx, pat in enumerate(pats):
            flat_patterns.append(pat)
            flat_meta.append(
                (group_key, local_idx, pat["text"], len(pat["tokens"]))
            )

    hits = _find_chunk_hits(tok, flat_patterns, chunk_size=chunk_size)
    if not hits:
        return results_by_group

    hit_positions = [h[0] for h in hits]
    with doc_path.open("rb") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            d = json.loads(line)
            ident = d.get("identity", [])
            page_id = str(ident[1]) if len(ident) >= 2 else str(ident[0])
            if page_id in excluded_set:
                continue

            doc_offset = d["offset"]
            doc_len = d["tokens"]
            lo = bisect_left(hit_positions, doc_offset)
            hi = bisect_left(hit_positions, doc_offset + doc_len)
            if lo == hi:
                continue

            doc_hits_by_group = {}
            for g_idx, flat_idx in hits[lo:hi]:
                group_key, local_pat_idx, pat_text, pat_len = flat_meta[flat_idx]
                if g_idx + pat_len > doc_offset + doc_len:
                    continue
                doc_hits_by_group.setdefault(group_key, []).append(
                    (local_pat_idx, g_idx, pat_text, pat_len)
                )

            boundaries = _target_boundaries(d, mask, ctx)
            for group_key, g_hits in doc_hits_by_group.items():
                g_hits.sort(key=lambda item: (item[0], item[1]))
                for _, g_idx, pat_text, pat_len in g_hits:
                    results_by_group[group_key].extend(
                        _emit_doc_windows(
                            d,
                            page_id,
                            ident,
                            g_idx - doc_offset,
                            pat_text,
                            pat_len,
                            ctx,
                            boundaries,
                        )
                    )
    return results_by_group


def scan_entity_mentions(
    data_dir,
    patterns,
    excluded_pages=None,
    ctx=None,
    chunk_size=DEFAULT_SCAN_CHUNK_SIZE,
):
    """Scan documents.jsonl and tokens.u16 in chunks for training windows containing mentions."""
    return scan_pattern_groups(
        data_dir,
        {"target": patterns},
        excluded_pages=excluded_pages,
        ctx=ctx,
        chunk_size=chunk_size,
    )["target"]


def deduplicate_windows(windows):
    """Merge entries for the same training window, preserving all distinct mention spans."""
    grouped = {}
    for w in windows:
        key = (w["window_start"], w["window_len"])
        if key not in grouped:
            item = dict(w)
            item["mention_spans"] = (
                [w["mention_span"]] if "mention_span" in w else []
            )
            item["patterns"] = [w["pattern"]] if "pattern" in w else []
            grouped[key] = item
        else:
            span = w.get("mention_span")
            if span and span not in grouped[key]["mention_spans"]:
                grouped[key]["mention_spans"].append(span)
            pat = w.get("pattern")
            if pat and pat not in grouped[key]["patterns"]:
                grouped[key]["patterns"].append(pat)

    for item in grouped.values():
        if item.get("mention_spans") and "mention_span" not in item:
            item["mention_span"] = item["mention_spans"][0]
    return list(grouped.values())


@torch.no_grad()
def eval_passage_loss_and_tokens(
    model_orig, model_fork, tok, mask, win, tokenizer=None
):
    """Evaluate token-level cross-entropy loss under both models on one training window."""
    a = win["window_start"]
    n = win["window_len"]
    y = torch.from_numpy(tok[a : a + n].astype("int64")).to(ovl.DEV)
    prev = BOS if win["window_idx"] == 0 else int(tok[a - 1])
    x = torch.cat((torch.tensor([prev], device=ovl.DEV), y[:-1]))[None]
    m = torch.from_numpy(mask[a : a + n] != 0).to(ovl.DEV)

    with torch.autocast(ovl.DEV, dtype=torch.bfloat16, cache_enabled=False):
        logits_orig = model_orig(x)[0].float()
        logits_fork = model_fork(x)[0].float()

        loss_orig = F.cross_entropy(logits_orig, y, reduction="none")
        loss_fork = F.cross_entropy(logits_fork, y, reduction="none")

    loss_orig_np = loss_orig.cpu().numpy()
    loss_fork_np = loss_fork.cpu().numpy()
    m_np = m.cpu().numpy()

    # Masked mean for the full window
    total_valid = int(m_np.sum())
    if total_valid == 0:
        return None

    win_loss_orig = float(loss_orig_np[m_np].mean())
    win_loss_fork = float(loss_fork_np[m_np].mean())

    # Mention span loss: combine all distinct mention spans in this window
    spans = win.get(
        "mention_spans",
        [win["mention_span"]] if "mention_span" in win else [],
    )
    mention_mask = np.zeros(n, dtype=bool)
    for s, e in spans:
        s_clamped = max(0, min(s, n))
        e_clamped = max(s_clamped, min(e, n))
        mention_mask[s_clamped:e_clamped] = True

    valid_mention = mention_mask & m_np
    if valid_mention.any():
        mention_loss_orig = float(loss_orig_np[valid_mention].mean())
        mention_loss_fork = float(loss_fork_np[valid_mention].mean())
    else:
        # A window with no scored mention tokens supplies no mention loss.
        return None

    # Token attribution breakdown around the mentions
    token_attributions = []
    if tokenizer is not None:
        if spans:
            view_start = max(0, min(s for s, _ in spans) - 5)
            view_end = min(n, max(e for _, e in spans) + 5)
        else:
            view_start, view_end = 0, n

        for i in range(view_start, view_end):
            raw_id = int(y[i].item())
            tok_text = (
                tokenizer.decode([raw_id - OFFSET])
                if raw_id >= OFFSET
                else f"<{raw_id}>"
            )
            token_attributions.append(
                {
                    "token_id": raw_id,
                    "token_text": tok_text,
                    "is_mention": bool(mention_mask[i]),
                    "is_target": bool(m_np[i]),
                    "loss_orig": round(float(loss_orig_np[i]), 4),
                    "loss_fork": round(float(loss_fork_np[i]), 4),
                    "delta": round(float(loss_fork_np[i] - loss_orig_np[i]), 4),
                }
            )

    return {
        "window_loss_orig": win_loss_orig,
        "window_loss_fork": win_loss_fork,
        "window_delta": win_loss_fork - win_loss_orig,
        "mention_loss_orig": mention_loss_orig,
        "mention_loss_fork": mention_loss_fork,
        "mention_delta": mention_loss_fork - mention_loss_orig,
        "token_attributions": token_attributions,
    }


def _group_deltas_by_document(deltas, page_ids=None):
    """Map each source page_id to its window delta sum and count."""
    if page_ids is None:
        return {i: (float(d), 1) for i, d in enumerate(deltas)}
    if len(page_ids) != len(deltas):
        raise ValueError(
            f"page_ids length ({len(page_ids)}) must match deltas length ({len(deltas)})"
        )
    grouped = {}
    for delta, pid in zip(deltas, page_ids, strict=True):
        key = str(pid)
        s, c = grouped.get(key, (0.0, 0))
        grouped[key] = (s + float(delta), c + 1)
    return grouped


def compute_bootstrap_significance(
    target_deltas,
    control_deltas,
    n_resamples=1000,
    seed=1234,
    target_page_ids=None,
    control_page_ids=None,
):
    """Compute document-clustered 95% bootstrap confidence interval and permutation p-value.

    Resample shared documents in pairs and group-exclusive documents separately,
    retaining every window of each draw. The one-sided permutation test swaps
    labels within shared documents and shuffles labels among exclusive documents.
    Without page IDs each window is an independent observation.
    """
    if (target_page_ids is None) != (control_page_ids is None):
        raise ValueError("Provide both target_page_ids and control_page_ids or neither")
    t_arr = np.asarray(target_deltas, dtype=np.float64)
    c_arr = np.asarray(control_deltas, dtype=np.float64)

    if len(t_arr) == 0:
        return {"error": "no target deltas"}
    if len(c_arr) == 0:
        return {"error": "no control deltas"}

    t_groups = _group_deltas_by_document(t_arr, target_page_ids)
    c_groups = _group_deltas_by_document(c_arr, control_page_ids)
    unit = "document" if target_page_ids is not None else "window"
    shared = [p for p in t_groups if p in c_groups] if unit == "document" else []
    shared_ids = set(shared)
    t_only = [v for p, v in t_groups.items() if p not in shared_ids]
    c_only = [v for p, v in c_groups.items() if p not in shared_ids]

    obs_target = float(t_arr.mean())
    obs_control = float(c_arr.mean())
    obs_diff = obs_target - obs_control

    # Store both halves of each shared page at the same offset in adjacent blocks.
    exclusive = len(t_only) + len(c_only)
    paired_t = np.arange(len(shared)) + exclusive
    paired_c = paired_t + len(shared)
    sums, counts = np.asarray(
        t_only + c_only + [t_groups[p] for p in shared] + [c_groups[p] for p in shared]
    ).T

    def difference(t, c):
        return sums[t].sum() / counts[t].sum() - sums[c].sum() / counts[c].sum()

    rng = np.random.default_rng(seed)
    diffs = np.empty(n_resamples, dtype=np.float64)
    for i in range(n_resamples):
        idx_t = rng.integers(len(t_only), size=len(t_only))
        idx_c = rng.integers(len(c_only), size=len(c_only)) + len(t_only)
        if shared:
            draw = rng.integers(len(shared), size=len(shared))
            idx_t = np.concatenate((idx_t, paired_t[draw]))
            idx_c = np.concatenate((idx_c, paired_c[draw]))
        diffs[i] = difference(idx_t, idx_c)

    ci_lo = float(np.percentile(diffs, 2.5))
    ci_hi = float(np.percentile(diffs, 97.5))

    perm_diffs = np.empty(n_resamples, dtype=np.float64)
    for i in range(n_resamples):
        perm = rng.permutation(exclusive)
        idx_t, idx_c = perm[: len(t_only)], perm[len(t_only) :]
        if shared:
            swap = rng.integers(2, size=len(shared))
            idx_t = np.concatenate((idx_t, np.where(swap, paired_c, paired_t)))
            idx_c = np.concatenate((idx_c, np.where(swap, paired_t, paired_c)))
        perm_diffs[i] = difference(idx_t, idx_c)

    p_value = float((perm_diffs >= obs_diff).mean())

    return {
        "bootstrap_unit": unit,
        "seed": int(seed),
        "n_target_windows": int(len(t_arr)),
        "n_control_windows": int(len(c_arr)),
        "n_target_documents": len(t_groups),
        "n_control_documents": len(c_groups),
        "n_shared_documents": len(shared),
        "target_delta_mean": round(obs_target, 4),
        "control_delta_mean": round(obs_control, 4),
        "net_unlearning": round(obs_diff, 4),
        "ci_95": [round(ci_lo, 4), round(ci_hi, 4)],
        "p_value": round(p_value, 4),
        "statistically_significant": bool(p_value < 0.05 and ci_lo > 0),
    }


def compute_filter_code_sha256():
    """Compute deterministic SHA-256 digest of this script file, normalized to LF."""
    source_bytes = Path(__file__).read_bytes().replace(b"\r\n", b"\n")
    return hashlib.sha256(source_bytes).hexdigest()


def make_topic_filter_spec(
    entity,
    patterns,
    mention_windows,
    stream_targets=None,
    tokenizer_sha256=None,
    aliases=None,
    sample_check_path=None,
    sample_check_data=None,
    primary_documents_excluded=None,
):
    """Describe candidate secondary ranges for a future topic fork.

    Merges contiguous or overlapping mention windows so target ranges are
    strictly sorted and non-overlapping. Normalizes script file source to LF line
    endings to guarantee a deterministic SHA-256 across all operating systems.
    """
    code_sha256 = compute_filter_code_sha256()

    raw_ranges = sorted(
        [
            [w["target_start"], w["target_len"]]
            for w in mention_windows
            if w.get("target_len", 0) > 0
        ]
    )

    merged = []
    for start, length in raw_ranges:
        if not merged:
            merged.append([start, length])
        else:
            prev_start, prev_len = merged[-1]
            prev_end = prev_start + prev_len
            if start <= prev_end:
                merged_end = max(prev_end, start + length)
                merged[-1][1] = merged_end - prev_start
            else:
                merged.append([start, length])

    sample_miss_rate = None
    sample_file_sha256 = None
    if sample_check_path is not None:
        sample_path = Path(sample_check_path)
        if not sample_path.is_file():
            sys.exit(f"sample check file not found: {sample_check_path}")
        sample_bytes = sample_path.read_bytes()
        sample_file_sha256 = hashlib.sha256(sample_bytes).hexdigest()
        sample_miss_rate = json.loads(sample_bytes.decode("utf-8"))
    elif sample_check_data is not None:
        sample_miss_rate = sample_check_data

    spec = {
        "filter_name": "topic_near_duplicate_filter",
        "version": "1.0.0",
        "filter_code_sha256": code_sha256,
        "tokenizer_sha256": tokenizer_sha256,
        "target_entity": entity,
        "aliases": list(aliases or []),
        "primary_documents_excluded": sorted(
            list(primary_documents_excluded or [])
        ),
        "matching_patterns": [p["text"] for p in patterns],
        "excluded_ranges_count": len(merged),
        "total_excluded_targets": sum(l for _, l in merged),
        "ranges": merged,
        "sample_miss_rate": sample_miss_rate,
        "sample_file_sha256": sample_file_sha256,
    }
    validate_topic_filter_spec(spec, stream_targets=stream_targets)
    return spec


def validate_topic_filter_spec(spec, stream_targets=None):
    """Validate that a topic filter spec satisfies all cryptographic and integrity constraints.

    Checks:
    - Required fields: filter_name, version, filter_code_sha256, tokenizer_sha256, target_entity, ranges
    - filter_code_sha256 matches actual sha256 of near_duplicates.py source (normalized to LF)
    - tokenizer_sha256 is present and, if set, is a 64-char hex string
    - sample_miss_rate is null or a dict
    - ranges are sorted, non-overlapping, strictly integer, have positive count, and lie within stream_targets
    """
    required_fields = [
        "filter_name",
        "version",
        "filter_code_sha256",
        "tokenizer_sha256",
        "target_entity",
        "ranges",
        "primary_documents_excluded",
    ]
    for f in required_fields:
        if f not in spec:
            raise ValueError(f"missing required field '{f}' in filter spec")

    pages = spec["primary_documents_excluded"]
    if not isinstance(pages, list) or any(not isinstance(page, str) or not page for page in pages):
        raise ValueError("primary_documents_excluded must list page IDs")

    expected_code_sha = compute_filter_code_sha256()
    if spec["filter_code_sha256"] != expected_code_sha:
        raise ValueError(
            f"filter_code_sha256 mismatch: spec has {spec['filter_code_sha256']}, "
            f"actual code is {expected_code_sha}"
        )

    if spec["tokenizer_sha256"] is not None:
        if (
            not isinstance(spec["tokenizer_sha256"], str)
            or len(spec["tokenizer_sha256"]) != 64
            or any(c not in "0123456789abcdefABCDEF" for c in spec["tokenizer_sha256"])
        ):
            raise ValueError(
                f"invalid tokenizer_sha256: {spec['tokenizer_sha256']}"
            )

    if spec.get("sample_miss_rate") is not None and not isinstance(
        spec["sample_miss_rate"], dict
    ):
        raise ValueError(
            f"sample_miss_rate must be null or dict, got {type(spec['sample_miss_rate'])}"
        )

    ranges = spec["ranges"]
    for i, r in enumerate(ranges):
        if not isinstance(r, (list, tuple)) or len(r) != 2:
            raise ValueError(f"range {i} must be [start, length], got {r}")
        start, count = r
        if not isinstance(start, int) or isinstance(start, bool):
            raise ValueError(f"range {i} start must be integer, got {start}")
        if not isinstance(count, int) or isinstance(count, bool):
            raise ValueError(f"range {i} count must be integer, got {count}")
        if count <= 0:
            raise ValueError(f"range {i} has non-positive count {count}")
        if start < 0:
            raise ValueError(f"range {i} has negative start {start}")
        if stream_targets is not None and start + count > stream_targets:
            raise ValueError(
                f"range {i} [{start}, {start + count}] exceeds stream targets {stream_targets}"
            )
        if i > 0:
            prev_start, prev_count = ranges[i - 1]
            if start <= prev_start:
                raise ValueError(
                    f"ranges not strictly sorted: range {i-1} start {prev_start} >= range {i} start {start}"
                )
            if prev_start + prev_count > start:
                raise ValueError(
                    f"ranges overlap: range {i-1} end {prev_start + prev_count} > range {i} start {start}"
                )
    return True


def spec_sha256(spec_dict_or_path):
    """Compute deterministic SHA-256 digest of a topic filter spec."""
    if isinstance(spec_dict_or_path, (str, Path)):
        data = json.loads(Path(spec_dict_or_path).read_text(encoding="utf-8"))
    else:
        data = spec_dict_or_path
    return hashlib.sha256(
        json.dumps(data, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()


def load_model(path, model_config):
    """Load TinyGPT model state dict into evaluation mode."""
    model = ovl.TinyGPT(**model_config).to(ovl.DEV)
    model.load_state_dict(
        torch.load(path, map_location=ovl.DEV, weights_only=True)
    )
    model.lm_head.weight = model.transformer["wte"].weight
    return model.eval()


def _excluded_identities(data_dir, genesis, ranges):
    """Resolve whole-document ranges against the index committed by entry 0."""
    directory = Path(data_dir) / "wikipedia"
    try:
        manifest = (directory / "stream.json").read_bytes()
        if hashlib.sha256(manifest).hexdigest() != genesis["data"]["wikipedia"]:
            raise ValueError("stream.json differs from entry 0")
        files = json.loads(manifest)["files"]
        if not isinstance(files, list):
            raise ValueError("expected a files array")
        indexes = [f for f in files if f["path"] == "documents.jsonl"]
        if len(indexes) != 1:
            raise ValueError("expected one documents.jsonl entry")
        expected = indexes[0]["sha256"]
    except (OSError, KeyError, TypeError, ValueError) as err:
        sys.exit(f"invalid wikipedia/stream.json: {err}")

    resolved = {}
    digest = hashlib.sha256()
    try:
        with (directory / "documents.jsonl").open("rb") as index:
            # Hash the same bytes we use for lookup, retaining only excluded rows.
            while line := index.readline((1 << 24) + 1):
                if len(line) > 1 << 24:
                    raise ValueError("document index row exceeds 16 MiB")
                digest.update(line)
                doc = json.loads(line)
                start, count = doc["target_start"], doc["targets"]
                # Empty articles may share their cursor with the following article.
                if start not in ranges or count == 0:
                    continue
                if type(start) is not int or type(count) is not int or count != ranges[start]:
                    raise ValueError(f"range at {start} does not match a whole document")
                if start in resolved:
                    raise ValueError(f"ambiguous document at {start}")
                resolved[start] = doc["identity"]
    except (OSError, KeyError, TypeError, ValueError, RecursionError) as err:
        sys.exit(f"invalid wikipedia/documents.jsonl: {err}")
    if digest.hexdigest() != expected:
        sys.exit("wikipedia/documents.jsonl sha256 mismatch against wikipedia/stream.json")
    if ranges.keys() != resolved.keys():
        sys.exit("control.exclude.wikipedia contains a range with no matching document")
    return resolved.values()


def resolve_excluded_pages(data_dir, genesis, entry):
    """Check the fork's document list before using any page IDs to skip mentions."""
    # loo_eval.check_fork has checked the range format and uniqueness of starts.
    ranges = dict(entry["control"]["exclude"]["wikipedia"])
    identities = _excluded_identities(data_dir, genesis, ranges)
    # cmd_fork sorts identities and ranges independently. Never pair them by position.
    listed = entry["fork"].get("documents")
    if not isinstance(listed, list) or len(listed) != len(ranges):
        sys.exit("fork.documents must list exactly the excluded documents")
    by_page = {}
    for identity in identities:
        if (not isinstance(identity, list) or len(identity) < 2
                or type(identity[1]) not in (int, str) or not str(identity[1]).strip()):
            sys.exit("missing page identity in wikipedia/documents.jsonl")
        page = str(identity[1])
        if page in by_page:
            sys.exit("duplicate excluded page in wikipedia/documents.jsonl")
        by_page[page] = identity
    seen = set()
    for doc in listed:
        if isinstance(doc, str):
            page = doc
        elif isinstance(doc, list) and len(doc) >= 2:
            page = str(doc[1])
            if loo_eval.canonical(doc) != loo_eval.canonical(by_page.get(page)):
                sys.exit("fork.documents identity disagrees with control.exclude.wikipedia")
        else:
            sys.exit("invalid page identity in fork.documents")
        if page not in by_page or page in seen:
            sys.exit("fork.documents disagrees with control.exclude.wikipedia")
        seen.add(page)
    return set(by_page)


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument(
        "--data", required=True, help="prepared Wikipedia data directory"
    )
    p.add_argument(
        "--original",
        required=True,
        help="original run directory with base-model.pt",
    )
    p.add_argument(
        "--fork",
        required=True,
        help="fork directory with base-model.pt and chain.jsonl",
    )
    p.add_argument(
        "--entity",
        default="3I/ATLAS",
        help="entity to evaluate for near-duplicate leakage",
    )
    p.add_argument(
        "--alias",
        nargs="*",
        default=[],
        help="explicit entity aliases to search for",
    )
    p.add_argument(
        "--control-entities",
        nargs="*",
        default=["1I/ʻOumuamua", "1I/'Oumuamua", "2I/Borisov"],
        help="comparison terms (not matched for rarity)",
    )
    p.add_argument(
        "--seed",
        type=int,
        default=1234,
        help="random seed for bootstrap and permutation significance tests (default: 1234)",
    )
    p.add_argument(
        "--sample-check",
        help="optional path to hand-checked validation sample JSON file",
    )
    p.add_argument(
        "--out-filter",
        help="optional path for proposed secondary ranges",
    )
    a = p.parse_args()

    from tokenizers import Tokenizer

    original_config, ctx = ovl._chat_config(Path(a.original))
    fork_config, fork_ctx = ovl._chat_config(Path(a.fork))
    if ctx != fork_ctx or original_config != fork_config:
        p.error("original and fork must have matching model configurations and context lengths")

    tok_path = Path(a.data) / "tokenizer" / "tokenizer.json"
    if not tok_path.is_file():
        sys.exit(f"tokenizer not found at {tok_path}")
    tok_bytes = tok_path.read_bytes()
    tokenizer_sha256 = hashlib.sha256(tok_bytes).hexdigest()
    tokenizer = Tokenizer.from_file(str(tok_path))

    fork_chain = loo_eval.read_chain("fork", a.fork)
    _, _, fork_entry = loo_eval.check_fork(fork_chain)
    excluded_pages = resolve_excluded_pages(a.data, fork_chain[0], fork_entry)
    cursor = fork_entry["control"]["cursor"]

    # 1. Scan target and control entity mentions in one single-pass chunked scan
    patterns = build_entity_patterns(
        tokenizer, a.entity, extra_aliases=a.alias
    )
    pattern_groups = {"__target__": patterns}
    control_keys = []
    for i, c_entity in enumerate(a.control_entities):
        key = f"control:{i}"
        control_keys.append((key, c_entity))
        pattern_groups[key] = build_entity_patterns(tokenizer, c_entity)

    scanned = scan_pattern_groups(
        a.data, pattern_groups, excluded_pages=excluded_pages, ctx=ctx
    )
    windows = deduplicate_windows(scanned["__target__"])

    # 2. Deduplicate per-control windows and combined control pool
    control_by_entity_windows = {}
    control_raw = []
    for key, c_entity in control_keys:
        c_raw = scanned[key]
        control_by_entity_windows[c_entity] = deduplicate_windows(c_raw)
        control_raw.extend(c_raw)
    control_windows = deduplicate_windows(control_raw)

    # 3. Load models
    model_orig = load_model(Path(a.original) / "base-model.pt", original_config)
    model_fork = load_model(Path(a.fork) / "base-model.pt", fork_config)
    tok_stream, mask_stream = stream_arrays(Path(a.data) / "wikipedia")

    # 4. Evaluate target passage losses
    target_results = []
    for w in windows:
        res = eval_passage_loss_and_tokens(
            model_orig, model_fork, tok_stream, mask_stream, w, tokenizer
        )
        if res:
            target_results.append({**w, **res})

    # 5. Evaluate control passage losses
    control_results = []
    for w in control_windows:
        res = eval_passage_loss_and_tokens(
            model_orig, model_fork, tok_stream, mask_stream, w
        )
        if res:
            control_results.append({**w, **res})

    target_articles = sorted({w["page_id"] for w in target_results})
    control_articles = sorted({w["page_id"] for w in control_results})
    control_counts_by_entity = {}
    for c_entity, c_wins in control_by_entity_windows.items():
        # Another control in the same window can be scored even if this one is masked.
        kept = []
        for w in c_wins:
            offset = w["window_start"]
            if any(mask_stream[offset + s : offset + e].any() for s, e in w["mention_spans"]):
                kept.append(w)
        control_counts_by_entity[c_entity] = {
            "windows": len(kept),
            "documents": len({w["page_id"] for w in kept}),
        }

    # 6. Statistical significance (document-clustered bootstrap and permutation test)
    target_deltas = [r["mention_delta"] for r in target_results]
    control_deltas = [r["mention_delta"] for r in control_results]
    stats = compute_bootstrap_significance(
        target_deltas,
        control_deltas,
        seed=a.seed,
        target_page_ids=[r["page_id"] for r in target_results],
        control_page_ids=[r["page_id"] for r in control_results],
    )

    # 7. Generate filter specification
    filter_spec = make_topic_filter_spec(
        a.entity,
        patterns,
        windows,
        stream_targets=ovl.targets(a.data, "wikipedia"),
        tokenizer_sha256=tokenizer_sha256,
        aliases=a.alias,
        sample_check_path=a.sample_check,
        primary_documents_excluded=excluded_pages,
    )
    filter_hash = spec_sha256(filter_spec)

    if a.out_filter:
        Path(a.out_filter).write_text(
            json.dumps(filter_spec, indent=2, sort_keys=True), encoding="utf-8"
        )

    # Count candidate windows before merging ranges, independently of loss masking.
    starts = [w["target_start"] for w in windows if w["target_len"] > 0]
    report = {
        "run_pair_verified": False,
        "context": ctx,
        "entity": a.entity,
        "aliases": a.alias,
        "control_entities": a.control_entities,
        "controls_matched_for_rarity": False,
        "primary_documents_excluded": sorted(list(excluded_pages)),
        "near_duplicate_mentions_found": len(target_results),
        "near_duplicate_documents_found": len(target_articles),
        "articles_with_mentions": target_articles,
        "control_mentions_found": len(control_results),
        "control_documents_found": len(control_articles),
        "control_counts_by_entity": control_counts_by_entity,
        "control_articles_with_mentions": control_articles,
        "statistics": stats,
        "fork_boundary": {
            "cursor": cursor,
            "earliest_target_start": min(starts, default=None),
            "windows_before_cursor": sum(start < cursor for start in starts),
            "windows_at_or_after_cursor": sum(start >= cursor for start in starts),
        },
        "topic_filter_ranges": filter_spec["excluded_ranges_count"],
        "topic_filter_spec_sha256": filter_hash,
        "sample_attribution_map": target_results[0]["token_attributions"]
        if target_results
        else [],
    }
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
