"""Parse and validate independent verification check lines against chain commitments.

Parses OVL check lines produced by simple/checker_pod.sh:
    OVL check PASS: segment 8 MATCH | anchor MATCH, timestamp OK | NVIDIA GeForce RTX 5090, 595.91.07 | torch 2.8.0+cu128 | final state 934d681c99e5 | release 96dc282a | 2026-10-21

Validates segment outcomes and bounds, anchor and timestamp status agreement,
final-state and release identifiers, and chain/anchor commitments, and stages
unreviewed records in RUN/reported-verifications.jsonl until reviewed.

Usage:
    python simple/check_line.py --run RUN --line "OVL check PASS: segment 8 MATCH | ..." --checker "community-pod-1"
    python simple/check_line.py --run RUN --file check_reports.txt
"""

import argparse
import hashlib
import json
import re
import sys
from pathlib import Path

from filelock import FileLock

sys.path.insert(0, str(Path(__file__).resolve().parent))
from ovl import read_chain


def parse_check_line(line: str) -> dict:
    """Parse a single OVL check line produced by checker_pod.sh into a structured dictionary."""
    line = line.strip()
    if not line.startswith("OVL check "):
        raise ValueError(f"Line does not start with 'OVL check ': {line[:40]}")

    parts = [p.strip() for p in line.split("|")]
    if len(parts) < 6:
        raise ValueError(f"Expected at least 6 pipe-separated sections, got {len(parts)}: {line}")

    # Section 0: OVL check <PASS|FAIL>: segment <K> <MATCH|MISMATCH>[, segment <J> ...]
    header = parts[0]
    m_head = re.match(r"^OVL check\s+([A-Z]+):\s*(.+)$", header)
    if not m_head:
        raise ValueError(f"Cannot parse check status header: '{header}'")
    overall_result = m_head.group(1)
    seg_part = m_head.group(2)

    segments = []
    for item in seg_part.split(","):
        item = item.strip()
        m_seg = re.match(r"^segment\s+(\d+)\s+([A-Z]+)$", item)
        if not m_seg:
            raise ValueError(f"Cannot parse segment item: '{item}'")
        segments.append((int(m_seg.group(1)), m_seg.group(2)))

    # Section 1: anchor <MATCH|MISMATCH>, <timestamp status>
    anchor_part = parts[1]
    m_anchor = re.search(r"\banchor\s+([A-Za-z]+)\b", anchor_part)
    anchor_status = m_anchor.group(1).upper() if m_anchor else ""
    timestamp_status = anchor_part.split(",", 1)[1].strip() if "," in anchor_part else ""

    # Section 2: <GPU>, <Driver> (or <GPU>)
    gpu_part = parts[2]
    if "," in gpu_part:
        gpu_name, driver = [x.strip() for x in gpu_part.split(",", 1)]
    else:
        gpu_name = gpu_part.strip()
        driver = "unknown"

    # Section 3: torch <version>
    torch_part = parts[3]
    m_torch = re.search(r"torch\s+(\S+)", torch_part)
    torch_version = m_torch.group(1) if m_torch else torch_part.strip()

    # Section 4: final state <prefix>
    state_part = parts[4]
    m_state = re.fullmatch(r"final state\s+([0-9a-fA-F]+)", state_part)
    final_state = m_state.group(1).lower() if m_state else ""

    # Section 5: release <commit>
    release_part = parts[5]
    m_rel = re.fullmatch(r"release\s+([0-9a-fA-F]+)", release_part)
    release_commit = m_rel.group(1).lower() if m_rel else ""

    # Section 6: date (if present)
    date_str = parts[6].strip() if len(parts) > 6 else ""

    return {
        "result": overall_result,
        "segments": segments,
        "anchor_status": anchor_status,
        "timestamp_status": timestamp_status,
        "gpu": gpu_name,
        "driver": driver,
        "torch": torch_version,
        "final_state": final_state,
        "release": release_commit,
        "date": date_str,
    }


def validate_check(parsed: dict, chain: list, anchor: dict = None) -> tuple[bool, str]:
    """Validate parsed check line fields against the run's chain and anchor."""
    if parsed["result"] != "PASS":
        return False, f"Check reported non-PASS status: {parsed['result']}"

    if not parsed["segments"]:
        return False, "Check reported no segments"

    for seg_idx, outcome in parsed["segments"]:
        if outcome != "MATCH":
            return False, f"Segment {seg_idx} reported non-MATCH outcome: {outcome}"
        total_segments = len(chain) - 1
        if not (0 <= seg_idx < total_segments):
            return False, f"Segment index {seg_idx} is out of bounds [0, {total_segments}) for chain"

    if parsed["anchor_status"] != "MATCH":
        return False, f"Anchor status must be MATCH, got {parsed['anchor_status']!r}"

    if parsed["timestamp_status"] != "timestamp OK":
        return False, f"Timestamp status must be 'timestamp OK', got {parsed['timestamp_status']!r}"

    final_state = parsed["final_state"]
    if not re.fullmatch(r"[0-9a-f]{8,64}", final_state):
        return False, f"Missing or unusable final state identifier: {final_state!r}"

    head_state = str(chain[-1].get("state", "")).lower()
    if not head_state.startswith(final_state):
        return False, (
            f"Final state prefix '{final_state}' does not match chain head state "
            f"'{head_state[:len(final_state)]}'"
        )

    release = parsed["release"]
    if not re.fullmatch(r"[0-9a-f]{7,40}", release):
        return False, f"Missing or unusable release identifier: {release!r}"

    if not isinstance(anchor, dict) or not anchor.get("chain_head_sha256"):
        return False, "Missing anchor or chain head digest"
    expected_entries = anchor.get("chain_entries")
    if len(chain) != expected_entries:
        return False, f"Chain length {len(chain)} differs from anchor {expected_entries}"

    expected_head = anchor["chain_head_sha256"]
    actual_head = hashlib.sha256(json.dumps(chain[-1], sort_keys=True).encode()).hexdigest()
    if actual_head != expected_head:
        return False, f"Chain head digest {actual_head} differs from anchor {expected_head}"

    return True, "OK"


def _normalize_line(line: str) -> str:
    return " ".join(line.split())


def to_canonical_record(parsed: dict, segment: int, checker: str, raw_line: str = "") -> dict:
    """Format into a verifications.jsonl record tagged as a self-reported paste line."""
    rec = {
        "checker": checker,
        "code": f"ovl.py {parsed['release']}",
        "driver": parsed["driver"],
        "gpu": parsed["gpu"],
        "replay_verified": False,
        "result": "MATCH",
        "segment": segment,
        "source": "reported_line",
    }
    if raw_line:
        rec["line_sha256"] = hashlib.sha256(_normalize_line(raw_line).encode("utf-8")).hexdigest()
    return rec


def _dedup_key(rec: dict) -> tuple:
    if "line_sha256" in rec:
        return (rec.get("segment"), rec.get("line_sha256"))
    return (
        rec.get("checker"),
        rec.get("segment"),
        rec.get("code"),
        rec.get("driver"),
        rec.get("gpu"),
        rec.get("result"),
    )


def main():
    p = argparse.ArgumentParser(description="Parse and validate independent verification check lines")
    p.add_argument("--run", required=True, help="Run directory containing chain.jsonl and anchor.json")
    p.add_argument("--line", help="Single OVL check line to parse and validate")
    p.add_argument("--file", help="Path to text file containing OVL check lines")
    p.add_argument("--checker", help="Checker name to emit reported-line record")
    p.add_argument("--append", action="store_true", help="Append validated records to RUN/reported-verifications.jsonl")
    p.add_argument("--json", action="store_true", help="Output validated records as JSON")
    a = p.parse_args()

    run = Path(a.run)
    chain = read_chain(run)
    total_segments = len(chain) - 1

    anchor_file = run / "anchor.json"
    try:
        anchor = json.loads(anchor_file.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as err:
        sys.exit(f"Cannot read {anchor_file}: {err}")
    if not isinstance(anchor, dict):
        sys.exit(f"{anchor_file} is invalid: expected a JSON object")

    lines = []
    if a.line:
        lines.append(a.line.strip())
    elif a.file:
        file_path = Path(a.file)
        if not file_path.is_file():
            sys.exit(f"Report file {file_path} not found")
        lines = [line.strip() for line in file_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    else:
        if not sys.stdin.isatty():
            lines = [line.strip() for line in sys.stdin if line.strip()]
        else:
            sys.exit("Provide --line, --file, or piped stdin")

    records = []
    seen_keys = set()
    validated_segments = set()
    total_valid_checks = 0
    batch_duplicates = 0

    for idx, raw_line in enumerate(lines, 1):
        if not raw_line.startswith("OVL check "):
            continue
        try:
            parsed = parse_check_line(raw_line)
            valid, msg = validate_check(parsed, chain, anchor)
            if not valid:
                print(f"Line {idx} INVALID: {msg}", file=sys.stderr)
                continue

            checker_name = a.checker or "independent-checker"
            for seg_idx, _ in parsed["segments"]:
                rec = to_canonical_record(parsed, seg_idx, checker_name, raw_line)
                key = _dedup_key(rec)
                if key in seen_keys:
                    batch_duplicates += 1
                    continue
                seen_keys.add(key)
                records.append(rec)
                validated_segments.add(seg_idx)
                total_valid_checks += 1
                if not a.json:
                    print(
                        f"REPORTED: segment {seg_idx} MATCH (replay unverified) | {rec['gpu']} ({rec['driver']}) "
                        f"| release {parsed['release']} | date {parsed['date']}"
                    )
        except Exception as e:
            print(f"Line {idx} ERROR: {e}", file=sys.stderr)

    if a.append and records:
        out_file = run / "reported-verifications.jsonl"
        with FileLock(str(out_file) + ".lock"):
            existing_keys = set()
            if out_file.is_file():
                for existing_line in out_file.read_text(encoding="utf-8").splitlines():
                    existing_line = existing_line.strip()
                    if existing_line:
                        existing_keys.add(_dedup_key(json.loads(existing_line)))
            to_append = [rec for rec in records if _dedup_key(rec) not in existing_keys]
            skipped = batch_duplicates + (len(records) - len(to_append))
            if to_append:
                with out_file.open("a", encoding="utf-8") as f:
                    for rec in to_append:
                        f.write(json.dumps(rec, sort_keys=True) + "\n")
        if to_append:
            print(f"Appended {len(to_append)} records to {out_file}", file=sys.stderr)
        if skipped:
            print(f"Skipped {skipped} duplicate check record(s)", file=sys.stderr)

    if a.json:
        print(json.dumps(records, indent=2))

    if total_segments > 0 and total_valid_checks > 0 and not a.json:
        print(
            f"\nSummary: {total_valid_checks} reported segment check(s) (replay unverified); "
            f"{len(validated_segments)}/{total_segments} unique segments"
        )
    if not records:
        sys.exit(1)


if __name__ == "__main__":
    main()
