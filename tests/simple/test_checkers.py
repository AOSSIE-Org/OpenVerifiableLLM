"""CPU tests for simple/checkers.py: registration by a merged pull request, the ledger and the bound.
Offline: a temporary git repository stands in for main, and a fake lookup for GitHub's merged_at."""
import base64
import hashlib
import io
import json
import os
from pathlib import Path
import subprocess
import sys

import pytest

pytest.importorskip("cryptography")
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "simple"))
import beacon  # noqa: E402
import checkers  # noqa: E402
import receipt  # noqa: E402

ANCHOR = Path(__file__).resolve().parent / "fixtures" / "simple-run-anchor.json"
ROUND = 33803213
SIG = "96e8f240423fbf4413bc2b4307c21997415c54fcd4a41e7bb0737725f983677179567037f503ddea716ada317e63a845"
SIG_NEXT_ROUND = "8cde408717873190727ec905e584cadeaf2e80cf93805d5e3b9cc6878ccef4c57ebcb0a320bf907b8f554d5589bd543a"
ROUNDS = {str(ROUND): SIG, str(ROUND + 1): SIG_NEXT_ROUND}
MERGED = beacon.round_time(ROUND) - checkers.MARGIN - 1  # a merge time whose round is ROUND
DAY = 86400


def fp_of(key):
    return receipt.fingerprint(receipt.public_hex(key))


def reg(key, m=1, merged_at=MERGED, k=1):
    return {"key_fp": fp_of(key), "commit": "c" * 40, "pr": 1, "merged_at": merged_at,
            "envelope": checkers.register(key, ANCHOR, k, m)}


def signed(key, tmp_path, j=1, rnd=ROUND, sig=SIG, match=True, k=1, position=None):
    """(name, bytes) of key's receipt for check j, signed from a verify report with that outcome."""
    head = receipt.release_of(ANCHOR)["chain_head_sha256"]
    segments = receipt.drawn(hashlib.sha256(bytes.fromhex(sig)).digest(), head, fp_of(key), 37, j, k, position)
    anchor = {"anchor": "RUN/anchor.json", "match": True, "timestamps": {"freetsa": "ok", "digicert": "ok"}}
    line = {"result": "PASS" if match else "FAIL", "chain_head": json.loads(ANCHOR.read_text())["final_state"],
            "checks": [anchor] + [{"segment": [s, s + 1], "match": match} for s in segments]}
    report = tmp_path / "local-verifications.jsonl"
    report.write_text(json.dumps(line) + "\n")
    env = receipt.sign_receipt(key, ANCHOR, rnd, sig, report, j, k, position)
    return f"{fp_of(key)[:8]}-{j}-{rnd}-{position}", json.dumps(env).encode()


def git_repo(path):
    """A repository isolated from the user's git config: functions that run git in it and commit to it."""
    env = dict(os.environ, GIT_CONFIG_GLOBAL=os.devnull, GIT_CONFIG_NOSYSTEM="1", GIT_AUTHOR_NAME="a",
               GIT_AUTHOR_EMAIL="a@example.com", GIT_COMMITTER_NAME="GitHub", GIT_COMMITTER_EMAIL="noreply@github.com")

    def git(*args):
        return subprocess.run(["git", "-C", str(path), *args], env=env, capture_output=True, check=True).stdout

    def commit(*files, rm=()):
        for name, text in files:
            (path / name).parent.mkdir(parents=True, exist_ok=True)
            (path / name).write_text(text)
        for name in rm:
            (path / name).unlink()
        git("add", "-A"); git("commit", "-q", "-m", "change")
        return git("rev-parse", "HEAD").decode().strip()
    path.mkdir()
    git("init", "-q", "-b", "main")
    commit(("README.md", "x"))
    return git, commit


def reg_file(key):
    return f"checkers/{fp_of(key)}.json", json.dumps(checkers.register(key, ANCHOR, 1, 1))


def campaign_file(close=MERGED):
    """checkers/campaigns/ANCHOR_SHA256.json with this close time; its round is then ROUND."""
    release = receipt.release_of(ANCHOR)
    return (f"checkers/campaigns/{release['anchor_sha256']}.json",
            json.dumps({"schema": checkers.CAMPAIGN_SCHEMA, "release": release, "close": close}))


def campaign(close=MERGED, merged_at=MERGED - DAY):
    return {"commit": "d" * 40, "pr": 2, "merged_at": merged_at, "body": json.loads(campaign_file(close)[1])}


@pytest.fixture
def key():
    return Ed25519PrivateKey.generate()


def test_bound_matches_the_hypergeometric_table():
    assert [checkers.max_forged(37, [1] * d) for d in (0, 1, 2, 10, 30, 50, 100)] == [37, 35, 28, 9, 3, 2, 1]
    assert checkers.max_forged(37, [37]) == 0
    assert checkers.max_forged(20, [1]) == 18  # 19 forged: missed with probability 1/20, which is not above 0.05


def test_registration_is_signed_and_names_its_release(key):
    env, release = checkers.register(key, ANCHOR, 2, 3), receipt.release_of(ANCHOR)
    assert checkers.read_registration(env, fp_of(key), release)["m"] == 3
    assert checkers.read_registration(env, fp_of(key), dict(release, anchor_sha256="0" * 64)) is None
    with pytest.raises(receipt.Invalid, match="file name"):
        checkers.read_registration(env, "0" * 64, release)
    body = json.loads(base64.b64decode(env["payload"]))
    env["payload"] = base64.b64encode(receipt.canonical(dict(body, m=1))).decode()
    with pytest.raises(receipt.Invalid, match="signature verification failed"):
        checkers.read_registration(env, fp_of(key), release)
    other_schema = receipt.seal(key, checkers.REG_TYPE, dict(body, schema="x"))
    with pytest.raises(receipt.Invalid, match="not a checker registration"):
        checkers.read_registration(other_schema, fp_of(key), release)
    for k, m in ((38, 1), (0, 1), (1, 0), (1, checkers.MAX_M + 1)):
        with pytest.raises(receipt.Invalid, match="bad k"):
            checkers.register(key, ANCHOR, k, m)


def test_registry_takes_each_keys_first_merged_registration(tmp_path, key):
    _, commit = git_repo(tmp_path / "repo")
    b, c = Ed25519PrivateKey.generate(), Ed25519PrivateKey.generate()
    first = commit(reg_file(key))
    commit(rm=[reg_file(key)[0]])
    again = commit(reg_file(key))
    mixed = commit(reg_file(b), ("simple/x.py", ""))
    direct = commit(reg_file(c))
    camp = commit(campaign_file())
    merges = {first: (7, MERGED), again: (8, MERGED + DAY), mixed: (9, MERGED), camp: (10, MERGED - DAY)}

    def merge(sha):
        if sha not in merges:
            raise receipt.Invalid("not the merge of a pull request")
        return merges[sha]
    regs, rejected, campaigns = checkers.registry(tmp_path / "repo", "main", merge)
    assert [(r["key_fp"], r["commit"], r["pr"]) for r in regs] == [(fp_of(key), first, 7)]
    anchor_sha = receipt.release_of(ANCHOR)["anchor_sha256"]
    assert (campaigns[anchor_sha]["pr"], campaigns[anchor_sha]["body"]["close"]) == (10, MERGED)
    assert [(x["commit"], x["reason"][:25]) for x in rejected] == [
        (mixed, "the commit that added it "), (direct, "not the merge of a pull r")]

    def offline(sha):
        raise OSError("network is down")
    with pytest.raises(OSError):
        checkers.registry(tmp_path / "repo", "main", offline)


def test_registry_lists_merge_commits_and_renames_whatever_the_git_config_says(tmp_path, key):
    git, commit = git_repo(tmp_path / "repo")
    git("config", "log.diffMerges", "off")
    git("checkout", "-q", "-b", "registration")
    commit(reg_file(key))
    git("checkout", "-q", "main")
    commit(("other.txt", "x"))
    git("merge", "-q", "--no-ff", "-m", "merge", "registration")
    merged = git("rev-parse", "HEAD").decode().strip()
    swap = commit(reg_file(Ed25519PrivateKey.generate()), rm=[reg_file(key)[0]])  # git sees a rename
    regs, rejected = checkers.registry(tmp_path / "repo", "main", lambda sha: (1, MERGED))[:2]
    assert ([r["commit"] for r in regs], [x["commit"] for x in rejected]) == ([merged], [swap])


def test_a_folder_name_with_a_space_is_not_another_keys_registration(tmp_path, key):
    _, commit = git_repo(tmp_path / "repo")
    path, text = reg_file(key)
    commit((f"checkers/x {path}", text))
    real = commit((path, text))
    regs, rejected = checkers.registry(tmp_path / "repo", "main", lambda sha: (1, MERGED))[:2]
    assert ([r["commit"] for r in regs], rejected) == ([real], [])


def test_github_merge_takes_only_a_pull_request_merged_into_main(monkeypatch):
    sha = "a" * 40
    pr = {"number": 5, "merge_commit_sha": sha, "merged_at": "2026-12-01T00:00:00Z", "base": {"ref": "main"}}

    def ask(answer):
        body = answer if isinstance(answer, bytes) else json.dumps(answer).encode()
        monkeypatch.setattr(checkers.urllib.request, "urlopen", lambda req, timeout: io.BytesIO(body))
        return checkers.github_merge(sha)
    assert ask([dict(pr, number=4, merged_at=None), pr]) == (5, 1796083200)
    for other in ([], [dict(pr, base={"ref": "dev"})], [dict(pr, merge_commit_sha="b" * 40)], [dict(pr, merged_at=None)]):
        with pytest.raises(receipt.Invalid, match="not the merge of a pull request into main"):
            ask(other)
    for broken in (b"<html>", b"", {"message": "Not Found"}, [{"number": 5}]):  # never "not merged"
        with pytest.raises(OSError, match="unexpected answer from GitHub"):
            ask(broken)


def test_ledger_lists_every_registered_check(tmp_path, key):
    regs, fp = [reg(key, m=2)], fp_of(key)
    first = signed(key, tmp_path, j=1)
    out = checkers.ledger(ANCHOR, regs, [first], ROUNDS, MERGED + 14 * DAY - 1, {fp})
    assert [c["status"] for c in out["keys"][0]["checks"]] == ["MATCH", "PENDING"]
    assert (out["verdict"], out["keys"][0]["round"], out["rejected"]) == ("INCOMPLETE", ROUND, [])
    out = checkers.ledger(ANCHOR, regs, [first], ROUNDS, MERGED + 14 * DAY, {fp})
    assert out["keys"][0]["checks"][1]["status"] == "MISSING" and len(out["keys"][0]["checks"][1]["segments"]) == 1
    late = signed(key, tmp_path, j=2)
    out = checkers.ledger(ANCHOR, regs, [first, late], ROUNDS, MERGED + 15 * DAY, {fp})
    assert (out["verdict"], out["bound"]["max_forged_segments"]) == ("CLEAN", 28)
    assert checkers.ledger(ANCHOR, regs, [first, late], ROUNDS, MERGED + 15 * DAY)["verdict"] == "INCOMPLETE"
    with pytest.raises(receipt.Invalid, match="no registration"):
        checkers.ledger(ANCHOR, regs, [first, late], ROUNDS, MERGED, {fp, "0" * 64})


def test_matching_checks_are_not_clean_while_a_round_is_unverified(tmp_path, key, monkeypatch):
    regs, fp, done = [reg(key, m=2)], fp_of(key), MERGED + 15 * DAY
    every_check = [signed(key, tmp_path, j=1), signed(key, tmp_path, j=2)]
    assert checkers.ledger(ANCHOR, regs, every_check, ROUNDS, done, {fp})["verdict"] == "CLEAN"
    monkeypatch.setitem(sys.modules, "py_ecc.bls.hash_to_curve", None)  # as if py_ecc were not installed
    with pytest.raises(RuntimeError, match="py_ecc is needed"):
        checkers.ledger(ANCHOR, regs, every_check, ROUNDS, done, {fp})
    out = checkers.ledger(ANCHOR, regs, every_check, ROUNDS, done, {fp}, require_bls=False)
    assert [c["status"] for c in out["keys"][0]["checks"]] == ["MATCH", "MATCH"]
    assert (out["verdict"], out["beacon_bls_verified"]) == ("UNVERIFIED_BEACON", False)


def test_receipts_for_a_check_that_was_not_registered_do_not_count(tmp_path, key):
    other_round = signed(key, tmp_path, rnd=ROUND + 1, sig=SIG_NEXT_ROUND)  # VALID for receipt.py
    assert receipt.verify_receipt(json.loads(other_round[1]), ANCHOR, ROUNDS)["verdict"] == "VALID"
    stranger = signed(Ed25519PrivateKey.generate(), tmp_path)
    other_j, other_k = signed(key, tmp_path, j=2), signed(key, tmp_path, k=2)
    out = checkers.ledger(ANCHOR, [reg(key)], [other_round, other_j, other_k, stranger], ROUNDS, MERGED, {fp_of(key)})
    assert [x["reason"][:30] for x in out["rejected"]] == ["its registration assigns round"] * 3 + ["its key has no registration fo"]
    assert out["keys"][0]["checks"][0]["status"] == "PENDING"


def test_different_receipts_for_one_draw_are_a_conflict(tmp_path, key):
    match, mismatch = signed(key, tmp_path), signed(key, tmp_path, match=False)
    out = checkers.ledger(ANCHOR, [reg(key)], [match, match], ROUNDS, MERGED, {fp_of(key)})
    assert out["keys"][0]["checks"][0]["status"] == "MATCH"
    out = checkers.ledger(ANCHOR, [reg(key)], [match, mismatch], ROUNDS, MERGED, {fp_of(key)})
    assert (out["keys"][0]["checks"][0]["status"], out["verdict"]) == ("CONFLICT", "DISPUTED")


def test_a_round_missing_from_the_rounds_file_is_listed(tmp_path, key):
    out = checkers.ledger(ANCHOR, [reg(key)], [signed(key, tmp_path)], {}, MERGED, {fp_of(key)})
    assert (out["rounds_needed"], out["verdict"], out["keys"][0]["checks"][0]["segments"]) == ([ROUND], "INCOMPLETE", None)
    assert "not in the rounds file" in out["rejected"][0]["reason"]
    # The registration keeps its entry, receipt or not: PENDING, then MISSING after 14 days. The ledger's
    # --allow-unverified-beacon (require_bls=False) is about BLS: a receipt without its round still doesn't
    # count, as receipt.py's WELL_FORMED doesn't.
    for receipts in ([], [signed(key, tmp_path)]):
        for now, status in ((MERGED, "PENDING"), (MERGED + 14 * DAY, "MISSING")):
            for require_bls in (True, False):
                out = checkers.ledger(ANCHOR, [reg(key)], receipts, {}, now, {fp_of(key)}, require_bls=require_bls)
                assert [(k["key_fp"], [c["status"] for c in k["checks"]]) for k in out["keys"]] == [(fp_of(key), [status])]
                assert (out["rounds_needed"], out["verdict"], len(out["rejected"])) == ([ROUND], "INCOMPLETE", len(receipts))
    other = reg(Ed25519PrivateKey.generate(), merged_at=MERGED + 3)  # nobody counts on this key, but its round is missing
    out = checkers.ledger(ANCHOR, [reg(key), other], [signed(key, tmp_path)], {str(ROUND): SIG}, MERGED, {fp_of(key)})
    assert (out["rounds_needed"], out["verdict"]) == ([ROUND + 1], "INCOMPLETE")


def test_cli_register_then_ledger(tmp_path, monkeypatch, capsys):
    _, commit = git_repo(tmp_path / "repo")
    keyfile = tmp_path / "checker.key"
    receipt.keygen(keyfile)
    args = ["register", "--key", str(keyfile), "--anchor", str(ANCHOR), "--m", "1", "--dir", str(tmp_path / "repo" / "checkers")]
    assert checkers.main(args) == 0
    assert checkers.main(args) == 1  # the file exists already
    (path,) = (tmp_path / "repo" / "checkers").iterdir()
    commit((f"checkers/{path.name}", path.read_text()))
    monkeypatch.setattr(checkers, "github_merge", lambda sha, repo: (5, MERGED))
    (tmp_path / "rounds.json").write_text(json.dumps(ROUNDS))
    capsys.readouterr()
    assert checkers.main(["ledger", "--anchor", str(ANCHOR), "--rounds", str(tmp_path / "rounds.json"),
                          "--repo", str(tmp_path / "repo"), "--now", str(MERGED + 15 * DAY)]) == 0
    out = json.loads(capsys.readouterr().out)
    assert (out["keys"][0]["pr"], out["keys"][0]["checks"][0]["status"]) == (5, "MISSING")


def test_campaign_checks_draw_distinct_segments_from_one_round(tmp_path):
    a, b, c = (Ed25519PrivateKey.generate() for _ in range(3))
    # a registers last, with 2 checks of 2 segments. c registers after the close: it draws ROUND + 1 on its own.
    joined, late = [reg(a, m=2, k=2, merged_at=MERGED - 50), reg(b, merged_at=MERGED - 90)], reg(c, merged_at=MERGED + 3)
    fps = {fp_of(k) for k in (a, b, c)}
    out = checkers.ledger(ANCHOR, [*joined, late], [], ROUNDS, MERGED, fps, campaign=campaign())
    by = {k["key_fp"]: k for k in out["keys"]}
    checks = by[fp_of(b)]["checks"] + by[fp_of(a)]["checks"]
    assert (out["campaign"]["round"], out["campaign"]["positions"]) == (ROUND, 5)
    assert [x["position"] for x in checks] == [0, 1, 3] and len({s for x in checks for s in x["segments"]}) == 5
    assert by[fp_of(c)]["round"] == ROUND + 1 and by[fp_of(c)]["checks"][0]["position"] is None
    for now, status in ((MERGED + 14 * DAY - 1, "PENDING"), (MERGED + 14 * DAY, "MISSING")):  # 14 days from the close
        out = checkers.ledger(ANCHOR, joined, [], ROUNDS, now, campaign=campaign())
        assert {x["status"] for k in out["keys"] for x in k["checks"]} == {status}

    receipts = [signed(b, tmp_path, position=0), signed(a, tmp_path, j=1, k=2, position=1),
                signed(a, tmp_path, j=2, k=2, position=3), signed(c, tmp_path, rnd=ROUND + 1, sig=SIG_NEXT_ROUND)]
    wrong = [signed(a, tmp_path, j=1, k=2, position=0), signed(a, tmp_path, j=1, k=2),
             signed(c, tmp_path, rnd=ROUND, position=3)]
    out = checkers.ledger(ANCHOR, [*joined, late], receipts + wrong, ROUNDS, MERGED + DAY, fps, campaign=campaign())
    assert [x["status"] for k in out["keys"] for x in k["checks"]] == ["MATCH"] * 4
    assert [x["reason"][:28] for x in out["rejected"]] == ["its campaign position is not"] * 2 + ["its registration assigns rou"]
    assert (out["verdict"], out["bound"]["campaign_segments_covered"], out["bound"]["independent_match_checks"]) == ("CLEAN", 5, 4)
    assert out["bound"]["max_forged_segments"] == checkers.max_forged(37, [5, 1])


def test_a_campaign_holds_one_position_per_segment_and_the_last_check_wraps(tmp_path):
    a, b = Ed25519PrivateKey.generate(), Ed25519PrivateKey.generate()
    # 37 segments: a takes positions 0..29 and b 30..39, so b's last 3 positions wrap to 0..2.
    regs = [reg(a, k=30, merged_at=MERGED - 90), reg(b, k=10, merged_at=MERGED - 50)]
    receipts = [signed(a, tmp_path, k=30, position=0), signed(b, tmp_path, k=10, position=30)]
    out = checkers.ledger(ANCHOR, regs, receipts, ROUNDS, MERGED + DAY, {fp_of(a), fp_of(b)}, campaign=campaign())
    by = {k["key_fp"]: k["checks"][0] for k in out["keys"]}
    assert (by[fp_of(a)]["position"], by[fp_of(b)]["position"]) == (0, 30)
    assert len(set(by[fp_of(a)]["segments"]) & set(by[fp_of(b)]["segments"])) == 3
    assert (out["campaign"]["positions"], out["campaign"]["distinct_segments"]) == (40, 37)
    assert (out["bound"]["campaign_match_positions"], out["bound"]["campaign_segments_covered"]) == (40, 37)
    assert (out["verdict"], out["bound"]["max_forged_segments"]) == ("CLEAN", 0)


@pytest.mark.parametrize("merged_at", [MERGED - 2 * DAY, MERGED - DAY, MERGED])  # before the file, with it, at the close
def test_a_campaign_does_not_re_roll_a_registration_merged_outside_it(key, merged_at):
    out = checkers.ledger(ANCHOR, [reg(key, merged_at=merged_at)], [], ROUNDS, MERGED, {fp_of(key)}, campaign=campaign())
    k = out["keys"][0]
    assert (k["campaign"], k["round"], k["checks"][0]["position"]) == (False, checkers.round_for(merged_at), None)
    assert out["campaign"]["positions"] == 0


@pytest.mark.parametrize("change, reason", [
    ({"merged_at": MERGED}, "the campaign file was merged after its close time"),
    ({"body": {**campaign()["body"], "release": {}}}, "not a campaign file for this release"),
    ({"body": {**campaign()["body"], "close": float(MERGED)}}, "not a campaign file for this release"),
    ({"body": []}, "not a campaign file for this release"),
])
def test_a_bad_campaign_file_is_listed_and_ignored(tmp_path, key, change, reason):
    out = checkers.ledger(ANCHOR, [reg(key)], [signed(key, tmp_path)], ROUNDS, MERGED, {fp_of(key)},
                          campaign={**campaign(), **change})
    assert out["campaign"] is None and out["rejected"][0]["reason"] == reason
    assert out["keys"][0]["checks"][0]["status"] == "MATCH"


def test_checks_needed_for_the_release():
    assert [checkers.checks_needed(37, f) for f in (1, 3, 5, 10)] == [(110, 36), (36, 23), (21, 16), (10, 9)]
    assert checkers.checks_needed(37, 1, k=3) == (36, 12)
    with pytest.raises(receipt.Invalid):
        checkers.checks_needed(37, 0)


def test_cli_campaign(tmp_path):
    args = ["campaign", "--anchor", str(ANCHOR), "--dir", str(tmp_path), "--close"]
    assert checkers.main([*args, str(MERGED)]) == 1  # in the past
    assert checkers.main([*args, "4102444800"]) == 0
    name, text = campaign_file(close=4102444800)
    assert json.loads((tmp_path / name.removeprefix("checkers/")).read_text()) == json.loads(text)


def test_cli_ledger_when_registrations_exceed_the_segments(tmp_path, monkeypatch, capsys):
    # 40 people register one check each in a campaign on 37 segments, so positions 37..39 start the order again.
    _, commit = git_repo(tmp_path / "repo")
    merges = {commit(campaign_file()): (1, MERGED - 5000)}
    keys = [Ed25519PrivateKey.generate() for _ in range(40)]
    for i, key in enumerate(keys):
        merges[commit(reg_file(key))] = (i + 2, MERGED - 1000 + i)  # merged in this order, before the close
    monkeypatch.setattr(checkers, "github_merge", lambda sha, repo: merges[sha])
    (tmp_path / "rounds.json").write_text(json.dumps(ROUNDS))
    (tmp_path / "receipts").mkdir()
    for i, key in enumerate(keys):
        name, data = signed(key, tmp_path, position=i)
        (tmp_path / "receipts" / f"{name}.json").write_bytes(data)
    capsys.readouterr()
    assert checkers.main(["ledger", "--anchor", str(ANCHOR), "--rounds", str(tmp_path / "rounds.json"),
                          "--receipts", str(tmp_path / "receipts"), "--repo", str(tmp_path / "repo"),
                          "--now", str(MERGED + DAY), "--independent", *map(fp_of, keys)]) == 0
    out = json.loads(capsys.readouterr().out)
    drew = {c["position"]: c["segments"] for k in out["keys"] for c in k["checks"]}
    assert (out["campaign"]["positions"], out["campaign"]["distinct_segments"], sorted(drew)) == (40, 37, list(range(40)))
    assert len({s for p in range(37) for s in drew[p]}) == 37
    assert [drew[p] for p in (37, 38, 39)] == [drew[p] for p in (0, 1, 2)]
    assert {c["status"] for k in out["keys"] for c in k["checks"]} == {"MATCH"}
    assert (out["bound"]["campaign_match_positions"], out["bound"]["campaign_segments_covered"]) == (40, 37)
    assert (out["verdict"], out["bound"]["max_forged_segments"], out["rejected"]) == ("CLEAN", 0, [])


def test_cli_plan(capsys):
    assert checkers.main(["plan", "--segments", "37", "--forged", "1"]) == 0
    out = json.loads(capsys.readouterr().out)
    assert (out["independent_checks"], out["campaign_checks"]) == (110, 36)
