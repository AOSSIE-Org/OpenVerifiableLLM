# Checker registrations

Each file here is one checker's signed registration for check receipts (`ovllm.checker-registration/v0`), named `<key_fp>.json`.

Create one with:

```bash
python simple/receipt.py keygen --out ~/.ovl/checker.key
python simple/receipt.py register --key ~/.ovl/checker.key --k 1 --m 3 --anchor RUN/anchor.json > checkers/<key_fp>.json
```

Open a pull request that adds only that file (`checkers/<key_fp>.json`). Once merged into `main`, its check schedule starts at `R0 = beacon.next_round(merged_at)`, and check `j` in `1..m` uses drand quicknet round `R0 + j`.

See [docs/design/check-receipts.md](../docs/design/check-receipts.md).
