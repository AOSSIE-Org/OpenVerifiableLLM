# OpenVerifiableLLM: check one training segment

Recomputes a random segment of the published OpenVerifiableLLM training run bit for bit and
prints MATCH or MISMATCH. Use an **RTX 5090** (the training GPU type). It takes about an hour
(a 22 GB download, which depends on the host's network, then about 20 minutes of training) and
originally cost about US$1–1.50. Check the current rental rate before you start.

1. Deploy on an RTX 5090 with this template (60 GB container disk, no volume needed).
2. Open **Logs** immediately or run `tail -f /workspace/check.log` in the web terminal.
   Watch for setup failures. Look for the overall `OVL check` result.
3. Save the result or error. **Terminate the pod even if the check fails.**
4. You can share the result and how you chose the segment in the project Discord.

In the environment editor, set `K` to `3` for three random segments. Alternatively, set
`SEGMENTS` to `7 8` without quotes for two specific segments.
Segments 31, 33 and 35 check transitions without training updates.

What runs: `simple/checker_pod.sh` from the OpenVerifiableLLM repository at a fixed commit. It
downloads the release's own code from Hugging Face
(`AOSSIE/openverifiable-enwiki-20260901-20260918-r1-evidence`) at a fixed revision, then runs
its `verify_segment.sh`, which hash-checks the data and the checkpoint against the record. The
record, checkpoints and data come from the same revision. Check which script the template pins.
On `main`, PASS requires a successful replay, an anchor match and valid DigiCert and FreeTSA
timestamps. A segment MATCH alone is insufficient.
The checker does not post your result. Public downloads need no Hugging Face token.
The rental requires a RunPod account.

First real run (21 Oct 2026, fresh RTX 5090, driver 595.91.07): segment 8 MATCH in 1139 s.

Template start command:

```
bash -c "(curl -fsSL https://raw.githubusercontent.com/AOSSIE-Org/OpenVerifiableLLM/<commit>/simple/checker_pod.sh | bash 2>&1 | tee /workspace/check.log) & exec /start.sh"
```
