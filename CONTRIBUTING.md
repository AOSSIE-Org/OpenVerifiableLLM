# Contributing

Start with [AOSSIE’s contribution guidelines](https://github.com/AOSSIE-Org/Info/blob/main/CONTRIBUTING.md).
Join [Discord](https://discord.gg/hjUhu33uAn) and link your GitHub account as described there.

## Choose one task

- **Check the release.** [Run the laptop check](README.md#check-the-release-on-a-cpu) or
  [replay a segment](docs/verify.md#2-one-segment-one-click). You can report a result without a PR.
- **Improve a guide.** Try a command from a fresh directory. Record the first step that fails,
  the expected output and the actual output. Remove credentials and private paths.
- **Fix the verifier.** Use the [Python 3.12 setup](README.md#setup). Run the CPU tests and Ruff.
  Include an honest case and a tampered case. See the [rules for changes](README.md#rules-for-changes).
- **Improve the site.** Use the [frontend setup](frontend/README.md#commands). Test the built site
  as well as the source. The evidence snapshot is already in the repository.

## Before opening a pull request

1. Search [issues](https://github.com/AOSSIE-Org/OpenVerifiableLLM/issues) and
   [pull requests](https://github.com/AOSSIE-Org/OpenVerifiableLLM/pulls). Help with an existing
   PR if it covers the same work. See the [roadmap](docs/roadmap.md#next) for priorities.
2. Small fixes can go straight to a PR. For larger changes, discuss the approach on an issue and
   follow AOSSIE’s assignment process. Discuss any change to the published hashes before coding.
3. Fork the repository. Create a branch from `main`. Make one focused change and update the
   relevant guide if commands or behaviour change.
4. Run the checks for the affected area. Use a conventional commit such as `docs: clarify CPU output`.
   Rebase on upstream `main` and open the PR against `main`. Complete the template, including
   which tools you used and how. Describe what you tested.
5. Address each CodeRabbit comment before requesting maintainer review. Announce the PR in the
   [project channel](https://discord.com/channels/1022871757289422898/1472946773235466443).

[Report a bug](README.md#bug-reports) · [Report a security problem privately](SECURITY.md)
