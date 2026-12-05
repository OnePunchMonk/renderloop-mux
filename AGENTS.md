# Rules for coding agents in this repo
- Write code only. Do NOT run training, GPU jobs, Modal deploys, pip installs, pytest, or any network calls.
- Do NOT git commit, push, or create remotes.
- Stay inside your assigned folders (see your prompt). Do not edit other folders.
- Python 3.11, type hints, small modules, no placeholders that pretend to work: if something needs verification against an upstream repo, raise NotImplementedError with a clear TODO naming the exact upstream file to check.
- Spec: SPEC.md. Shared interfaces: INTERFACES.md. Follow them exactly.
