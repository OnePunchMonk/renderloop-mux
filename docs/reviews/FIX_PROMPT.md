Fix the council review findings in docs/reviews/codex.md, docs/reviews/cursor.md, docs/reviews/mistral.md.
Only fix findings in YOUR folders (given in your prompt). For cross-folder interface issues, fix your side to match INTERFACES.md; if INTERFACES.md itself must change, write the proposed change to docs/reviews/INTERFACE_CHANGES_<you>.md instead of editing it.
If a finding is wrong, do not change code; explain why in your summary. Keep AGENTS.md rules: no running, no installs, no pytest, no git.
End with a table: finding (reviewer #) | fixed / rejected (why) | file.
