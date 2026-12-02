# Sweep sample copies and the macOS temp cleaner (2026-12-02)

Two samples of revision 73's stage-end sweep failed overnight with FileNotFoundError inside `bowen-mutant-*`.

- [ ] T-313 ⟨later⟩ **Copy without the old file dates.** `tools/mutant_runner.py` copies `src`, `config` and `tools`
  with `shutil.copytree`, whose default `copy2` keeps each file's dates, into the default temp folder; macOS deletes
  files there that look older than 3 days at about 03:35 each night, so a sample running then loses its config. Fix:
  `copy_function=shutil.copy`, or a temp folder under the repository's scratch. The file is in the engine hash, so the
  fix goes into the next engine batch; until then runs set `TMPDIR=$HOME/sweep_tmp` (`docs/two_mac_sweep.md`).
