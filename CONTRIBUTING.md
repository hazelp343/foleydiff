# Contributing to foleydiff

Thanks for taking the time to contribute! This is a small research-leaning
library, so the bar is "keep it simple, keep it tested".

## Development setup

```bash
git clone https://github.com/hazelp343/foleydiff.git
cd foleydiff
python -m venv .venv && source .venv/bin/activate

# CPU-only PyTorch keeps installs small; drop the index URL for a GPU build.
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -e ".[dev]"
pre-commit install
```

## The loop

```bash
pytest                 # run the test suite
ruff check .           # lint
ruff format .          # format
mypy                   # type-check
```

`scripts/check.sh` runs all of the above in one go.

## Guidelines

- **One concern per pull request.** Small, reviewable diffs merge faster.
- **Tests travel with code.** New behaviour needs a test; bug fixes need a
  regression test. Keep tests CPU-friendly and fast — use the `tiny` preset.
- **Type everything public.** Public functions and classes carry annotations;
  the deeply dynamic model internals are the only exempt area (see `mypy.ini`).
- **No heavyweight dependencies.** The runtime deps are PyTorch and NumPy. If
  you think a new dependency is warranted, open an issue first.
- **Document user-facing changes** in `CHANGELOG.md` under `Unreleased`.

## Commit messages

Conventional Commits are appreciated but not enforced (`feat:`, `fix:`,
`docs:`, `refactor:`...). Write messages that explain *why*, not just *what*.

## Reporting bugs

Open an issue with a minimal reproduction. The smaller the snippet, the faster
the fix.
