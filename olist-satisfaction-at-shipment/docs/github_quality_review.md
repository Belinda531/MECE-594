# GitHub quality review: checklist and guidelines

Use this before submitting. Work top to bottom; each item has a **How to check** you can run. Tick the box only
when you have seen the evidence. Sections marked ★ are the ones most likely to cost marks or cause
real problems.

**Quick run (about 1 minute):**

```bash
make check                                   # ruff lint + format check + 44 tests
git ls-files | grep -E '\.(csv|gz|parquet|joblib|pkl|xlsx|env)$'   # must print NOTHING
git ls-files | grep -iE 'salt|secret|credential|\.env'              # must print NOTHING
grep -rn "OLIST_PIPELINE_SALT=" --include="*" . 2>/dev/null | grep -v "export\|README\|docs/"   # no hard-coded salt
```

---

## 1. ★ Repository contents and hygiene

- [ ] **No data committed.** Raw Olist CSVs, processed Parquet and fitted `.joblib` files are not tracked.
  *How to check:* the first command above prints nothing; `.gitignore` lists `data/raw/*`, `data/processed/*`,
  `artifacts/*.joblib`.
- [ ] **No secrets.** The hashing salt, API keys and `.env` files are not in the repo or in its history.
  *How to check:* second command above; `git log -p | grep -i salt` shows no real value. If a secret was ever
  committed, rotate it (it stays in history even after deletion).
- [ ] **No generated clutter:** no `__pycache__`, `.pytest_cache`, `.ruff_cache`, `.ipynb_checkpoints`,
  `.DS_Store`, `*.egg-info`.
- [ ] **Empty folders preserved with `.gitkeep`** (`data/raw`, `data/processed`, `artifacts`, `reports`).
- [ ] **Small repository.** `du -sh .git` is a few MB. Anything over 10 MB means data or binaries slipped in.
- [ ] **A `LICENSE` file** for your code, and a note on the dataset licence (see README section 11).
- [ ] **Meaningful history:** commits are small, messages say *what and why* ("Add as-of seller late-handoff
  rate"), not "update" or "fix stuff". Each teammate has commits under their own name.

## 2. ★ Folder structure

- [ ] Source code in `src/<package>/`, tests in `tests/`, config in `config/`, docs in `docs/`.
- [ ] One responsibility per module (loading, cleaning, features, history, split, privacy, preprocessing,
  validation, orchestration). No file over about 400 lines.
- [ ] No business logic in notebooks. Notebooks (if any) live in `notebooks/`, are numbered
  (`01_eda.ipynb`), run top-to-bottom, have outputs cleared or small, and **import** from `src/`.
- [ ] No duplicated code between notebooks and modules; no `final_v2_copy.py` files.
- [ ] Generated artifacts are written to `data/processed/`, `artifacts/`, `reports/`, never next to source files.
- [ ] Paths are relative to the repo root or come from `config.yaml`; no `C:\Users\...` or `/home/me/...`.

## 3. ★ Reproducibility

- [ ] **Fresh-clone test.** On a clean machine or new virtual environment:
  `git clone ... && python -m venv .venv && pip install -r requirements.txt && pip install -e . && make check`
  passes without manual steps.
- [ ] **One command builds the data:** `python -m olist_pipeline` (documented in README with the expected
  input files and runtime).
- [ ] **Dependencies declared** in `requirements.txt` / `pyproject.toml` with minimum versions; Python version
  stated; versions you actually tested are listed.
- [ ] **Randomness controlled:** a seed in config; model code uses it (`random_state=`).
- [ ] **Determinism proven:** run the pipeline twice (same salt) and compare outputs; they are identical.
- [ ] **Config over constants:** split dates, thresholds and windows live in `config/config.yaml`, not scattered
  in code. Unknown config keys raise an error.
- [ ] **CI passes** on the default branch (`.github/workflows/ci.yml`), and the badge or last run is green.
- [ ] **Tests do not need private data.** They use synthetic fixtures so reviewers can run them.
- [ ] **Generated docs are generated:** `docs/data_dictionary.md` and `reports/data_quality_report.md` come
  from the pipeline; if you change a feature, re-run and commit the refreshed docs.

## 4. ★ Code formatting and style

- [ ] `ruff format --check .` passes (formatter), `ruff check .` passes (linter). One tool, one configuration
  in `pyproject.toml`; line length 110.
- [ ] **Imports** grouped (standard library, third party, local) and sorted; no unused imports or variables.
- [ ] **Naming:** `snake_case` functions and variables, `PascalCase` classes, `UPPER_CASE` constants;
  names say what the thing *is* (`seller_hist_dissat_rate`, not `feat12`).
- [ ] **Type hints** on public function signatures; `from __future__ import annotations` at the top.
- [ ] **Functions are small and pure** where possible: take data in, return data out, no hidden global state.
  A function that reads files, transforms and writes in one go is hard to test.
- [ ] **No magic numbers.** `0.995`, `20.0`, `90` are named config values or constants with a comment.
- [ ] **Comments explain *why*, not *what*** (`# strict '<' so an order never sees its own label`).
- [ ] **No commented-out code, no debug `print`s;** use `logging`.
- [ ] **Errors are specific and helpful:** `raise ValueError("split must be one of ...")`, not bare `assert`
  for user input or silent `except: pass`.

## 5. Docstring standard (Google style, enforced by ruff rule `D`)

Every public module, class, function and method has a docstring. Template:

```python
def asof_aggregate(queries, events, *, key, q_time, e_time, values, window_days=None):
    """Aggregate past events for every query row (strictly before its time).

    One-paragraph explanation of behaviour and any non-obvious rule.

    Args:
        queries: Rows to compute features for.
        events: Past events with the same ``key`` column.
        key: Grouping column present in both frames.
        window_days: If given, only events in ``[q_time - window, q_time)`` count.

    Returns:
        DataFrame indexed like ``queries`` with ``n`` and ``sum_<value>`` columns.

    Raises:
        ValueError: If event values contain NaN.
    """
```

- [ ] First line is a one-sentence summary ending with a period, imperative mood ("Return", "Compute").
- [ ] `Args`, `Returns`, `Raises` present when relevant; units and shapes stated (days vs hours, BRL).
- [ ] Docstrings match the code (rename a parameter, update its docstring).
- [ ] `ruff check .` reports no `D` errors. Test files are exempt.

## 6. Documentation

- [ ] **README** answers in order: what is this, results/status, structure, setup, how to run, how to load the
  output, caveats, licence, team. A stranger can run it without asking you.
- [ ] **Every command in the README works** exactly as written (copy-paste them in a clean environment).
- [ ] **Data dictionary** covers every feature and target, with units.
- [ ] **Limitations are stated honestly** (modest signal, distribution shift, label maturity, privacy audit).
- [ ] **Links work** (relative links to `docs/...`; no links to your local machine).
- [ ] **Team table filled in** with real names and roles; contributors match the commit history.
- [ ] **Citations:** dataset source and licence; any paper or method you rely on.

## 7. ★ Data science correctness (reviewer's questions)

- [ ] **Prediction checkpoint is explicit** and every feature is known by then. List of banned columns exists
  and is asserted in code.
- [ ] **Split is chronological**, with disjoint orders and asserted ordering.
- [ ] **Everything learned is fitted on train only** (imputer, scaler, quantiles, encoders, target statistics).
- [ ] **Historical features are as-of** and tested by a causality check that can actually fail.
- [ ] **Test set untouched** for tuning; README says so.
- [ ] **Class imbalance acknowledged;** accuracy is not the headline metric.
- [ ] **Baseline reported** (majority class) so results have context.
- [ ] **Subgroup/fairness view planned** (by region) and sensitive proxies documented.
- [ ] **Cohort numbers reconcile** with the team EDA (96,702 eligible orders; 77,815 / 6,113 / 12,503).

## 8. Privacy and responsible AI

- [ ] Identifiers hashed with a **secret** salt supplied via environment variable, never in code.
- [ ] Free text, city names and raw ids never reach saved files; a guard fails the run if they do.
- [ ] Sensitive-proxy columns listed and an option to drop them.
- [ ] Re-identification audit reported and its limits stated; processed data marked internal-only.
- [ ] No real customer content in tests, notebooks, screenshots or slides.

## 9. Testing

- [ ] `pytest` passes locally and in CI; tests are fast (seconds), deterministic, and independent of order.
- [ ] Tests cover: cleaning rules, target and cohort, split boundaries, as-of history (including a *future
  perturbation* and a *deliberately leaky implementation*), train-only preprocessing, privacy guards,
  end-to-end output contract.
- [ ] **A test fails when you break the thing it protects.** Spot-check: change `side="left"` to
  `side="right"` in `history.py`; the leakage tests must fail. Then revert.
- [ ] New code comes with a test; bug fixes come with a regression test.

## 10. Collaboration workflow

- [ ] Work happens on **branches** and merges through **pull requests**, each reviewed by one teammate.
- [ ] PR description says what changed, why, and how it was tested; links the issue.
- [ ] `main` always passes CI. No force-pushes to `main`.
- [ ] Issues track open tasks; labels (`bug`, `data`, `docs`, `modelling`) used consistently.
- [ ] Interface changes (column names, class encoding, split dates) are announced to teammates **before**
  merging; downstream notebooks depend on them.
- [ ] Release tag (`v1.0`) on the submitted commit so the graders see exactly what you submitted.

---

## Best-practice guidelines (short version)

1. **Make the safe path the easy path.** One command to build, one to test, one to format.
2. **Put rules where they are enforced,** not only in documents: a failing test beats a paragraph.
3. **Keep data out of Git, keep recipes in Git.** Anyone with raw data and the salt can rebuild everything.
4. **Single source of truth.** Features live in one registry; docs are generated from it.
5. **Prefer config to constants,** and fail loudly on unknown keys.
6. **Write tests that can fail.** Prove each safeguard by breaking it once.
7. **Be honest in the README.** Reviewers trust a repository that states its limits.
8. **Review as a stranger.** Clone into a new folder, follow the README literally, and note every stumble.

## Severity guide for review comments

| Level | Examples | Action |
|---|---|---|
| **Blocker** | Data or secret committed; leakage; failing CI; README commands broken | Fix before submission |
| **Major** | Missing tests for new logic; undocumented feature; hard-coded paths | Fix before submission if time allows |
| **Minor** | Naming, comment wording, small formatting | Fix or note |
| **Nit** | Taste | Optional |
