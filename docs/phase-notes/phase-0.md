# Phase 0 — Scaffold and environment

**Date:** 2026-09-22 · **Status:** complete

---

## What this phase was for

Build an empty but correctly structured project that installs, tests and lints cleanly.
No model, no clinical content, no data processing yet. The point is that every later
phase drops into a skeleton that already enforces the safety rules.

---

## What your machine has

| Item | Found |
|---|---|
| OS | macOS 26.5, arm64 (Apple Silicon) |
| Python (system) | 3.14.6 and anaconda 3.13.9 — no 3.11 |
| Python (project) | **3.11.14**, installed and managed by `uv` |
| uv | installed during this phase (0.12.17) |
| git | 2.54.0 |
| ollama | 0.34.0 — present, not yet exercised (Phase 5) |
| Flutter | not installed — needed only in Phase 8 |
| GPU | Apple **MPS** (no CUDA). Training code must select CUDA → MPS → CPU. |
| Disk free | 288 GB |

Your system and anaconda Pythons were not modified. The project uses its own
`.venv/` with a `uv`-managed 3.11 — see `docs/decisions.md` D-001 for why 3.11.

---

## What was built

| File | What it does |
|---|---|
| `.gitignore` | Keeps `data/`, `mlruns/`, `third_party/`, model weights and caches out of git. `data/` is unconditional. |
| `pyproject.toml` | Package `gramsaathi`, src layout, Python 3.11.x, Phase 0–2 dependencies only. Ruff configured to require type hints in `src/`. |
| `Makefile` | `setup`, `test`, `lint`, `format`, `tree`, `data-demo`, `clean`. Everything runs via `uv run`, so you never need to activate the venv manually. |
| `src/gramsaathi/**/__init__.py` | The seven packages from CLAUDE.md, each with a one-line docstring saying what belongs there. |
| `tests/test_architecture.py` | **Enforces Hard Rule 1.** Parses every file in `core/` and fails on LLM, agent or network imports. |
| `tests/test_smoke.py` | Imports every subpackage; loads the demo `triage` table if present, skips cleanly if not. |
| `scripts/unpack_demo.sh` | Unzips the MIMIC-IV-ED demo into `data/raw/mimic-iv-ed-demo-2.2/`. Re-runnable. Prints the download link if the ZIP is missing. |
| `docs/CLINICAL_REVIEW.md` | Empty register with review instructions and the status vocabulary. Fills up from Phase 1. |
| `docs/decisions.md` | Four decisions recorded (D-001 to D-004). |
| `README.md` | What this is, how to set it up, the data rules, the safety properties. |
| `.claude/settings.json` | Kept from the starter kit, unmodified. Denies reads of the credentialed MIMIC directories. |

---

## The one piece worth understanding

`tests/test_architecture.py` is the only thing in this phase that does real work, and
it is the mechanism behind Hard Rule 1.

It reads each `.py` file under `src/gramsaathi/core/` and parses it into an **abstract
syntax tree** — Python's own structural representation of the code — then walks that
tree collecting every `import`. If any of them is `ollama`, `requests`, `httpx`,
`langgraph`, `gramsaathi.agents` (and so on), the test fails.

Two things make this stronger than grepping the file for the word "requests":

1. A comment or docstring that mentions `requests` is invisible to the AST, so it
   cannot cause a false failure.
2. An `import requests` hidden **inside a function body** is still a node in the tree,
   so it cannot sneak past.

There is also a third test, `test_the_scanner_actually_catches_a_violation`, which
writes a deliberately bad file and checks the scanner flags it. Without that, an empty
`core/` directory would make the rule pass vacuously forever — a green test that proves
nothing. This is a test for the test.

**How it could fail:** it checks *static* imports only. Something like
`importlib.import_module(name)` with a name built at runtime would slip through. If we
ever need dynamic imports in the core, we'll add a runtime guard as well. For now the
core has no such code, and this catches the realistic mistake — someone adding a
convenient `import requests` while debugging.

---

## How to run it

```bash
make setup    # once — installs Python 3.11 and the dependencies
make test     # 10 passed, 1 skipped
make lint     # all checks passed
make tree     # see the layout
```

Current result: **10 passed, 1 skipped**. The skip is
`test_demo_triage_table_loads` — the demo dataset is not on disk yet.

---

## What is still a placeholder or draft

- **No MIMIC-IV-ED demo data.** Download the ZIP from
  <https://physionet.org/content/mimic-iv-ed-demo/2.2/> (open access, no credentials),
  drop it in the project root, run `make data-demo`. The skipped test will then run.
- **No KTAS data.** Goes at `data/raw/ktas/data.csv` when you have it.
- **Full MIMIC:** PhysioNet application still pending.
- **`configs/` is empty** — the first real config, `colour_mapping.yaml`, arrives in
  Phase 1 and will be the first row in `docs/CLINICAL_REVIEW.md`.
- **`evalsets/` is empty** — the negation stress set is written by hand in Phase 3.
- **No clinical co-investigator confirmed.** Everything clinical stays draft until
  there is one. This is the biggest open item in the project, and it blocks Phase 3
  being called finished rather than blocking it being started.
- **Ollama is installed but untested**, and `llama3.1:8b` is not pulled. Phase 5.

---

## Next

Phase 1 — the data layer: `PatientRecord` schema, MIMIC and KTAS loaders,
patient-grouped splits, the KUTS-style prompt builder, and `scripts/build_dataset.py`.

You can start Phase 1 without the demo data — the schema, prompt builder and split
logic all have their own tests and fixtures. But `build_dataset.py` cannot produce its
colour counts until the demo ZIP is in place, so downloading it now is worthwhile.
