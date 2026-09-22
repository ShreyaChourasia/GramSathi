# Design Decisions

One entry per significant choice: what we decided, what else we considered, and why.
Newest last. Clinical decisions do **not** belong here — they go in `CLINICAL_REVIEW.md`.

---

## D-001 — Python 3.11 managed by `uv`

**Date:** 2026-09-22 · **Phase:** 0

**Decision:** Pin the project to Python 3.11 and let `uv` install and manage that
interpreter in a project-local `.venv/`.

**Alternatives considered:**
- Use the machine's existing Python 3.13 / 3.14 — rejected: several dependencies we
  need later (medspaCy, scispaCy, torch builds, onnxruntime) lag new Python releases,
  and spaCy pins are already the tightest constraint in this stack.
- Use the anaconda 3.13 environment — rejected: shared with the user's other work, so
  a dependency conflict here would break something unrelated.
- `venv` + `pip` — kept as the documented fallback if `uv` is unavailable.

**Why:** `uv` fetches its own 3.11 without touching the system or anaconda Python, so
the project is reproducible and isolated. `make setup` is then a single command on any
machine.

---

## D-002 — Hard Rule 1 enforced by AST scan, not by convention

**Date:** 2026-09-22 · **Phase:** 0

**Decision:** `tests/test_architecture.py` parses each file in `src/gramsaathi/core/`
into an abstract syntax tree and fails the build on any forbidden import.

**Alternatives considered:**
- Grep for import strings — rejected: false positives on comments and docstrings, and
  it misses imports written unusually.
- Import-time guards / a custom import hook — rejected: heavier, and it only catches a
  violation when that code path actually runs.

**Why:** The determinism of the core is a safety property. A property that only holds
because everyone remembered it is not a property. The AST scan catches a violation at
`make test` time, including imports hidden inside a function body. The file also
contains a test-of-the-test so an empty `core/` cannot make it vacuously pass.

---

## D-003 — Dependencies added per phase, not up front

**Date:** 2026-09-22 · **Phase:** 0

**Decision:** `pyproject.toml` carries only what Phases 0–2 need. torch, transformers,
medspaCy, langgraph, onnx and fastapi are added in the phase that introduces them.

**Alternatives considered:** install everything now — rejected.

**Why:** Two reasons. Practically, medspaCy and scispaCy pin different spaCy versions
(see CLAUDE.md gotchas), so resolving them before we know which we need invites a
conflict we cannot yet evaluate. Organisationally, a small environment installs fast
and keeps `make setup` reliable on a laptop.

---

## D-004 — Temporal split deferred until full MIMIC arrives

**Date:** 2026-09-22 · **Phase:** 0 (implemented in Phase 1)

**Decision:** Phase 1 ships a patient-grouped random split with a fixed seed. A
temporal split is added once full MIMIC-IV-ED is approved.

**Why:** The demo has ~100 patients over a narrow window — a temporal split on it would
produce splits too small to mean anything. Patient grouping (no patient in two splits)
is the property that matters now; temporal holdout is the stronger test we add when
there is enough data to support it.
