# GramSaathi

A screening-level triage assistant for ASHA workers in rural India.

An ASHA worker holds the phone; a patient or family member describes symptoms by
voice, text or pictogram cards in Hindi, English or Hinglish. GramSaathi returns one
of four colours and a spoken instruction:

| Level | Meaning | Action |
|---|---|---|
| 🔴 RED | Possible threat to life | Call 108 now, nearest capable 24x7 facility |
| 🟡 YELLOW | Needs a doctor soon | PHC/CHC within 24h, eSanjeevani if delayed |
| 🟢 GREEN | Home care for now | Home advice, AAM/eSanjeevani this week, ASHA follow-up |
| ⚪ GREY | System is unsure | Teleconsult with CHO/doctor now |

**It never diagnoses and never advises treatment.** It screens and refers.

## Research contribution

The best published triage model (KUTS, *Commun Med* 2025) builds its clinical
knowledge prompt from measured vital signs. Villages have no instruments, so that
layer is empty. We replace it with **danger-sign knowledge prompts** — guideline
sentences generated from symptoms the patient actually reports — with **assertion
gating**, so a denied symptom (*"bukhar nahi hai"*) never triggers a rule.

## Status

**Phase 0 complete** — scaffold, environment, safety tests. No model yet.
See `docs/BUILD_PLAN.md` for the ten-phase plan and `docs/phase-notes/` for what each
phase actually produced.

All clinical content is **draft, pending sign-off** by a clinical co-investigator.

## Setup

Requires [`uv`](https://docs.astral.sh/uv/) (`brew install uv`). It installs
Python 3.11 for you — your system Python is untouched.

```bash
make setup     # create .venv with Python 3.11, install the package + dev tools
make test      # run the test suite
make lint      # ruff format check + lint
make format    # auto-fix formatting
make tree      # print the repo layout
```

Without `uv`:

```bash
python3.11 -m venv .venv && source .venv/bin/activate && pip install -e ".[dev]"
```

## Data

`data/` is gitignored in full and nothing inside it is ever committed.

- **MIMIC-IV-ED demo** (open access) — download from
  [PhysioNet](https://physionet.org/content/mimic-iv-ed-demo/2.2/), put the ZIP in the
  project root and run `make data-demo`. ~100 patients: it checks the pipeline runs and
  nothing more. Any result on it is labelled *pipeline check only*.
- **Full MIMIC-IV-ED / MIMIC-IV-Ext CDS** — credentialed under a PhysioNet data use
  agreement. Processed locally only; never read by any assistant. `.claude/settings.json`
  denies reads of those directories.
- **KTAS** — Kaggle "Emergency Service - Triage Application", 1,267 rows,
  semicolon-separated, cp1254 encoding. Place at `data/raw/ktas/data.csv`.

## Safety properties enforced in code

These are tested, not merely documented — see `CLAUDE.md` for the full list.

1. The screening core is deterministic: no LLM, agent or network imports
   (`tests/test_architecture.py` scans the AST of every file in `core/`).
2. Agents may only escalate or abstain — `final = max(core, agent)` is clamped in code.
3. Red-flag overrides escalate only.
4. Missing fields are omitted, never imputed.
5. Self-harm content exits triage into a safeguarding path and never gets a colour.

## Layout

```
configs/     every tunable and every clinical rule (YAML, all draft)
data/        GITIGNORED — raw and processed datasets
evalsets/    hand-built evaluation data we own (committed)
src/gramsaathi/
  data/      loaders, schema, splits, prompt builder
  core/      DETERMINISTIC screening core — no LLM, no network
  agents/    intake, verify, referral, followup, safeguarding
  eval/      metrics, experiment runner, reports
  edge/      distillation, ONNX export, quantization, benchmarks
  api/       FastAPI backend and CHO dashboard
scripts/     thin CLI entry points
tests/       pytest + hypothesis
docs/        build plan, clinical review register, decisions, phase notes
```

## Licence

MIT for the code. Datasets keep their own licences and are not redistributed here.
