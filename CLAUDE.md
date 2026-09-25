# GramSaathi — Project Brief for Claude Code

Read this whole file before doing anything. It is the source of truth for how this project is built.
The phase-by-phase plan lives in `docs/BUILD_PLAN.md`. Read the relevant phase before starting it.

---

## Who you are working with

Shreya — 4th-year B.Tech AI & ML student at BIT Mesra, building this as a research project and working prototype.

- Strong in: ML systems, on-device inference, quantization, performance work. Don't over-explain those.
- New to: clinical NLP, agent frameworks (LangGraph), backend/app development, medical datasets.
- **Explain in simple language.** Before any non-obvious design choice, give a one-line "why".
- Give runnable commands, not descriptions of commands.
- Prefer small, reviewable steps over large file dumps. After writing a file, say in one or two lines what it does.

---

## What we are building

**GramSaathi** is a screening-level triage assistant for ASHA workers in rural India.

An ASHA worker holds the phone. A patient or family member describes symptoms by voice, text or pictogram cards, in Hindi, English or Hinglish. The system returns one of four colours and a spoken instruction:

| Level  | Meaning                     | Action                                          |
|--------|-----------------------------|-------------------------------------------------|
| RED    | Possible threat to life     | Call 108 now, nearest capable 24x7 facility     |
| YELLOW | Needs a doctor soon         | PHC/CHC within 24h, eSanjeevani if delayed      |
| GREEN  | Home care for now           | Home advice, AAM/eSanjeevani this week, ASHA follow-up |
| GREY   | System is unsure (abstains) | Teleconsult with CHO/doctor now                 |

**Research contribution:** the best published triage model (KUTS, Commun Med 2025) builds its clinical "knowledge prompt" only from measured vital signs. Villages have no instruments, so that layer is empty. We replace it with **danger-sign knowledge prompts** — guideline sentences generated from symptoms the patient actually reports, with **assertion gating** so denied symptoms ("bukhar nahi hai") never trigger rules.

**Research questions:**
- RQ1: How much accuracy is lost without vitals?
- RQ2: How much do danger-sign knowledge prompts recover?
- RQ3: How much more does a bounded clarification agent recover (0–3 questions)?
- RQ4: What is lost by compressing the core to run offline on a cheap phone?

---

## HARD RULES — never break these

These are safety properties. Each one must be enforced **in code and in tests**, not just in prompts or comments.

1. **The screening core is deterministic.** Nothing in `src/gramsaathi/core/` may import an LLM client, an agent, a network library, or anything that calls the internet. Same input → same output, always. `tests/test_architecture.py` enforces this by scanning imports.
2. **Agents never lower severity.** Any agent output is clamped in code: `final_level = max(core_level, agent_level)` on the ordering GREEN < YELLOW < RED, and an agent may additionally set GREY. Never rely on the LLM "obeying" a prompt. Property-based tests (hypothesis) must prove this with adversarial mocked LLM outputs.
3. **Red-flag override is escalate-only.** Deterministic danger-sign rules can raise a level, never lower it.
4. **Every agent has a budget, a fallback, and a step log.** Max steps and max seconds are config values. If Ollama is down or the budget runs out, a deterministic fallback runs. Every step is appended to a JSONL audit log.
5. **Resource state never enters the core.** Bed counts, facility load, queue length — none of these may be an input to the screening model. Only the referral agent sees them.
6. **Emotion/distress never enters the severity score.** Distress may change tone of the spoken message and trigger human escalation. Nothing more.
7. **Missing fields are omitted, never imputed.** If there's no temperature, the prompt simply doesn't mention temperature.
8. **Uncertain → GREY.** Abstention threshold is calibrated on validation data, never on test data.
9. **Self-harm or suicidal content exits triage** into a separate safeguarding path with human contact. Never produce a colour for it.
10. **No diagnosis, no treatment advice** in any text the system outputs. Screening and referral only.

---

## DATA RULES — legal and ethical, not optional

- `data/` is **always** in `.gitignore`. Never commit anything inside it.
- **MIMIC-IV-ED demo** (`data/raw/mimic-iv-ed-demo-2.2/`) is open access. You may read and inspect it freely.
- **Full MIMIC-IV-ED and MIMIC-IV-Ext CDS** (`data/raw/mimic-iv-ed/`, `data/raw/mimic-iv-ext-cds/`) are credentialed under a PhysioNet data use agreement. **You must never read, open, cat, head, grep or print rows from these directories.** Doing so would send patient-level data to an external service, which the agreement forbids. Instead: write the code, tell Shreya the command to run, and only look at **aggregate outputs** (counts, means, metric tables) that the code prints.
- Full MIMIC data must only ever be processed locally. The agent LLM for anything touching it is local Ollama only.
- **KTAS dataset** (`data/raw/ktas/data.csv`, from Kaggle "Emergency Service - Triage Application"): 1,267 rows, **semicolon-separated**, **cp1254 encoding**. Label = `KTAS_expert`. Open data; fine to inspect.
- Hand-built evaluation sets we create ourselves (negation stress set, vignettes) live in `evalsets/` and **are** committed.
- **Never put synthetic or LLM-generated text into any test set.**
- Split by patient ID (never let one patient appear in two splits). Add a temporal split once full MIMIC is available.
- The demo has ~100 patients. **Results on it are meaningless** — it's for checking the pipeline runs. Label any demo result "pipeline check only".

---

## CLINICAL CONTENT RULES

- Shreya is not a doctor and neither are you. **No clinical rule, mapping, threshold or question is ever final** until the clinical co-investigator signs it off.
- Every clinical item lives in `configs/*.yaml` with a `status: draft_needs_clinician_signoff` field and a `source:` field (e.g. `IMNCI general danger signs`, or `source: TODO`).
- Every draft item is listed in `docs/CLINICAL_REVIEW.md` so the clinician can review everything in one place.
- Do not invent medical facts. If unsure of a clinical detail, write `source: TODO` and flag it rather than guessing.

---

## Important domain gotchas

- **The narrator is often not the patient.** In ASHA screening, a son says "Papa ke seene mein dard hai". Standard ConText would tag "Papa" as a *family experiencer* and discard the symptom — wrong, Papa **is** the patient. The intake form records who the patient is, and experiencer logic is relative to the patient, not the speaker.
- **Hindi negation usually comes after the symptom**: "bukhar **nahi** hai". English triggers look forward ("no fever"). Hindi/Hinglish negation triggers must use `direction: BACKWARD` in medspaCy ConText.
- **ESI/KTAS → colour mapping is provisional**: ESI 1–2 → RED, 3 → YELLOW, 4–5 → GREEN. Lives in config, marked draft.
- **MIMIC-IV-ED has no age column** — age comes from the MIMIC-IV `patients` table (`anchor_age`), which the ED demo doesn't include.
- **medspaCy and scispaCy pin different spaCy versions.** Check compatibility before installing both. The core uses a transparent lexicon matcher first (works offline, handles Hinglish); scispaCy is optional for English enrichment later.

---

## Tech stack

- Python 3.11, `uv` for environments (fall back to `venv` + `pip` if uv unavailable)
- PyTorch with automatic device selection: CUDA → Apple MPS → CPU
- HuggingFace `transformers`, `scikit-learn`, `pandas`, `pyarrow`, `pydantic`, `pyyaml`
- `medspacy` for assertion (ConText), custom lexicon matcher for concepts
- `mlflow` for experiment tracking (local `mlruns/`, gitignored)
- `pytest`, `hypothesis`, `ruff`
- Agents: `langgraph` + `ollama` (model: `llama3.1:8b`) — Phase 5
- Edge: `onnx`, `onnxruntime` — Phase 6
- Backend: `fastapi`, SQLite for dev — Phase 7
- App: Flutter — Phase 8

---

## Repository layout

```
GramSathi/
├── CLAUDE.md                  ← this file
├── README.md
├── pyproject.toml
├── Makefile                   ← setup / test / lint / format
├── .gitignore
├── configs/                   ← every tunable + every clinical rule (YAML)
├── data/                      ← GITIGNORED
│   ├── raw/                   ← mimic-iv-ed-demo-2.2/, ktas/, later mimic-iv-ed/
│   └── processed/
├── evalsets/                  ← hand-built eval data we own (committed)
├── src/gramsaathi/
│   ├── data/                  ← loaders, splits, prompt builder
│   ├── core/                  ← DETERMINISTIC screening core. No LLM. No network.
│   ├── agents/                ← intake, verify, referral, followup, graph, fallbacks
│   ├── eval/                  ← metrics, experiment runner, reports
│   ├── edge/                  ← distill, onnx export, quantize, benchmark
│   └── api/                   ← FastAPI backend
├── scripts/                   ← thin CLI entry points
├── tests/
├── third_party/               ← external repos (e.g. KUTS) — gitignored
├── app/                       ← Flutter ASHA app (Phase 8)
└── docs/
    ├── BUILD_PLAN.md
    ├── CLINICAL_REVIEW.md
    ├── decisions.md           ← one entry per significant design decision
    └── phase-notes/           ← plain-English note after each phase
```

---

## Coding conventions

- Type hints everywhere. Short docstrings in plain English saying *what* and *why*.
- Nothing hard-coded that belongs in `configs/`.
- Every module gets tests. `make test` must pass before a phase is called done.
- Fixed seeds. Every experiment logs its config, seed and git commit hash.
- **Never report a metric you didn't compute.** Never round a bad result into a good one.
- Commit after each completed task with a clear message (`feat(core): add assertion gating with Hindi backward triggers`).
- Record significant choices in `docs/decisions.md`: the decision, the alternatives, why.

---

## How to work through a phase

1. **Start:** read the phase in `docs/BUILD_PLAN.md`. Restate the goal in 2–3 sentences, list the files you'll create, and wait for "go".
2. **Build** in small steps. Run tests as you go.
3. **Ask, don't guess**, whenever something needs Shreya's decision or clinical input.
4. **If data is missing** (e.g. full MIMIC not approved yet), use the demo or small fixtures. Never fabricate data.
5. **Finish:** run `make test` and `make lint`. Write `docs/phase-notes/phase-N.md` in plain English (what was built, why, how to run it, what is still a placeholder or draft). Update **Current status** below. Commit. Then **stop** and summarise.

---

## Current status  (update at the end of every phase)

- Current phase: **6 — complete.** Next up: Phase 7 (backend + CHO dashboard).
- Environment: Python **3.11.14** via `uv` in `.venv/` (system + anaconda Pythons untouched). macOS arm64, device = **MPS** (no CUDA). `make test` → 410 passed; `make lint` → clean. Pinned to **numpy<2** so medspaCy's `spacy<3.8` constraint is respected (D-014).
- Data available: **MIMIC-IV-ED demo loaded** at `data/raw/mimic-iv-ed-demo-2.2/` (checksums verified) — 222 stays / 64 patients, processed into `data/processed/{train,val,test}.parquet`. KTAS: **not yet** (`data/raw/ktas/data.csv`). Full MIMIC: PhysioNet application pending.
- **Demo caveats that constrain Phase 2:** label distribution is severely skewed (52% RED); **GREEN has only 2 examples, both in train — val and test have zero**, so macro-averaged metrics on the demo are meaningless, not merely weak. 15 records are unlabelled and must be filtered. `build_dataset.py` prints both as warnings.
- Clinical items awaiting review: **29 items** (incl. **CR-005** self-harm triggers + the unverified Tele-MANAS number) (incl. **CR-004**, the 4:1 under-triage:over-triage cost ratio — the sharpest one) — CR-001/002 (colour mappings), CR-003 (does a GREY on a true RED count as a missed RED?), CR-100/101 (lexicon, assertion rules) and **20 danger-sign rules DS-001…DS-034**. See `docs/CLINICAL_REVIEW.md`. **This is now the project's largest open item.**
- Phase 3 caveat: the negation stress set scores 100% but was **assistant-written**, and the same assistant wrote the lexicon — it measures internal consistency, not real-world accuracy. See `evalsets/README.md`.
- Clinical co-investigator: **not yet confirmed** — all clinical content is draft.
- Ollama: **0.34.0 running, `llama3.1:8b` pulled and exercised live.** On the first real session the model tried to downgrade RED→YELLOW and the clamp blocked it — see `docs/phase-notes/phase-5.md`.
- Flutter: not installed. Phase 8.
- **RQ4 (measured, random weights — size/latency only):** MuRIL fp32 **904 MB** → INT8 **226 MB** (still over the 150 MB target) → distilled INT8 **51.5 MB** (meets it). **Quantisation alone is not enough.** MuRIL's 197k-token vocabulary makes the embedding table 64% of parameters, so vocabulary size — not layer count — is the lever. Latency measured on a Mac, not a phone; re-measure in Phase 8.

## Commands

- Setup: `make setup`  (installs Python 3.11 via uv, creates `.venv/`, installs `-e ".[dev]"`)
- Tests: `make test`   (`uv run pytest`)
- Lint: `make lint`    (`uv run ruff format --check . && uv run ruff check .`)
- Format: `make format`
- Layout: `make tree`
- Unpack demo data: `make data-demo`
- Build dataset: `uv run python scripts/build_dataset.py` (prints aggregates only; safe on credentialed data)
- Baselines: `make baselines` → `results/phase2_baselines.md`
- Explain any text: `uv run python scripts/core_demo.py "<text>" --patient father --age 58`
- Score negation stress set: `uv run python scripts/core_demo.py --stress`
- Fetch encoder: `uv run python scripts/fetch_model.py` (deliberate; the model code is `local_files_only` by default)
- Train: `uv run python scripts/train_model.py --knowledge none|vitals|danger_signs`
- Full session: `uv run python scripts/run_session.py "<text>" --patient father --age 58 --lat 23.4 --lon 85.45` (add `--no-llm` to force the deterministic path)
- Compress for the phone: `make compress` → `results/phase6_edge.md`
- One experiment: `uv run python scripts/report.py configs/experiments/<name>.yaml` (add `--allow-test` only for a final evaluation)

No need to activate the venv — every target runs through `uv run`.
