# GramSaathi — Build Plan

Ten phases. Each ends with passing tests, a plain-English phase note, and a stop for review.
Phases 0–4 are the research core. 5 adds agents. 6–8 make it deployable. 9 produces the paper results.

---

## Phase 0 — Scaffold and environment

**Goal:** an empty but correctly structured project that installs, lints and tests cleanly.

**Build**
- Check the machine first and report: OS, Python version, whether `uv` exists, GPU (CUDA / Apple MPS / none), free disk space, whether `git` and `ollama` are installed. Adapt to what you find.
- `git init`. `.gitignore` covering `data/`, `mlruns/`, `third_party/`, `models/`, `*.onnx`, `.venv/`, `__pycache__/`, `.env`.
- `pyproject.toml` (package `gramsaathi`, src layout), Python 3.11 environment, core dependencies only for now: pandas, pyarrow, pydantic, pyyaml, scikit-learn, pytest, hypothesis, ruff.
- `Makefile` with `setup`, `test`, `lint`, `format`.
- Full folder layout from CLAUDE.md, with `__init__.py` files and a one-line docstring in each package saying what belongs there.
- If the demo ZIP is in the project folder, unzip it into `data/raw/mimic-iv-ed-demo-2.2/`. If not, tell Priyam exactly where to put it.
- `.claude/settings.json` already exists (denies reads of the credentialed data folders). Keep it; do not loosen it.
- `tests/test_smoke.py`: package imports; demo `triage` table loads if present (skip cleanly if absent).
- `tests/test_architecture.py`: scans every file in `src/gramsaathi/core/` and fails if it imports `ollama`, `langgraph`, `langchain`, `openai`, `anthropic`, `requests`, `httpx`, `urllib`, `socket`, or anything from `gramsaathi.agents`.
- Empty `docs/CLINICAL_REVIEW.md` (with a header and table) and `docs/decisions.md`.
- Short `README.md`: what this is, how to set up, how to run tests.

**Done when:** `make setup && make test && make lint` pass. Print the tree. First commit.

---

## Phase 1 — Data layer

**Goal:** load every dataset into one common record format, and turn records into KUTS-style text prompts with and without vitals.

**Build**
- `src/gramsaathi/data/schema.py`: a `PatientRecord` pydantic model — id, patient_id, free_text (chief complaint), optional age, sex, pregnant, vitals (all optional), arrival mode, source dataset, label (ESI/KTAS level) and mapped colour.
- `loaders.py`:
  - `load_mimic_ed(root)` — reads `triage` + `edstays` (`.csv` or `.csv.gz`, found recursively). Same function must work for demo and full data.
  - `load_ktas(path)` — `sep=";"`, `encoding="cp1254"`, label `KTAS_expert`. Handle its non-numeric "could not measure" codes in vitals columns as missing.
- `configs/colour_mapping.yaml`: ESI→colour and KTAS→colour, `status: draft_needs_clinician_signoff`. Add both to `docs/CLINICAL_REVIEW.md`.
- `splits.py`: patient-grouped train/val/test split with a fixed seed. Note in `docs/decisions.md` that a temporal split is added once full MIMIC arrives.
- `prompts.py`: `build_patient_prompt(record, use_vitals: bool) -> str`. Missing fields omitted, not imputed. Deterministic field order.
- `scripts/build_dataset.py`: loads, validates, splits, writes `data/processed/*.parquet`, prints aggregate counts only.
- `docs/data_card.md`: sources, sizes, label distributions, known limitations. Aggregates only.
- Tests: prompt omits missing fields; with/without-vitals differ only in vitals; no patient appears in two splits; KTAS loader handles encoding and separator.

**Done when:** `python scripts/build_dataset.py` runs on the demo and prints per-split colour counts.

---

## Phase 2 — Evaluation harness and baselines (RQ1 skeleton)

**Goal:** a trustworthy way to measure any model, plus simple baselines. Built before any fancy model so the fancy model has something honest to beat.

**Build**
- `eval/metrics.py`, each with a hand-computed unit test:
  - `red_sensitivity` and `missed_red_rate` (headline safety metric)
  - `over_referral_rate` (predicted more urgent than truth)
  - `under_triage_rate`
  - Quadratic Weighted Kappa, macro F1, confusion matrix
  - Expected Calibration Error
  - `coverage_accuracy_curve` (accuracy when the least-confident X% abstain)
- Baselines: majority class; TF-IDF + logistic regression (balanced class weights) — each run **with vitals** and **without vitals**.
- `eval/runner.py`: config-driven experiments (`configs/experiments/*.yaml`), fixed seed, logs config + metrics + git hash to MLflow.
- `scripts/report.py`: writes a markdown results table to `results/`.
- KUTS study: clone the KUTS repository linked from its paper into `third_party/KUTS` (verify the URL; it has been reported as `github.com/TobyLieu/KUTS`). Read the code. Write `docs/kuts_notes.md` explaining its pipeline — patient information prompt, knowledge prompt rules, encoder, uncertainty head — and exactly which parts we keep and replace. **Do not run it on any credentialed data.**

**Done when:** one command runs both baselines in both settings on the demo and produces a results table labelled "pipeline check only".

---

## Phase 3 — Clinical NLP: concepts, assertion, danger signs  ★ core research contribution

**Goal:** from any free text, deterministically produce asserted symptoms, matched danger-sign rules, and the knowledge sentences that go into the model's input.

**Build**
- `configs/symptom_lexicon.yaml`: canonical concepts with English, Hindi (Devanagari) and Hinglish surface forms. Seed examples: chest pain / *seene mein dard*; breathlessness / *saans phool rahi*; fever / *bukhar*; vomiting / *ulti*; convulsions / *daura, jhatke*; unconscious / *behosh*; bleeding / *khoon*; snakebite / *saanp ne kaata*; unable to drink / *pi nahi pa raha*. Draft status.
- `core/concepts.py`: transparent lexicon matcher (spaCy `PhraseMatcher` or equivalent). Returns spans + canonical concept.
- `core/assertion.py`: medspaCy ConText with:
  - English triggers (defaults are fine to start)
  - **Hindi/Hinglish negation triggers with `direction: BACKWARD`** — *nahi, nahin, nai, na*
  - Hindi/Hinglish hypothetical triggers — *shayad, ho sakta hai, dar hai*
  - Historical triggers — *pehle, pichhle saal, tha, thi*
  - Experiencer logic **relative to the recorded patient**, not the speaker (see CLAUDE.md gotchas)
  - Output: each concept tagged ASSERTED / NEGATED / HYPOTHETICAL / HISTORICAL / OTHER_PERSON
- `configs/danger_signs.yaml`: each rule has `id`, `name`, `conditions` (`all_of` / `any_of` concepts, optional age / sex / pregnancy constraints), `level`, `knowledge_sentence`, `source`, `status`. Seed a small draft set across four groups: IMNCI child general danger signs, pregnancy danger signs, adult emergencies, rural emergencies (snakebite, poisoning, heat stroke). All draft; all listed in `docs/CLINICAL_REVIEW.md`.
- `core/knowledge.py`: matches **only ASSERTED** concepts against rules; returns matched rules and knowledge sentences in deterministic order, most severe first.
- `core/override.py`: escalate-only red-flag override.
- `evalsets/negation_stress.csv`: ~60 hand-written items across English, Hindi and Hinglish with expected assertion per concept. Written by us, committed.
- `scripts/core_demo.py "<text>"`: prints concepts, assertions, matched rules, knowledge sentences, override level.
- Tests: the worked example below; negation stress accuracy reported; property test that adding a NEGATED concept never adds a rule match.

**Worked example that must pass**
Input: `"Papa ke seene mein subah se bhaaripan hai, saans phool rahi hai, bukhar nahi hai"`, patient = father, age 58
→ chest heaviness ASSERTED, breathlessness ASSERTED, fever NEGATED
→ adult chest-discomfort-with-breathlessness rule matches → RED.

**Done when:** the demo script handles the worked example correctly, and negation stress accuracy is printed per language.

---

## Phase 4 — Screening model

**Goal:** the full deterministic `screen()` function: text in, colour + evidence out.

**Build**
- Encoders selectable in config: `google/muril-base-cased`, `ai4bharat/indic-bert`, `dmis-lab/biobert-v1.1` (verify each model ID exists on HuggingFace before use).
- Input = patient information prompt + knowledge prompt, with a config switch `knowledge: none | vitals | danger_signs` (the RQ1/RQ2 ablation).
- Heads:
  - Ordinal head (CORAL-style) over GREEN < YELLOW < RED
  - Cost-sensitive loss: under-triage weighted more than over-triage (ratio in config, documented)
  - Evidential (Dirichlet) uncertainty head as an alternative
- `core/calibrate.py`: temperature scaling on validation; choose the GREY threshold on validation to reach a target RED sensitivity. Never touch test data.
- `core/screen.py`: `screen(record) -> ScreeningResult` with level, probabilities, uncertainty, concepts, assertions, matched rules, knowledge sentences, overrides applied, and a short plain-language reason. Runs model → override → abstention in that order.
- Training script with automatic device selection (CUDA → MPS → CPU), small batch sizes, and gradient accumulation so it runs on a laptop.
- Tests: determinism (same input twice → identical output); override never lowers; GREY threshold fitted only on validation.

**Done when:** `screen()` runs end to end on demo records and on the worked example. Demo metrics labelled "pipeline check only".

---

## Phase 5 — Agentic layer

**Goal:** four bounded agents around the core, each with a deterministic fallback.

**Build**
- Check Ollama is installed and running with `llama3.1:8b`; if not, give Priyam exact install commands and continue with fallbacks.
- `agents/llm.py`: Ollama client with timeouts and retries; if unreachable, raises a typed error that triggers fallbacks.
- `agents/intake.py`: finds **near-miss rules** (some but not all conditions satisfied), picks the most useful question from `configs/questions.yaml` (bilingual, draft), max 3 questions, max 90 seconds. Fallback: scripted question tree.
- `agents/verify.py`: may escalate or set GREY. Output passes through a code-level clamp — it can never lower the core level.
- `agents/referral.py`: tools = facility lookup from `configs/facilities_sample.yaml` (**clearly fake sample facilities**, labelled as such), haversine distance, capability filter (24x7, obstetric care, antivenom), 108 action, eSanjeevani placeholder. Max 6 tool calls, 10 seconds. Fallback: nearest capable facility by rule.
- `agents/followup.py`: creates follow-up tasks; processes replies (better / same / worse / did not reach care); "worse" triggers a re-screen. SMS/IVR is a stub interface for now.
- `agents/safeguarding.py`: separate path for self-harm content.
- `agents/graph.py`: LangGraph wiring. Every step appended to `logs/audit.jsonl`.
- `scripts/run_session.py`: full CLI flow — text in, questions asked, colour, referral, follow-up task.
- Tests with a **mocked LLM**: hypothesis property test feeding adversarial outputs (e.g. "downgrade to GREEN") proves the clamp holds; budget limits hold; fallbacks run when Ollama is down; safeguarding path triggers.

**Done when:** `run_session.py` works with Ollama running **and** with Ollama stopped.

---

## Phase 6 — Edge compression (RQ4)

**Goal:** the core running offline and fast on a cheap phone's CPU.

**Build**
- Knowledge distillation from the best Phase 4 model to a smaller student.
- ONNX export; INT8 quantization (start with dynamic quantization; Priyam may prefer another scheme — ask).
- `edge/bench.py`: model size, p50/p95 CPU latency, peak memory, and accuracy / RED-sensitivity delta versus full precision.
- Parity test: agreement rate between full-precision and quantized predictions.

**Done when:** a benchmark table exists comparing full, distilled and quantized versions. Targets: under 150 MB, under 1 second per screen on CPU.

---

## Phase 7 — Backend and CHO dashboard

**Goal:** the server side for syncing cases and for human oversight.

**Build**
- FastAPI: `/screen`, `/sync` (batch upload from phones), `/cases`, `/cases/{id}/override` (requires a written reason).
- SQLite for development; append-only audit table.
- Simple CHO dashboard (server-rendered HTML is fine) listing GREY and escalated cases with full evidence and an override form.
- `docker-compose.yml` for API + dashboard + Ollama.

**Done when:** `docker compose up` starts everything and a screen submitted via the API appears on the dashboard.

---

## Phase 8 — ASHA app (Flutter)

**Goal:** the offline-first phone app. Large phase — break it into sub-steps and stop after each.

**Build (sub-steps)**
1. Check Flutter SDK and Android emulator are installed; if not, give setup commands.
2. Screens: patient details → symptom input (pictogram cards + text) → questions → result (large colour, reason, safety-netting advice) → actions (108, directions, eSanjeevani).
3. v1 calls the local API. v2 runs the quantized ONNX core on-device with `onnxruntime`.
4. Offline queue with sync when online.
5. Hindi text-to-speech for the result.

**Done when:** a full screening runs on the Android emulator with networking turned off (v2).

---

## Phase 9 — Evaluation and paper assets

**Goal:** every result in the paper produced by one command.

**Build**
- `evalsets/vignettes/` schema for clinicians to fill: id, language, text, age, sex, pregnant, expected_level, rationale, reviewer_1, reviewer_2. Include a short guide for reviewers. Compute Cohen's kappa between reviewers.
- Ablation runner covering: knowledge source (none / vitals / danger signs), assertion gating on/off, clarification questions 0–3, verification agent on/off, full vs quantized, language and input modality.
- Figures: coverage–accuracy curve, questions-vs-accuracy curve, per-language breakdown, subgroup breakdown by sex and age band.
- `results/REPORT.md` generated automatically.

**Done when:** `make results` regenerates every table and figure from scratch.
