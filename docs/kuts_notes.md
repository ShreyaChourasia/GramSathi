# KUTS — what it does, what we keep, what we replace

Notes from reading the KUTS reference implementation, which GramSaathi builds on and
departs from.

**Scope of these notes.** They describe the **code** at
<https://github.com/TobyLieu/KUTS> (cloned to `third_party/KUTS`, gitignored), read on
2026-09-22. Everything below marked *observed* was read directly in that repository and
can be checked against the line references. **We have not read the paper**; claims here
about what KUTS *reports* come from our own project brief, not from the publication, and
should be confirmed against it before anything goes in a write-up.

The whole repository is 800 lines across four files, so it can be read end to end in an
afternoon, and it is worth doing.

---

## The pipeline, as implemented

```
pickle file with a pre-computed `know_text` field per record
        │
        ▼
tokenizer (t5-base, max_length = 160)          utils/dataset.py:141
        │
        ▼
T5EncoderModel("t5-base")  →  mean-pool last hidden state
        │                                       models/modeling.py:26-40
        ▼
Linear(768 → num_classes)                       models/modeling.py:35
        │
        ▼
evidential head: softplus → Dirichlet α = evidence + 1
        │                                       main.py:84-102
        ▼
loss = annealed cross-entropy + evidential ACE, wrapped in focal loss
                                                main.py:73-131
```

Selection is on a validation split; the test split is scored once at the final epoch
(`main.py:325-395`).

---

## Five things we learned from the code

### 1. The model is text-only. The vitals are not numeric inputs.

This is the single most important finding, and it is not obvious from the outside.

`forward()` accepts thirteen arguments — `age, gender, dp, sp, sense, temp, spo,
breath, hr, lai` among them — and `main.py:289` dutifully moves every one of them to the
GPU and passes them in. **The body of `forward()` then ignores all of them** and uses
only the text encoder output (`models/modeling.py:38-40`).

So the vital signs reach the model **only as words inside the prompt**. The numeric
arguments are vestigial.

*Why this matters to us:* it means our prompt-based approach is faithful to KUTS rather
than a simplification of it, and that the RQ1 ablation — building the same prompt with
and without the vitals line — is exactly the comparison KUTS's own architecture makes.
It also means our TF-IDF baseline's weak handling of numbers-as-tokens is the same
weakness KUTS has, not an extra handicap we imposed (see decisions.md D-011).

### 2. The knowledge-prompt builder is not in the repository.

`know_text` is read straight out of a pickle (`utils/dataset.py:118`). The function that
would have produced it appears only as a commented-out call, in two places:

```python
# grade_rec = classify_medical_conditions(temp, hr, breath, sp, spo)
#   utils/dataset.py:40 and :120
```

`classify_medical_conditions` is **defined nowhere in the repository**. Its signature
tells us what the knowledge layer was built from — temperature, heart rate, breathing
rate, systolic pressure, SpO2 — which confirms our brief's account that the knowledge
prompt is derived purely from measured vitals. But the thresholds, the wording of the
generated sentences, and the rule structure are all absent.

*Consequence:* the paper's central contribution is **not reproducible from this code**.
We cannot diff our danger-sign knowledge prompts against theirs, and we cannot report a
faithful KUTS reimplementation as a baseline without inventing the missing piece. Any
comparison we publish has to say so plainly.

*Opportunity:* it also means there is no canonical wording we are obliged to match. Our
`knowledge_sentence` field in `configs/danger_signs.yaml` (Phase 3) is free to be written
for an ASHA context and for clinician review, which is what we want anyway.

### 3. The uncertainty head is evidential, and worth borrowing.

`main.py:84-102` implements a Dirichlet evidential head: `softplus(logits)` gives
non-negative evidence, `α = evidence + 1` parameterises a Dirichlet, and the loss adds an
annealed evidential term to the cross-entropy. `main.py:96` anneals a temperature
coefficient from 0.01 to 1.0 across training.

This is the mechanism our `GREY` abstention can be built on in Phase 4, and the build
plan already lists an evidential head as an alternative to the ordinal one. Reading this
implementation first will save time there.

Two caveats we should not copy:
- `probs = torch.sigmoid(logits)` (`main.py:291`) for a multi-class problem. Sigmoid
  outputs do not sum to one, so they are not a distribution over classes, yet they are
  fed to `roc_auc_score(..., multi_class='ovo')`. We should use the Dirichlet mean.
- Nothing calibrates the uncertainty against held-out data. Our Phase 4 adds temperature
  scaling on validation (Hard Rule 8), which this does not have.

### 4. The split is stratified by class, but not grouped by patient.

`main.py:213-225` collects indices per class and calls `random_split` on each. That
balances the classes across splits — good — but the unit is the **record**, not the
person.

MIMIC-IV-ED patients frequently have several ED stays. Our own demo shows 222 stays for
64 patients, an average of 3.5 each. Under a record-level split, the same patient's
visits can land in both train and test, and the model can score well by recognising the
person rather than the presentation.

*This is a leak we must not inherit.* `src/gramsaathi/data/splits.py` groups on
`patient_id`, and `assert_no_patient_leak()` runs on every dataset build rather than
only in tests (decisions.md D-005). When we compare our numbers to KUTS's, this
difference alone could make our results look worse while actually being sounder — and
the write-up needs to say that rather than quietly benefit from the confusion.

### 5. The run is not reproducible: the seed is commented out.

```python
# torch.manual_seed(0)      main.py:186
```

With `random_split` unseeded, every execution produces a different split and a different
result. There is no seed argument in `run.sh`. So the published numbers cannot be
regenerated, and we cannot tell how much of any reported gap is variance.

*What we do instead:* seed in config, logged with every run alongside the git commit
(`src/gramsaathi/eval/runner.py`). Our `git_commit()` even appends `-dirty` when the tree
has uncommitted changes, so a result can never quietly claim a code state it did not have.

---

## What we keep

| From KUTS | Why |
|---|---|
| Two-part prompt: patient information + knowledge | It is the architecture of the idea, and it works without numeric feature engineering. |
| Knowledge as *text* fed to a text encoder | Confirmed by the code: this is how the vitals actually enter. Keeps the model architecture simple and the input auditable. |
| Encoder + pooled representation + small head | Standard, cheap, and distillable for Phase 6. |
| Evidential (Dirichlet) uncertainty as an option | A principled source for the GREY abstention. |
| Class-stratified splitting | Sensible; we add patient grouping on top. |

## What we replace

| KUTS | GramSaathi | Why |
|---|---|---|
| Knowledge prompt from **measured vitals** | Knowledge prompt from **reported danger signs** | A village ASHA worker has no thermometer, no BP cuff, no pulse oximeter. KUTS's knowledge layer would be empty — this is the gap the project exists to fill. |
| No assertion handling | **Assertion gating** (Phase 3) | Symptoms arrive as speech. "bukhar nahi hai" must not fire a fever rule; Hindi negation is backward-looking, which off-the-shelf ConText gets wrong. |
| English clinical shorthand | Hindi / Hinglish / English, spoken by a family member | Different input distribution entirely; drives the encoder choice (MuRIL, IndicBERT). |
| Record-level split | **Patient-grouped** split | Prevents the same person appearing in train and test. |
| Seed commented out | Seed in config, logged with git commit | Reproducibility. |
| `t5-base` encoder | Multilingual encoder, then distilled + INT8 for phones | RQ4: it has to run offline on a cheap handset. |
| Accuracy / AUROC / weighted F1 as headline | **`missed_red_rate`** as headline | Accuracy treats a missed RED and an over-referral as equally wrong. They are not. |
| No abstention pathway | GREY, calibrated on validation | A screening tool that cannot say "I don't know" will guess on the cases where guessing is most dangerous. |

---

## Practical notes

- **No licence file.** The repository ships no LICENSE, so its terms are unclear. We
  read it for understanding and do not vendor, copy or redistribute any of its code.
  `third_party/` is gitignored. If we ever want to reuse a fragment, ask the authors.
- **Do not run it on credentialed data.** Its data path expects a pickle we would have to
  build from MIMIC. Per DATA RULES that build would happen locally only, and we have no
  reason to run it at all — reading the code was the goal.
- Environment in the README is Python 3.7.6 / PyTorch 1.8.1 / CUDA 11.4, and it
  recommends four GPUs. We are on a laptop with Apple MPS. Another reason not to try to
  run it.
- `token_type_ids` is set to the attention mask (`utils/dataset.py:148`) and then dropped
  before T5 is called — a no-op. T5 has no token type embeddings. Harmless, but a sign
  the code was adapted from a BERT pipeline, which is worth remembering when reading it.

---

## Open questions for the paper

Things the code cannot answer and we should check when reading the publication:

1. What were the actual thresholds and sentence templates in
   `classify_medical_conditions`? Without them, "knowledge prompt" is underspecified.
2. Does the paper report patient-grouped splitting, or is the record-level split in the
   code what produced the published numbers?
3. How many runs back each reported number, and with what variance — given the seed is
   not set?
4. Is `sigmoid` on multi-class logits what was used for the reported AUROC?
