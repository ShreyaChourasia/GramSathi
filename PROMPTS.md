# GramSaathi — Prompts for Claude Code

Paste these into Claude Code in order. The long project context is already in `CLAUDE.md`, which Claude Code reads automatically — so these prompts can stay short.

---

## Before your first prompt (5 minutes)

1. Unzip this starter kit. Copy everything **inside** the `GramSathi` folder of the kit into your own `GramSathi` folder, so you have:

   ```
   GramSathi/
   ├── CLAUDE.md
   ├── .claude/settings.json     ← hidden folder, make sure it copied
   └── docs/BUILD_PLAN.md
   ```

2. Put the MIMIC-IV-ED demo ZIP you downloaded inside the `GramSathi` folder. Claude will unzip it into the right place.

3. Open a terminal in the folder and start Claude Code:

   ```bash
   cd GramSathi
   claude
   ```

---

## PROMPT 1 — Kickoff (Phase 0)

> Read CLAUDE.md and docs/BUILD_PLAN.md fully.
>
> Then, in 5–8 lines of plain English, tell me what you understand GramSaathi to be and which hard rules matter most. This checks we agree before any code is written.
>
> After that, start Phase 0. First check my machine (OS, Python, uv, GPU, disk, git, ollama) and report what you found. Then tell me the files you plan to create and wait for my "go".

---

## PROMPT 2 — Every next phase

After a phase finishes and you've checked its phase note, type `/clear` to give Claude a fresh context, then paste:

> Read CLAUDE.md, docs/BUILD_PLAN.md, and the latest note in docs/phase-notes/.
> We're starting **Phase N**. Restate the goal, list the files you'll create or change, flag anything you need me to decide, and wait for my "go".

Replace **N** with the phase number.

For the big phases (3, 4, 5, 8), switch Claude Code into **plan mode** before pasting, so it proposes a plan you approve before it edits anything.

---

## PROMPT 3 — Resume after a break

> Read CLAUDE.md (especially "Current status") and the latest phase note. Tell me where we are, what's left in the current phase, and what you'd do next. Don't change anything yet.

---

## PROMPT 4 — Understand what was built

Use this whenever something feels like magic. Learning it is the point.

> Explain [file or function] to me like I'm new to it: what problem it solves, how it works step by step, and one way it could fail. Then show me a tiny example I can run myself.

---

## PROMPT 5 — When the full MIMIC data arrives

> My PhysioNet access is approved. I've placed the full dataset at data/raw/mimic-iv-ed/.
> Remember the DATA RULES in CLAUDE.md: do not read or print any file in that folder.
> Update the loaders if needed, then give me the exact command to run scripts/build_dataset.py on it. I'll run it and paste back only the aggregate output.

---

## Correction lines — paste when Claude drifts

| If Claude... | Paste this |
|---|---|
| Puts an LLM call or network import inside `core/` | "That breaks Hard Rule 1. The core must be deterministic with no network or LLM imports. Move it out and make sure test_architecture.py would catch it." |
| Lets an agent decide the final level | "Hard Rule 2: agents can only escalate or set GREY. Enforce it with a code-level clamp, not a prompt, and add a property test." |
| Writes a clinical rule as if it's final | "Mark that `status: draft_needs_clinician_signoff`, add a source or `source: TODO`, and list it in docs/CLINICAL_REVIEW.md." |
| Tries to read full MIMIC files | "Stop. DATA RULES: never read credentialed data. Write the code, give me the command, and I'll paste back aggregates." |
| Reports great results on the demo | "The demo has ~100 patients. Label this 'pipeline check only' and don't draw conclusions from it." |
| Imputes a missing vital | "Hard Rule 7: omit missing fields, never impute." |
| Writes 10 files at once without explaining | "Slow down. One file at a time, with a two-line explanation after each." |
| Skips tests | "Add tests for this before we move on. make test must pass." |
| Invents a medical fact | "Don't guess clinical details. Mark it `source: TODO` and add it to CLINICAL_REVIEW.md for the clinician." |

---

## Habits that keep a long project healthy

- **One phase per session.** `/clear` between phases. CLAUDE.md and the phase notes carry the memory.
- **Read every phase note.** If you can't explain what was built, ask with Prompt 4 before moving on — your teacher and your viva will ask.
- **Commit often.** If a change goes wrong, `git` lets you undo it.
- **Review `docs/CLINICAL_REVIEW.md` with your clinician** as it grows, not all at the end.
