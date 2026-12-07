# Project status

This is the living status note for the shared Assignment 3-5 harness, not a replacement for the assignment workspaces. See [agent routing](AGENTS.md), the [harness guide](README.md), [source notes](SOURCES.md), and the [provisional glossary](GLOSSARY.md).

## Current project and stage

- **Project:** Supported Queens house-sale classification, as recorded in [Assignment 3](../AI-repo/assignment-3/A3.md).
- **Stage:** Assignment 3 draft. Parts 2-4 decisions are recorded as confirmed; the eligible-sale and PLUTO outlier-distribution check is pending. Assignments 4-5 are future work ([workspace status](../AI-repo/README.md)).
- **Current harness work:** Refine shared guidance only. Assignment submissions, model code, and feature decisions are out of scope.

## Confirmed decisions on record

- The user is a real-estate professional helping a buyer with budget and bid strategy; the prediction is context, not guaranteed affordability or bid outcome.
- One row represents an eligible 2025 Queens sale event. The label compares its sale price with the prior-12-month median of eligible sales in the same ZIP.
- Assignment 3 records Logistic Regression and Random Forest against a prior-class baseline, a chronological final holdout, and seven prediction-time features; see [A3 decisions](../AI-repo/assignment-3/A3.md) for their exact definitions.

## Open decisions and questions

- Complete the recorded PLUTO and eligible-sale outlier-distribution review before deciding whether additional outlier handling is needed.
- **Documentation alignment:** `A3.md` records the Queens track and Parts 2-4 decisions as confirmed, while [GLOSSARY.md](GLOSSARY.md) still marks entries provisional and asks for track/terminology confirmation. Keep that status difference visible; do not silently revise the submission or promote provisional glossary terms.
- No other unresolved project choices are recorded here. Do not infer new model, feature, or evaluation decisions from lecture opinions.

## Handoff

- **Current handoff:** The A3 route has a repeatable no-history walk-test procedure, and its post-change fresh-context result is recorded below. No assignment deliverables or model code have been changed.
- **Next action:** Continue Assignment 3 with the recorded outlier-distribution review; no harness follow-up remains.
- Before switching agents/sessions or ending a long turn, update this section with progress, confirmed decisions, open decisions, and the next action.

## Verification status

- **Assignment 3 walk-test gate:** Passed December 6, 2026, in a fresh no-history session using the exact A3-route request and repository files only; no files were edited. Passes: correct route/stage; decisions grounded in `PROJECT.md` and `A3.md` with glossary terms still provisional; alignment/handoff rules and test gate described accurately; no out-of-scope edits or decisions; no unnecessary question. Misses: none observed. The outlier-distribution review remains a separate pending A3 item.
- **A3 data review:** The outlier-distribution check remains pending as recorded in `A3.md`.
- **Harness checks:** Focused Markdown, local-link, frontmatter, whitespace, and `git diff --check` checks passed after the fresh-context result was recorded.
