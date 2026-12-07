# Project glossary

These terms are provisional and grounded in the [supported-track A3 specification](https://github.com/bipin-a/aidi-1100-2026/blob/main/Assignments/Assignment3.md). Confirm the project track and terminology before treating them as project decisions.

- **Eligible sale** - A sale in building class category `01`-`03`, recorded at `$10,000` or more, matched to a PLUTO lot with a valid ZIP.
- **Comparison window** - The 12 months before a sale, ending the day before its sale date.
- **Comparison sales** - Eligible sales in the same PLUTO ZIP during the comparison window; skip a target sale if there are fewer than 20.
- **Above-median label** - `1` when the target price is above the comparison-sales median; `0` when it is equal to or below it.
- **Prediction-time inputs** - The address and proposed sale date; selected features must exist or be derivable when those inputs are received.

Use the [agent entry](AGENTS.md) and [harness guide](README.md) for workflow, [PROJECT.md](PROJECT.md) for current decisions and open questions, and [SOURCES.md](SOURCES.md) for adaptation notes.
