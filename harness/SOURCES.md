# Source and adaptation notes

This is a short record of ideas considered for the harness, not a submission-ready reflection. See [agent routing](AGENTS.md), the [harness guide](README.md), [current project status](PROJECT.md), and the [glossary](GLOSSARY.md).

| Reference | Adopted | Left out |
|---|---|---|
| [ICM Software Workspace Template](https://github.com/bipin-a/icm-software-workspace-template) | One clear entrypoint, explicit routing, and stage-specific checks; use only the small/solo scale. | The seven-stage general delivery system, project machinery, and checker/toolchain would add unnecessary setup here. |
| [icm-architect](https://github.com/RinDig/icm-architect) | Plain folders and Markdown for sequence, context, and checks; keep a fresh-session walk test as an explicit A3 gate. | No workspace generator, copied scripts, or full ICM protocol. |
| [domain-modeling skill](https://github.com/mattpocock/skills/tree/main/skills/engineering/domain-modeling) | A glossary and careful handling of ambiguous terms. The local skill is a short, assignment-specific adaptation, not a copy. | No automatic ADR process or unconfirmed terminology changes. |
| [human-call skill](https://github.com/bipin-a/icm-software-workspace-template/tree/main/.agents/skills/human-call) | Investigate facts first and ask only when the answer changes a consequential decision. | The full decision framework is not reproduced; this harness keeps the interaction concise. |
| [firstmate](https://github.com/kunchenguid/firstmate) | Reference-only: keep the agent focused and escalate real decisions. | Not installed or run: its documented macOS/Linux platform and tmux-oriented runtime do not fit this Windows workspace. |
| [grill-with-docs](https://github.com/mattpocock/skills/tree/main/skills/engineering/grill-with-docs) and [pstack](https://github.com/cursor/plugins/tree/main/pstack) | Read as options for rigorous planning and verification. | Not installed: the relentless interview and Cursor/plugin-specific workflow are not needed for this concise first draft. |
| [GitHub Copilot skill format](https://docs.github.com/en/copilot/how-tos/copilot-on-github/customize-copilot/customize-cloud-agent/add-skills) | Put the usable project skill in `.github/skills/<name>/SKILL.md` with `name` and `description` frontmatter so Copilot can discover it. | No external skill or dependency installation. |

No third-party skill files or scripts were copied into the repository.

## Course lecture notes

The following are concise adaptations of visible AIDI 1100 lecture summaries, not copied transcripts or repository-wide policy:

- [November 24, 2026](https://aidi-1100.pages.dev/nov-24/): frame, design, specify, verify understanding, then build; the summary also describes a project doc of open questions and a domain glossary. Adapted as a short living project-status note, glossary links, and an alignment check.
- [November 26, 2026](https://aidi-1100.pages.dev/nov-26/): write a handoff document when switching agents and start a fresh session; agree on vocabulary, keep the harness light, and make agent work easy to verify. Adapted as a PROJECT.md handoff rule and an evidence-based walk-test gate.
- [December 1, 2026](https://aidi-1100.pages.dev/dec-01/): build only the harness needed for the project; specialized agents and sub-agents keep context small; use a glossary to check alignment and steer proposals. Adapted as scoped shared guidance and focused checks.

These are course-specific suggestions, not universal rules. For example, the December 1 summary presents its data-ownership statement as the instructor's view; this harness does not promote that or other lecture-specific opinions into repository policy.
