# Brand context

What Caliper knows about the brand, written by agents and people, read by every
analysis. Plain files, reviewed in git.

| File | What |
|---|---|
| `intake.yaml` | The setup interview (validated by `caliper.contracts.intake.Intake`), including goals and budget limits that `caliper report --intake` uses |
| `measurement-plan.md` | What to model now, what needs a test, what data to add (`caliper plan --write`) |
| `model-learnings.md` | Findings from each model run, with run ids |
| `actions.yaml` | What was done about a report's suggestions, by id (`caliper report --actions`, validated by `caliper.contracts.actions.ActionLog`) |
| `data-sources.md` | Where data comes from, mapping decisions, known issues |
| `learning-agenda.md` | Open questions the data can't answer yet, and how to answer them |

Don't put secrets or customer-level data here.
