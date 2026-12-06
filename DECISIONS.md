# Team decisions log (Milestone 2)

Every shared decision goes here: date, who decided, what, and why (team plan, section 8).
Announce it in the group chat **before** pushing. Newest entries at the bottom.
Detailed, task-specific reasoning lives in `docs/report/colorization_decisions.md` (Member 1).

| Date | Who | Decision | Why |
|---|---|---|---|
| 2026-12-05 | Member 2 | The MLflow experiment for colorization is named **`cub200-colorization`**, not `cub-colorization` as written in the team plan (section 6). | Member 1's code already logs the grayscale baseline under `cub200-colorization` (`src/evaluation/colorization_metrics.py`), and classification uses `cub200-classification`. Keeping one name puts every colorization run, baseline included, in one experiment. The name is set in `configs/colorization.yaml`, so it can be changed in one place if the team decides otherwise. |
