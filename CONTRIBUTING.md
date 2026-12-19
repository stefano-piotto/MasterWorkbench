# Student contribution workflow

The public Streamlit application is deployed from `main`. Do not commit directly to `main`.

## Assigned branches

| Work area | Branch | Primary files |
| --- | --- | --- |
| ActiveLearn | `student/activelearn` | `MasterWorkbench-Streamlit/src/activelearn_page.py`, `MasterWorkbench-Streamlit/activelearn_ed/` |
| Pareto | `student/pareto` | `MasterWorkbench-Streamlit/src/pareto_page.py`, `MolParetoBO-Studio/molpareto/` |
| Polys | `student/polys` | `MasterWorkbench-Streamlit/src/polys_page.py`, `MasterWorkbench-Streamlit/src/polys_core.py` |

Documentation and tests belonging to each work area may be changed in the matching `docs/`, `examples/`, and `tests/` locations.

## Start work

```bash
git clone https://github.com/danielapiz/MasterWorkbench.git
cd MasterWorkbench
git fetch origin
git switch student/activelearn
```

Replace the final branch name with the assigned branch. Before each new change:

```bash
git fetch origin
git rebase origin/main
```

## Test locally

From `MasterWorkbench-Streamlit`:

```bash
python -m pip install -r requirements.txt
python -m pip install pytest
python -m pytest -q
```

For standalone Pareto changes, also run from `MolParetoBO-Studio`:

```bash
python -m pip install -r requirements.txt
python -m pytest -q
```

## Submit a change

```bash
git add <changed-files>
git commit -m "Describe the change"
git push origin HEAD
```

Open a pull request into `main`. Complete the checklist, include the test result, and explain any change to scientific assumptions, defaults, input schemas, or output interpretation. The public app updates only after review and merge.

## Repository rules

- Never commit uploaded datasets, local campaigns, `runtime/`, `.env` files, API keys, or credentials.
- Keep the user interface in English.
- Add or update tests for every functional change.
- Preserve disabled navigation controls until their prerequisites are satisfied.
- Treat generated scientific results as exploratory unless independently validated.
- Keep each pull request focused on one work area or one clearly defined cross-cutting change.
