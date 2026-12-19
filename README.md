# MasterWorkbench

MasterWorkbench is a public Streamlit workspace integrating three scientific tools:

- **ActiveLearn** — experimental design, retrospective benchmarks, and persistent prospective campaigns;
- **Pareto** — notebook-aligned multi-objective molecular optimisation;
- **Polys** — contact-network, trajectory-dynamics, and symbolic-state analysis.

**Public application:** [masterworkbench-unisa.streamlit.app](https://masterworkbench-unisa.streamlit.app/)

The public application is deployed from `main` with this entrypoint:

```text
MasterWorkbench-Streamlit/app.py
```

## Run locally

Python 3.12 is the reference runtime.

```bash
cd MasterWorkbench-Streamlit
python -m venv .venv
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

## Ready examples and guides

The application includes ready-to-run inputs and complete in-app guides. Source copies are available in:

- [`MasterWorkbench-Streamlit/docs/ACTIVELEARN_QUICK_START.md`](MasterWorkbench-Streamlit/docs/ACTIVELEARN_QUICK_START.md)
- [`MasterWorkbench-Streamlit/docs/PARETO_USER_GUIDE.md`](MasterWorkbench-Streamlit/docs/PARETO_USER_GUIDE.md)
- [`MasterWorkbench-Streamlit/docs/POLYS_USER_GUIDE.md`](MasterWorkbench-Streamlit/docs/POLYS_USER_GUIDE.md)

## Student development

Students work only in the dedicated branches:

- `student/activelearn`
- `student/pareto`
- `student/polys`

Changes reach the public application through a pull request into `main`. See [`CONTRIBUTING.md`](CONTRIBUTING.md) for the exact workflow and test commands.

## Scientific status

This is research software. Generated rankings, molecular suggestions, benchmarks, and symbolic analyses require scientific review and independent validation.
