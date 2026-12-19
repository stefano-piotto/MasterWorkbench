# MolParetoBO Studio

An interactive web application built from the original MolParetoBO notebook project. The app keeps the project's chemistry and optimization logic intact while presenting it as a polished, database-oriented discovery workspace inspired by the clear browse/search/inspect flow of YADAMP.

## Run on port 8521

In PowerShell:

```powershell
.\setup.ps1
.\run.ps1
```

Open <http://localhost:8521>.

`run.ps1` also runs setup automatically when `.venv` does not yet exist.

## Web app features

- Project overview with the bundled Pareto portfolio
- Live seed editing and RDKit molecule preview
- Methyl add/remove and aromatic F, Cl, OH, and Me mutation operators
- QED, SA, logP, ESOL-style logS, and transparent toxicity-proxy oracles
- Molecular-weight and QED suitability filters
- Morgan-fingerprint, multi-output Random Forest surrogate
- Quality + uncertainty + diversity acquisition
- Five-objective Pareto-front calculation
- Interactive objective projections, acquisition history, and candidate inspection
- Persistent target registry with PDB/PDBQT upload and local-folder discovery
- Local AutoDock Vina execution with Meeko ligand preparation and saved pose/log artifacts
- Searchable molecule library and CSV exports
- Methods page documenting assumptions and limitations

## Relationship to the source project

The original notebook, reports, slides, data, and figures remain in this repository. Reusable notebook logic has been refactored into `molpareto/core.py`; `app.py` is the Streamlit presentation layer.

## Scientific limitation

This is a teaching and workflow-design prototype. QED and RDKit descriptors are computational estimates; logS is an ESOL-style estimate; the toxicity value is explicitly a heuristic proxy. Results are not experimental, clinical, or regulatory evidence.

## Local docking setup

Install AutoDock Vina locally, then either add `vina.exe` to `PATH`, set the
`VINA_EXECUTABLE` environment variable, place it at `tools/vina.exe`, or enter
its absolute path in the Docking page. Receptor files copied into
`data/targets` are discovered automatically; uploads from the app are stored in
the same registry. Vina requires a PDBQT receptor. Plain PDB files can be kept
in the registry and prepared with the bundled Meeko command, but protonation,
waters, cofactors, missing atoms, and the binding-site box remain scientific
choices that must be reviewed.

## Tests

After setup:

```powershell
.\.venv\Scripts\python.exe -m pytest
```
