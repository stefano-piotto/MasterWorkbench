# MasterWorkbench Streamlit

Local Streamlit application with three operational work areas: ActiveLearn, Pareto, and Polys. ActiveLearn provides experimental-design campaigns, Pareto runs the notebook-aligned MolParetoBO workflow, and Polys performs contact-network and symbolic-state analysis on synthetic, distance-table, or molecular-dynamics inputs.

## ActiveLearn capabilities

- Generic CSV/XLSX import with explicit mapping for ID, endpoint, numeric and categorical features, group, objective, and unit.
- Ten independent Random Forest models by default, with 100 trees per forest and `min_samples_leaf=2`.
- Mean prediction and empirical uncertainty from the sample standard deviation across models.
- Gower distance for mixed data and Tanimoto distance for molecular fingerprints.
- Deterministic greedy batch acquisition combining uncertainty, diversity, and predicted utility.
- One-seed preview plus repeated paired retrospective benchmarking.
- Persistent SQLite campaigns with proposal, booking, measurement import, partial closure, cancellation, restart, and audit history.
- Validated PLGA V2 importer, ChEMBL snapshot curation, linked pharmaceutical-program registry, and Murcko-aware molecular workflows.
- Portable ZIP export/import with manifest, checksums, dataset, and tabular records.
- Recoverable deletion of stored campaigns and clearing controls for temporary uploads and benchmark previews.
- A command-line interface using the same engine as the Streamlit UI.

The quick benchmark is always labelled as a preview and must not be reported as a scientific result.

## Installation

Python 3.11 or 3.12 is recommended. On Windows PowerShell:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

On Linux:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

Start the local application:

```powershell
.\run.ps1
```

The application is available at <http://127.0.0.1:8522>. The upload limit is 500 MB.

## Quick Start Guide and ready-to-run examples

Open **ActiveLearn → Quick Start Guide** to read the manual directly inside the application. The same English guide is stored in [`docs/ACTIVELEARN_QUICK_START.md`](docs/ACTIVELEARN_QUICK_START.md).

Ready-to-run files are available in **ActiveLearn → Data & Quality**:

- `molecules_campaign_example.csv`: 20 measured molecules + 26 candidates;
- `formulations_campaign_example.csv`: 20 measured formulations + 15 candidates;
- `molecules_benchmark_example.csv`: 46 fully measured synthetic endpoints;
- `formulations_benchmark_example.csv`: 60 fully measured synthetic endpoints.

Example endpoints are synthetic and are intended only to verify the workflow. The official PLGA V2 files are stored in `data_sources/plga_v2/files`.

## Pareto quick start

Open **Pareto → Seed & Oracle**, then click **Use notebook ibuprofen seed**. Continue through the sections as they unlock:

1. **Mutations** generates and scores the molecular neighbourhood;
2. **Surrogate** fits and validates the five-output Random Forest;
3. **Pareto Front** calculates the non-dominated portfolio;
4. **Active Loop** performs quality/uncertainty/diversity acquisition;
5. **Results** displays and downloads the completed run.

The complete English manual and worked Ibuprofen case are readable directly in **Pareto → User Guide** and stored in [`docs/PARETO_USER_GUIDE.md`](docs/PARETO_USER_GUIDE.md). The ready one-row input is available at `examples/pareto/ibuprofen_test_seed.csv`. The UI also accepts a CSV with `name` and `smiles` columns or one manually entered seed. Grey navigation buttons unlock only when the required preceding calculation is complete.

## Polys quick start

Open **Polys → Data & Setup** and click **Load synthetic example**. Continue through **Contacts**, **Dynamics**, **Symbolic States**, **Validation**, and **Results & Export** as the sections unlock. The workflow calculates real contact matrices, persistence, network turnover, lag sensitivity, numeric tokens, nine symbolic states, transition probabilities, and a shuffled-sequence null control.

Polys accepts a complete pair-distance CSV or an MDAnalysis-compatible topology and trajectory. The complete English manual, input schemas, scientific limitations, and worked examples are readable in **Polys → User Guide** and stored in [`docs/POLYS_USER_GUIDE.md`](docs/POLYS_USER_GUIDE.md).

## Data deletion

- **Clear uploaded file** removes an unsaved upload and its mapping from the current browser session.
- **Delete benchmark preview** clears the in-memory benchmark result.
- **Delete stored campaign** requires the full campaign UUID, deletes the campaign records from SQLite, and moves campaign files to `runtime/trash` for recovery.
- **Reset all saved campaigns** performs the same recoverable deletion for every active campaign after exact confirmation.

Export the campaign ZIP first when a portable backup is required.

## CLI

List campaigns:

```powershell
python -m activelearn_ed list-campaigns --database runtime/activelearn_ed.sqlite --storage runtime/campaigns
```

Run a retrospective preview on a CSV file:

```powershell
python -m activelearn_ed quick-benchmark `
  --input data.csv `
  --id object_id `
  --endpoint endpoint `
  --numeric "feature_1,feature_2" `
  --categorical "material,process" `
  --group study_id `
  --output runtime/quick_benchmark
```

Audit PLGA V2 data:

```powershell
python -m activelearn_ed plga-audit `
  --source data_sources\plga_v2\files `
  --output runtime\plga_v2_audit
```

## Tests

```powershell
python -m pytest -q
```

The tests cover the ActiveLearn engine and examples, the complete Pareto workflow, Polys distance validation and contact dynamics, symbolic transitions and null controls, result archives, and the full Streamlit workflows.

## Persistence and security

Runtime data is stored in `runtime/activelearn_ed.sqlite` and `runtime/campaigns/`. A remote deployment must place these paths on a persistent volume. Archives contain no tokens or secrets, do not use pickle, and verify the dataset SHA-256 checksum during import. Exported CSV files protect text cells against formula injection.

Scientific interpretation and experimental validation remain the user's responsibility.
