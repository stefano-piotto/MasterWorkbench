# MolParetoBO Studio — Complete User Guide

## What this tool does

MolParetoBO Studio explores a local chemical neighbourhood around one seed molecule. It generates transparent structural variants, evaluates five computational endpoints, fits a molecular surrogate, identifies non-dominated compromises, and simulates a surrogate-assisted acquisition loop.

The application follows the original MolParetoBO notebook:

1. validate one molecular seed;
2. generate interpretable local mutations;
3. calculate the notebook oracles;
4. train a Morgan-fingerprint Random Forest surrogate;
5. calculate a five-objective Pareto front;
6. acquire new candidates using quality, uncertainty, and diversity;
7. inspect and export the final results.

> **Scientific scope.** This is a computational design and teaching workflow. QED and SA are cheminformatics scores; logS and toxicity are simplified proxies. A selected molecule is not a validated drug candidate. Review structures chemically and obtain experimental evidence before making scientific or development decisions.

## Start the application

From the `MasterWorkbench-Streamlit` folder, run:

```powershell
.\run.ps1
```

Open <http://127.0.0.1:8522> and select **Pareto**.

## Ready-to-run input

The bundled input contains the notebook seed:

```csv
name,smiles
Ibuprofen,CC(C)Cc1ccc(cc1)C(C)C(=O)O
```

<!-- READY_SEED_DOWNLOAD -->

You do not have to upload the file for the first run. In **Seed & Oracle**, click **Use notebook ibuprofen seed**.

## How navigation works

The thin orange/white navigation bar follows the scientific sequence. A grey button is disabled because its required calculation does not exist yet.

| Section | Purpose | Requirement |
| --- | --- | --- |
| Overview | Summarize the notebook workflow and fixed scientific choices | Always available |
| Seed & Oracle | Validate and score the starting molecule | Always available |
| Mutations | Generate and filter the molecular neighbourhood | Validated seed |
| Surrogate | Run a fixed holdout validation | At least eight suitable molecules |
| Pareto Front | Calculate non-dominated solutions | Completed surrogate validation |
| Active Loop | Simulate iterative model-guided acquisition | Calculated Pareto front |
| Results | Inspect and export the completed loop | Completed active loop |
| User Guide | Read this manual and the worked example | Always available |

Each calculation is stored in the current Streamlit browser session. Pareto runs are not saved to the ActiveLearn campaign database. Download the result files before restarting the server, closing the session, or clicking **Start a new Pareto session**.

## Input formats

### Seed CSV

Required columns:

| Column | Meaning | Example |
| --- | --- | --- |
| `name` | Non-empty molecule label | `Ibuprofen` |
| `smiles` | Valid SMILES structure | `CC(C)Cc1ccc(cc1)C(C)C(=O)O` |

The file may contain several alternative seeds. After upload, select one row and click **Use selected seed**. The optimization itself starts from one selected molecule.

The validator:

- rejects empty files and missing columns;
- parses and sanitizes every SMILES with RDKit;
- converts each structure to canonical SMILES;
- rejects structures duplicated after canonicalization;
- requires a non-empty name for every row.

### Manual input

Expand **Enter one seed manually**, enter a name and a SMILES string, then click **Validate and use seed**. Manual input passes through the same RDKit validation and canonicalization.

## Detailed workflow

### 1. Seed & Oracle

Select the bundled Ibuprofen seed, upload a seed CSV, or enter one molecule manually. The application calculates:

| Output | Direction | Interpretation |
| --- | --- | --- |
| QED | Higher is preferred | Drug-likeness score between 0 and 1 |
| SA | Lower is preferred | Synthetic accessibility score; lower is generally easier |
| logP | Near 2.5 is preferred | RDKit Crippen lipophilicity estimate |
| logS | Higher is preferred | ESOL-style aqueous-solubility estimate |
| Tox proxy | Lower is preferred | Transparent structural-alert and property penalty |
| MW | Filter only | Molecular weight in g/mol |

The seed card confirms that the SMILES is valid and shows the canonical representation used by the remaining calculations.

### 2. Mutations

This section creates a local, interpretable chemical neighbourhood. Defaults reproduce the core notebook setup:

| Setting | Default | Effect |
| --- | ---: | --- |
| Generations | 2 | Number of consecutive mutation shells |
| Maximum parents per generation | 6 | Beam width used to expand the next generation |
| Minimum QED | 0.30 | Rejects candidates below this value |
| Minimum molecular weight | 150 | Lower MW filter |
| Maximum molecular weight | 450 | Upper MW filter |

Available operators:

- **Methyl addition:** adds a methyl group to eligible carbon atoms;
- **Methyl removal:** removes eligible terminal carbon atoms;
- **Aromatic F:** substitutes an aromatic hydrogen with fluorine;
- **Aromatic Cl:** substitutes an aromatic hydrogen with chlorine;
- **Aromatic OH:** substitutes an aromatic hydrogen with hydroxyl;
- **Aromatic Me:** substitutes an aromatic hydrogen with methyl.

The generator sanitizes each structure, canonicalizes it, removes duplicates, scores all endpoints, and records the parent, generation, and mutation. The fixed minimum of eight heavy atoms is applied in addition to the controls shown in the UI.

Click **Generate and score candidate pool**. The summary shows unique, suitable, and rejected molecules. At least eight suitable molecules are required to unlock **Surrogate**.

Practical guidance:

- start with all operators and the defaults;
- if fewer than eight molecules pass, enable more operators, increase the number of generations, or relax QED/MW filters;
- if the pool becomes unnecessarily large, reduce generations or maximum parents;
- inspect unusual valence, reactive motifs, stereochemistry, and synthetic plausibility outside the automated scores.

### 3. Surrogate

Click **Run surrogate holdout validation**. The application:

1. keeps suitable, unique molecules;
2. makes a deterministic 75/25 train/holdout split with random seed 42;
3. converts SMILES to Morgan fingerprints with radius 2 and 2048 bits;
4. fits five Random Forest regressors through a multi-output wrapper;
5. predicts QED, SA, logP, logS, and toxicity proxy on the holdout set;
6. reports MAE and R² for every endpoint.

The Random Forest uses 160 trees per endpoint, maximum depth 8, and minimum leaf size 1.

How to read the metrics:

- **MAE** is the average absolute prediction error in the endpoint's own units; lower is better.
- **R²** compares the predictions with a mean-only reference; values nearer 1 are better, but small or low-variance holdouts can make R² unstable.
- The observed-versus-predicted QED chart is one projection of a five-endpoint model, not the complete validation.
- A perfect result for a constant endpoint is not evidence that the endpoint is scientifically informative.

This holdout measures interpolation inside the generated local neighbourhood. It does not demonstrate performance on unrelated scaffolds or experimental assays.

### 4. Pareto Front

Click **Calculate Pareto front**. A molecule is on the front when no other suitable molecule is at least as good in all five objectives and strictly better in at least one.

Internally, every dimension is converted to maximization:

```text
[QED, -SA, -|logP - 2.5|, logS, -toxicity_proxy]
```

No single weighted endpoint is used to define the front. This preserves trade-offs: one molecule may have higher QED while another has better solubility or synthetic accessibility.

The chart displays two selected axes only. Orange points are members of the full five-objective front; blue points are dominated candidates. Changing the chart axes does not recalculate membership.

Use the table, not a single 2D projection, when comparing final molecules. Click **Download Pareto front** to export the non-dominated set.

### 5. Active Loop

The active loop simulates which computationally scored molecules would be evaluated next if oracle labels were revealed in batches.

Default design:

| Setting | Default | Meaning |
| --- | ---: | --- |
| Initial labelled molecules | 12 | Seed plus a deterministic random initial design |
| Iterations | 4 | Maximum acquisition rounds |
| Batch size | 4 | Candidates selected per round |
| Quality weight α | 0.5 | Preference for predicted multi-objective quality |
| Uncertainty weight β | 0.3 | Preference for tree-ensemble disagreement |
| Diversity weight γ | 0.2 | Preference for fingerprint distance from labelled molecules |

The UI normalizes the three weights to sum to one. At least one weight must be positive.

For every round, the application:

1. fits the five-output surrogate on the currently labelled subset;
2. predicts means and tree-ensemble dispersion for the remaining candidates;
3. converts predictions to the five preferred directions;
4. min-max normalizes and averages predicted quality;
5. calculates mean endpoint uncertainty from tree dispersion;
6. calculates diversity as one minus mean Tanimoto similarity to labelled molecules;
7. ranks candidates with `acquisition = α·quality + β·uncertainty + γ·diversity`;
8. reveals the existing computational oracle labels for the selected batch;
9. updates the labelled set and Pareto history.

Tree dispersion is an empirical model-disagreement signal, not a calibrated posterior uncertainty. The loop is retrospective over the generated and already scored pool; it does not run laboratory experiments.

### 6. Results

After the active loop, the application opens **Results** automatically.

Summary cards show:

- evaluated molecules;
- final five-objective Pareto-front size;
- newly acquired molecules;
- final 2D hypervolume.

The history plot and table contain:

| Column | Meaning |
| --- | --- |
| `iteration` | 0 for the initial design, then the acquisition round |
| `labelled` | Molecules whose oracle values are available to the model |
| `remaining` | Suitable candidates not yet acquired |
| `front_size` | Five-objective non-dominated molecules in the labelled set |
| `hypervolume` | QED versus negative-SA 2D diagnostic with fixed reference `[0.3, -5.0]` |
| `batch` | Mutation labels acquired in the round |
| `mean_acquisition` | Mean acquisition score of the selected batch |

The displayed hypervolume is deliberately a two-objective progress diagnostic. It is not the hypervolume of the full five-objective front.

Three downloads are available:

- `molpareto_history.csv` — optimization trajectory;
- `molpareto_final_front.csv` — final evaluated non-dominated portfolio;
- `molpareto_selections.csv` — acquired batches and acquisition components.

Click **Start a new Pareto session** only after downloading anything you want to keep. It clears the current seed, pool, surrogate validation, front, and loop results.

## Worked use case — Ibuprofen neighbourhood optimization

### Question

Can the notebook generate local Ibuprofen analogues and identify compromises among drug-likeness, synthetic accessibility, lipophilicity, estimated solubility, and the structural toxicity proxy?

### Procedure

1. Open **Pareto → Seed & Oracle**.
2. Click **Use notebook ibuprofen seed**.
3. Confirm the canonical SMILES and endpoint cards.
4. Open **Mutations** and keep all default settings and all six operators.
5. Click **Generate and score candidate pool**.
6. Open **Surrogate** and click **Run surrogate holdout validation**.
7. Open **Pareto Front** and click **Calculate Pareto front**.
8. Inspect several axis pairs, including QED versus SA and logS versus logP.
9. Open **Active Loop**, keep `12` initial molecules, `4` iterations, batch size `4`, and weights `0.5/0.3/0.2`.
10. Click **Run active optimization loop**.
11. In **Results**, inspect the history, final front, and acquired batches; then download all three CSV files.

### Expected seed values

The bundled Ibuprofen seed produces approximately:

| Endpoint | Value |
| --- | ---: |
| QED | 0.822 |
| SA | 2.192 |
| logP | 3.073 |
| logS | -3.531 |
| Tox proxy | 0.000 |
| MW | 206.3 |

### Expected default run

With the current engine and random seed 42, the default case produces 99 unique molecules, with all 99 passing the default filters. The deterministic holdout check gives:

| Endpoint | MAE | R² |
| --- | ---: | ---: |
| QED | 0.008 | 0.747 |
| SA | 0.081 | 0.814 |
| logP | 0.151 | 0.836 |
| logS | 0.127 | 0.810 |
| Tox proxy | 0.000 | 1.000 |

The toxicity proxy is zero throughout this particular neighbourhood, so its perfect metric only reflects a constant target. It does not validate toxicity prediction.

The active loop starts with 12 labelled molecules and acquires 16 more across four batches. The default deterministic run ends with:

| Result | Value |
| --- | ---: |
| Evaluated molecules | 28 |
| Remaining candidates | 71 |
| Final five-objective front | 13 |
| Final QED/SA 2D hypervolume | 1.880 |

These values are a software regression reference for the bundled example, not a scientific benchmark. They can change intentionally if the oracle definitions, mutation logic, model, or dependency versions change.

### Interpretation

The output answers a portfolio question, not “which molecule is best?” The final front contains different trade-offs. Use chemical review to remove implausible or unsuitable structures, then choose candidates according to the real project constraints. If solubility is critical, inspect high-logS members; if synthesis is limiting, prioritize lower SA; if lipophilicity must remain close to 2.5, inspect the absolute logP deviation.

## Output data dictionary

The candidate pool and front exports can contain:

| Column | Meaning |
| --- | --- |
| `name` | Seed or mutation label |
| `smiles` | Canonical SMILES |
| `mutation` | Operator and atom index, or `SEED` |
| `generation` | Mutation generation, starting at 0 |
| `parent` | Parent label used to create the molecule |
| `kept` | Passed the suitability filters |
| `qed` | QED score |
| `sa` | Synthetic accessibility score |
| `logp` | Crippen logP estimate |
| `logp_fit` | Negative absolute distance from logP 2.5 |
| `logs` | ESOL-style logS estimate |
| `tox` | Transparent toxicity proxy penalty |
| `mw` | Molecular weight |
| `heavy_atoms` | Heavy-atom count |
| `rotatable_bonds` | Rotatable-bond count |
| `rings` | Ring count |
| `tpsa` | Topological polar surface area |
| `on_front` | Member of the calculated Pareto front |

The selection export additionally contains predicted endpoints and:

| Column | Meaning |
| --- | --- |
| `acq_quality` | Normalized mean predicted five-objective quality |
| `acq_uncertainty` | Normalized tree-ensemble dispersion |
| `acq_diversity` | Normalized fingerprint diversity from labelled molecules |
| `acquisition` | Weighted combined ranking score |
| `selected_iteration` | Round in which the candidate was acquired |

## Troubleshooting

### A navigation button is grey

Complete the prerequisite shown in its tooltip. The usual sequence is seed → pool → surrogate → front → loop → results. The guide remains available at all times.

### The seed is rejected

Check that the CSV has exact `name` and `smiles` headers, every name is non-empty, and every SMILES parses in RDKit. Canonically equivalent SMILES are treated as duplicates.

### Fewer than eight suitable molecules pass

Enable all operators, use two generations, increase maximum parents, lower the minimum QED, or widen the MW range. Review the resulting chemical space after relaxing filters.

### The pool is very large

Reduce generations or maximum parents. Start with two generations and six parents before expanding the search.

### R² is poor or unstable

The holdout may be small, the endpoint may have little variance, or the generated structures may not support reliable interpolation. Inspect MAE, target range, and observed-versus-predicted rows together.

### The active loop stops early

The remaining candidate pool may be exhausted. The application selects at most the available number of molecules in each round.

### Results disappeared

Pareto state is session-based, not a persistent campaign. A new browser session, server restart, or **Start a new Pareto session** clears it. Download outputs after each important run.

## Reproducibility and responsible use

- The bundled workflow uses random seed 42 for the holdout and active loop.
- Canonical SMILES and duplicate removal make the pool deterministic for fixed software versions and parameters.
- Dependency or algorithm changes can change canonicalization, descriptors, generated structures, and metrics.
- Record the seed SMILES, mutation settings, filters, surrogate metrics, acquisition settings, software version, and downloaded CSV files for every reported run.
- Do not interpret the toxicity proxy as a safety assessment or the ESOL-style score as measured solubility.
- Do not treat QED, SA, or Pareto membership as evidence of efficacy, selectivity, developability, or clinical value.

## Recommended next scientific step

Use this workflow to generate and prioritize a transparent local portfolio. Then replace or supplement the teaching oracles with project-relevant validated predictors or experimental measurements, define applicability domains, perform medicinal-chemistry review, and prospectively test a small diverse batch.
