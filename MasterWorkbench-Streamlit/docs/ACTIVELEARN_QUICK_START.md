# ActiveLearn-ED — Quick Start Guide

## Choose a ready-to-run example

The example endpoints are synthetic. They are provided only to learn the workflow and verify the software; they are not experimental or scientific results.

| Goal | Ready-to-run file |
| --- | --- |
| Try a molecular campaign | `molecules_campaign_example.csv` — 20 measured + 26 candidates |
| Try a molecular benchmark | `molecules_benchmark_example.csv` — 46 measured |
| Try a formulation campaign | `formulations_campaign_example.csv` — 20 measured + 15 candidates |
| Try a formulation benchmark | `formulations_benchmark_example.csv` — 60 measured |

<!-- EXAMPLE_DOWNLOADS -->

Start the application:

```powershell
.\run.ps1
```

Open <http://127.0.0.1:8522>, then select **ActiveLearn → Data & Quality** and upload one of the CSV files.

## Example 1 — molecular campaign

Upload `molecules_campaign_example.csv` and select:

- **Unique ID column:** `object_id`
- **Endpoint:** `pKi`
- **Objective:** Maximize
- **Endpoint unit:** `pKi`
- **Numeric pre-experiment features:** `MW`, `cLogP`, `TPSA`, `HBD`, `HBA`, `RotBonds`
- **Categorical pre-experiment features:** none
- **Retrospective split group:** `scaffold_group`

Do not use `smiles` as a model feature. Create the campaign with the default weights `U=0.4`, `D=0.4`, `P=0.2`. Open **Campaigns**, select the campaign, and click **Calculate greedy proposal**. The resulting table contains predicted response `mu`, predictive dispersion `u`, diversity `D`, normalized components, and the acquisition score.

After creation, the application opens and selects the new campaign automatically. Saved-campaign labels include the chosen name, creation date, mode, and short UUID. The full campaign folder is displayed on the Campaigns page.

To continue:

1. confirm and book the proposed batch;
2. enter a pKi measurement for each booked ID;
3. import the measurements;
4. after closing the batch, calculate the next proposal.

## Example 2 — formulation campaign

Upload `formulations_campaign_example.csv` and select:

- **Unique ID column:** `formulation_id`
- **Endpoint:** `EE`
- **Objective:** Maximize
- **Endpoint unit:** `%`
- **Numeric pre-experiment features:** `polymer_MW`, `LA_GA`, `mol_MW`, `mol_logP`, `mol_TPSA`, `mol_melting_point`, `mol_Hacceptors`, `mol_Hdonors`, `drug_polymer_ratio`, `surfactant_concentration`, `aqueous_organic_ratio`, `pH`
- **Categorical pre-experiment features:** `polymer_type`, `surfactant_type`, `solvent_type`, `process_type`
- **Retrospective split group:** `drug_group`

`study_group` is available for a separate sensitivity analysis but must not enter the model. The example intentionally excludes `particle_size` and `LC`, because they are post-experiment outcomes and are not valid primary EE predictors.

Imported EE measurements must be finite and between 0 and 100%.

## Run the one-seed preview benchmark

Open **Benchmark** and click **Load molecular benchmark example** or **Load formulation benchmark example**. These buttons load both the fully measured data and the correct mapping. Alternatively, upload a `*_benchmark_example.csv` file in **Data & Quality** and configure the mapping manually. Every benchmark row must have a finite endpoint.

For the first run, use:

- seed `42`;
- 20 initial observations;
- 15 new labels;
- batch size 5.

Click **Run quick comparison**. All five policies share the same split, initial set, pool, budget, preprocessing, and model settings. This output is always a **one-seed preview, not a publication result**.

For the molecular benchmark use `scaffold_group`; for the formulation benchmark use `drug_group`. Use `study_group` only for the separate study-split sensitivity analysis.

## Use the real PLGA V2 data

The five official CSV files are available offline in [`data_sources/plga_v2/files`](../data_sources/plga_v2/files). Validate and curate them with:

```powershell
python -m activelearn_ed plga-audit `
  --source data_sources\plga_v2\files `
  --output runtime\plga_v2_audit
```

Run the real retrospective demonstration with 20 initial measurements and two batches of five:

```powershell
python -m activelearn_ed plga-demo `
  --source data_sources\plga_v2\files `
  --seed 42 `
  --output runtime\plga_demo
```

This is a retrospective simulation: the evaluator reveals EE values only after batch selection. It is not a prospective laboratory campaign.

## Interpret the output

- `mu`: predicted response in the endpoint's real unit;
- `u`: sample dispersion among the ten forests, not a calibrated confidence interval;
- `D`: minimum distance from measured objects and objects already reserved in the same batch;
- `score`: normalized combination of uncertainty, diversity, and predicted utility.

A high prediction does not demonstrate feasibility, safety, or clinical quality. High pKi does not establish mechanism, and high EE does not demonstrate release or stability.

## Clear or delete data

- **Clear uploaded file** removes the current unsaved upload and mapping from the browser session.
- **Delete benchmark preview** clears the current in-memory preview result.
- **Delete stored campaign** removes the campaign from SQLite after exact confirmation and moves its files to `runtime/trash`, where they remain recoverable.
- **Reset all saved campaigns** clears the complete active campaign list after exact confirmation and moves all campaign folders to `runtime/trash`.

The operational database is `runtime/activelearn_ed.sqlite`; individual datasets are stored under `runtime/campaigns/<campaign UUID>/dataset.csv`. Do not delete `examples` or `data_sources` when resetting campaign work.

Workflow navigation is state-aware: Benchmark requires a fully measured dataset, Results & Figures requires a completed benchmark, and Campaigns plus Audit & Export require at least one saved campaign. Unavailable sections are shown in grey.

Export a campaign ZIP before deletion when you need a portable backup.
