# Polys — Complete User Guide

## Purpose

Polys converts molecular motion into interpretable contact-network states. It accepts a ready synthetic example, a complete site-pair distance table, or molecular-dynamics files supported by MDAnalysis. The workflow calculates contacts, persistence, network turnover, numeric tokens, nine symbolic states, transition probabilities, and a shuffled-sequence null control.

> **Scientific scope.** A distance cutoff defines geometric proximity only. It does not automatically identify hydrogen bonds, ionic interactions, hydrophobic contacts, or causal mechanisms. Validate the site mapping, units, periodic boundaries, cutoffs, sampling interval, and representative frames for every real study.

## Start the application

Run the application from the `MasterWorkbench-Streamlit` folder:

```powershell
.\run.ps1
```

Open <http://127.0.0.1:8522> and select **Polys**.

## Ready-to-run example

The bundled distance example reproduces the six-site synthetic section of the original notebook. It contains 120 frames and all 15 unordered pairs among sites `S0`–`S5`. A second three-frame, two-residue PDB is included to verify the real MDAnalysis import route.

<!-- SYNTHETIC_DOWNLOAD -->

The example is synthetic and is intended to verify the software. It is not a molecular simulation or a scientific result.

In **Data & Setup**, **Load mini MD example** parses the bundled multi-model PDB through MDAnalysis. It is a software fixture, not a physical simulation.

## Navigation

Grey sections unlock only after their prerequisite calculation.

| Section | Purpose | Requirement |
| --- | --- | --- |
| Overview | Workflow and packaged CG-fiber reference | Always available |
| Data & Setup | Load synthetic, CSV, or MD trajectory data | Always available |
| Contacts | Apply cutoffs, calculate persistence, build graph | Validated distance table |
| Dynamics | Calculate Jaccard, formed/broken contacts, lag sensitivity | Contact matrices |
| Symbolic States | Create numeric tokens and nine symbolic states | Dynamic analysis |
| Validation | Transition matrix and shuffled-sequence control | Symbolic sequences |
| Results & Export | Inspect and export all result tables | Completed validation |
| User Guide | Read this guide | Always available |

The active analysis is stored in the current Streamlit session. Download the result ZIP before restarting the server or starting a new Polys session.

## Input route 1 — synthetic example

Open **Data & Setup** and click **Load synthetic example**. This is the recommended first run because it exercises the complete pipeline without external files.

The synthetic data contain persistent and intermittent relationships:

- `S0–S2` is initially close and later separates;
- `S1–S4` switches between contact and non-contact intervals;
- `S2–S3` forms intermittent short contacts;
- other pairs fluctuate mostly at larger distances.

The random seed is fixed at 42, so the example is reproducible for a fixed software version.

## Input route 2 — pair-distance CSV

The CSV must be in complete long form.

Required columns:

| Column | Meaning |
| --- | --- |
| `frame` | Numeric frame identifier |
| `site_i` | First site identifier |
| `site_j` | Second site identifier |
| `distance_nm` | Minimum or representative inter-site distance in nm |

Optional column:

| Column | Meaning |
| --- | --- |
| `time_ps` | One time value in ps for every frame; defaults to the frame value if absent |

Every frame must contain every unordered site pair exactly once. Self-pairs, duplicate pairs, negative distances, non-finite values, empty identifiers, incomplete frames, and fewer than two frames are rejected. Pair order is normalized automatically, so `A,B` and `B,A` represent the same pair.

For `N` sites, every frame must contain `N(N−1)/2` rows. For example, six sites require 15 rows per frame.

## Input route 3 — topology and trajectory

Install the requirements with `setup.ps1`, including MDAnalysis. Open **Extract distances from a molecular-dynamics trajectory** and provide:

- a topology file such as PDB, GRO, PSF, TPR, PRMTOP, or MOL2;
- an optional trajectory such as XTC, TRR, DCD, NetCDF, LAMMPS trajectory, or PDB;
- an MDAnalysis atom selection;
- a grouping rule;
- start, stop, and stride values;
- whether periodic boundary conditions should be used;
- the default contact cutoff for the next section.

### Site grouping

**Residues** creates one site per selected residue. **Segments** creates one site per selected segment. **Fixed consecutive size** divides the selected atoms or beads into consecutive groups of the requested size; the selected atom count must be exactly divisible by that number.

For every selected frame, the application calculates the full atom/bead distance matrix using MDAnalysis and stores the minimum distance between each pair of sites. MDAnalysis coordinates are treated as Å and converted to nm. Periodic boundary conditions are applied only when enabled and valid box dimensions exist.

Interactive protection limits the analysis to 300 sites and two million pair-distance rows. Increase the stride or reduce the selection when a proposed analysis exceeds this limit.

## Contacts

The **primary cutoff** produces the binary contact matrices used by every downstream calculation. The **sensitivity cutoffs** produce additional contact-count curves but do not change the primary matrices. The **persistent-edge threshold** controls which pairs appear in the graph.

For site pair `i,j` at frame `t`:

```text
contact(t,i,j) = distance_nm(t,i,j) ≤ primary_cutoff_nm
```

Contact persistence is the fraction of analyzed frames in which the pair is in contact. The graph contains all sites as nodes and pairs at or above the chosen persistence threshold as edges. Node size reflects persistent degree; edge width reflects persistence.

### Choosing a cutoff

Do not treat the notebook defaults as universal. Inspect distance distributions, use system-specific chemical knowledge, compare several thresholds, and manually inspect representative frames. For coarse-grained models, use the model's mapping and interaction scale; for atomistic systems, define interaction-specific geometry where appropriate.

## Dynamics

For consecutive contact networks, Polys reports:

- **Jaccard similarity:** intersection divided by union of the two edge sets;
- **formed:** contacts absent previously and present now;
- **broken:** contacts present previously and absent now;
- **persistent:** contacts present in both frames.

Jaccard near 1 indicates similar edge sets; a lower value indicates more network turnover. The lag analysis repeats Jaccard comparison at several frame separations. This reveals whether apparent persistence depends strongly on temporal resolution.

Frame lag must be interpreted using the trajectory time step and stride. A lag of 10 analyzed frames does not have a universal physical duration.

## Numeric tokens

For each site and transition between two consecutive analyzed frames, the application calculates:

| Field | Meaning |
| --- | --- |
| `degree` | Current number of neighbouring sites |
| `formed` | Neighbours newly contacted |
| `broken` | Previous neighbours no longer contacted |
| `persistent` | Neighbours contacted in both frames |
| `token` | Compact label `Dxx_Fxx_Bxx_Pxx` |

The consistency identity is:

```text
degree = formed + persistent
```

Local turnover is:

```text
(formed + broken) / (formed + broken + persistent)
```

When the denominator is zero, turnover is set to zero.

## Symbolic states

The default notebook method divides degree and turnover independently at their 1/3 and 2/3 quantiles. Each variable receives `L`, `M`, or `H`, producing nine possible states:

```text
L_L  L_M  L_H
M_L  M_M  M_H
H_L  H_M  H_H
```

The first letter describes connectivity and the second describes turnover. For example, `H_L` means high degree and low local turnover relative to the analyzed dataset.

Manual thresholds are available for sensitivity studies or comparisons that require fixed definitions. Quantile thresholds make categories dataset-relative; do not compare symbols across systems unless the thresholding procedure is compatible and explicitly documented.

The stripe chart displays up to 40 sites and 150 analyzed frames for readability. The exported table always contains the complete symbolic dataset.

## Transition validation

Transitions are counted only within the same site sequence. The row-normalized matrix estimates:

```text
P(next_symbol | current_symbol)
```

Two summary measures are calculated:

- **stay probability:** fraction of transitions that remain in the same symbolic state;
- **conditional entropy:** uncertainty of the next state given the current state, in bits.

The null model independently shuffles every site's sequence. This preserves site-specific symbol counts but destroys temporal order. The application reports null means, 95% permutation intervals, and empirical one-sided p-values for unusually high stay and unusually low entropy.

This test addresses temporal ordering relative to one specific null model. It does not establish equilibrium, mechanism, causality, or predictive value. Increase permutations for final analysis; the synthetic quick run can use 200.

## Results and export

The complete ZIP includes:

- validated distance table and site map;
- contact evolution at all selected cutoffs;
- pair persistence;
- persistent-network nodes and edges;
- turnover time series;
- lag-sensitivity table;
- numeric tokens;
- symbolic sequences;
- transition counts and probabilities;
- validation summary and null distribution;
- an analysis manifest containing source and threshold settings.

The result page also provides the original notebooks and the packaged CG-fiber reference archive.

## Worked use case — synthetic six-site dynamics

### Goal

Verify that Polys detects temporally organized contact states in the deterministic six-site demonstration.

### Procedure

1. Open **Polys → Data & Setup**.
2. Click **Load synthetic example**.
3. Open **Contacts**.
4. Keep primary cutoff `0.55 nm`, sensitivity cutoffs `0.45, 0.55, 0.65`, and persistence threshold `0.25`.
5. Click **Calculate contacts and graph**.
6. Confirm that the contact curves and persistence graph appear.
7. Open **Dynamics** and retain lags `1, 2, 5, 10, 20`.
8. Click **Calculate contact dynamics**.
9. Inspect consecutive Jaccard, formed/broken contacts, and lag sensitivity.
10. Open **Symbolic States**, keep **Notebook quantiles**, and click **Create symbolic sequences**.
11. Inspect symbol frequency and the stripe map.
12. Open **Validation**, keep 200 permutations and seed 42, and run the validation.
13. Open **Results & Export** and download `polys_analysis.zip`.

### Expected structure

The input contains:

| Quantity | Expected value |
| --- | ---: |
| Sites | 6 |
| Frames | 120 |
| Pair-distance rows | 1,800 |
| Numeric/symbolic observations | 714 |

With the default synthetic setup, the real sequences have higher stay probability and lower conditional entropy than independently shuffled sequences. Exact p-values depend on the selected number of permutations. These values confirm that the software retains the designed temporal organization; they are not scientific evidence about a molecule.

## Worked use case — packaged CG-fiber reference

The **Overview** displays precomputed results from the extended notebook's coarse-grained fiber example:

- 126 molecular groups;
- 299 symbolic observations per group;
- 37,674 symbolic rows;
- nine observed symbolic states;
- observed stay approximately `0.211` versus null mean approximately `0.125`;
- observed conditional entropy approximately `2.893 bit` versus null mean approximately `3.105 bit`.

This package does not contain the source topology and trajectory, so the app presents it as a reference and does not pretend to recalculate distances from those files. To reproduce it fully, load the original compatible topology and trajectory through **Data & Setup** and document the exact MDAnalysis selection, fixed group size, frame range, stride, PBC handling, and cutoff.

## Troubleshooting

### A section is grey

Complete the previous calculation. The required sequence is data → contacts → dynamics → symbols → validation → results.

### The CSV is rejected as incomplete

Check that every frame contains exactly the same complete unordered pair set. A missing pair prevents construction of comparable adjacency matrices.

### The trajectory button is disabled

Install the updated requirements with `setup.ps1`, restart the app, and upload a topology. MDAnalysis is loaded only for the trajectory route.

### Fixed-size grouping fails

The selected atom count must be divisible by the requested group size. Verify the selection and excluded solvent/ion names before changing the group size.

### Periodic-boundary results look wrong

Verify that the trajectory contains valid box dimensions and that the topology/trajectory units and wrapping are appropriate. Compare representative distances manually.

### No persistent edges appear

The primary distance cutoff may be too strict, the persistence threshold may be too high, or the sites may genuinely remain separated. Inspect distance and persistence tables before changing parameters.

### Only a few symbols appear

Quantile edges can coincide when degree or turnover has little variance. This is a property of the data and threshold rule. Inspect the numeric tokens and consider scientifically justified manual thresholds.

### Results disappeared

The analysis is session-based. Download the ZIP before restarting the server or clicking **Start a new Polys session**.

## Quality checklist for real studies

- Document topology and trajectory provenance.
- State coordinate, distance, and time units.
- Record atom selection and site grouping.
- Verify solvent/ion exclusions.
- Confirm periodic-boundary handling.
- Justify primary and sensitivity cutoffs.
- Test frame range and stride sensitivity.
- Inspect representative frames manually.
- Record symbol thresholds and permutation settings.
- Keep synthetic and real results clearly separated.
- Avoid chemical labels that cannot be supported by distance geometry alone.
- Preserve the complete result ZIP with the source files and software version.
