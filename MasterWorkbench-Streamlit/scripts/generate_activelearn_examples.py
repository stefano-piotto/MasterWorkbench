from __future__ import annotations

from pathlib import Path
import sys

import numpy as np
import pandas as pd
from rdkit import Chem
from rdkit.Chem.Scaffolds import MurckoScaffold

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from activelearn_ed.features import molecule_features_from_smiles


OUTPUT = ROOT / "examples" / "activelearn"


SMILES = [
    "CCO",
    "CCCO",
    "CCCCO",
    "CCCCCO",
    "CC(=O)O",
    "CCC(=O)O",
    "CCCC(=O)O",
    "CCOC(=O)C",
    "CCCOC(=O)C",
    "CC(C)O",
    "c1ccccc1",
    "Cc1ccccc1",
    "CCc1ccccc1",
    "Oc1ccccc1",
    "Nc1ccccc1",
    "COc1ccccc1",
    "O=Cc1ccccc1",
    "CC(=O)c1ccccc1",
    "O=C(O)c1ccccc1",
    "CC(=O)Oc1ccccc1C(=O)O",
    "Fc1ccccc1",
    "Clc1ccccc1",
    "Brc1ccccc1",
    "FC(F)(F)c1ccccc1",
    "c1ccncc1",
    "c1ccc2[nH]ccc2c1",
    "c1ncc[nH]1",
    "O1CCNCC1",
    "N1CCCCC1",
    "C1CCCCC1",
    "c1ccc2ccccc2c1",
    "c1ccc2cc3ccccc3cc2c1",
    "CC(=O)NC1=CC=C(C=C1)O",
    "CC(C)CC1=CC=C(C=C1)C(C)C(=O)O",
    "Cn1c(=O)c2c(ncn2C)n(C)c1=O",
    "CN1CCC[C@H]1c2cccnc2",
    "CCN(CC)C(=O)c1c(NC(C)C)cccc1C",
    "CC(=O)CC(c1ccccc1)c2c(O)cccc2C(=O)O",
    "O=C(O)c1ccccc1O",
    "Oc1ccccc1O",
    "Oc1ccc(O)cc1",
    "Oc1cccc(O)c1",
    "NC(N)=O",
    "NCC(=O)O",
    "N[C@@H](C)C(=O)O",
    "CC(=O)C",
]


def molecule_examples() -> tuple[pd.DataFrame, pd.DataFrame]:
    descriptors, _ = molecule_features_from_smiles(SMILES)
    scaffolds = []
    for index, smiles in enumerate(descriptors["canonical_smiles"]):
        molecule = Chem.MolFromSmiles(smiles)
        scaffold = MurckoScaffold.MurckoScaffoldSmiles(mol=molecule, includeChirality=True)
        scaffolds.append(scaffold or f"acyclic-{index + 1:03d}")
    values = np.clip(
        5.2
        + 0.24 * descriptors["cLogP"].to_numpy()
        + 0.004 * descriptors["MW"].to_numpy()
        - 0.003 * descriptors["TPSA"].to_numpy()
        + 0.08 * descriptors["HBD"].to_numpy()
        + 0.12 * np.sin(np.arange(len(descriptors))),
        4.0,
        9.0,
    )
    benchmark = pd.DataFrame(
        {
            "object_id": [f"mol-{index + 1:03d}" for index in range(len(descriptors))],
            "smiles": descriptors["canonical_smiles"],
            "scaffold_group": scaffolds,
            "MW": descriptors["MW"],
            "cLogP": descriptors["cLogP"],
            "TPSA": descriptors["TPSA"],
            "HBD": descriptors["HBD"],
            "HBA": descriptors["HBA"],
            "RotBonds": descriptors["RotBonds"],
            "pKi": np.round(values, 3),
        }
    )
    campaign = benchmark.copy()
    campaign.loc[20:, "pKi"] = np.nan
    return campaign, benchmark


def formulation_examples() -> tuple[pd.DataFrame, pd.DataFrame]:
    count = 60
    index = np.arange(count)
    drugs = np.array([f"drug-{value + 1:02d}" for value in index % 12])
    polymer_type = np.array(["PLGA-50:50", "PLGA-65:35", "PLGA-75:25"])[index % 3]
    surfactant = np.array(["PVA", "Poloxamer", "Tween-80"])[(index // 2) % 3]
    solvent = np.array(["acetone", "ethyl acetate", "dichloromethane"])[(index // 3) % 3]
    process = np.array(["single-emulsion", "nanoprecipitation"])[index % 2]
    polymer_mw = 20 + 10 * (index % 6)
    la_ga = np.array([1.0, 1.86, 3.0])[index % 3]
    mol_mw = 180 + 11 * (index % 17)
    mol_logp = 0.8 + 0.22 * (index % 13)
    mol_tpsa = 35 + 4.5 * (index % 14)
    melting = 70 + 7 * (index % 19)
    h_acceptors = 2 + index % 7
    h_donors = index % 4
    drug_polymer = 0.05 + 0.025 * (index % 8)
    surfactant_concentration = 0.5 + 0.5 * (index % 6)
    aqueous_organic = 2 + 0.6 * (index % 7)
    ph = 5.5 + 0.5 * (index % 6)
    ee = np.clip(
        42
        + 3.5 * mol_logp
        + 0.18 * polymer_mw
        - 18 * drug_polymer
        + 2.2 * surfactant_concentration
        - 0.09 * mol_tpsa
        + 2.0 * np.sin(index / 3),
        5,
        98,
    )
    benchmark = pd.DataFrame(
        {
            "formulation_id": [f"form-{value + 1:03d}" for value in index],
            "drug_group": drugs,
            "study_group": [f"study-{value + 1:02d}" for value in index % 10],
            "polymer_type": polymer_type,
            "surfactant_type": surfactant,
            "solvent_type": solvent,
            "process_type": process,
            "polymer_MW": polymer_mw,
            "LA_GA": la_ga,
            "mol_MW": mol_mw,
            "mol_logP": np.round(mol_logp, 3),
            "mol_TPSA": mol_tpsa,
            "mol_melting_point": melting,
            "mol_Hacceptors": h_acceptors,
            "mol_Hdonors": h_donors,
            "drug_polymer_ratio": np.round(drug_polymer, 3),
            "surfactant_concentration": surfactant_concentration,
            "aqueous_organic_ratio": aqueous_organic,
            "pH": ph,
            "EE": np.round(ee, 3),
        }
    )
    campaign = benchmark.iloc[:35].copy()
    campaign.loc[20:, "EE"] = np.nan
    return campaign, benchmark


def main() -> None:
    OUTPUT.mkdir(parents=True, exist_ok=True)
    molecules_campaign, molecules_benchmark = molecule_examples()
    formulations_campaign, formulations_benchmark = formulation_examples()
    molecules_campaign.to_csv(OUTPUT / "molecules_campaign_example.csv", index=False)
    molecules_benchmark.to_csv(OUTPUT / "molecules_benchmark_example.csv", index=False)
    formulations_campaign.to_csv(OUTPUT / "formulations_campaign_example.csv", index=False)
    formulations_benchmark.to_csv(OUTPUT / "formulations_benchmark_example.csv", index=False)


if __name__ == "__main__":
    main()
