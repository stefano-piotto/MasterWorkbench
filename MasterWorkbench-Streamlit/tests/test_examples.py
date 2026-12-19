from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from activelearn_ed.benchmark import run_quick_benchmark
from activelearn_ed.campaign import CampaignService
from activelearn_ed.schemas import AcquisitionWeights, EnsembleConfig, GenericSchema


EXAMPLES = PROJECT_ROOT / "examples" / "activelearn"


class ReadyToRunExampleTests(unittest.TestCase):
    def test_molecule_examples_are_ready_for_campaign_and_benchmark(self) -> None:
        campaign = pd.read_csv(EXAMPLES / "molecules_campaign_example.csv")
        benchmark = pd.read_csv(EXAMPLES / "molecules_benchmark_example.csv")
        self.assertEqual(int(campaign["pKi"].notna().sum()), 20)
        self.assertGreaterEqual(int(campaign["pKi"].isna().sum()), 5)
        schema = GenericSchema(
            "object_id",
            "pKi",
            ("MW", "cLogP", "TPSA", "HBD", "HBA", "RotBonds"),
            group_column="scaffold_group",
        )
        result = run_quick_benchmark(
            benchmark,
            schema,
            initial_size=20,
            max_new_labels=5,
            policies=("Combined",),
            ensemble_config=EnsembleConfig(n_models=2, trees_per_model=2, n_jobs=1),
        )
        self.assertEqual(result.curves["n_observed"].tolist(), [20, 25])

    def test_formulation_example_campaign_proposes_and_checks_ee(self) -> None:
        frame = pd.read_csv(EXAMPLES / "formulations_campaign_example.csv")
        numeric = (
            "polymer_MW",
            "LA_GA",
            "mol_MW",
            "mol_logP",
            "mol_TPSA",
            "mol_melting_point",
            "mol_Hacceptors",
            "mol_Hdonors",
            "drug_polymer_ratio",
            "surfactant_concentration",
            "aqueous_organic_ratio",
            "pH",
        )
        categorical = ("polymer_type", "surfactant_type", "solvent_type", "process_type")
        schema = GenericSchema(
            "formulation_id",
            "EE",
            numeric,
            categorical,
            endpoint_unit="%",
            group_column="drug_group",
        )
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            service = CampaignService(root / "campaign.sqlite", root / "storage")
            campaign_id = service.create(
                frame,
                schema,
                "ready formulation example",
                AcquisitionWeights(),
                ensemble=EnsembleConfig(n_models=2, trees_per_model=2, n_jobs=1),
            )
            proposal = service.propose(campaign_id, 5)
            service.book(proposal["batch_uuid"].iloc[0])
            with self.assertRaises(ValueError):
                service.add_measurements(
                    proposal["batch_uuid"].iloc[0],
                    pd.DataFrame({"object_id": [proposal["object_id"].iloc[0]], "measurement": [105]}),
                )


if __name__ == "__main__":
    unittest.main()
