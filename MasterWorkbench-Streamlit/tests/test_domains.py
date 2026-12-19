from __future__ import annotations

import io
import sys
import tempfile
import unittest
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from activelearn_ed.benchmark import paired_aulc_summary
from activelearn_ed.data.chembl import load_adrb1_snapshot
from activelearn_ed.data.plga import (
    PLGA_POST_EXPERIMENT_COLUMNS,
    PLGA_PRIMARY_FEATURES,
    load_plga_v2,
    run_plga_retrospective_demo,
)
from activelearn_ed.schemas import EnsembleConfig
from activelearn_ed.program import ProgramService


PLGA_SOURCE = PROJECT_ROOT / "data_sources" / "plga_v2" / "files"


class PLGARealDataTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.bundle = load_plga_v2(PLGA_SOURCE)

    def test_real_v2_files_and_verified_mapping(self) -> None:
        self.assertEqual(len(self.bundle.curated), 433)
        self.assertEqual(len(self.bundle.benchmark), 433)
        self.assertEqual(self.bundle.manifest["mapping"]["rows_aligned"], 433)
        self.assertEqual(self.bundle.manifest["doi"], "10.17632/sbjf5csrdm.2")
        self.assertEqual(self.bundle.manifest["files"]["NP_dataset.csv"]["sha256"], "abd73481413a27d01cce12cd01be68554ba6881d2995cca12abd761c04275143")

    def test_primary_features_are_pre_experiment_only(self) -> None:
        forbidden = {*PLGA_POST_EXPERIMENT_COLUMNS, "small_molecule_name", "reference"}
        self.assertFalse(forbidden.intersection(PLGA_PRIMARY_FEATURES))
        self.assertEqual(self.bundle.schema_by_drug.group_column, "small_molecule_name")
        self.assertEqual(self.bundle.schema_by_study.group_column, "reference")
        self.assertTrue(self.bundle.benchmark["EE"].between(0, 100).all())

    def test_real_two_batch_demo(self) -> None:
        result = run_plga_retrospective_demo(
            self.bundle,
            seed=17,
            ensemble_config=EnsembleConfig(n_models=2, trees_per_model=3, n_jobs=1, seed=17),
        )
        self.assertEqual(result.curves["n_observed"].tolist(), [20, 25, 30])
        self.assertEqual(len(result.acquisitions), 10)
        self.assertEqual(result.acquisitions["iteration"].nunique(), 2)


class ChEMBLCurationTests(unittest.TestCase):
    def test_snapshot_filters_aggregates_and_builds_molecular_features(self) -> None:
        rows = [
            {
                "activity_id": "a1",
                "assay_chembl_id": "assay1",
                "document_chembl_id": "doc1",
                "molecule_chembl_id": "m1",
                "canonical_smiles": "CCO",
                "standard_type": "Ki",
                "standard_relation": "=",
                "standard_value": 10,
                "standard_units": "nM",
                "target_chembl_id": "CHEMBL213",
                "target_organism": "Homo sapiens",
                "target_type": "SINGLE PROTEIN",
                "confidence_score": 9,
                "data_validity_comment": None,
                "activity_comment": None,
            },
            {
                "activity_id": "a2",
                "assay_chembl_id": "assay2",
                "document_chembl_id": "doc2",
                "molecule_chembl_id": "m1b",
                "canonical_smiles": "CCO",
                "standard_type": "Ki",
                "standard_relation": "=",
                "standard_value": 1,
                "standard_units": "nM",
                "target_chembl_id": "CHEMBL213",
                "target_organism": "Homo sapiens",
                "target_type": "SINGLE PROTEIN",
                "confidence_score": 9,
                "data_validity_comment": None,
                "activity_comment": None,
            },
            {
                "activity_id": "bad",
                "assay_chembl_id": "assay3",
                "document_chembl_id": "doc3",
                "molecule_chembl_id": "m2",
                "canonical_smiles": "c1ccccc1",
                "standard_type": "Ki",
                "standard_relation": "<",
                "standard_value": 20,
                "standard_units": "nM",
                "target_chembl_id": "CHEMBL213",
                "target_organism": "Homo sapiens",
                "target_type": "SINGLE PROTEIN",
                "confidence_score": 9,
                "data_validity_comment": None,
                "activity_comment": None,
            },
        ]
        payload = pd.DataFrame(rows).to_csv(index=False).encode()
        bundle = load_adrb1_snapshot(payload)
        self.assertEqual(len(bundle.curated), 1)
        self.assertAlmostEqual(bundle.curated["pKi"].iloc[0], 8.5)
        self.assertEqual(bundle.curated["measurement_count"].iloc[0], 2)
        self.assertEqual(len(bundle.curated["fingerprint"].iloc[0]), 2048)
        self.assertEqual(bundle.exclusions["reason"].tolist(), ["censored_or_non_equality"])


class RepeatedMetricsTests(unittest.TestCase):
    def test_paired_aulc_sign_and_censoring(self) -> None:
        rows = []
        for seed in range(4):
            for policy, values in (("Random", [1.0, 0.8, 0.6]), ("Combined", [1.0, 0.7, 0.4])):
                for observed, mae in zip((20, 25, 30), values):
                    rows.append({"seed": seed, "policy": policy, "n_observed": observed, "mae": mae})
        summary = paired_aulc_summary(
            pd.DataFrame(rows),
            bootstrap_seed=99,
            bootstrap_samples=200,
            mae_threshold=0.5,
        ).set_index("policy")
        self.assertLess(summary.loc["Combined", "mean_delta_vs_random"], 0)
        self.assertGreater(summary.loc["Combined", "mean_relative_improvement_pct"], 0)
        self.assertEqual(summary.loc["Combined", "paired_attainment_count"], 0)
        self.assertTrue(np.isnan(summary.loc["Combined", "mean_experiment_saving_pct"]))


class LinkedProgramTests(unittest.TestCase):
    def test_identity_queues_persistence_and_export(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            database = Path(temporary) / "program.sqlite"
            service = ProgramService(database)
            program_id = service.create_program(
                "ADRB1 oral program",
                target="ADRB1",
                mechanism_goal="antagonist",
                route="oral",
                budgets={"Ki": 10, "formulation": 5},
            )
            service.add_compound(program_id, "cmp-1", standardized_structure="CCO")
            service.add_assay(program_id, "cmp-1", "assay-1", "Ki", "nM", "=", value=10)
            molecular, formulations = service.next_experiments(program_id)
            self.assertEqual(
                molecular["state"].tolist(),
                ["measured affinity; mechanism requires verification"],
            )
            self.assertTrue(formulations.empty)
            with self.assertRaises(ValueError):
                service.add_formulation(
                    program_id,
                    "form-bad",
                    "missing-compound",
                    composition={"polymer": "PLGA"},
                    process={},
                )
            service.add_formulation(
                program_id,
                "form-1",
                "cmp-1",
                composition={"polymer": "PLGA"},
                process={"method": "emulsion"},
            )
            service.add_formulation_result(program_id, "form-1", "result-1", "EE", "%", 82.0)
            _, formulation_queue = service.next_experiments(program_id)
            self.assertEqual(
                formulation_queue["state"].tolist(),
                ["EE measured; overall quality still requires evaluation"],
            )
            restarted = ProgramService(database)
            self.assertEqual(len(restarted.compounds(program_id)), 1)
            self.assertGreaterEqual(len(restarted.events(program_id)), 4)
            with zipfile.ZipFile(io.BytesIO(restarted.export_zip(program_id))) as archive:
                self.assertIn("manifest.json", archive.namelist())
                self.assertIn("formulations.csv", archive.namelist())


if __name__ == "__main__":
    unittest.main()
