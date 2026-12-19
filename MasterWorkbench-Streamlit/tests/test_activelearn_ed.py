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

from activelearn_ed.acquisition import greedy_acquisition, minmax_normalize
from activelearn_ed.benchmark import grouped_split, run_quick_benchmark
from activelearn_ed.campaign import CampaignService
from activelearn_ed.distance import GowerSpec, tanimoto_distance
from activelearn_ed.features import pki_from_ki_nm
from activelearn_ed.models import fit_forest_ensemble
from activelearn_ed.persistence import export_campaign_zip, import_campaign_zip, query_frame
from activelearn_ed.schemas import AcquisitionWeights, EnsembleConfig, GenericSchema


def synthetic_frame(n: int = 36, measured: int | None = None) -> pd.DataFrame:
    index = np.arange(n)
    endpoint = 1.5 + np.sin(index / 4) + index * 0.03
    if measured is not None:
        endpoint = endpoint.astype(float)
        endpoint[measured:] = np.nan
    return pd.DataFrame(
        {
            "object_id": [f"obj-{value:03d}" for value in index],
            "group": [f"g-{value // 4:02d}" for value in index],
            "x1": index / max(1, n - 1),
            "x2": np.cos(index / 5),
            "kind": np.where(index % 2, "B", "A"),
            "endpoint": endpoint,
        }
    )


SCHEMA = GenericSchema(
    id_column="object_id",
    endpoint_column="endpoint",
    numeric_features=("x1", "x2"),
    categorical_features=("kind",),
    group_column="group",
    endpoint_unit="a.u.",
)


class ScientificContractTests(unittest.TestCase):
    def test_pki_conversion_and_validation(self) -> None:
        self.assertAlmostEqual(pki_from_ki_nm(1), 9.0)
        self.assertAlmostEqual(pki_from_ki_nm(10), 8.0)
        for invalid in (0, -1, np.nan, np.inf):
            with self.assertRaises(ValueError):
                pki_from_ki_nm(invalid)

    def test_tanimoto_and_gower_edge_cases(self) -> None:
        self.assertEqual(tanimoto_distance(np.array([1, 0, 1]), np.array([1, 0, 1])), 0.0)
        distance = tanimoto_distance(np.array([1, 0, 0]), np.array([0, 1, 0]))
        self.assertGreaterEqual(distance, 0.0)
        self.assertLessEqual(distance, 1.0)

        development = pd.DataFrame({"variable": [0.0, 10.0], "constant": [3, 3], "category": ["A", "B"]})
        spec = GowerSpec.fit(development, ("variable", "constant"), ("category",))
        self.assertNotIn("constant", spec.ranges)
        self.assertEqual(spec.distance(development.iloc[0], development.iloc[0]), 0.0)
        self.assertEqual(spec.distance(development.iloc[0], development.iloc[1]), 1.0)
        missing = pd.Series({"variable": np.nan, "constant": 3, "category": np.nan})
        self.assertTrue(np.isnan(spec.distance(missing, development.iloc[0])))

    def test_normalization_weights_and_greedy_batch_diversity(self) -> None:
        np.testing.assert_array_equal(minmax_normalize(np.array([7.0, 7.0, 7.0])), np.zeros(3))
        with self.assertRaises(ValueError):
            AcquisitionWeights(0.5, 0.5, 0.5)
        candidates = pd.DataFrame({"x": [1.0, 1.0, 0.5]})
        labelled = pd.DataFrame({"x": [0.0]})
        spec = GowerSpec.fit(pd.concat([labelled, candidates]), ("x",), ())
        selected = greedy_acquisition(
            pd.Series(["A", "B", "C"]),
            candidates,
            labelled,
            np.ones(3),
            np.ones(3),
            spec,
            AcquisitionWeights(0.0, 1.0, 0.0),
            batch_size=2,
        )
        self.assertEqual(selected["object_id"].tolist(), ["A", "C"])

    def test_ensemble_mean_and_sample_dispersion(self) -> None:
        frame = synthetic_frame(24)
        model = fit_forest_ensemble(
            frame,
            SCHEMA,
            EnsembleConfig(n_models=3, trees_per_model=5, n_jobs=1, seed=7),
        )
        mean, uncertainty = model.predict(frame.head(4))
        self.assertEqual(mean.shape, (4,))
        self.assertEqual(uncertainty.shape, (4,))
        self.assertTrue(np.isfinite(mean).all())
        self.assertTrue((uncertainty >= 0).all())

    def test_hidden_pool_labels_do_not_change_first_batch(self) -> None:
        frame = synthetic_frame(30)
        labelled = frame.iloc[:18].copy()
        pool = frame.iloc[18:26].copy()
        model = fit_forest_ensemble(
            labelled,
            SCHEMA,
            EnsembleConfig(n_models=3, trees_per_model=5, n_jobs=1, seed=13),
        )
        mean_a, uncertainty_a = model.predict(pool)
        altered_pool = pool.copy()
        altered_pool["endpoint"] = np.linspace(-1000, 1000, len(altered_pool))
        mean_b, uncertainty_b = model.predict(altered_pool)
        np.testing.assert_allclose(mean_a, mean_b)
        np.testing.assert_allclose(uncertainty_a, uncertainty_b)
        distance = GowerSpec.fit(
            pd.concat([labelled, pool]).loc[:, SCHEMA.feature_columns],
            SCHEMA.numeric_features,
            SCHEMA.categorical_features,
        )
        common = dict(
            candidate_ids=pool["object_id"],
            candidate_features=pool.loc[:, SCHEMA.feature_columns],
            labelled_features=labelled.loc[:, SCHEMA.feature_columns],
            distance_spec=distance,
            weights=AcquisitionWeights(),
            batch_size=5,
        )
        first = greedy_acquisition(mean=mean_a, uncertainty=uncertainty_a, **common)
        second = greedy_acquisition(mean=mean_b, uncertainty=uncertainty_b, **common)
        self.assertEqual(first["object_id"].tolist(), second["object_id"].tolist())

    def test_group_split_and_quick_benchmark_share_a_budget(self) -> None:
        frame = synthetic_frame(48)
        development, test = grouped_split(frame, SCHEMA, seed=11)
        groups = frame["group"].to_numpy()
        self.assertFalse(set(groups[development]).intersection(groups[test]))
        result = run_quick_benchmark(
            frame,
            SCHEMA,
            seed=11,
            initial_size=20,
            max_new_labels=10,
            batch_size=5,
            ensemble_config=EnsembleConfig(n_models=2, trees_per_model=3, n_jobs=1, seed=11),
        )
        final_budget = result.curves.groupby("policy")["n_observed"].max()
        self.assertEqual(final_budget.nunique(), 1)
        self.assertEqual(set(result.curves["policy"]), {"Random", "Uncertainty", "Diversity", "Exploitation", "Combined"})


class CampaignRoundTripTests(unittest.TestCase):
    def test_delete_campaign_removes_records_and_moves_files_to_trash(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            database = root / "campaigns.sqlite"
            storage = root / "storage"
            service = CampaignService(database, storage)
            campaign_uuid = service.create(
                synthetic_frame(24, measured=16),
                SCHEMA,
                "delete-me",
                AcquisitionWeights(),
                ensemble=EnsembleConfig(n_models=2, trees_per_model=3, n_jobs=1, seed=3),
            )
            original_directory = storage / campaign_uuid
            self.assertTrue((original_directory / "dataset.csv").is_file())

            recovery_path = service.delete_campaign(campaign_uuid)

            self.assertIsNotNone(recovery_path)
            self.assertFalse(original_directory.exists())
            self.assertTrue((recovery_path / "dataset.csv").is_file())
            self.assertTrue(service.list_campaigns().empty)
            with self.assertRaises(KeyError):
                service.get_campaign(campaign_uuid)
            deleted = query_frame(
                database,
                "SELECT campaign_uuid,recovery_path FROM deleted_campaigns",
            )
            self.assertEqual(deleted["campaign_uuid"].tolist(), [campaign_uuid])
            self.assertEqual(deleted["recovery_path"].tolist(), [str(recovery_path)])

    def test_create_propose_book_measure_restart_export_import(self) -> None:
        with tempfile.TemporaryDirectory() as first, tempfile.TemporaryDirectory() as second:
            first_root = Path(first)
            service = CampaignService(first_root / "campaigns.sqlite", first_root / "storage")
            campaign_uuid = service.create(
                synthetic_frame(26, measured=16),
                SCHEMA,
                "round-trip",
                AcquisitionWeights(),
                ensemble=EnsembleConfig(n_models=3, trees_per_model=5, n_jobs=1, seed=5),
            )
            proposal = service.propose(campaign_uuid, batch_size=3)
            self.assertEqual(len(proposal), 3)
            open_batch = service.open_batch(campaign_uuid)
            self.assertEqual(open_batch["status"].unique().tolist(), ["proposed"])
            self.assertEqual(len(open_batch.columns), len(set(open_batch.columns)))
            batch_uuid = proposal["batch_uuid"].iloc[0]
            service.book(batch_uuid)
            measurements = pd.DataFrame(
                {
                    "object_id": proposal["object_id"],
                    "measurement": [2.1, 2.2, 2.3],
                }
            )
            service.add_measurements(batch_uuid, measurements)

            restarted = CampaignService(first_root / "campaigns.sqlite", first_root / "storage")
            loaded = restarted.load_dataset(campaign_uuid)
            self.assertEqual(int(loaded["endpoint"].notna().sum()), 19)
            self.assertIn("measurements_imported", set(restarted.audit(campaign_uuid)["event_type"]))
            payload = export_campaign_zip(first_root / "campaigns.sqlite", campaign_uuid)
            with zipfile.ZipFile(io.BytesIO(payload)) as archive:
                self.assertIn("manifest.json", archive.namelist())
                self.assertIn("dataset.csv", archive.namelist())

            second_root = Path(second)
            restored_uuid = import_campaign_zip(
                second_root / "campaigns.sqlite",
                second_root / "storage",
                payload,
            )
            self.assertEqual(restored_uuid, campaign_uuid)
            restored = CampaignService(second_root / "campaigns.sqlite", second_root / "storage")
            self.assertEqual(restored.get_campaign(restored_uuid)["name"], "round-trip")
            self.assertEqual(int(restored.load_dataset(restored_uuid)["endpoint"].notna().sum()), 19)
            self.assertEqual(len(restored.batch_items(restored_uuid)), 3)


if __name__ == "__main__":
    unittest.main()
