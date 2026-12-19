from __future__ import annotations

import sys
import unittest
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.activelearn_page import NOTEBOOK_PATH, load_notebook_summary
from src.pareto_page import DATA_ROOT, load_pareto_data
from src.polys_page import RESULTS_ZIP, load_poly_results


class MasterWorkbenchMVPTests(unittest.TestCase):
    def test_activelearn_material(self) -> None:
        summary = load_notebook_summary(NOTEBOOK_PATH)
        self.assertEqual(summary["cells"], 11)
        self.assertGreaterEqual(summary["n_estimators"] or 0, 10)
        self.assertAlmostEqual(sum(summary["weights"].values()), 1.0)

    def test_pareto_material(self) -> None:
        candidates, history = load_pareto_data(DATA_ROOT)
        self.assertTrue({"smiles", "qed", "sa", "on_front"}.issubset(candidates.columns))
        self.assertTrue(candidates["on_front"].astype(bool).any())
        self.assertGreaterEqual(len(history), 1)

    def test_polys_material(self) -> None:
        frames = load_poly_results(RESULTS_ZIP)
        self.assertIn("validation_summary.csv", frames)
        self.assertIn("contact_evolution.csv", frames)
        self.assertIn("transition_matrix.csv", frames)


if __name__ == "__main__":
    unittest.main()
