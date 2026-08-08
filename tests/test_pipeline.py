"""
Unit testing suite for CREAN data engineering pipeline and ML modules.
"""

import os
import sys
import unittest
import pandas as pd
import numpy as np

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from src.business_ops.process_architecture import calculate_psi, map_crean_processes


class TestCREANPipeline(unittest.TestCase):

    def test_psi_calculation_zero_drift(self):
        ref = np.random.normal(0, 1, 1000)
        target = np.random.normal(0, 1, 1000)
        psi = calculate_psi(ref, target)
        self.assertLess(psi, 0.10, f"Expected low PSI for identical distributions, got {psi}")

    def test_crean_processes_count(self):
        processes = map_crean_processes()
        self.assertEqual(len(processes), 7, "CREAN architectural processes must be exactly 7")
        process_ids = [p["proceso_id"] for p in processes]
        self.assertEqual(process_ids, ["P1", "P2", "P3", "P4", "P5", "P6", "P7"])


if __name__ == "__main__":
    unittest.main()
