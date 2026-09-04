"""Compare a fresh run with the aggregate study snapshot, allowing numerical drift.

Usage: python check_reproduction.py --results reproduced_study
No participant data are needed to compare existing result tables.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd


def compare(results, reference):
    checks = {}
    for filename in ("overall_results.csv", "question_results.csv"):
        expected = pd.read_csv(reference / filename)
        actual = pd.read_csv(results / filename)
        if "item_id" in expected:
            expected = expected.set_index("item_id").sort_index()
            actual = actual.set_index("item_id").sort_index()
            if not expected.index.equals(actual.index):
                raise AssertionError("Question IDs differ from the reference.")
        elif len(expected) != 1 or len(actual) != 1:
            raise AssertionError("Expected exactly one overall result.")
        checks[filename] = {}
        for column in ["estimate", "se", "ci_low", "ci_high", "df", "p_value",
                       "p_holm", "pre_mean", "post_mean", "pre_sd", "post_sd",
                       "n", "n_students", "n_teachers", "n_changes"]:
            if column not in expected:
                continue
            if column.startswith("p_"):
                absolute, relative = 1e-18, 1e-3
            elif column == "df":
                absolute, relative = .02, .001
            elif column in ["n", "n_students", "n_teachers", "n_changes"]:
                absolute, relative = 0, 0
            else:
                absolute, relative = 1e-5, 0
            np.testing.assert_allclose(actual[column], expected[column], atol=absolute,
                                       rtol=relative, err_msg=f"{filename}: {column}")
            checks[filename][column] = float(np.max(np.abs(actual[column] - expected[column])))
    return checks


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, required=True)
    parser.add_argument("--reference", type=Path,
                        default=Path(__file__).resolve().parent / "results" / "study")
    arguments = parser.parse_args()
    print(json.dumps(compare(arguments.results, arguments.reference), indent=2))
    print("Reproduction checks passed.")
