"""Sensitivity analyses of the overall average change."""
import warnings

import numpy as np
import pandas as pd
from scipy import stats
import statsmodels.api as sm


def t_result(estimate, standard_error, degrees_freedom):
    statistic = estimate / standard_error
    critical = stats.t.ppf(.975, degrees_freedom)
    return {"estimate": float(estimate), "se": float(standard_error),
            "df": float(degrees_freedom), "t_value": float(statistic),
            "ci_low": float(estimate - critical * standard_error),
            "ci_high": float(estimate + critical * standard_error),
            "p_value": float(2 * stats.t.sf(abs(statistic), degrees_freedom))}


def equal_teacher_result(arrays):
    means = np.array([group.mean() for group in arrays])
    return t_result(means.mean(), means.std(ddof=1) / np.sqrt(len(means)), len(means) - 1)


def gee_result(data, item_order):
    """Joint Gaussian GEE with teacher clusters and nested student dependence.

    Bias-reduced sandwich covariance; a t reference with G-1 df for the overall
    contrast, matching the earlier analysis. Recomputed from analytic data.
    """
    design = np.column_stack([(data.item_id == item).astype(float) for item in item_order])
    student_groups = pd.factorize(pd.MultiIndex.from_frame(data[["teacher_id", "student_id"]]))[0]
    with warnings.catch_warnings(record=True) as caught:
        result = sm.GEE(data.change.to_numpy(), design, groups=data.teacher_id.to_numpy(),
                        dep_data=student_groups[:, None], family=sm.families.Gaussian(),
                        cov_struct=sm.cov_struct.Nested()).fit(cov_type="bias_reduced")
    if not result.converged:
        raise RuntimeError("GEE sensitivity fit did not converge.")
    weights = np.ones(len(item_order)) / len(item_order)
    answer = t_result(float(weights @ result.params),
                      float(np.sqrt(weights @ result.cov_params() @ weights)),
                      data.teacher_id.nunique() - 1)
    return answer, [str(w.message) for w in caught]
