"""Independent algebra checks and numerical sensitivity checks.

These checks assess implementation, not study design or causal validity.
"""
import warnings

import numpy as np
from scipy.linalg import block_diag
import statsmodels.api as sm

from .model import NestedREML


def dense_components(arrays, log_variances, heterogeneous=True):
    """Direct GLS/REML reference for small data sets; intentionally unoptimized."""
    q = arrays[0].shape[1]
    teacher_variance, student_variance = np.exp(log_variances[:2])
    residual_variances = (np.exp(log_variances[2:]) if heterogeneous
                          else np.repeat(np.exp(log_variances[2]), q))
    student_covariance = np.diag(residual_variances) + student_variance * np.ones((q, q))
    covariance = block_diag(*[
        np.kron(np.eye(len(group)), student_covariance)
        + teacher_variance * np.ones((len(group) * q, len(group) * q))
        for group in arrays])
    design = np.tile(np.eye(q), (sum(map(len, arrays)), 1))
    response = np.concatenate(arrays).ravel()
    precision_design = np.linalg.solve(covariance, design)
    information = design.T @ precision_design
    fixed_covariance = np.linalg.inv(information)
    beta = fixed_covariance @ precision_design.T @ response
    residual = response - design @ beta
    negative_reml = 0.5 * (
        np.linalg.slogdet(covariance)[1] + np.linalg.slogdet(information)[1]
        + residual @ np.linalg.solve(covariance, residual)
        + (len(response) - q) * np.log(2 * np.pi))
    return negative_reml, beta, fixed_covariance


def check_dense_algebra(model):
    arrays = [group[:3] for group in model.arrays[:2]]
    block = NestedREML(arrays, model.heterogeneous).components(model.log_variances)
    dense = dense_components(arrays, model.log_variances, model.heterogeneous)
    for expected, observed in zip(dense, block):
        np.testing.assert_allclose(observed, expected, atol=1e-8, rtol=1e-10)
    return float(abs(block[0] - dense[0]))


def check_reduced_mixedlm(model):
    """Check means and overall SE using an independent statsmodels fit.

    Conditional on fitted question residual variances, inverse-variance student
    averages isolate the common random effects. Restore the equal-item contrast
    contribution. This is not an independent check of heterogeneous-model df.
    """
    q = model.q
    residual_variances = (np.exp(model.log_variances[2:]) if model.heterogeneous
                          else np.repeat(np.exp(model.log_variances[2]), q))
    weights = (1 / residual_variances) / np.sum(1 / residual_variances)
    responses = np.concatenate(model.arrays)
    groups = np.concatenate([np.repeat(k, len(a)) for k, a in enumerate(model.arrays)])
    with warnings.catch_warnings(record=True) as caught:
        reduced = sm.MixedLM(responses @ weights, np.ones((len(responses), 1)),
                             groups=groups).fit(reml=True, method="powell", disp=False)
    if not reduced.converged:
        raise RuntimeError("Independent statsmodels validation fit did not converge.")
    equal_weights = np.ones(q) / q
    offset = float(responses.mean(axis=0) @ (equal_weights - weights))
    estimate = float(reduced.fe_params[0]) + offset
    student_covariance = (np.diag(residual_variances)
                          + np.exp(model.log_variances[1]) * np.ones((q, q)))
    offset_variance = float((equal_weights - weights) @ student_covariance
                            @ (equal_weights - weights) / len(responses))
    standard_error = float(np.sqrt(reduced.bse_fe[0]**2 + offset_variance))
    primary = model.contrast(equal_weights)
    np.testing.assert_allclose(estimate, primary["estimate"], atol=1e-5, rtol=0)
    np.testing.assert_allclose(standard_error, primary["se"], atol=2e-5, rtol=0)
    np.testing.assert_allclose(float(np.asarray(reduced.cov_re)[0, 0]),
                               np.exp(model.log_variances[0]), atol=2e-5, rtol=0)
    np.testing.assert_allclose(reduced.scale, np.exp(model.log_variances[1])
                               + 1 / np.sum(1 / residual_variances), atol=2e-5, rtol=0)
    expected_beta = estimate + responses.mean(axis=0) - responses.mean()
    np.testing.assert_allclose(model.beta, expected_beta, atol=1e-5, rtol=0)
    return {"overall_estimate": estimate, "overall_se": standard_error,
            "warnings": [str(w.message) for w in caught],
            "scope": "Question means, common variances and overall SE; not heterogeneous Satterthwaite df."}


def check_hessian_sensitivity(model):
    """Check df for the overall mean AND all items using twice the Hessian step."""
    records = []
    for name, weights in [("overall", np.ones(model.q) / model.q)] + [
            (f"item_{k + 1}", row) for k, row in enumerate(np.eye(model.q))]:
        primary = model.contrast(weights)
        alternate = model.contrast(weights, hessian_step=2 * model.settings.hessian_step)
        if not np.isclose(primary["df"], alternate["df"], atol=0.02, rtol=0.001):
            raise RuntimeError(f"Satterthwaite df unstable to Hessian step for {name}.")
        records.append({"contrast": name, "df": primary["df"],
                        "df_double_step": alternate["df"],
                        "p_value_double_step": alternate["p_value"]})
    return records
