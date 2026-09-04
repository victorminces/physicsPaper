"""Checks against independent dense algebra and an analytic balanced special case."""
import numpy as np
from scipy import stats

from survey_analysis.model import NestedREML
from survey_analysis.validation import dense_components


def test_block_reml_matches_dense_unequal_groups_and_heterogeneous_variances():
    generator = np.random.default_rng(61)
    arrays = [generator.normal(size=(n, 4)) for n in [2, 5, 3]]
    for heterogeneous, variances in [(True, [.3, .7, .4, .8, 1.2, 2.0]),
                                      (False, [.3, .7, 1.1])]:
        log_variances = np.log(variances)
        efficient = NestedREML(arrays, heterogeneous).components(log_variances)
        direct = dense_components(arrays, log_variances, heterogeneous)
        for observed, expected in zip(efficient, direct):
            np.testing.assert_allclose(observed, expected, rtol=1e-11, atol=1e-10)


def test_reordering_groups_students_and_questions_preserves_likelihood():
    generator = np.random.default_rng(39)
    arrays = [generator.normal(size=(n, 4)) for n in [2, 5, 3]]
    variances = np.array([.3, .7, .4, .8, 1.2, 2.0])
    original = NestedREML(arrays).components(np.log(variances))
    order = np.array([2, 0, 3, 1])
    permuted_arrays = [group[::-1, order] for group in arrays[::-1]]
    permuted = NestedREML(permuted_arrays).components(np.log(np.r_[variances[:2], variances[2:][order]]))
    np.testing.assert_allclose(permuted[0], original[0], atol=1e-10)
    np.testing.assert_allclose(permuted[1], original[1][order], atol=1e-10)
    np.testing.assert_allclose(permuted[2], original[2][np.ix_(order, order)], atol=1e-10)


def test_satterthwaite_against_balanced_anova_special_case():
    """At an interior homogeneous REML solution, orthogonal ANOVA strata apply.

    Overall variance is group-mean sample variance / G, with G-1 df. Each
    question additionally has a contrast variance with (N-1)*(Q-1) df.
    This validates the df formula independently of a second numerical Hessian.
    """
    generator = np.random.default_rng(154)
    g, n, q = 16, 8, 4
    arrays = []
    for _ in range(g):
        group = (np.array([.1, .2, .4, .8]) + generator.normal(0, .8)
                 + generator.normal(0, .7, size=(n, 1))
                 + generator.normal(0, 1, size=(n, q)))
        arrays.append(group)
    model = NestedREML(arrays, heterogeneous=False).fit()
    total_students = g * n
    response = np.concatenate(arrays)
    # Question contrasts remove both random intercepts; remove their fixed means.
    contrast_residual = response - response.mean(axis=1, keepdims=True)
    contrast_residual -= contrast_residual.mean(axis=0, keepdims=True)
    residual_df = (total_students - 1) * (q - 1)
    residual_variance = np.square(contrast_residual).sum() / residual_df
    overall_variance = np.var([group.mean() for group in arrays], ddof=1) / g
    overall = model.contrast(np.ones(q) / q)
    np.testing.assert_allclose(overall["se"]**2, overall_variance, rtol=2e-4)
    np.testing.assert_allclose(overall["df"], g - 1, rtol=2e-3)
    item_contrast_variance = (1 - 1 / q) * residual_variance / total_students
    item_variance = overall_variance + item_contrast_variance
    expected_df = item_variance**2 / (
        overall_variance**2 / (g - 1) + item_contrast_variance**2 / residual_df)
    for k in range(q):
        item = model.contrast(np.eye(q)[k])
        expected_p = 2 * stats.t.sf(abs(response[:, k].mean() / np.sqrt(item_variance)), expected_df)
        np.testing.assert_allclose(item["df"], expected_df, rtol=2e-3)
        np.testing.assert_allclose(item["p_value"], expected_p, rtol=3e-3)
