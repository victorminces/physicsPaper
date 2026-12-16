"""A crossed-out class term must recover the released teacher/student model."""
import numpy as np
import pandas as pd

from run_revision_analysis import dense_validation
from survey_analysis.classroom import ClassroomREML
from survey_analysis.revision_input import class_membership


def test_classroom_likelihood_matches_dense_and_zero_class_limit():
    rng = np.random.default_rng(42)
    teachers = [[rng.normal(size=(n, 3)) for n in sizes] for sizes in [(2, 3), (4,), (5, 3)]]
    parameters = np.log([.12, .36, 1.1, .9, 2.2, .18])
    assert dense_validation(teachers, parameters) < 1e-8
    model = ClassroomREML(teachers)
    reverse = ClassroomREML([[cls[::-1] for cls in group[::-1]] for group in teachers[::-1]])
    for a, b in zip(model.components(parameters), reverse.components(parameters)):
        np.testing.assert_allclose(a, b, atol=1e-10)


def test_class_labels_require_corroboration_without_filling_disagreements():
    a, b, agree, pre_ok, post_ok = class_membership(
        pd.Series(['83 (3rd period)', '83', '7', '8', '', '9']),
        pd.Series(['83', '7', '7', '2', '83', '']))
    assert list(a) == ['83', '83', '7', '8', '', '9']
    assert list(b) == ['83', '7', '7', '2', '83', '']
    assert list(agree) == [True, False, True, False, False, False]
    assert list(pre_ok) == [True, True, True, False, False, False]
    assert list(post_ok) == [True, True, True, False, True, False]
