import numpy as np
import pandas as pd
import pytest

from survey_analysis.data import load_codebook, prepare_data, write_synthetic_data
from survey_analysis.pipeline import holm_adjust


@pytest.fixture
def data_file(tmp_path):
    path = tmp_path / "synthetic.csv"
    write_synthetic_data(path, load_codebook())
    return path


def test_preparation_discards_extra_personal_columns(data_file):
    data = pd.read_csv(data_file)
    data["teacher"] = "EXAMPLE PERSONAL FIELD"
    data.to_csv(data_file, index=False)
    clean, wide, arrays = prepare_data(data_file, load_codebook())
    assert "teacher" not in clean
    assert len(clean) == len(wide) * 8
    assert len(arrays) == 20


@pytest.mark.parametrize("problem", ["missing_item", "duplicate", "range", "fractional", "bad_change", "missing_response"])
def test_invalid_data_are_rejected(data_file, problem):
    data = pd.read_csv(data_file)
    if problem == "missing_item":
        data = data.iloc[1:]
    elif problem == "duplicate":
        data = pd.concat([data, data.iloc[:1]])
    elif problem == "range":
        data.loc[0, "pre"] = 4
    elif problem == "fractional":
        data["pre"] = data.pre.astype(float)
        data.loc[0, "pre"] = .5
    elif problem == "bad_change":
        data["change"] = data.post - data.pre + 1
    else:
        data.loc[0, "post"] = np.nan
    data.to_csv(data_file, index=False)
    with pytest.raises(ValueError):
        prepare_data(data_file, load_codebook())


def test_holm_known_values_ties_and_input_order():
    # Sorted p's .001, .01, .01, .04 give running maxima .004, .03, .03, .04.
    np.testing.assert_allclose(holm_adjust([.04, .01, .001, .01]), [.04, .03, .004, .03])
    np.testing.assert_allclose(holm_adjust([.9, .8, .7]), [1, 1, 1])


def test_holm_rejects_invalid_probabilities():
    with pytest.raises(ValueError):
        holm_adjust([.1, np.nan])
