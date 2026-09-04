"""Read, validate and reshape a previously matched analytic data set."""
from pathlib import Path

import numpy as np
import pandas as pd


def load_codebook():
    return pd.read_csv(Path(__file__).resolve().parents[1] / "codebook.csv")


def prepare_data(path, codebook):
    """Keep only required fields; never export names or other extra columns.

    student_id may be local to a teacher: (teacher_id, student_id) is the key.
    This function checks existing matches; it does not create pre/post matches.
    """
    data = pd.read_csv(path, dtype={"teacher_id": str, "student_id": str, "item_id": str})
    required = ["teacher_id", "student_id", "item_id", "pre", "post"]
    missing = set(required) - set(data.columns)
    if missing:
        raise ValueError(f"Missing required columns: {sorted(missing)}")
    if data[required].isna().any().any():
        raise ValueError("Analytic data contain missing identifiers or responses.")
    for column in required[:3]:
        if data[column].str.strip().eq("").any():
            raise ValueError(f"Empty identifiers in {column}.")
    if set(data.item_id) != set(codebook.item_id):
        raise ValueError("Observed item IDs must exactly match the codebook.")
    key = ["teacher_id", "student_id", "item_id"]
    if data.duplicated(key).any():
        raise ValueError("Duplicate teacher/student/question rows.")
    for column in ["pre", "post"]:
        data[column] = pd.to_numeric(data[column], errors="raise")
        if not data[column].isin(range(-3, 4)).all():
            raise ValueError(f"{column} must contain integers from -3 through +3.")
    computed_change = data.post - data.pre
    if "change" in data and not np.allclose(data.change, computed_change, atol=1e-12, rtol=0):
        raise ValueError("Provided change values disagree with post minus pre.")
    data = data[required].copy()
    data["change"] = computed_change
    wide = data.pivot(index=["teacher_id", "student_id"], columns="item_id",
                      values="change").reindex(columns=codebook.item_id).sort_index()
    if wide.isna().any().any():
        raise ValueError("Every included student must have all eight matched questions.")
    arrays = [group.to_numpy(float) for _, group in wide.groupby(level="teacher_id", sort=True)]
    if len(arrays) < 3:
        raise ValueError("At least three teacher groups are required for this workflow.")
    return data.sort_values(key).reset_index(drop=True), wide, arrays


def write_synthetic_data(path, codebook, seed=20260903):
    """Generate artificial Likert responses, unrelated to study participants."""
    generator = np.random.default_rng(seed)
    rows = []
    for teacher in range(20):
        teacher_shift = generator.normal(0, 0.45)
        for student in range(24 + teacher % 5):
            student_shift = generator.normal(0, 0.65)
            for k, item in enumerate(codebook.item_id):
                pre = int(np.clip(np.rint(generator.normal(0, 1.2)), -3, 3))
                shift = 0.2 + 0.06 * k + teacher_shift + student_shift
                post = int(np.clip(np.rint(pre + shift + generator.normal(0, 0.7 + k * .08)), -3, 3))
                rows.append([f"DEMO{teacher:02d}", f"S{student:03d}", item, pre, post])
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows, columns=["teacher_id", "student_id", "item_id", "pre", "post"]).to_csv(path, index=False)
