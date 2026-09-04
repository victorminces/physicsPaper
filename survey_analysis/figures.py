"""Publication figures, always in codebook/manuscript order."""
import textwrap

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy import stats


def make_figures(output, questions, overall, arrays, model, synthetic=False):
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10,
                         "axes.spines.top": False, "axes.spines.right": False,
                         "axes.spines.left": False, "axes.edgecolor": "#B4C0CA"})
    blue, gray = "#2E74B5", "#8193A3"
    labels = [textwrap.fill(label, 32) for label in questions.label]
    positions = np.arange(len(questions))

    def save(figure, name):
        if synthetic:
            figure.suptitle("Synthetic demonstration data", fontsize=12)
        figure.tight_layout()
        for extension in ("png", "pdf", "svg"):
            figure.savefig(output / f"{name}.{extension}", dpi=300)
        plt.close(figure)

    figure, axis = plt.subplots(figsize=(10.2, 5.8))
    axis.hlines(positions, questions.pre_mean, questions.post_mean, color="#C9D5DF", linewidth=4)
    axis.scatter(questions.pre_mean, positions, s=55, color=gray, label="Pre", zorder=3)
    axis.scatter(questions.post_mean, positions, s=55, color=blue, label="Post", zorder=3)
    for k, row in questions.iterrows():
        axis.annotate(f"{row.pre_mean:.2f}", (row.pre_mean, k), xytext=(-12, 8),
                      textcoords="offset points", ha="right", color=gray, fontsize=9)
        axis.annotate(f"{row.post_mean:.2f}", (row.post_mean, k), xytext=(12, -10),
                      textcoords="offset points", color=blue, fontsize=9)
    axis.set_yticks(positions, labels)
    axis.invert_yaxis()
    axis.tick_params(axis="y", length=0)
    minimum = min(questions.pre_mean.min(), questions.post_mean.min())
    maximum = max(questions.pre_mean.max(), questions.post_mean.max())
    axis.set_xlim(minimum - .4, maximum + .5)
    axis.axvline(0, color="#D5DCE1", lw=.8)
    axis.grid(axis="x", alpha=.12)
    axis.set_xlabel("Mean response (full response scale: −3 to +3)")
    axis.legend(loc="lower right", bbox_to_anchor=(1, 1), frameon=False, ncol=2)
    save(figure, "figure1_pre_post")

    figure, axis = plt.subplots(figsize=(10.2, 6))
    records = [overall] + questions.to_dict("records")
    for k, row in enumerate(records):
        axis.plot([row["ci_low"], row["ci_high"]], [k, k], color=blue, linewidth=2)
        axis.scatter(row["estimate"], k, marker="D" if k == 0 else "o", color=blue, zorder=3)
    axis.set_yticks(range(len(records)), ["Overall average"] + labels)
    axis.invert_yaxis()
    axis.tick_params(axis="y", length=0)
    axis.axvline(0, color=gray, linestyle="--", linewidth=1)
    axis.axhline(.5, color="#D5DCE1", linewidth=.8)
    axis.set_xlabel("Model estimated post-minus-pre change (points), pointwise 95% CI")
    save(figure, "figure2_mixed_changes")

    # BLUPs follow conditional Gaussian expectations, using the fitted means.
    variances = np.exp(model.log_variances)
    within_student_cov = np.diag(variances[2:]) + variances[1] * np.ones((model.q, model.q))
    precision = np.linalg.inv(within_student_cov)
    precision_one = precision @ np.ones(model.q)
    residuals, fitted_values, teacher_effects = [], [], []
    for group in arrays:
        centered = group - model.beta
        teacher_effect = (variances[0] * (centered.sum(axis=0) @ precision_one)
                          / (1 + variances[0] * len(group) * precision_one.sum()))
        student_effect = variances[1] * ((centered - teacher_effect) @ precision_one)
        fitted = model.beta + teacher_effect + student_effect[:, None]
        residuals.append(group - fitted)
        fitted_values.append(fitted)
        teacher_effects.append(float(teacher_effect))
    residuals = np.concatenate(residuals)
    fitted_values = np.concatenate(fitted_values)
    standardized = residuals / np.sqrt(variances[2:])
    figure, axes = plt.subplots(1, 2, figsize=(10.2, 4.4))
    axes[0].scatter(fitted_values.ravel(), standardized.ravel(), s=3, alpha=.12, color=blue)
    axes[0].axhline(0, color=gray, linewidth=.8)
    axes[0].set(xlabel="Conditional fitted change", ylabel="Residual divided by fitted residual SD")
    stats.probplot(standardized.ravel(), dist="norm", plot=axes[1])
    axes[1].set(title="Normal Q Q plot", ylabel="Residual divided by fitted residual SD")
    save(figure, "figure3_diagnostics")
    return {"conditional_residual_skewness": float(stats.skew(residuals.ravel())),
            "conditional_residual_excess_kurtosis": float(stats.kurtosis(residuals.ravel())),
            "note": "Conditional residuals are correlated and shrunken; plots are descriptive."}
