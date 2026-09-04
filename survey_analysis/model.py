"""One joint Gaussian mixed model, with students nested within teachers.

The response is post minus pre. All questions are fitted together. See
METHODS.md for the statistical equation, covariance algebra and inference.
No data are read and no models are fitted when this module is imported.
"""
from dataclasses import dataclass

import numpy as np
from scipy import optimize, stats
from statsmodels.tools.numdiff import approx_hess3


@dataclass(frozen=True)
class NumericalSettings:
    """Controls are in log-variance units; rationale is in METHODS.md."""

    lower_log_variance: float = -16.0
    upper_log_variance: float = 7.0
    boundary_margin: float = 2.0
    hessian_step: float = 0.001
    variance_gradient_step: float = 0.0002


class NestedREML:
    """Fit question means with teacher and nested-student random intercepts.

    Parameters
    ----------
    teacher_arrays : sequence of arrays
        One (number of students, number of questions) change matrix per teacher.
        Every student must have every question, in the same column order.
    heterogeneous : bool
        True gives each question its own residual variance (primary model).
        False uses a common residual variance (sensitivity analysis).
    """

    def __init__(self, teacher_arrays, heterogeneous=True, settings=None):
        self.arrays = [np.asarray(a, dtype=float) for a in teacher_arrays]
        if len(self.arrays) < 2 or any(a.ndim != 2 or len(a) == 0 for a in self.arrays):
            raise ValueError("Supply at least two nonempty teacher matrices.")
        self.q = self.arrays[0].shape[1]
        if self.q < 2 or any(a.shape[1] != self.q or not np.isfinite(a).all()
                             for a in self.arrays):
            raise ValueError("Teacher matrices must have the same complete question columns.")
        self.heterogeneous = heterogeneous
        self.settings = settings or NumericalSettings()
        self.group_sizes = np.array([len(a) for a in self.arrays], dtype=float)
        self.n_students = int(self.group_sizes.sum())
        self.n_observations = self.n_students * self.q
        self.group_sums = np.array([a.sum(axis=0) for a in self.arrays])
        self.response_crossproduct = sum(a.T @ a for a in self.arrays)

    def components(self, log_variances):
        """Return negative REML log likelihood, question means and covariance.

        Uses teacher block identities; no full observation covariance is stored.
        Names below correspond to A, h, d_j, M and b in METHODS.md.
        """
        variance = np.exp(log_variances)
        teacher_variance, student_variance = variance[:2]
        residual_variances = (variance[2:] if self.heterogeneous
                              else np.repeat(variance[2], self.q))
        within_student_cov = (np.diag(residual_variances)
                              + student_variance * np.ones((self.q, self.q)))
        within_student_precision = np.linalg.inv(within_student_cov)
        precision_times_one = within_student_precision @ np.ones(self.q)
        denominator = (1 + teacher_variance * self.group_sizes
                       * precision_times_one.sum())
        fixed_information = (
            self.n_students * within_student_precision
            - np.sum(teacher_variance * self.group_sizes**2 / denominator)
            * np.outer(precision_times_one, precision_times_one)
        )
        fixed_covariance = np.linalg.inv(fixed_information)
        fixed_score = (
            within_student_precision @ self.group_sums.sum(axis=0)
            - precision_times_one * np.sum(
                teacher_variance * self.group_sizes / denominator
                * (self.group_sums @ precision_times_one))
        )
        question_means = fixed_covariance @ fixed_score
        log_determinant = (
            self.n_students * np.linalg.slogdet(within_student_cov)[1]
            + np.log(denominator).sum()
        )
        residual_quadratic = (
            np.trace(within_student_precision @ self.response_crossproduct)
            - np.sum(teacher_variance / denominator
                     * (self.group_sums @ precision_times_one)**2)
            - fixed_score @ question_means
        )
        negative_reml = 0.5 * (
            log_determinant + np.linalg.slogdet(fixed_information)[1]
            + residual_quadratic
            + (self.n_observations - self.q) * np.log(2 * np.pi)
        )
        return float(negative_reml), question_means, fixed_covariance

    def fit(self, start=None):
        """Optimize variance components, then check boundaries and curvature."""
        if start is None:
            residual_guess = np.maximum(np.concatenate(self.arrays).var(axis=0) - 0.6, 0.2)
            start = np.log(np.r_[0.02, 0.5, residual_guess if self.heterogeneous
                                else residual_guess.mean()])
        expected = 2 + (self.q if self.heterogeneous else 1)
        start = np.asarray(start, dtype=float)
        if start.shape != (expected,) or not np.isfinite(start).all():
            raise ValueError(f"Expected {expected} finite starting log variances.")
        bounds = [(self.settings.lower_log_variance,
                   self.settings.upper_log_variance)] * expected
        objective = lambda parameters: self.components(parameters)[0]
        candidates = []
        for shift in (0, 0.7, -0.7):
            initial = start.copy()
            initial[:2] += shift
            candidate = optimize.minimize(
                objective, initial, method="L-BFGS-B", bounds=bounds,
                options={"ftol": 1e-13, "gtol": 1e-6, "maxiter": 1500})
            candidates.append(candidate)
        finite = [fit for fit in candidates if np.isfinite(fit.fun)]
        if not finite:
            raise RuntimeError("No finite REML optimization result.")
        best_initial = min(finite, key=lambda fit: fit.fun)
        candidates.append(optimize.minimize(
            objective, best_initial.x, method="Powell", bounds=bounds,
            options={"ftol": 1e-12, "xtol": 1e-7, "maxiter": 500}))
        converged = [fit for fit in candidates if fit.success and np.isfinite(fit.fun)]
        if not converged:
            raise RuntimeError("REML did not converge; inspect the data and specification.")
        best = min(converged, key=lambda fit: fit.fun)
        if best.fun - min(fit.fun for fit in candidates) > 1e-5:
            raise RuntimeError("Nonconverged run found a better objective; investigate optimization.")
        self.log_variances = best.x
        self.nll, self.beta, self.cov = self.components(best.x)
        boundary = bool(np.any(best.x < self.settings.lower_log_variance
                              + self.settings.boundary_margin)
                        or np.any(best.x > self.settings.upper_log_variance
                                  - self.settings.boundary_margin))
        self.hessian = self.information_hessian(self.settings.hessian_step)
        eigenvalues = np.linalg.eigvalsh(self.hessian)
        if boundary:
            raise RuntimeError("Variance estimate near optimization boundary; current inference is unsuitable.")
        if eigenvalues.min() <= 0:
            raise RuntimeError("REML Hessian is not positive definite; inference cannot proceed.")
        self.diagnostics = {
            "converged": True, "message": str(best.message),
            "reml_negative_loglik": self.nll,
            "variance_parameters": np.exp(best.x).tolist(),
            "hessian_eigenvalues": eigenvalues.tolist(), "at_boundary": boundary,
            "optimizer_runs": [{"success": bool(f.success), "nll": float(f.fun),
                                "message": str(f.message)} for f in candidates],
        }
        return self

    def information_hessian(self, step):
        """Observed information in log-variance coordinates."""
        hessian = approx_hess3(self.log_variances,
                              lambda parameters: self.components(parameters)[0], epsilon=step)
        return (hessian + hessian.T) / 2

    def contrast(self, weights, hessian_step=None):
        """Two-sided Satterthwaite t inference for one fixed-effect contrast.

        Use ones(q)/q for the overall mean; identity(q)[k] for question k.
        The CI is pointwise. Holm adjustment is applied separately to item p's.
        """
        weights = np.asarray(weights, dtype=float)
        if weights.shape != (self.q,) or not np.isfinite(weights).all() or not np.any(weights):
            raise ValueError("Supply one finite, nonzero contrast vector of length q.")
        estimate = float(weights @ self.beta)
        variance = float(weights @ self.cov @ weights)
        gradient = np.empty(len(self.log_variances))
        step = self.settings.variance_gradient_step
        for k in range(len(gradient)):
            displacement = np.zeros(len(gradient))
            displacement[k] = step
            plus_cov = self.components(self.log_variances + displacement)[2]
            minus_cov = self.components(self.log_variances - displacement)[2]
            gradient[k] = weights @ (plus_cov - minus_cov) @ weights / (2 * step)
        hessian = self.hessian if hessian_step is None else self.information_hessian(hessian_step)
        variance_of_variance = float(gradient @ np.linalg.solve(hessian, gradient))
        if variance <= 0 or variance_of_variance <= 0:
            raise RuntimeError("Invalid contrast variance or Satterthwaite denominator.")
        degrees_freedom = 2 * variance**2 / variance_of_variance
        standard_error = float(np.sqrt(variance))
        t_value = estimate / standard_error
        critical = stats.t.ppf(0.975, degrees_freedom)
        return {"estimate": estimate, "se": standard_error, "df": degrees_freedom,
                "t_value": t_value, "ci_low": float(estimate - critical * standard_error),
                "ci_high": float(estimate + critical * standard_error),
                "p_value": float(2 * stats.t.sf(abs(t_value), degrees_freedom))}
