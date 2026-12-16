"""Joint REML with a class intercept between teacher and student.

The covariance is block diagonal across teachers. Each layer adds variance
times a vector of ones outer-product to its children's block diagonal matrix.
The small crossproduct for [question design, response] is updated with the
matrix determinant lemma and Sherman–Morrison identity.
"""
import numpy as np
from scipy import optimize, stats

from .model import NestedREML


def rank_one(cross, score, information, logdet, variance):
    """Add a shared intercept; score = W' V^-1 1, information = 1' V^-1 1."""
    denominator = 1 + variance * information
    cross -= (variance / denominator)[..., None, None] * (
        score[..., :, None] * score[..., None, :])
    return (cross, score / denominator[..., None], information / denominator,
            logdet + np.log(denominator))


class ClassroomREML(NestedREML):
    """Teacher blocks each contain several class matrices, one row per student."""

    def __init__(self, teachers, heterogeneous=True):
        super().__init__([np.concatenate(classes) for classes in teachers], heterogeneous)
        sizes = [len(classes) for classes in teachers]
        self.teacher_starts = np.r_[0, np.cumsum(sizes)[:-1]]
        classes = [np.asarray(group, float) for teacher in teachers for group in teacher]
        self.class_sizes = np.array([len(group) for group in classes], float)
        self.class_sums = np.array([group.sum(axis=0) for group in classes])
        self.class_crossproducts = np.array([group.T @ group for group in classes])

    def components(self, parameters):
        teacher, student, *tail = np.exp(parameters)
        classroom = tail.pop() if len(tail) > (self.q if self.heterogeneous else 1) else 0.
        residual = np.asarray(tail) if self.heterogeneous else np.repeat(tail[0], self.q)
        within = np.diag(residual) + student
        precision = np.linalg.inv(within)
        n = self.class_sizes
        q = self.q
        cross = np.zeros((len(n), q + 1, q + 1))
        cross[:, :q, :q] = n[:, None, None] * precision
        cross[:, :q, q] = cross[:, q, :q] = self.class_sums @ precision
        cross[:, q, q] = np.einsum('cij,ij->c', self.class_crossproducts, precision)
        h = precision.sum(axis=1)
        score = np.column_stack((n[:, None] * h, self.class_sums @ h))
        class_summary = rank_one(cross, score, n * h.sum(),
                                 n * np.linalg.slogdet(within)[1], classroom)
        teacher_input = [np.add.reduceat(value, self.teacher_starts, axis=0)
                         for value in class_summary]
        teacher_cross, _, _, logdet = rank_one(*teacher_input, teacher)
        total = teacher_cross.sum(axis=0)
        information = total[:q, :q]
        cov = np.linalg.inv(information)
        beta = cov @ total[:q, q]
        nll = .5 * (logdet.sum() + np.linalg.slogdet(information)[1]
                    + total[q, q] - total[:q, q] @ beta
                    + (self.n_observations - q) * np.log(2 * np.pi))
        return float(nll), beta, cov

    def fit(self, start=None):
        """Estimate all variances; accept only convergence away from boundaries."""
        if start is None:
            guess = np.maximum(np.concatenate(self.arrays).var(axis=0) - .6, .2)
            start = np.log(np.r_[.02, .5, guess if self.heterogeneous else guess.mean(), .03])
        objective = lambda p: self.components(p)[0]
        bounds = [(-16, 7)] * len(start)
        starts = [start, start + np.r_[1., 0., np.zeros(len(start)-3), -1.],
                  start + np.r_[-1., 0., np.zeros(len(start)-3), 1.]]
        fits = [optimize.minimize(objective, x, method='L-BFGS-B', bounds=bounds,
                                 options={'ftol': 1e-13, 'gtol': 1e-6}) for x in starts]
        best = min(fits, key=lambda fit: fit.fun)
        refined = optimize.minimize(objective, best.x, method='Powell', bounds=bounds,
                                    options={'ftol': 1e-12, 'xtol': 1e-7})
        fits.append(refined)
        good = [fit for fit in fits if fit.success and np.isfinite(fit.fun)]
        if not good:
            raise RuntimeError('Classroom REML did not converge.')
        best = min(good, key=lambda fit: fit.fun)
        if best.fun - min(fit.fun for fit in fits) > 1e-5:
            raise RuntimeError('A nonconverged fit had a materially lower objective.')
        self.log_variances = best.x
        self.nll, self.beta, self.cov = self.components(best.x)
        if np.any(best.x < -14) or np.any(best.x > 5):
            raise RuntimeError(f'Classroom fit near boundary: {np.exp(best.x).tolist()}')
        self.hessian = self.information_hessian(self.settings.hessian_step)
        eigenvalues = np.linalg.eigvalsh(self.hessian)
        if eigenvalues.min() <= 0:
            raise RuntimeError('Classroom REML Hessian is not positive definite.')
        self.diagnostics = {'negative_reml': self.nll, 'variance_parameters': np.exp(best.x).tolist(),
                            'hessian_eigenvalues': eigenvalues.tolist(),
                            'optimizer_objectives': [float(fit.fun) for fit in fits]}
        return self


def shared_sd_profile(model, index):
    """Approximate 95% REML profile interval for a shared random-intercept SD."""
    optimum = model.log_variances.copy()
    variance = float(np.exp(optimum[index]))
    free = np.arange(len(optimum)) != index % len(optimum)
    cutoff = stats.chi2.ppf(.95, 1)

    def profile(candidate):
        params = optimum.copy()
        params[index] = np.log(candidate) if candidate > 0 else -np.inf

        def objective(nuisance):
            params[free] = nuisance
            return model.components(params)[0]

        bounds = [(-16, 7)] * int(free.sum())
        fit = optimize.minimize(objective, optimum[free], method='L-BFGS-B', jac='3-point',
                                bounds=bounds, options={'ftol': 1e-12, 'gtol': 1e-6, 'maxiter': 1000})
        if not fit.success:
            fit = optimize.minimize(objective, fit.x, method='Powell', bounds=bounds,
                                    options={'ftol': 1e-12, 'xtol': 1e-7})
        if not fit.success or fit.fun < model.nll - 1e-4:
            raise RuntimeError('Shared variance profile failed numerical validation.')
        return 2 * (fit.fun - model.nll) - cutoff

    lo = optimize.brentq(profile, 0, variance) if profile(0) > 0 else 0.
    hi = max(.2, 2 * variance)
    while profile(hi) < 0:
        hi *= 2
    hi = optimize.brentq(profile, variance, hi, xtol=1e-7)
    return {'sd': variance**.5, 'profile_low': lo**.5, 'profile_high': hi**.5}


def single_item_variation(teachers, item):
    """Per-item REML with teacher and class intercepts; profile teacher variance.

    A student's one change per item means student variation is the residual.
    Plug-in EBLUP intervals account for fixed-mean uncertainty, conditional on
    estimated variance components. Boundary class estimates are permitted.
    """
    classes = [group[:, item] for groups in teachers for group in groups]
    starts = np.r_[0, np.cumsum([len(g) for g in teachers])[:-1]]
    n = np.asarray([len(x) for x in classes], float)
    sums = np.asarray([x.sum() for x in classes])
    squares = np.asarray([x @ x for x in classes])

    def evaluate(x):
        vt, vc, ve = x
        cross = np.array([[n, sums], [sums, squares]]).transpose(2, 0, 1) / ve
        score = np.column_stack((n, sums)) / ve
        by_class = rank_one(cross, score, n / ve, n * np.log(ve), vc)
        by_teacher = [np.add.reduceat(k, starts, axis=0) for k in by_class]
        updated, _, _, logdet = rank_one(*[a.copy() for a in by_teacher], vt)
        info, response, square = updated.sum(axis=0)[[0, 0, 1], [0, 1, 1]]
        beta = response / info
        nll = .5 * (logdet.sum() + np.log(info) + square - response * beta
                    + (n.sum() - 1.) * np.log(2 * np.pi))
        return nll, beta, info, by_teacher[1], by_teacher[2]

    bounds = [(0, None), (0, None), (1e-6, None)]
    fits = [optimize.minimize(lambda x: evaluate(x)[0], x, bounds=bounds,
                             options={'ftol': 1e-12})
            for x in ([.03, .05, 1.5], [.2, .1, 2.], [0., 0., 1.])]
    good = [f for f in fits if f.success and np.isfinite(f.fun)]
    if not good:
        raise RuntimeError('Single-item variation optimization failed.')
    fit = min(good, key=lambda f: f.fun)
    vt, vc, ve = fit.x
    nll, beta, info, score, information = evaluate(fit.x)

    def profile(variance):
        fit_at = optimize.minimize(lambda y: evaluate([variance, *y])[0], [vc, ve],
                                   bounds=bounds[1:], options={'ftol': 1e-12})
        if not fit_at.success:
            raise RuntimeError('Teacher variance profile did not converge.')
        return 2 * (fit_at.fun - nll) - stats.chi2.ppf(.95, 1)

    low = optimize.brentq(profile, 0, vt) if vt > 0 and profile(0) > 0 else 0.
    high = max(.2, 2 * vt)
    while profile(high) < 0:
        high *= 2
    high = optimize.brentq(profile, vt, high)
    denominator = 1 + vt * information
    mean = beta + vt * (score[:, 1] - beta * score[:, 0]) / denominator
    se = np.sqrt(vt / denominator + 1 / (info * denominator**2))
    return {'teacher_sd': vt**.5, 'profile_low': low**.5, 'profile_high': high**.5,
            'class_sd': vc**.5, 'residual_sd': ve**.5, 'teacher_boundary': vt < 1e-7,
            'class_boundary': vc < 1e-7}, mean, mean - 1.96 * se, mean + 1.96 * se
