"""Run the classroom and item-level revision analyses from matched workbooks."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import platform
import warnings

os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
os.environ.setdefault('OMP_NUM_THREADS', '1')

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats
from scipy.linalg import block_diag
import scipy
import statsmodels.api as sm
from statsmodels.stats.multitest import multipletests

from survey_analysis.classroom import ClassroomREML, shared_sd_profile, single_item_variation
from survey_analysis.data import load_codebook, prepare_data
from survey_analysis.model import NestedREML
from survey_analysis.revision_input import reconstruct
from survey_analysis.sensitivity import t_result


MAIN = ['physics_enjoyment', 'science_career', 'physics_career']


def split_classes(data, order, class_column):
    complete = data.dropna(subset=[class_column])
    wide = complete.pivot(index=['teacher_id', class_column, 'student_id'],
                          columns='item_id', values='change')[order]
    teachers = [[part.to_numpy() for _, part in group.groupby(level=1)]
                for _, group in wide.groupby(level=0)]
    return complete, teachers


def dense_validation(teachers, parameters):
    """Verify likelihood, means and fixed-effect covariance independently."""
    toy = [[c[:min(4, len(c))] for c in t[:2]] for t in teachers[:3]]
    model = ClassroomREML(toy)
    vt, vs, *rest = np.exp(parameters)
    vc = rest.pop()
    q = model.q
    blocks = []
    for teacher in toy:
        class_blocks = [np.kron(np.eye(len(group)), np.diag(rest) + vs) + vc for group in teacher]
        blocks.append(block_diag(*class_blocks) + vt)
    covariance = block_diag(*blocks)
    design = np.tile(np.eye(q), (model.n_students, 1))
    y = np.concatenate(model.arrays).ravel()
    precision_design = np.linalg.solve(covariance, design)
    information = design.T @ precision_design
    cov = np.linalg.inv(information)
    beta = cov @ (precision_design.T @ y)
    error = y - design @ beta
    nll = .5 * (np.linalg.slogdet(covariance)[1] + np.linalg.slogdet(information)[1]
                + error @ np.linalg.solve(covariance, error)
                + (len(y) - q) * np.log(2 * np.pi))
    for actual, expected in zip(model.components(parameters), [nll, beta, cov]):
        np.testing.assert_allclose(actual, expected, atol=1e-8, rtol=1e-10)
    zero_class = model.components(parameters[:-1])
    for actual, expected in zip(zero_class, NestedREML(model.arrays).components(parameters[:-1])):
        np.testing.assert_allclose(actual, expected, atol=1e-8, rtol=1e-10)
    return float(abs(model.components(parameters)[0] - nll))


def independent_reduced_validation(teachers, model):
    """Refit the weighted student-mean reduction using statsmodels MixedLM."""
    vt, vs, *tail = np.exp(model.log_variances)
    vc = tail.pop()
    residual = np.asarray(tail)
    precision_sum = (1 / residual).sum()
    weights = (1 / residual) / precision_sum
    rows = [(i, j, float(y)) for i, teacher in enumerate(teachers)
            for j, group in enumerate(teacher) for y in group @ weights]
    frame = pd.DataFrame(rows, columns=['teacher', 'classroom', 'change'])
    with warnings.catch_warnings(record=True) as caught:
        reduced = sm.MixedLM.from_formula('change ~ 1', frame, groups='teacher', re_formula='1',
                                         vc_formula={'classroom': '0 + C(classroom)'})
        start = sm.regression.mixed_linear_model.MixedLMParams.from_components(
            cov_re=np.array([[vt / (vs + 1 / precision_sum)]]),
            vcomp=np.array([vc / (vs + 1 / precision_sum)]))
        fit = reduced.fit(start_params=start, reml=True, method='lbfgs', maxiter=1000, disp=False)
    if not fit.converged:
        raise RuntimeError('Independent reduced MixedLM fit did not converge.')
    variance_difference = np.asarray([fit.cov_re.iloc[0, 0] - vt, fit.vcomp[0] - vc,
                                     fit.scale - (vs + 1 / precision_sum)])
    all_students = np.concatenate(model.arrays)
    # The centered question contrasts cancel all shared random intercepts.
    check_beta = fit.fe_params.iloc[0] + all_students.mean(axis=0) - all_students.mean(axis=0) @ weights
    equal = np.ones(model.q) / model.q
    offset = equal - weights
    check_se = np.sqrt(fit.bse_fe.iloc[0]**2 + (offset**2 @ residual) / model.n_students)
    beta_difference = np.max(np.abs(check_beta - model.beta))
    se_difference = abs(check_se - np.sqrt(equal @ model.cov @ equal))
    if beta_difference > 2e-5 or se_difference > 5e-5 or np.max(np.abs(variance_difference)) > 1e-4:
        raise RuntimeError(f'Independent reduced MixedLM differences: beta={beta_difference}, '
                           f'SE={se_difference}, variances={variance_difference.tolist()}')
    return dict(max_item_estimate_difference=float(beta_difference), overall_se_difference=float(se_difference),
                variance_differences=variance_difference.tolist(), warnings=[str(w.message) for w in caught])


def estimates_for(model, order, name, n, teachers, classes=None):
    rows = []
    for item, contrast in zip([*order, 'overall_supplement'],
                              [*np.eye(len(order)), np.ones(len(order)) / len(order)]):
        try:
            result = model.contrast(contrast)
        except RuntimeError:
            raise RuntimeError(f'Unstable inference for {name}/{item}') from None
        rows.append(dict(model=name, item_id=item, n_students=n, n_teachers=teachers,
                         n_classes=classes, **result))
    return adjusted(rows)


def adjusted(rows):
    item_rows = [r for r in rows if r['item_id'] != 'overall_supplement']
    if all(np.isfinite(r['p_value']) for r in item_rows):
        for row, p in zip(item_rows, multipletests([r['p_value'] for r in item_rows], method='holm')[1]):
            row['p_holm'] = float(p)
    return rows


def mean_test(values):
    return t_result(float(values.mean()), float(values.std(ddof=1) / np.sqrt(len(values))), len(values) - 1)


def equal_teacher(data, order, name):
    wide = data.groupby(['teacher_id', 'item_id']).change.mean().unstack()[order]
    wide['overall_supplement'] = wide.mean(axis=1)
    return adjusted([dict(model=name, item_id=item, n_students=data.groupby(['teacher_id','student_id']).ngroups,
                          n_teachers=len(wide), **mean_test(wide[item])) for item in wide])


def gee(data, order):
    design = np.column_stack([data.item_id.eq(item) for item in order]).astype(float)
    nested = pd.factorize(pd.MultiIndex.from_frame(data[['teacher_id', 'student_id']]))[0]
    with warnings.catch_warnings(record=True) as record:
        fit = sm.GEE(data.change.to_numpy(), design, groups=data.teacher_id.to_numpy(),
                     dep_data=nested[:, None], family=sm.families.Gaussian(),
                     cov_struct=sm.cov_struct.Nested()).fit(cov_type='bias_reduced')
    if not fit.converged:
        raise RuntimeError('Nested GEE did not converge.')
    t = data.teacher_id.nunique()
    rows = [dict(model='nested_gee_full', item_id=item, n_students=len(data)//len(order),
                 n_teachers=t, **t_result(weights @ fit.params,
                                          np.sqrt(weights @ fit.cov_params() @ weights), t - 1))
            for item, weights in zip([*order, 'overall_supplement'],
                                     [*np.eye(len(order)), np.ones(len(order)) / len(order)])]
    return adjusted(rows), [str(w.message) for w in record]


def school_sensitivities(data, order, settings, sample):
    """School-level estimands and a paired OLS sensitivity clustered by school."""
    data = data.merge(settings[['teacher_id', 'school_id']], validate='many_to_one', how='left')
    if data.school_id.isna().any():
        raise ValueError('Every teacher must have a verified school group.')
    g = data.school_id.nunique()
    t = data.teacher_id.nunique()
    n = len(data) // len(order)
    school_means = data.groupby(['school_id', 'item_id']).change.mean().unstack()[order]
    school_means['overall_supplement'] = school_means.mean(axis=1)
    equal = [dict(model=f'equal_school_{sample}', item_id=item, n_students=n,
                  n_teachers=t, n_schools=g, **mean_test(school_means[item])) for item in school_means]

    # For intercept-only OLS, each school block's hat matrix has one nonzero
    # eigenvalue n_school/N. The CR2 adjustment scales its residual sum by
    # 1/sqrt(1-n_school/N). Use a conventional t(G-1) reference as sensitivity.
    wide = data.pivot(index=['school_id','teacher_id','student_id'], columns='item_id', values='change')[order]
    wide['overall_supplement'] = wide.mean(axis=1)
    clustered = []
    for item in wide:
        values = wide[item]
        estimate = values.mean()
        residuals = (values - estimate).groupby(level=0).agg(['sum', 'size'])
        variance = np.sum(residuals['sum']**2 / (1 - residuals['size']/n)) / n**2
        clustered.append(dict(model=f'school_cluster_cr2_{sample}', item_id=item,
                              n_students=n, n_teachers=t, n_schools=g,
                              **t_result(estimate, np.sqrt(variance), g - 1)))
    return adjusted(equal) + adjusted(clustered)


def describe(data, codebook, primary, out):
    summary, distribution, transitions = [], [], []
    for item, group in data.groupby('item_id', sort=False):
        pre, post = group.pre, group.post
        n = len(pre)
        summary.append(dict(item_id=item, n=n, pre_mean=pre.mean(), pre_sd=pre.std(ddof=1),
                            post_mean=post.mean(), post_sd=post.std(ddof=1),
                            arithmetic_change=group.change.mean(), change_sd=group.change.std(ddof=1),
                            improved_n=int((post > pre).sum()), unchanged_n=int((post == pre).sum()),
                            declined_n=int((post < pre).sum())))
        for wave in ('pre', 'post'):
            for score in range(-3, 4):
                count = int(group[wave].eq(score).sum())
                distribution.append(dict(item_id=item, wave=wave, score=score, n=count,
                                         paired_denominator=n, percent=100*count/n))
        if item in MAIN:
            for before, after in [(False, False), (False, True), (True, False), (True, True)]:
                prior = pre.gt(0).eq(before)
                count = int((prior & post.gt(0).eq(after)).sum())
                transitions.append(dict(item_id=item, pre_positive=before, post_positive=after,
                                        n=count, paired_denominator=n, percent=100*count/n,
                                        prior_category_n=int(prior.sum()),
                                        prior_category_percent=100*count/prior.sum(),
                                        net_positive_change_pp=100*(post.gt(0).mean()-pre.gt(0).mean())))
    descriptive = codebook[['item_id','label','match_type']].merge(pd.DataFrame(summary))
    descriptive.to_csv(out/'descriptive.csv', index=False)
    pd.DataFrame(distribution).to_csv(out/'category_distributions.csv', index=False)
    pd.DataFrame(transitions).to_csv(out/'positive_transitions.csv', index=False)
    paired = primary.groupby('item_id').change.agg(sample_change_sd='std', raw_change='mean').reset_index()
    paired['raw_dz'] = paired.raw_change / paired.sample_change_sd
    return paired


def plot_teacher(raw, shrunk, labels, output):
    order = np.random.default_rng(10144).permutation(sorted(raw.teacher_id.unique()))
    fig, axes = plt.subplots(1, 3, sharex=True, sharey=True, figsize=(11, 6.4), layout='constrained')
    fig.supxlabel('Paired change (response points)')
    fig.supylabel('Teacher group in common anonymized order')
    for item, ax in zip(MAIN, axes):
        dots = raw[raw.item_id.eq(item)].set_index('teacher_id').loc[order]
        y = np.arange(len(order))
        ax.axvline(0, color='.45', linestyle='--', linewidth=.8)
        if shrunk is not None:
            intervals = shrunk[shrunk.item_id.eq(item)].set_index('teacher_id').reindex(order)
            if intervals.model_mean.notna().all():
                ax.hlines(y, intervals.prediction_low, intervals.prediction_high, color='#7b9bb8', linewidth=1.2)
                ax.scatter(intervals.model_mean, y, color='#206296', s=20,
                           label='Model estimate and plug-in interval')
        ax.scatter(dots.agreement_raw_mean, y, facecolors='white', edgecolors='black', s=20, label='Observed mean')
        ax.set_title(labels[item].replace(' career interest', '\ncareer interest'), fontsize=10)
        ax.set_yticks(y, [f'{k+1:02d}   n={n}' for k, n in enumerate(dots.agreement_n)], fontsize=8)
        ax.grid(axis='x', alpha=.2)
    axes[0].invert_yaxis()
    fig.legend(*axes[0].get_legend_handles_labels(), loc='outside upper center', fontsize=8,
               ncol=2, frameon=False)
    for extension in ['pdf', 'png']:
        name = 'teacher_panels_exploratory_shrinkage' if shrunk is not None else 'teacher_panels'
        fig.savefig(output/f'{name}.{extension}', dpi=300)
    plt.close(fig)


def run(args):
    out = args.output
    out.mkdir(parents=True, exist_ok=True)
    if any(out.iterdir()):
        raise ValueError('Use a new, empty output directory.')
    codebook = load_codebook()
    order = codebook.item_id.tolist()
    labels = codebook.set_index('item_id').label.to_dict()
    baseline, _, baseline_arrays = prepare_data(args.baseline, codebook)
    data, class_audit, gender, wording = reconstruct(args.source, baseline, codebook)
    class_audit.to_csv(out/'class_recovery.csv', index=False)
    wording.to_csv(out/'survey_wording_audit.csv', index=False)
    (out/'gender_counts.json').write_text(json.dumps(dict(gender), indent=2), encoding='utf-8')
    settings = pd.read_csv(args.settings) if args.settings else None
    if settings is not None:
        joined = class_audit.merge(settings, left_on='teacher', right_on='teacher_id', validate='one_to_one')
        if len(joined) != len(class_audit) or len(joined) != len(settings):
            raise ValueError('The verified roster must cover each analyzed teacher exactly once.')
        joined.groupby('state').agg(schools=('school_id','nunique'), teachers=('teacher_id','size'),
                                    n_students=('matched','sum')).to_csv(out/'geography.csv')
        coverage = {'teachers_with_tracking_record': int(joined.tracking_n.gt(0).sum()),
                    'teachers_with_refresher_application': int(joined.refresher_application_n.gt(0).sum()),
                    'teachers_in_initial_workshop_roster': int(joined.workshop_roster_n.gt(0).sum()),
                    'teachers_with_exit_tickets': int(joined.exit_ticket_rows.gt(0).sum()),
                    'exit_ticket_rows': int(joined.exit_ticket_rows.sum()),
                    'teacher_lesson_pairs': int(joined.unique_valid_lesson_numbers.sum()),
                    'teachers_with_all_ten_lessons_documented': int(joined.unique_valid_lesson_numbers.eq(10).sum()),
                    'nonempty_change_comments': int(joined.nonempty_change_comments.sum()),
                    'nonempty_technical_issue_comments': int(joined.nonempty_technical_issue_comments.sum())}
        (out/'teacher_records_coverage.json').write_text(json.dumps(coverage, indent=2), encoding='utf-8')
    print('Verified all paired response vectors and teacher blocks against baseline.', flush=True)
    results, model_audit = [], {}
    for name, column in [('class_agreement', 'strict_class'), ('class_pre_corroborated', 'pre_class'),
                         ('class_post_corroborated', 'post_class')]:
        fit_data, teachers = split_classes(data, order, column)
        n = len(fit_data)//len(order)
        classes = sum(map(len, teachers))
        model = ClassroomREML(teachers).fit()
        model_audit[name] = model.diagnostics
        model_audit[name]['dense_nll_difference'] = dense_validation(teachers, model.log_variances)
        model_audit[name]['max_df_step_difference'] = max(abs(model.contrast(w)['df'] -
            model.contrast(w, hessian_step=.002)['df']) for w in np.eye(len(order)))
        if model_audit[name]['max_df_step_difference'] > .05:
            raise RuntimeError('Classroom model df numerically unstable.')
        results += estimates_for(model, order, name, n, len(teachers), classes)
        results += equal_teacher(fit_data, order, f'equal_teacher_{name}')
        print(f'{name}: {n} students, {classes} classes, {len(teachers)} teachers.', flush=True)
        if column == 'strict_class':
            strict, strict_teachers, strict_model = fit_data, teachers, model
            model_audit[name]['independent_weighted_reduction'] = independent_reduced_validation(teachers, model)
            no_class = NestedREML(model.arrays).fit()
            results += estimates_for(no_class, order, 'teacher_only_agreement', n, len(teachers))
            common = ClassroomREML(teachers, heterogeneous=False).fit()
            results += estimates_for(common, order, 'class_common_residual_agreement', n, len(teachers), classes)
            model_audit['teacher_only_agreement'] = no_class.diagnostics
            model_audit['class_common_residual_agreement'] = common.diagnostics
    baseline_model = NestedREML(baseline_arrays).fit()
    results += estimates_for(baseline_model, order, 'teacher_only_full', len(data)//len(order), len(baseline_arrays))
    hom = NestedREML(baseline_arrays, heterogeneous=False).fit()
    results += estimates_for(hom, order, 'teacher_only_common_residual_full', len(data)//len(order), len(baseline_arrays))
    results += equal_teacher(data, order, 'equal_teacher_full')
    gee_rows, model_audit['gee_warnings'] = gee(baseline, order)
    results += gee_rows
    for name, frame in [('full', data), ('agreement', strict)]:
        # Direction is invariant to monotone recoding. Teachers remain the units.
        directional = frame.assign(change=np.sign(frame.change))
        results += equal_teacher(directional, order, f'equal_teacher_sign_score_{name}')
        if settings is not None:
            results += school_sensitivities(frame, order, settings, name)
    inference = pd.DataFrame(results).merge(codebook[['item_id','label','match_type']], how='left')
    inference.to_csv(out/'item_model_comparison.csv', index=False)
    table = inference.loc[inference.model.eq('class_agreement') & inference.item_id.isin(order)].copy()
    descriptive = strict.groupby('item_id').agg(pre_mean=('pre','mean'), post_mean=('post','mean'),
                                               pre_sd=('pre','std'), post_sd=('post','std')).reset_index()
    table = table.merge(descriptive, on='item_id')
    table.to_csv(out/'table1_class_agreement_candidate.csv', index=False)
    scaled = table[table.item_id.isin(MAIN)].merge(describe(data, codebook, strict, out), on='item_id')
    for field in ['estimate','ci_low','ci_high']:
        scaled['standardized_'+field] = scaled[field]/scaled.sample_change_sd
    scaled.to_csv(out/'paired_standardized.csv', index=False)
    shared = []
    for label, index in [('teacher', 0), ('classroom_within_teacher', -1)]:
        try:
            shared.append(dict(level=label, **shared_sd_profile(strict_model, index)))
        except RuntimeError as exc:
            shared.append(dict(level=label, sd=float(np.exp(strict_model.log_variances[index]/2)),
                               failure=str(exc)))
    pd.DataFrame(shared).to_csv(out/'joint_variance_profiles.csv', index=False)
    classroom_means = strict.groupby(['teacher_id','strict_class','item_id']).change.agg(
        raw_mean='mean', n='size').reset_index()
    classroom_means.to_csv(out/'classroom_raw_means_private.csv', index=False)
    omissions, omission_failures = [], []
    teacher_ids = sorted(strict.teacher_id.unique())
    for k, teacher_id in enumerate(teacher_ids):
        reduced = [group for i, group in enumerate(strict_teachers) if i != k]
        try:
            omit = ClassroomREML(reduced).fit(strict_model.log_variances)
            rows = estimates_for(omit, order, 'class_agreement_loo', omit.n_students, len(reduced), sum(map(len, reduced)))
        except RuntimeError as exc:
            omission_failures.append(dict(omitted_teacher=teacher_id, explanation=str(exc)))
            continue
        omissions += [dict(omitted_teacher=teacher_id, **row) for row in rows]
    pd.DataFrame(omissions).to_csv(out/'teacher_omission_models.csv', index=False)
    model_audit['omission_failures'] = omission_failures
    raw = data.groupby(['teacher_id','item_id']).change.agg(raw_mean='mean',n='size').reset_index()
    concordant = strict.groupby(['teacher_id','item_id']).change.agg(agreement_raw_mean='mean',agreement_n='size').reset_index()
    raw = raw.merge(concordant, validate='one_to_one')
    raw.to_csv(out/'teacher_raw_means.csv', index=False)
    direction = []
    for item, frame in raw.groupby('item_id'):
        for column in ['raw_mean','agreement_raw_mean']:
            direction.append(dict(item_id=item, sample=column, positive=int((frame[column]>0).sum()),
                                  zero=int((frame[column]==0).sum()), negative=int((frame[column]<0).sum())))
    for column in ['raw_mean', 'agreement_raw_mean']:
        values = raw.groupby('teacher_id')[column].mean()
        direction.append(dict(item_id='overall_supplement', sample=column, positive=int((values>0).sum()),
                              zero=int((values==0).sum()), negative=int((values<0).sum())))
    pd.DataFrame(direction).to_csv(out/'teacher_direction.csv', index=False)
    predictions, variation = [], []
    for item in MAIN:
        explanation = None
        try:
            info, means, lows, highs = single_item_variation(strict_teachers, order.index(item))
            variation.append(dict(item_id=item, **info))
        except RuntimeError as exc:
            explanation = str(exc)
            means = lows = highs = np.full(len(teacher_ids), np.nan)
            variation.append(dict(item_id=item, failure=explanation))
        predictions += [dict(teacher_id=t, item_id=item, model_mean=m, prediction_low=l,
                             prediction_high=h, note=explanation)
                        for t, m, l, h in zip(teacher_ids, means, lows, highs)]
    prediction_frame = pd.DataFrame(predictions)
    prediction_frame.to_csv(out/'teacher_model_estimates.csv', index=False)
    pd.DataFrame(variation).to_csv(out/'teacher_variance_profiles.csv', index=False)
    plot_teacher(raw, None, labels, out)
    plot_teacher(raw, prediction_frame, labels, out)
    model_audit.update(input_sha256=hashlib.sha256(args.baseline.read_bytes()).hexdigest(),
                       versions={'python': platform.python_version(), 'numpy': np.__version__,
                                 'pandas': pd.__version__, 'scipy': scipy.__version__,
                                 'statsmodels': sm.__version__}, item_order=order,
                       classroom_variance_order=['teacher', 'student', *order, 'classroom'])
    (out/'revision_audit.json').write_text(json.dumps(model_audit, indent=2), encoding='utf-8')
    print(f'Finished revision analyses in {out}', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, required=True, help='Directory containing the authorized matched workbook folders.')
    parser.add_argument('--baseline', type=Path, required=True, help='Released deidentified paired CSV.')
    parser.add_argument('--settings', type=Path, help='Optional private deidentified teacher/school roster and coverage counts.')
    parser.add_argument('--output', type=Path, required=True, help='New directory outside the public checkout.')
    run(parser.parse_args())
