# Validation record

The analysis engine was checked on 3 September 2026 with Python 3.12.14 on Windows and
the package versions recorded in results/study/model_audit.json.

## Completed checks

- **Cleaned-data release 1.1.0 was rerun successfully.** Teacher names and old
  linkage codes were removed; new random codes preserve the nesting structure.
  All primary results, Holm decisions, sensitivities and 20 omission refits match
  the prior release within numerical tolerance. Details are in
  data/reproduction_after_deidentification.json.

- **12 automated tests passed.** The tests compare efficient REML evaluation with
  direct full covariance calculations for unequal group sizes and heterogeneous
  residual variances; verify invariance to group/student/question ordering; compare
  Satterthwaite df and p values with an analytic balanced/common-residual special
  case; reject incomplete, duplicate, invalid and inconsistent response records;
  discard extra personal fields; and verify Holm correction with tied p values.
- **The complete study workflow ran successfully**, including all 20 omission
  refits, the common-residual and joint GEE sensitivities, and generation of the
  result tables, figures and report. The analytic sample contains 1,304 students,
  20 teacher groups and 10,432 matched question changes.
- **The complete synthetic workflow ran successfully**, using 520 artificial
  students in 20 artificial teacher groups, without reading any study data or
  previous analysis outputs. Its results are not study findings.
- **Runtime numerical checks passed.** Both covariance specifications matched a
  small direct dense calculation; the independent reduced statsmodels MixedLM
  recovered the question means and overall SE within documented tolerances;
  doubling the numerical Hessian step produced stable df for all nine contrasts.
- **Regression comparison with the earlier analysis passed.** The refactor retained
  the substantive estimates and inference; tiny last-digit differences arise from
  reordering columns and updated numerical libraries. The overall result remains
  0.382 points, SE 0.042, 95% CI [0.292, 0.472], p approximately 3.35 × 10⁻⁷.
  Detailed numeric differences are recorded in regression_comparison.json.

## What these checks do and do not establish

The dense calculation checks the likelihood, GLS means and fixed-effect covariance
independently of the block identities. The reduced MixedLM check uses an independent
optimizer and implementation, conditional on fitted residual variances. It does
not independently reproduce the full heterogeneous-model Satterthwaite p values
in a separate standard statistical package. The balanced special-case test has
independently derived df and p values but cannot establish accuracy for every
possible unbalanced data set. The numerical Hessian check assesses stability.

These checks do not establish Gaussian assumptions, absence of attrition or
matching bias, validity of a composite scale, or causality. The program stops
if a variance component is near a numerical boundary; adapting inference for
boundary fits is outside this release. No journal approval or external statistical
peer review is claimed.

## Repeat the checks

```text
python -m pytest
python run_analysis.py --demo --output new_demo_results
python run_analysis.py --data data/matched_responses.csv --output reproduced_study
python check_reproduction.py --results reproduced_study
```

The final command compares counts exactly, estimates/SEs/CIs to absolute tolerance
1e−5, df to 0.02 + 0.001 × |reference|, and p values to 0.001 relative tolerance
plus 1e−18 absolute tolerance. These tolerances allow insignificant floating-point
drift while detecting changes in reported inference. They are not model-fitting
criteria and never force estimates toward reference values.
