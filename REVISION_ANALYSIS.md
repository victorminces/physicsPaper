# Classroom and item-level analysis

This workflow extends the released paired-change model with a nested classroom
intercept and keeps the released results and entry point available separately.
Run from the repository root using an environment with the baseline packages
and `openpyxl`. The revision was checked with Python 3.11, NumPy 2.1.3, pandas
2.2.3, SciPy 1.15.1, statsmodels 0.15.0, openpyxl 3.1.5 and pytest 8.4.2.

```text
python run_analysis.py --data data/matched_responses.csv --output <baseline-rerun-directory>
python check_reproduction.py --results <baseline-rerun-directory>
python run_revision_analysis.py --source <authorized-workbook-root> --baseline data/matched_responses.csv --settings <private-settings-csv> --output <new-private-output-directory>
python -m pytest -q
```

Each workbook is expected at `<authorized-workbook-root>/<group>/surveyMatched.xlsx`.
Keep the source workbooks, school grouping and revision outputs in authorized
storage. The optional settings CSV contains one row per anonymous teacher block
with `teacher_id`, `school_id`, `state`, `tracking_n`, `refresher_application_n`,
`workshop_roster_n`, `exit_ticket_rows`, `unique_valid_lesson_numbers`,
`nonempty_change_comments` and `nonempty_technical_issue_comments`. The settings
IDs correspond to the sorted source workbook directories, using `R01`, `R02`,
and so on. Supply a verified grouping for the same source order. Without this
CSV, the workflow runs the other analyses and omits school sensitivities and
roster coverage summaries.

## Data and analysis choices

Preserve the original paired workbook rows. Verify normalized pre/post name
alignment privately and compare complete paired response-vector multisets within
each teacher block with the released sample, without assigning public IDs to
source individuals. The class agreement analysis uses students with the same
nonblank pre/post class label after normalization. A label is corroborated if
it has at least one agreeing pair within that teacher. Two sensitivities assign
using the corroborated pre or post label, respectively, and omit unknowns. A
same-sample teacher-only model separates adding the class term from changing
the sample. The workbook is the source for exact question wording.

For student `i` in class `c` and teacher `t`, the observed paired change for
question `q` is modeled as

```text
delta[t,c,i,q] = beta[q] + u[t] + a[t,c] + v[t,c,i] + e[t,c,i,q].
```

`beta[q]` is the item mean change. `u`, `a`, and `v` are independent zero-mean
Gaussian teacher, class-within-teacher, and student-within-class intercepts.
`e` is independent Gaussian residual error with its own variance for each item.
The eight items are estimated jointly by restricted maximum likelihood. Two-sided
Satterthwaite tests use the same observed-Hessian and contrast-variance approach
as the release. Holm adjustment covers the eight item tests within each model.
Confidence intervals are pointwise. The equal-item average is a supplementary
summary of the eight coefficients. Raw SDs summarize observed responses.

`classroom.py` combines class and teacher covariance blocks by rank-one updates.
Tests compare the likelihood, fixed effects, and covariance with direct dense GLS
and with the released model at zero class variance. The runner checks
degrees-of-freedom stability at two finite-difference steps. An independent
statsmodels fit on inverse-residual-variance weighted student means verifies
the primary fixed effects, common variance components and overall SE conditional
on the joint fit's item-specific variance estimates. This reduction does not check
heterogeneous-model Satterthwaite degrees of freedom independently.

Equal-teacher and equal-school summaries use a t reference across the relevant
cluster averages. The CR2 school sensitivity fits an intercept to each item and
uses the bias-reduced cluster variance with a conventional t(G−1) reference.
The teacher-clustered nested GEE uses a bias-reduced covariance and t(G−1).
The sign-score sensitivity uses +1, 0, and −1 for improvement, no change and
decline, then equally weights teacher means. Its estimate is in probability
difference units rather than response points. Leave-one-teacher-out analyses
are influence diagnostics and are not additional primary hypothesis families.

For each central item, the per-item teacher/class model's teacher-level estimates
are empirical BLUPs of the latent teacher mean. Their approximate 95% intervals
propagate fixed-mean uncertainty conditional on estimated variance components.
They omit uncertainty in the variance estimates. Variance profiles use the usual
chi-squared(1) likelihood-ratio cutoff as an approximation, with lower endpoint
zero when included. Near-zero components can produce almost complete pooling,
so the observed-mean panels are the clearest descriptive display. The shrinkage
panels and model intervals are exploratory. No teacher-specific significance
tests are conducted.

Model-scaled changes and interval endpoints use the observed paired change SD
from the same sample, treated as fixed. Raw paired standardized change is also
retained as the arithmetic mean divided by that same SD. Transition summaries
use >0 as positive and provide both matched and prior-category denominators.
