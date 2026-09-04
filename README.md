# Student survey statistical analysis

Publication supplement, version 1.1.0 (analysis engine 1.0.0). This package implements one joint multilevel
mixed model of eight matched pre/post question changes. It produces the overall
test, item tests with Holm correction, descriptive means and SDs, sensitivity
analyses, graphs, a readable results report and a machine-readable audit.

## Start here

1. Read **METHODS.md** for the full equation, every model term and numerical details.
2. Read **results/study/analysis_report.md** for the reproduced study results.
3. The main analysis is **survey_analysis/model.py**; the workflow is
   **survey_analysis/pipeline.py**. Item labels and verbatim wording are in **codebook.csv**.
4. Read **VALIDATION.md** for the scope and limits of verification.

The deidentified matched study data are included in **data/matched_responses.csv**.
Only randomized teacher/student codes, question IDs, and pre/post response values
are retained. Names, original linkage codes and identifying metadata are excluded;
no identity linkage key is included. See **DATA.md** for preparation details.
Aggregate results and a separate synthetic demonstration are also included.

## Install and run

Tested with Python 3.12.14 on Windows. From this directory, create an environment
and install the pinned dependencies. The commands below also work with a standard
Python installation; substitute its launcher if it is not named `python`.

```text
python -m venv .venv
```

Activate it on Windows PowerShell with `.\.venv\Scripts\Activate.ps1`, or on
macOS/Linux with `source .venv/bin/activate`, then run:

```text
python -m pip install -r requirements-lock.txt
python -m pytest
python run_analysis.py --demo --output demo_results
```

The demo creates `demo_results_synthetic_input.csv` and a results directory with
plots explicitly labeled as synthetic. It is unrelated to the study observations.
For the actual analysis:

```text
python run_analysis.py --data data/matched_responses.csv --output reproduced_study
python check_reproduction.py --results reproduced_study
```

Use a new or empty output directory. The entire workflow runs with that one command,
including all leave-one-teacher-out refits. No older scripts, intermediate GEE results,
personal paths, internet connections or manual figure/Holm commands are required.
`requirements-lock.txt` pins the full tested dependency set; `requirements.txt`
lists just the direct dependencies for reference.
Plots are saved as 300 dpi PNG plus vector PDF and SVG. Cross-platform execution is
supported by the code but has only been tested on Windows; tiny numerical differences
can arise across numerical-library versions and BLAS implementations.

## Analytic data contract

One row contains one student's matched responses to one question. Required columns:

| Column | Meaning |
|---|---|
| teacher_id | Pseudonymous teacher/group identifier |
| student_id | Pseudonymous student identifier, unique within teacher |
| item_id | One of the eight IDs in codebook.csv |
| pre | Integer response on the coded scale −3 to +3 |
| post | Integer response on the coded scale −3 to +3 |

`(teacher_id, student_id)` defines a student; `(teacher_id, student_id, item_id)`
must be unique. All eight matched questions must be present for every included
student. Missing, fractional and out-of-range responses are rejected. If `change`
is supplied, it must equal `post - pre`; the workflow recomputes it regardless.
Additional columns are discarded and never copied into results. Do not use names
as identifiers in any data you distribute. Output audits contain the source file's
SHA-256 hash, software versions and group counts, but no source filename or identifiers.

This release starts with the **previously matched analytic data**. It validates,
selects columns and reshapes those data; it does not rerun workbook extraction,
identity matching, eligibility decisions or missing-data exclusions. Those upstream
decisions must be documented in the manuscript/data provenance record. It does not
silently discard incomplete cases or imply that the included sample is unbiased.

## Statistical choices

- All eight questions enter one model. Teacher and student-within-teacher random
  intercepts account for dependence of change scores.
- The primary fit uses question-specific residual variances and Gaussian REML.
  Individual response categories are treated numerically.
- The overall estimate equally weights the eight question means. It is not a
  separately fitted scale or a separate model for each question.
- Two-sided item p values use Satterthwaite t inference and Holm correction across
  eight item tests. The overall test is reported separately. One joint model does
  not remove the multiplicity of eight individual claims.
- Item confidence intervals are pointwise 95% intervals, not Holm-adjusted intervals.
- Descriptive SDs summarize individual responses using n − 1, not uncertainty in a mean.
- Sensitivity analyses include a common residual variance, nested GEE with a
  bias-reduced sandwich and t(G − 1), equal teacher weighting, and omission of each
  teacher group followed by refitting.
- No preregistration or causal interpretation is claimed. The heterogeneous
  residual specification was chosen during analysis. Wording/context differs
  between pre and post for five questions; codebook wording is verbatim, including
  the original spelling “payed”.

## Files and outputs

| File | Purpose |
|---|---|
| run_analysis.py | Portable command-line entry point |
| survey_analysis/data.py | Validation, reshaping and synthetic example generator |
| survey_analysis/model.py | Documented joint REML fit and Satterthwaite contrasts |
| survey_analysis/validation.py | Dense covariance, independent MixedLM and numerical checks |
| survey_analysis/sensitivity.py | Joint GEE and equal-teacher sensitivity calculations |
| survey_analysis/figures.py | Figures in manuscript order and residual diagnostics |
| survey_analysis/pipeline.py | Orchestration, Holm correction, tables and report |
| tests/ | Independent algebra, analytic inference, invalid-input and Holm checks |
| data/matched_responses.csv | Deidentified matched study data used by the analysis |
| data/deidentification_audit.json | Retained fields, sample counts and cleaned-data checksum |
| DATA.md | Deidentification procedure and data scope |
| check_reproduction.py | Compare a fresh run against the aggregate study snapshot |
| results/study/question_results.csv | Model results plus descriptive means and SDs |
| results/study/question_holm_results.csv | Raw and Holm-adjusted item p values |
| results/study/overall_results.csv | Overall estimate, inference and sample counts |
| results/study/sensitivity_results.csv | Three alternative overall analyses |
| results/study/leave_one_teacher_out.csv | All omission refits, using run-local group numbers |
| results/study/fixed_effect_covariance.csv | Covariance among all eight fitted question means |
| results/study/model_audit.json | Diagnostics, numerical settings and software provenance |
| results/study/analysis_report.md | Readable results with graphs |

The released study outputs are a snapshot. Re-running writes a separate directory.
SHA256SUMS.txt inventories the released files so recipients can verify integrity.
This code has not been certified by a journal or independently peer reviewed.
