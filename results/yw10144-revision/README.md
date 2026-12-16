# Classroom and item-level results

This snapshot evaluates paired survey responses for the Listening to Waves study.
The full matched sample contains 1,304 students across 20 teacher groups. The
classroom model uses 1,271 students with agreeing normalized pre and post class
labels, covering 64 classroom groups and all 20 teachers. Sensitivity analyses
using corroborated labels from either survey retain 1,300 and 1,302 students.

| Main outcome | Estimated change | Pointwise 95% CI |
|---|---:|---:|
| Physics enjoyment | +0.463 | [0.358, 0.568] |
| Science/engineering career interest | +0.301 | [0.192, 0.411] |
| Physics-related career interest | +0.444 | [0.335, 0.554] |

All eight item tests passed Holm correction in the class-agreement model, across
the full comparison set, and in each of the 20 teacher-omission refits. Each main
outcome had a positive observed mean change in 19 of 20 teacher groups. These are
short-term paired comparisons from a single-group design.

- [Candidate Table I](table1_class_agreement_candidate.csv) gives the observed
  pre and post means and SDs, fitted changes, pointwise intervals and raw and
  Holm-adjusted p-values for the eight outcomes in the class-agreement sample.
- [Model comparison](item_model_comparison.csv) gives the item estimates and the
  supplementary eight-item contrast for each specification. The equal-teacher
  sign-score models use probability difference units. Other estimates use the
  original response scale.
- [Omission summary](teacher_omission_summary.csv) gives the range of estimates
  and largest Holm p-value over the 20 class-model refits for each item.
- [Descriptive statistics](descriptive.csv), [seven-category distributions](category_distributions.csv)
  and [transitions at zero](positive_transitions.csv) describe the full matched
  sample. [Standardized changes](paired_standardized.csv) use the classroom
  agreement sample and treat the observed SD of paired changes as fixed.
- [Teacher direction counts](teacher_direction.csv) summarize observed means
  across groups. [Joint SD profiles](joint_variance_profiles.csv) and
  [item-specific SD profiles](teacher_variance_profiles.csv) summarize model-based
  variation, with approximate intervals that include zero.
- [Survey wording audit](survey_wording_audit.csv) compares source worksheet
  headers with the release codebook.

The [revision workflow](../../REVISION_ANALYSIS.md) describes the model, data
checks and commands. The classroom models use authorized source workbooks, and
the school sensitivity analyses use the verified school grouping. Those inputs
are maintained in private research storage. The released deidentified matched
CSV contains the responses needed to rerun the baseline model.
