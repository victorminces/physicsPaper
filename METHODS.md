# Statistical model and implementation

## Full equation and terms

For teacher group j, student i within that teacher, and question q = 1,…,8:

```text
Δ_ijq = Y_ijq,post − Y_ijq,pre
      = μ + α_q + u_j + v_ij + ε_ijq,      Σ_q α_q = 0.

u_j   ~ Normal(0, τ_T²)
v_ij  ~ Normal(0, τ_S²)
ε_ijq ~ Normal(0, σ_q²)
```

| Symbol | Meaning |
|---|---|
| Y_ijq,pre and Y_ijq,post | Coded pre and post responses, each from −3 through +3 |
| Δ_ijq | Matched post-minus-pre change, ranging from −6 through +6 |
| μ | Equal-question average change across the eight fitted question means |
| α_q | Question q's deviation from that overall average, constrained to sum to zero |
| u_j | Teacher group's random deviation in change, shared by its students/questions |
| v_ij | Student's random deviation in change, shared by that student's eight questions |
| ε_ijq | Remaining question-specific change residual |
| τ_T² | Between-teacher variance in change |
| τ_S² | Student-within-teacher variance in change |
| σ_q² | Residual variance for question q (eight distinct primary-model variances) |

The random terms are mutually independent, and distinct teachers, students and
residuals are independent apart from the shared terms shown above. The covariance
between different questions for one student is τ_T² + τ_S²; between different
students sharing a teacher it is τ_T²; between teachers it is zero.

The software fits β_q = μ + α_q using eight question-indicator columns and no
additional intercept. Then μ = (1/8)Σ_q β_q and α_q = β_q − μ. This is one model,
with a single covariance estimate for all eight means. Student random effects are
nested within teacher; they are not separate models for each question. Because
the response is a paired change, random effects concern heterogeneity of change,
not baseline response levels. Modeling changes does not estimate a separate
pre/post covariance structure or a time random slope.

## Exact Gaussian REML through teacher blocks

Let Q denote the number of questions (eight here), n_j the number of students in
teacher j, N = Σ_j n_j, and 1 a Q-vector of ones. Every student has all Q questions.
Define A = diag(σ_1²,…,σ_Q²) + τ_S² 11′. The teacher covariance block is
V_j = I_(n_j) ⊗ A + τ_T² 1_(n_jQ)1_(n_jQ)′.

The code uses a determinant lemma and a rank-one inverse identity. Let
h = A⁻¹1, d_j = 1 + τ_T² n_j 1′h, s_j = Σ_i Δ_ij (a Q-vector),
and C = Σ_ji Δ_ij Δ_ij′. Then:

```text
M = X′V⁻¹X = N A⁻¹ − Σ_j (τ_T² n_j² / d_j) h h′
b = X′V⁻¹y = A⁻¹ Σ_j s_j − h Σ_j (τ_T² n_j / d_j)(s_j′h)
β̂ = M⁻¹ b
Cov(β̂) = M⁻¹
log|V| = N log|A| + Σ_j log(d_j)
y′Py = tr(A⁻¹C) − Σ_j (τ_T² / d_j)(s_j′h)² − b′β̂
−log L_REML = ½ {log|V| + log|M| + y′Py + (NQ − Q)log(2π)}
```

These equal the direct full-covariance GLS/REML calculations. They avoid allocating
an NQ by NQ matrix. The implementation includes the displayed constant; likelihood
comparisons require identical responses and fixed-effects design. Comparing models
with different fixed-effects designs using REML is outside this workflow.

## Optimization and numerical controls

Variance components are optimized on the natural-log scale to preserve positivity.
The order is teacher variance, student variance, then question residual variances
in codebook order. Bounds [−16, 7] prevent numerical overflow and near-zero matrices;
they are numerical guards, not substantive priors. Fits within two log units of
either bound are rejected because the interior Hessian inference is unsuitable.

Starting variances are 0.02 for teacher, 0.5 for student, and
max(var(observed changes in question q) − 0.6, 0.2) for each residual. These are
heuristics for this response scale, not fixed estimates. Three L-BFGS-B runs shift
the initial teacher/student log variances by 0, +0.7 and −0.7. They use ftol = 1e−13,
gtol = 1e−6 and at most 1,500 iterations. Powell refinement uses ftol = 1e−12,
xtol = 1e−7 and at most 500 iterations. The lowest converged objective is selected;
a materially better nonconverged objective causes an error. Every run is recorded.

The observed Hessian of negative REML is calculated using statsmodels approx_hess3
with step 0.001 in log-variance coordinates and symmetrized. All eigenvalues must
be positive. The derivative of a contrast variance uses central differences with
step 0.0002. The complete settings are named in NumericalSettings and recorded in
each audit. A second Hessian step of 0.002 checks the overall and all eight item df;
agreement is required within absolute tolerance 0.02 plus relative tolerance 0.001.
This check detects numerical instability; it is not a proof of inferential accuracy.

## Satterthwaite inference

For a fixed contrast c, let θ = log(variance components), H be the observed negative
REML Hessian at θ̂, and V_c(θ) = c′Cov(β̂; θ)c. Using g = ∂V_c/∂θ at θ̂:

```text
estimated Var(V_c) = g′ H⁻¹ g
df_c = 2 V_c² / (g′ H⁻¹ g)
SE_c = sqrt(V_c)
t_c = (c′β̂) / SE_c
p_c = 2 × Pr(T_df_c ≥ |t_c|)
95% CI = c′β̂ ± t_(0.975,df_c) SE_c
```

For the overall contrast, c = 1/8 for all questions. For question q, c is its unit
vector. Tests are two-sided against zero change. These are approximate finite-sample
degrees of freedom, not exact t distributions, Kenward–Roger adjustments, or a direct
lmerTest fit. Twenty teacher groups are a limited basis for estimating the upper
level of variation; the approximation and sensitivity analyses should be reported.

## Holm correction and descriptive statistics

Holm correction applies to the eight individual question hypotheses β_q = 0.
Sort their raw p values p_(1) ≤ … ≤ p_(8). The adjusted value in sorted position k
is min(1, max_(r≤k)[(8−r+1)p_(r)]), then restored to manuscript order. The code uses
statsmodels multipletests(method="holm"). The single overall contrast is outside
this item family. Using one joint model does not eliminate multiplicity when
making eight item-specific claims. This family definition is explicit and is not
claimed to have been preregistered. Pointwise CIs are not multiplicity-adjusted.

Pre/post means and SDs use the same complete matched sample. SD is the ordinary
sample SD with denominator n−1 and describes response dispersion; it is not the
standard error of a mean. No cluster adjustment is applied to descriptive SDs.

## Sensitivities and checks

The common-residual model replaces σ_q² with one σ². The GEE sensitivity fits all
eight question means jointly with Gaussian family, teacher clusters and nested
student working dependence; it uses a bias-reduced sandwich and t(G−1) overall
reference. Equal-teacher analysis averages the raw mean change of each teacher,
using the sample SD of those means divided by sqrt(G), and t(G−1). Each teacher is
also omitted in turn and all primary variance parameters are refitted.

The independent statsmodels MixedLM check reduces each student's Q changes to an
inverse-residual-variance weighted mean. Given the fitted residual variances, this
isolates the common random effects. The difference between this weighted mean and
the equal-question mean is restored using the fixed question contrasts, including
their variance contribution. This independently checks all question means, common
variance components and overall SE, but not full heterogeneous-model Satterthwaite df.
An analytic balanced/common-residual special-case test checks the df and p formula.

## Scope and references

This is an observational matched pre/post analysis. There is no untreated control
group, no demonstrated causal identification and no validation of an eight-item
latent scale. Ordinal responses are treated as numeric; Gaussian distributional
assumptions are approximations. Five items use different pre/post contexts.
The complete-case analytic sample and upstream matching require separate provenance.

- Satterthwaite FE (1946). An approximation of the distribution of estimates of
  variance components. Biometrics Bulletin 2(6):110–114.
  https://doi.org/10.2307/3002019
- Holm S (1979). A simple sequentially rejective multiple test procedure.
  Scandinavian Journal of Statistics 6(2):65–70.
- Kuznetsova A, Brockhoff PB, Christensen RHB (2017). lmerTest package: Tests in
  linear mixed effects models. Journal of Statistical Software 82(13):1–26.
  https://doi.org/10.18637/jss.v082.i13 (methodological background; package not used).
- statsmodels mixed-model documentation:
  https://www.statsmodels.org/stable/mixed_linear.html
- statsmodels multiple-testing documentation:
  https://www.statsmodels.org/stable/generated/statsmodels.stats.multitest.multipletests.html
