# Model Card — German Credit scoring model v2 (reweighed logistic regression)

**Owner:** Rassilkhan Aldiyar (ML II, RK2, Variant 5) · **Version:** v2 (rollback target: v1) · **Date:** December 2026

> **Disclaimer: academic prototype for coursework. It is not a real banking approval system and must not be used to decide on real loans.**

**Model details.** A logistic regression (C = 1) on 19 applicant features: 7 standardised numerics and 12 one-hot
categoricals. It was trained with Kamiran–Calders reweighing on (sex code, label), strength 2.0, chosen in Stage 3 by a
fixed rule. Sex is used **only as a training weight, never as an input**. The API rejects any request that contains it.
The output is P(good credit). A score ≥ 0.5 returns `approve`; a lower score returns `refer_to_human_review`. The model
never declines anyone automatically. The API also returns one of 4 descriptive segments (Stage 1).

**Intended use.** Teaching and research; as a design, decision support for a loan officer on small consumer loans
(triage and ranking). **Prohibited use:** real lending decisions; fully automated rejection; setting credit limits;
any other population; any use without human review and a right of appeal; feeding sex, marital status or other
protected attributes as inputs.

**Inputs / target.** 7 numeric (duration, amount, installment rate, residence, age, number of credits, dependants) and
12 categorical features (account status, credit history, purpose, savings, employment, debtors, property, other plans,
housing, job, telephone, foreign worker). Target: `credit_risk` (1 = good loan).

**Training data.** Statlog German Credit: 1,000 loans from 1973–75 in southern Germany, with bad loans oversampled
(30 %). It is public and anonymised. Known label errors: the sex/marital code A92 also contains male singles (Grömping,
2019), so "sex" is a noisy proxy. The data is old and small, and its base rates are not those of today's applicants.

**Performance** (5-fold out-of-fold, mean ± sd over 5 seeds). ROC-AUC 0.779 ± 0.005; accuracy 0.750 ± 0.005. On the held-out
20 % test split: AUC 0.755 and accuracy 0.715. Without mitigation (v1): 0.782 / 0.751.

**Fairness** (demographic parity difference = gap in approval rate; EO = equalized-odds difference; 95 % bootstrap CI).

| group | v1 (no mitigation) | v2 (deployed) |
|---|---|---|
| sex: DP | 0.048 ± 0.011 | **0.028 ± 0.019** (seed 0: 0.004 [0.001, 0.062]) |
| sex: EO | 0.046 ± 0.017 | 0.036 ± 0.020 |
| age < 25 vs ≥ 25: DP | 0.158 ± 0.020 | **0.128 ± 0.021 — not fixed** |
| sex × age (4 groups): EO | 0.222 ± 0.031 | 0.213 ± 0.021 — young applicants' good payers refused most |

*Proxy warning:* the input features predict the sex code with AUC 0.71, mainly through age, employment duration and
housing. Removing the sex column does **not** make the model blind to sex.

**Who could be harmed.** Young applicants: they have a lower approval rate even among people who later repaid (TPR 0.70
for young men vs 0.90 for older men in the unmitigated audit). Applicants with short employment histories, mostly women and young people in this
data. Anyone whose situation changed after the data period, such as a recession (see the monitoring below).

**Monitoring and maintenance.** PSI per feature and on the score (alert at ≥ 0.25; the noise floor is about 0.10), plus
KS tests with Bonferroni correction on the numeric features, run on every monthly batch. Because concept drift is
invisible to PSI, AUC and fairness metrics are re-estimated on matured loans every quarter. **Rollback:**
`python scripts/rollback.py` or `MODEL_VERSION=v1`. Retraining is triggered by a PSI alert on ≥ 2 features or by an
AUC drop > 0.05.

**Caveats and recommendations.** The intervals are wide (n = 1,000). Fairness was measured against historical labels
that may be biased themselves. Age is both a risk factor and a protected attribute, and this needs a legal decision
before deployment.

**Would I sign it?** Yes, **for decision support with mandatory human review and appeal**, after the age disparity has
been reviewed with the compliance team. No, for automated decisions.
