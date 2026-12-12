---
title: "The Loan Officer's Dilemma: Does Removing the Gender Column Remove Gender?"
subtitle: "Machine Learning II (SFT6540) — RK2 Final Research Project, Variant 5"
author: "Rassilkhan Aldiyar Turebekuly (Расильхан Алдияр Туребекұлы)"
date: "December 2026"
geometry: margin=2cm
fontsize: 10pt
---

**Thesis.** *Removing the gender column does not remove gender.* **Short answer from my evidence:** partly true. On the
Statlog German Credit data, the other 19 features predict the "female" code with ROC-AUC 0.71, and a model trained without
the column still approves "women" 4.8 ± 1.1 percentage points less often than "men". Removing the column cut the gap by
about half (from 8.8 pp), but it did not remove it. The evidence against the thesis is just as important. The model's
score separates the sexes only weakly (AUC 0.53). The 95 % interval of the remaining gap almost reaches zero. The
largest disparity in this model is by **age**, not by sex. Also, the "sex" label in this dataset is itself unreliable
(Section 1). Every number below can be reproduced with `make all` from the repository (fixed seeds; mean ± sd over 5 seeds
or splits where randomness matters).

# 1. Problem and data

A bank automates credit decisions and the regulator asks whether the model is fair. I use **Statlog German Credit**
(1,000 applicants, 20 attributes, 700 good / 300 bad loans; public and anonymised). The model predicts `credit_risk`
(1 = good) from 19 features: 7 numeric, 12 categorical, one-hot encoded and standardised to 57 columns.
`personal_status_sex` is never a model feature. I only use it to build the protected attribute.

*Two data problems I found and fixed or flagged.*
(1) The labelled CSV mirror had the `purpose` labels shifted by one position. I restored the Statlog labels by matching
category counts (for example, A43 radio/television, n = 280; this is checked by a unit test).
(2) Grömping (2019) showed that the Statlog code table is wrong in several places. In the corrected *South German Credit*
data, the code read as "female: divorced/separated/married" (A92, n = 310) also contains **male singles**. Like the
fairness literature (for example AIF360), I use A92 as "female", but I treat it as a **noisy proxy label**. I also
audit `age_group` (< 25 vs ≥ 25) and the intersection sex × age. EDA: no missing values and no duplicate rows. The strongest single associations with the
target are account status (Cramér's V 0.35), credit history (0.25) and duration (Spearman −0.21); the largest
numeric pair correlation is duration–amount (0.62). The bad-loan rate is 35.2 % for "female" vs 27.7 %
for "male", and 40.9 % for young vs 28.1 % for older applicants. So the **historical labels already differ by group**.

# 2. Stage 1 — Customer segmentation

**Methods.** Two dimensionality reductions: PCA (17 components keep 80 % of the variance) and t-SNE (perplexity 5 and 30).
Three clustering methods: k-means, Ward agglomerative and a diagonal GMM, for k = 2…8. **Choice of k.** The criteria
disagree. Silhouette and Calinski–Harabasz pick k = 2 for every method. Davies–Bouldin picks 7, 8 or 3, and the GMM BIC
picks 7. I therefore combined four criteria for k-means with a rank sum: silhouette, CH, DB and **bootstrap stability**
(mean ARI over 20 bootstrap samples, with each bootstrap model extended to all points by nearest centroid).
k = 4 wins (rank sum 11; k = 5: 12; k = 2: 15). It is also by far the most stable partition: **ARI 0.86 ± 0.10**,
against 0.59 ± 0.38 for k = 2. Agreement between methods at k = 4 is moderate: ARI 0.48 between k-means and Ward and 0.21
between k-means and GMM. The segments are therefore one reasonable partition, not natural kinds. Table: size, bad-loan
rate, share with the "female" code, share under 25, and medians of age, amount (DM) and duration (months); names are
assigned by rule in `src/lod/model.py`.

| Segment | n | bad | "fem." | <25 | age | amount | months | what defines it |
|---------------------|-----|------|------|------|-----|-------|------|------------------------------------|
| Family breadwinners | 142 | 30.3% | 9.9% | 4.2% | 38 | 2,482 | 15 | all support 2 dependants; 87% "male single" code |
| Big-ticket long loans | 153 | **49.7%** | 28.1% | 13.1% | 32 | 7,685 | 36 | large, long loans; 37% managers/self-employed |
| Settled seniors | 249 | **17.7%** | 25.3% | 1.2% | 46 | 1,908 | 15 | ≥ 7 years employed, long residence, other credits |
| Young starters | 456 | 30.0% | **41.7%** | 26.3% | 27 | 1,937 | 15 | short employment, most renters, consumer goods |

In business terms, *big-ticket* loans default 2.8 times more often than loans to *settled seniors*. These two segments
need different limits and collateral rules. The segments are also **demographic**: 42 % of *Young starters* carry the
"female" code, against 10 % of *Family breadwinners*. This is the first sign that life-stage features carry sex
information (Stage 3).

**The trap (null models).** For each null model I repeated the whole pipeline 20 times. Null 1 shuffles every column
independently: the marginals stay, but all real structure is destroyed. Null 2 samples a single Gaussian with the real
covariance. At **k = 2**, the k with the best silhouette, the real silhouette (0.157) falls **inside** the
column-permuted null distribution (0.145 ± 0.036; empirical p = 0.71). Its stability (0.59) is also no better than the
null's (0.52). So the "best-looking" clustering means nothing. At **k = 4**, the real silhouette of 0.129 beats all 20
permuted nulls (0.098 ± 0.006, p = 0.048) and all Gaussian nulls (0.078). Its stability of 0.86 is also far above the
null's 0.49 ± 0.06. t-SNE shows convincing "clusters" even for one Gaussian blob. In the real data, its sharpest island
is simply the applicants with `people_liable = 2`: a single binary column, not a customer type.

![Left: real silhouette (k = 4) vs 20 nulls. Right: t-SNE of ONE Gaussian blob, coloured by k-means.](../figures/stage1_null_model.png){width=80%}

# 3. Stage 2 — Generative models for the minority (bad-credit) class

**Models.** A conditional VAE (8-dimensional latent; MLP 128-128; MSE loss for numerics plus cross-entropy per one-hot
group; 300 epochs) and a conditional **WGAN-GP** (noise 32; MLP 256-256; Gumbel-softmax for categorical outputs; 5
critic steps per generator step; λ = 10; 3,000 iterations). Both are trained on the training split, conditioned on the
label. Samples are decoded by argmax per category and by rounding the numerics to valid integers. SMOTE (in the encoded
space, with the same decoding) and random oversampling are the baselines. The bad class is topped up to balance. All
results are over 5 stratified 75/25 splits; the test sets are always real.

| Oversampling (logistic regression) | ROC-AUC | Δ AUC vs none (paired) | recall on bad loans | Δ recall (paired) |
|-----------------|----------|----------|----------|----------|
| none | 0.794 ± 0.033 | — | 0.477 ± 0.081 | — |
| random oversampling | 0.787 ± 0.024 | −0.008 ± 0.011 | 0.683 ± 0.070 | +0.205 ± 0.050 |
| SMOTE | 0.789 ± 0.028 | −0.005 ± 0.006 | 0.685 ± 0.034 | +0.208 ± 0.054 |
| CVAE | 0.780 ± 0.035 | −0.015 ± 0.008 | 0.632 ± 0.056 | +0.155 ± 0.053 |
| cWGAN-GP | 0.776 ± 0.034 | −0.019 ± 0.019 | 0.621 ± 0.058 | +0.144 ± 0.053 |

**Did synthetic data help?** Not in ranking quality. No method improves AUC, and the CVAE lowers it slightly but
consistently (−0.015 ± 0.008). The large recall gains are mostly a **threshold effect**: random duplication gives the
same gain. With gradient boosting, the generators give the largest recall gains (CVAE +0.115 ± 0.068, cWGAN-GP
+0.112 ± 0.036, SMOTE +0.088, random oversampling +0.048), but the AUC is again unchanged.

| Quality of 225 synthetic bad cases | C2ST AUC (0.5 = ideal) | category coverage | NDB cell JS | median DCR | closer than 5 % of holdout | exact copies |
|------------------|---------|-------|-------|------|--------|------|
| real holdout (reference) | 0.46 ± 0.08 | 0.98 | 0.017 | 2.72 | 6.7 % | 0 |
| CVAE (β = 1) | 0.71 ± 0.01 | 0.94 | 0.014 | 2.27 | 12.9 % | 0 |
| cWGAN-GP | 0.85 ± 0.03 | **0.79** | 0.022 | 2.27 | 13.8 % | 0 |
| SMOTE | **0.45 ± 0.03** | 0.99 | 0.008 | **0.24** | **99.8 %** | 1.4 ± 1.1 |

*Quality metric:* a classifier two-sample test (C2ST; logistic regression with 5-fold CV). *Concrete mode-collapse test:*
(a) the share of real categories with frequency ≥ 1 % that the generator ever produces, and (b) an NDB-style test with 10
k-means cells fitted on real data. **The GAN partially collapses**: it never produces 21 % of the real categories (it
drops rare purposes and job types), although no cell is empty. *Privacy (nearest-neighbour check):* this is the most
useful finding. SMOTE looks "perfect" by C2ST only because its samples are interpolations that lie almost on top of real
customers. 99.8 % of SMOTE samples are closer to a training record than 95 % of unseen real customers are, and on
average 1.4 samples per run are exact copies. The VAE and GAN samples are about twice as often "too close" as the
holdout (13 % vs 6.7 %). This is a mild memorisation signal, and the data would need differential privacy before
sharing. **Train on synthetic, test on real:** CVAE 0.759 ± 0.036 and cWGAN-GP 0.748 ± 0.034, against 0.794 ± 0.033 for
training on real data.

**β sweep (CVAE, 5 seeds).** As β grows, the KL term falls from 18.6 (β = 0.1) to 0.0002 (β = 8). Active latent units fall
from 8 to 0, and **posterior collapse** begins at β = 4. At β = 8 only 73 % of the samples are distinct: the VAE equivalent
of mode collapse. The best C2ST is at β = 0.5 (0.56 ± 0.01). β = 0.1 over-fits (test reconstruction 12.9 against 8.7 at
β = 0.5). With hindsight, I would deploy β = 0.5 instead of β = 1. **Latent space.** The latent mean of a model that never
saw sex still predicts "female" with AUC 0.68 and young age with AUC 0.86. The generator learns the demographic structure
too. A linear path between a young, small-loan applicant and an older, big-loan applicant moves smoothly: amount
1,454 → 6,309 DM and age 25 → 45, with categories switching from radio/TV to a car (`results/stage2_interpolation.csv`).

# 4. Stage 3 — Fairness audit

Approval means P(good) ≥ 0.5. Every applicant is scored out-of-fold (5-fold CV) by a logistic regression **without**
the sex column. Intervals are 95 % percentile bootstrap intervals (1,000 resamples, seed 0); ± is the sd over 5 CV seeds.
Out-of-fold AUC 0.782 ± 0.005, accuracy 0.751 ± 0.005.

| Unaware model | Demographic parity diff. | Disparate impact | Equalized odds diff. |
|-----------------|-----------------|------------|-----------------|
| sex ("female" vs "male") | 0.030 [0.002, 0.086]; 0.048 ± 0.011 | 0.96 [0.89, 1.00] | 0.014 [0.009, 0.138]; 0.046 ± 0.017 |
| age (< 25 vs ≥ 25) | **0.142 [0.062, 0.227]**; 0.158 ± 0.020 | **0.82** [0.72, 0.92] | 0.160 [0.076, 0.265]; 0.166 ± 0.011 |
| sex × age (4 groups, intersectional) | 0.149 [0.093, 0.290]; 0.173 ± 0.021 | 0.81 [0.64, 0.89] | **0.202 [0.126, 0.383]**; 0.222 ± 0.031 |
| *with* the sex column (aware model) | 0.088 [0.034, 0.147] | 0.89 [0.82, 0.96] | 0.086 [0.030, 0.207] |

**Evidence for the thesis.** (1) Removing the column cuts the sex gap from 0.088 to 0.048, but not to zero. (2) **Proxy
feature:** the 19 remaining features predict "female" with AUC 0.71 (both logistic regression and gradient boosting). The
strongest single proxy is **age** (AUC 0.64): 48 % of applicants aged ≤ 27 carry the "female" code, against 20–24 % of
older applicants. Employment duration (0.62) and housing (0.59) come next. **Evidence against.** The unaware score itself
separates the sexes only with AUC 0.53, and dropping age, employment duration and housing cuts the sex gap to 0.019
(AUC unchanged at 0.783). In other words, sex "leaks" mainly through life stage. Because the A92 code also contains male
singles, part of this "gender" signal may in fact be **marital status and age**. **Intersectional result:** young men and
young women are approved least often (64.6 % and 65.5 %, against 79.5 % for older men). The equalized-odds gap of 0.20 is
the largest in the audit. Young men have the lowest true-positive rate (0.70): good young payers are refused most often.

**Mitigation and trade-off.** I compared two methods. (a) Kamiran–Calders **reweighing** on (sex, label), with strength 0
→ 3; it needs sex only during training. (b) A **separate decision threshold** for "female" applicants (0.30 → 0.55); this
needs sex at decision time, which is disparate treatment and is unlawful in many jurisdictions. I fixed the selection
rule before looking at the curve: the smallest strength with mean DP < 0.03 and an accuracy loss below 0.5 pp. This gives
**reweighing strength 2.0**: DP 0.048 → 0.028 ± 0.021, EO 0.046 → 0.036 ± 0.023, and accuracy 0.751 → 0.750. A threshold
of 0.45 for women reaches DP 0.009 and EO 0.031, but each step beyond that point raises EO quickly (EO 0.25 at a
threshold of 0.30). Fairness bought on one metric is paid for on another. **The age gap (DP 0.128 ± 0.021) is not fixed
by the sex mitigation.** I flag it as the main open risk in the Model Card.

![Accuracy vs demographic parity (left) and vs equalized odds (right) for both mitigations (mean ± sd over 5 seeds).](../figures/stage3_tradeoff.png){width=88%}

# 5. Stage 4 — Deployment and monitoring

This is an **academic prototype, not a banking approval system**. A **FastAPI** service (`api/main.py`) exposes `/health` and `/predict`. The **Pydantic** schema validates types, ranges
and the allowed categories. It uses `extra="forbid"`, so a request that contains `sex` or `personal_status_sex` is
rejected with 422. The service never declines a loan automatically: low scores return `refer_to_human_review`. It also
returns the Stage 1 segment. A slim, non-root **Dockerfile** has a health check. There are **17 pytest tests**: API
validation, determinism, monotonic risk, PSI/KS behaviour, the reweighing identity and known-value fairness metrics.
**GitHub Actions** run three jobs: ruff lint → retrain + pytest + drift check → docker build + container smoke test.
**MLflow** logs the parameters, metrics and model bundle of v1 (unaware) and v2 (reweighed, deployed). On the held-out 20 %,
v2 has AUC 0.755 vs 0.750 and a sex DP of 0.002 vs 0.038.

**Drift (economic shock).** Batches of 1,000 applications are resampled from the holdout (20 repetitions). The shock
raises loan amounts and durations and moves applicants to negative balances, short employment and no savings. It also
adds **concept drift**: more defaults at the same features. At severity 1, 3.6 features per batch cross PSI 0.25 on average (in the first batch: amount 0.39,
duration 0.35, employment 0.31, with status just below at 0.246), the KS test flags amount and duration (Bonferroni, α = 0.01), the score PSI
reaches 0.42 ± 0.05, AUC falls from 0.76 to 0.66, and approvals fall from 71 % to 56 %. **The noise floor matters:** with
no shift at all, the maximum feature PSI is already 0.10 ± 0.02 because there are many small bins. KS also fires 0.7 times per batch with
no shift, because resampled batches contain many repeated rows. So I alert at PSI 0.25, not at 0.10, and treat KS
alone as a warning. **Concept-only drift is invisible to PSI:** the features stay identical, every PSI stays at 0.10 and the
alerts stay silent, while AUC falls to 0.64. PSI must therefore be paired with monitoring of matured-loan labels.
**Rollback** (README): `python scripts/rollback.py` switches `models/registry.json` back to the previous version. Pinning
`MODEL_VERSION=v1` on the container does the same without a rebuild, and `/health` confirms which version is live.

![Feature PSI, score PSI and AUC as shock severity grows; the dashed line is concept-only drift.](../figures/stage4_drift.png){width=92%}

# 6. Limitations

The data has only 1,000 rows from the 1970s, and bad loans were heavily oversampled. Many intervals are therefore wide:
the sex DP interval of the unaware model almost touches zero. The "sex" variable is wrong for part of the sample, so all
sex results are about a *code*, not about verified gender. The labels are past lending outcomes, so equalized odds
measures parity with respect to a possibly biased history. Age is both a legitimate risk factor and a protected
characteristic; I did not resolve that tension. The segments depend on the encoding: they are moderately method-dependent
(ARI 0.21–0.48). The generator results come from small models and short training, and the GAN might improve with tuning.
Finally, the drift scenarios are simulated, not observed.

# 7. Stage 5 case study — the Apple Card credit-limit controversy (2019–2021)

In November 2019, software developer David Heinemeier Hansson reported on social media that the Apple Card, issued by
Goldman Sachs, gave him a credit limit 20 times higher than his wife's. The couple filed joint tax returns, and he said
she had the better credit score. Other customers, including Apple co-founder Steve Wozniak, described similar
experiences. The New York State Department of Financial Services (NYDFS) opened an investigation. Goldman's defence was
the one my thesis tests: the algorithm does not use gender, and decisions rest on creditworthiness. Hansson's reply
summed up the problem: no gender-discrimination *intent*, but a gender-discrimination *outcome* from a black box.

The NYDFS report of March 2021 found **no unlawful discrimination under fair-lending law**. The investigation reviewed
thousands of pages of records, interviewed applicants and witnesses, and analysed underwriting data for about 400,000
New York applicants. The individual differences were explained by credit factors. One example: a person who used a
spouse's cards only as an authorised user builds little credit history of their own. The regulator also said the rules
need to be modernised, and Goldman later improved transparency for declined applicants.

My results reproduce both halves of this story. *First*, "we don't use gender" is not a fairness guarantee: in my data,
the remaining features recover the sex code with AUC 0.71, and the unaware model still shows a gap. *Second*,
investigating a gap is different from proving discrimination.
*Limits of the public evidence:* the viral evidence was two couples, the model and data are not public, and "no
unlawful discrimination" is a legal finding for New York applicants, not a measurement of every fairness metric. In my data, most of the gap is carried by legitimate-looking
credit variables (age, employment duration, housing), just as the NYDFS found that credit history explained the
differences. Those variables can still encode a structural disadvantage, like the authorised-user effect in the Apple
case. The lesson for my Model Card is to measure outcome disparities with uncertainty intervals, to explain individual
decisions, and to give applicants a human appeal. A viral pair of anecdotes (n = 2) cannot show discrimination, and
neither can a gap whose 95 % interval crosses zero. But neither should the absence of the gender column end the
investigation.

# 8. Essay — My project in 2030

Statements about the present are facts (from my results or sources); statements about 2030 are my predictions.
**Foundation models.** *Prediction:* banks will score applicants with large
tabular foundation models and LLM agents that read bank statements, not with a 57-feature logistic regression. My
Stage 2 finding then becomes central: a latent space trained without sex still encoded it (AUC 0.68). A foundation model
trained on billions of records will encode protected traits even more densely. A fairness audit will therefore need
proxy probes on embeddings, not only on input columns.

**Regulation.** *Fact:* under the EU AI Act, creditworthiness scoring of natural persons is a *high-risk* use. By 2030 a model
like mine would need documented data governance, bias examination, logging, human oversight and post-market monitoring.
*Prediction:* these are exactly the Model Card, the bootstrap fairness intervals, the drift alerts and the rollback plan of this
project, but they will be mandatory and audited. Kazakhstan is building its own AI legislation, and Kazakh banks
offering instant consumer credit will face similar duties. An important design point: my selected mitigation uses
sex only during training. Regulators are likely to accept this kind of mitigation more readily than thresholds that use
sex at decision time.

**Edge AI and privacy.** *Prediction:* pre-scoring may run on the customer's phone, so raw financial data never leaves the device. Monitoring will
become federated: PSI computed on aggregated histograms, which my drift code already uses. Concept drift will remain
hard, because labels mature only after months. **Synthetic data.** *Fact:* in my tests synthetic data did not
raise AUC, and SMOTE nearly copied customers. *Prediction:* synthetic data will be used for testing and sharing, with
a mandatory privacy test, not for accuracy.

**Explainability and automated lending.** *Prediction:* by 2030 an applicant will expect a reason and a counterfactual: "With a guarantor, or with a
duration under 24 months, you would be approved." A 2019 Apple-Card-style controversy will be settled by such
explanations, plus continuous intersectional fairness audits with confidence intervals, instead of by tweets; the
safe pattern for automated lending will be "automatic approve, human-reviewed decline". My thesis will still hold, and more
strongly: removing a column removes nothing from a model that can rebuild the information. Fairness will have to be
measured, mitigated and monitored continuously, not assumed.

# References

Grömping, U. (2019). *South German Credit Data: Correcting a Widely Used Data Set.* Report 4/2019, Beuth University of
Applied Sciences Berlin; UCI ML Repository, South German Credit (doi:10.24432/C5X89F). ·
Hofmann, H. (1994). Statlog (German Credit Data), UCI ML Repository. ·
Kamiran, F. & Calders, T. (2012). Data preprocessing techniques for classification without discrimination. *KAIS* 33. ·
Gulrajani, I. et al. (2017). Improved training of Wasserstein GANs. *NeurIPS.* ·
Kingma, D. & Welling, M. (2014). Auto-encoding variational Bayes. *ICLR*; Higgins, I. et al. (2017). β-VAE. *ICLR.* ·
Chawla, N. et al. (2002). SMOTE. *JAIR* 16. · Hardt, M., Price, E. & Srebro, N. (2016). Equality of opportunity in
supervised learning. *NeurIPS.* · Mitchell, M. et al. (2019). Model cards for model reporting. *FAT\**. ·
New York State Department of Financial Services (2021). *Report on Apple Card Investigation*, March 2021.

**Use of AI tools.** An AI assistant (Claude, Anthropic) was used to draft code and report text. Every number is produced
by the scripts in this repository (`results/`), and I can explain and reproduce each of them.
