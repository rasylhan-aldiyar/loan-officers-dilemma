# Essay — My project in 2030

Each paragraph separates **[Fact]** (true today, with a source or from my own results) from **[Prediction]** (my
opinion, which may be wrong).

**Foundation models.** [Fact] My credit model is a 57-feature logistic regression. Yet even my small CVAE, which never
saw sex, encoded it in its latent space (probe AUC 0.68). [Prediction] By 2030, banks will score applicants with tabular
foundation models and LLM agents that read bank statements. These models will encode protected traits even more
densely, so audits must probe embeddings, not only input columns.

**Regulation.** [Fact] The EU AI Act lists creditworthiness assessment of natural persons as a *high-risk* use. Such
systems need risk management, data governance, logging, human oversight and post-market monitoring. [Prediction] By
2030 these duties will be audited routinely. The artefacts of this project — Model Card, bootstrap fairness intervals,
drift alerts and rollback plan — will be the *minimum*, not extras. Kazakhstan and the region will adopt similar rules
for instant consumer lending.

**Automated lending.** [Fact] My API never rejects automatically; low scores go to human review. [Prediction] Pressure
for instant decisions will push towards full automation for small loans. The defensible design will be "automatic
approve, human-reviewed decline", plus fast appeals.

**Fairness audits.** [Fact] In my data, an audit on sex alone would have missed the largest gap, which is by age
(DP 0.16), and the intersectional gap for young applicants (EO 0.22). [Prediction] Continuous, intersectional audits
with confidence intervals will replace one-off checks, run by third parties on standardised test sets.

**Explainability.** [Fact] Logistic regression gives per-feature contributions directly. [Prediction] Applicants will
expect a reason and a counterfactual for every decision. Opaque models will need certified explanation methods, or
they will be replaced by interpretable ones for this use.

**Edge AI and privacy.** [Fact] My drift monitoring needs only histograms (PSI), not raw records. [Prediction]
Pre-scoring will run on the customer's phone, and monitoring will be federated: banks will share aggregated
histograms, not data. Differential privacy will become standard for any shared training data.

**Synthetic data.** [Fact] My SMOTE samples looked "perfect" (C2ST 0.45) but 99.8 % of them were closer to a real
customer than 95 % of unseen customers are; the VAE and GAN were safer but still twice as "close" as real holdout data.
Synthetic data did not improve AUC. [Prediction] Synthetic data will be used for testing and sharing, not for
accuracy. Regulators will require a privacy test (DCR or membership inference) before any synthetic set leaves a bank.

**Conclusion.** [Prediction] The thesis will hold more strongly in 2030: removing a column removes nothing from a model
that can rebuild the information. Fairness must be measured, mitigated and monitored continuously, not assumed.
