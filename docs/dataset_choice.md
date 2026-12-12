# Dataset choice

| Criterion | **German Credit (chosen)** | UCI Adult Income | Give Me Some Credit (Kaggle) |
|---|---|---|---|
| Real credit decision as target | yes: good/bad loan | no: income > 50K (a proxy for creditworthiness) | yes: serious delinquency in 2 years |
| Protected attributes | sex (noisy code), age | sex, race, age (clean) | age only, **no sex** |
| Size | 1,000 | 48,842 | 150,000 |
| Mixed categorical + numeric (needed for tabular VAE/GAN) | yes (13 cat + 7 num) | yes | almost only numeric |
| Minority class for synthesis | bad loans 30 % | >50K 24 % | delinquent 6.7 % |
| Licence / access | CC BY 4.0, UCI, direct download | CC BY 4.0, UCI | Kaggle competition rules, login required |

**Why German Credit.** It is the only one of the three that is both a **real credit decision** and contains a
**sex variable**, which the thesis ("removing the gender column…") needs. Give Me Some Credit has no sex at all, so
the thesis could not be tested without inventing protected attributes; Adult is not a credit dataset.

**Costs of this choice (stated up front).**
* Small n = 1,000 → wide confidence intervals; every result is given with CI or mean ± sd.
* The sex code is wrong for part of the sample (Grömping 2019, *South German Credit*): A92 mixes women with
  male singles. I treat "sex" as a noisy proxy and also audit age (clean).
* 1970s German data with bad loans oversampled; base rates are not today's.

**Source.** Hofmann, H. (1994). Statlog (German Credit Data). UCI ML Repository. doi:10.24432/C5NC77. Licence CC BY 4.0.
Labelled CSV mirror used: `https://raw.githubusercontent.com/selva86/datasets/master/GermanCredit.csv`
(two label errors fixed — see `data/README.md`). Features: 7 numeric (duration, amount, installment_rate,
present_residence, age, number_credits, people_liable), 12 categorical (status, credit_history, purpose, savings,
employment_duration, other_debtors, property, other_installment_plans, housing, job, telephone, foreign_worker) and
`personal_status_sex` (used only to build the protected attribute). Target `credit_risk` (1 = good). No missing
values, no duplicates.
